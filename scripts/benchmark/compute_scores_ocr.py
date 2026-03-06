#!/usr/bin/env python3
"""Run the benchmarking process for OCR-noisy datasets."""

import argparse
import pathlib
import json
import pandas as pd
from loguru import logger
from tqdm import tqdm
from sc_segmenter.segmenters.hierarchical_segmenter import HierarchicalSegmenter


def parse_arguments():
    parser = argparse.ArgumentParser(
        description="Run segmentation benchmark on OCR-noisy data"
    )
    parser.add_argument(
        "--language", type=str, required=True,
        choices=["grc", "lat", "seals"]
    )
    parser.add_argument(
        "--noise_level", type=str, required=True,
        choices=["mild", "severe", "sota"]
    )
    parser.add_argument(
        "--annotation", type=str,
        choices=["binary", "quadri"], default="binary"
    )
    parser.add_argument("--beam_width", type=int, default=3)
    return parser.parse_args()


def main():
    args = parse_arguments()

    logger.info(
        f"Starting OCR benchmark: {args.language}, {args.noise_level}, "
        f"HIERARCHICAL, {args.annotation}, beam_width={args.beam_width}"
    )

    FILE_PATH = pathlib.Path(__file__).parent.resolve()
    MODEL_PATH = (
        f"SphRbtHyk/{args.language}_character-classifier-{args.annotation}-final"
    )
    AR_MODEL = f"SphRbtHyk/{args.language}_xglm-564M-finetuned"

    # Load clean ground truth
    with open(f"{FILE_PATH}/test_datasets/{args.language}/ms.json") as f:
        clean_dataset = json.load(f)

    # Load noisy dataset
    noise_prefix_map = {"grc": "greek", "lat": "lat", "seals": "seals"}
    noise_prefix = noise_prefix_map[args.language]
    noisy_path = (
        f"{FILE_PATH}/test_datasets/ocr/{args.language}/"
        f"{noise_prefix}_{args.noise_level}.json"
    )
    with open(noisy_path) as f:
        noisy_dataset = json.load(f)

    logger.info(f"Loaded noisy dataset from {noisy_path}")

    scores = []
    segmentations = []

    segmenter = HierarchicalSegmenter(
        autoregressive_model_path=AR_MODEL,
        character_model_path=MODEL_PATH,
        beam_width=args.beam_width
    )

    # Count total number of verses
    total_verses = sum(
        len(chapter_content)
        for ms_content in noisy_dataset.values()
        for chapter_content in ms_content.values()
    )

    logger.info(f"Processing {total_verses} verses...")

    ix = 0
    errors = 0
    skipped = 0

    with tqdm(
        total=total_verses,
        desc=f"HIERARCHICAL {args.language} {args.noise_level}",
        unit="verse"
    ) as pbar:
        for ms, ms_content in noisy_dataset.items():
            for chapter, chapter_content in ms_content.items():
                for verse, noisy_text in chapter_content.items():
                    try:
                        # Get corresponding clean ground truth
                        if (ms not in clean_dataset or
                                chapter not in clean_dataset.get(ms, {}) or
                                verse not in clean_dataset.get(ms, {}).get(chapter, {})):
                            skipped += 1
                            pbar.update(1)
                            continue

                        clean_text = clean_dataset[ms][chapter][verse]
                        noisy_input = noisy_text.replace(" ", "")
                        ground_truth = clean_text.split()

                        # Compute scores with noisy=True for alignment
                        segmented = segmenter.compute_scores(
                            text=noisy_input,
                            ground_truth=ground_truth,
                            noisy=True
                        )
                        scores.append(segmented)

                        predicted_words = segmenter.segment(text=noisy_input)
                        segmentations.append({
                            "ref": f"{ms}/{chapter}/{verse}",
                            "clean": clean_text,
                            "noisy": noisy_text,
                            "predicted": " ".join(predicted_words)
                        })
                        ix += 1
                        pbar.update(1)
                        pbar.set_postfix({'ok': ix, 'err': errors, 'skip': skipped})

                    except Exception as e:
                        errors += 1
                        logger.error(f"Problem at {ms}/{chapter}/{verse}: {e}")
                        pbar.update(1)

    logger.info(f"Completed: {ix} ok, {errors} errors, {skipped} skipped")

    if scores:
        scores_df = pd.DataFrame(scores).mean()
        output_file = (
            f"results/{args.language}_{args.noise_level}_{args.annotation}_"
            f"HIERARCHICAL_{args.beam_width}.csv"
        )
        scores_df.to_csv(output_file)
        logger.info(f"Results saved to {output_file}")
        logger.info(f"Mean scores:\n{scores_df}")

        seg_file = (
            f"results/{args.language}_{args.noise_level}_HIERARCHICAL_"
            f"{args.annotation}_{args.beam_width}_segments.json"
        )
        with open(seg_file, "w") as f:
            json.dump(segmentations, f, indent=2, ensure_ascii=False)
        logger.info(f"Segmentations saved to {seg_file}")
    else:
        logger.error("No successful segmentations to save!")


if __name__ == "__main__":
    main()
