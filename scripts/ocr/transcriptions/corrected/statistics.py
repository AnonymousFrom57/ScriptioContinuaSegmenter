"""General script for generate statistics regarding the comparison of the
ground truth files (gt) and the general files.

Script outputs:
    - Total number of token in transcription and ground truth
    - Character Error Rate (not taking into account spaces)
    - Word Error Rate (Jaccard distance on word sets)
    - Accuracy of segmentation between words

Depending on Latin and on Greek (Latin -> r files, Greek -> v files)
"""

import os
from pathlib import Path
from collections import defaultdict


def compute_cer(transcription: str, ground_truth: str) -> float:
    """Compute Character Error Rate (CER) using Jaccard distance (1 - Jaccard similarity)."""
    trans_no_spaces = set(transcription.replace(" ", "").lower())
    gt_no_spaces = set(ground_truth.replace(" ", "").lower())

    if len(gt_no_spaces) == 0 and len(trans_no_spaces) == 0:
        return 0.0
    if len(gt_no_spaces) == 0 or len(trans_no_spaces) == 0:
        return 1.0

    intersection = len(trans_no_spaces & gt_no_spaces)
    union = len(trans_no_spaces | gt_no_spaces)

    jaccard_similarity = intersection / union
    return 1 - jaccard_similarity


def compute_wer(transcription: str, ground_truth: str) -> float:
    """Compute Word Error Rate (WER) using Jaccard distance on word sets."""
    trans_words = set(transcription.lower().split())
    gt_words = set(ground_truth.lower().split())

    if len(gt_words) == 0 and len(trans_words) == 0:
        return 0.0
    if len(gt_words) == 0 or len(trans_words) == 0:
        return 1.0

    intersection = len(trans_words & gt_words)
    union = len(trans_words | gt_words)

    jaccard_similarity = intersection / union
    return 1 - jaccard_similarity


def compute_segmentation_accuracy(transcription: str, ground_truth: str) -> float:
    """
    Compute segmentation accuracy by comparing word boundaries.

    We align characters (ignoring spaces) and check if the word boundaries
    in the transcription match those in the ground truth.
    """
    # Build boundary sets: positions where a space occurs after the character
    def get_boundaries(text: str) -> set:
        """Get character positions (in no-space version) after which a word boundary exists."""
        boundaries = set()
        char_pos = 0
        for i, c in enumerate(text):
            if c == " ":
                continue
            # Check if next non-space character is preceded by a space
            if i + 1 < len(text) and text[i + 1] == " ":
                boundaries.add(char_pos)
            char_pos += 1
        return boundaries

    trans_boundaries = get_boundaries(transcription.lower())
    gt_boundaries = get_boundaries(ground_truth.lower())

    if len(gt_boundaries) == 0:
        return 1.0 if len(trans_boundaries) == 0 else 0.0

    # Count correct boundaries (present in both)
    correct = len(trans_boundaries & gt_boundaries)

    # Precision and recall
    precision = correct / len(trans_boundaries) if trans_boundaries else 0.0
    recall = correct / len(gt_boundaries) if gt_boundaries else 0.0

    # F1 score as accuracy measure
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def count_tokens(text: str) -> int:
    """Count the number of tokens (words) in text."""
    return len(text.split())


def main():
    script_dir = Path(__file__).parent

    # Find all transcription files (not ground truth)
    transcription_files = [f for f in os.listdir(script_dir)
                           if f.endswith(".txt") and not f.endswith("_gt.txt")
                           and f != "statistics.py"]

    greek_stats = defaultdict(list)
    latin_stats = defaultdict(list)

    greek_files = []
    latin_files = []

    for trans_file in sorted(transcription_files):
        gt_file = trans_file.replace(".txt", "_gt.txt")

        trans_path = script_dir / trans_file
        gt_path = script_dir / gt_file

        if not gt_path.exists():
            print(f"Warning: No ground truth found for {trans_file}")
            continue

        with open(trans_path, "r", encoding="utf-8") as f:
            transcription = f.read().strip()

        with open(gt_path, "r", encoding="utf-8") as f:
            ground_truth = f.read().strip()

        # Compute statistics
        trans_tokens = count_tokens(transcription)
        gt_tokens = count_tokens(ground_truth)
        cer = compute_cer(transcription, ground_truth)
        wer = compute_wer(transcription, ground_truth)
        seg_accuracy = compute_segmentation_accuracy(transcription, ground_truth)

        file_stats = {
            "file": trans_file,
            "trans_tokens": trans_tokens,
            "gt_tokens": gt_tokens,
            "cer": cer,
            "wer": wer,
            "seg_accuracy": seg_accuracy
        }

        # Determine language based on filename suffix
        base_name = trans_file.replace(".txt", "")
        if base_name.endswith("v"):
            greek_stats["files"].append(file_stats)
            greek_files.append(trans_file)
        elif base_name.endswith("r"):
            latin_stats["files"].append(file_stats)
            latin_files.append(trans_file)

    # Print results
    def print_stats(language: str, stats: dict):
        print(f"\n{'='*60}")
        print(f"{language} Statistics")
        print(f"{'='*60}")

        if not stats["files"]:
            print("No files found.")
            return

        total_trans_tokens = 0
        total_gt_tokens = 0
        total_cer = 0
        total_wer = 0
        total_seg_accuracy = 0

        print(f"\n{'File':<15} {'Trans Tok':>10} {'GT Tok':>10} {'CER':>8} {'WER':>8} {'Seg Acc':>8}")
        print("-" * 70)

        for file_stats in stats["files"]:
            print(f"{file_stats['file']:<15} {file_stats['trans_tokens']:>10} "
                  f"{file_stats['gt_tokens']:>10} {file_stats['cer']:>8.4f} "
                  f"{file_stats['wer']:>8.4f} {file_stats['seg_accuracy']:>8.4f}")
            total_trans_tokens += file_stats["trans_tokens"]
            total_gt_tokens += file_stats["gt_tokens"]
            total_cer += file_stats["cer"]
            total_wer += file_stats["wer"]
            total_seg_accuracy += file_stats["seg_accuracy"]

        n_files = len(stats["files"])
        print("-" * 70)
        print(f"{'TOTAL/AVG':<15} {total_trans_tokens:>10} {total_gt_tokens:>10} "
              f"{total_cer/n_files:>8.4f} {total_wer/n_files:>8.4f} {total_seg_accuracy/n_files:>8.4f}")

        print(f"\nSummary:")
        print(f"  - Number of files: {n_files}")
        print(f"  - Total tokens in transcriptions: {total_trans_tokens}")
        print(f"  - Total tokens in ground truth: {total_gt_tokens}")
        print(f"  - Average Character Error Rate: {total_cer/n_files:.4f} ({total_cer/n_files*100:.2f}%)")
        print(f"  - Average Word Error Rate: {total_wer/n_files:.4f} ({total_wer/n_files*100:.2f}%)")
        print(f"  - Average Segmentation Accuracy (F1): {total_seg_accuracy/n_files:.4f} ({total_seg_accuracy/n_files*100:.2f}%)")

    print_stats("GREEK (verso pages)", greek_stats)
    print_stats("LATIN (recto pages)", latin_stats)

    # Overall summary
    print(f"\n{'='*60}")
    print("OVERALL SUMMARY")
    print(f"{'='*60}")
    all_files = greek_stats["files"] + latin_stats["files"]
    if all_files:
        total_trans = sum(f["trans_tokens"] for f in all_files)
        total_gt = sum(f["gt_tokens"] for f in all_files)
        avg_cer = sum(f["cer"] for f in all_files) / len(all_files)
        avg_wer = sum(f["wer"] for f in all_files) / len(all_files)
        avg_seg = sum(f["seg_accuracy"] for f in all_files) / len(all_files)

        print(f"  - Total files processed: {len(all_files)}")
        print(f"  - Greek files: {len(greek_stats['files'])}")
        print(f"  - Latin files: {len(latin_stats['files'])}")
        print(f"  - Total transcription tokens: {total_trans}")
        print(f"  - Total ground truth tokens: {total_gt}")
        print(f"  - Overall Average CER: {avg_cer:.4f} ({avg_cer*100:.2f}%)")
        print(f"  - Overall Average WER: {avg_wer:.4f} ({avg_wer*100:.2f}%)")
        print(f"  - Overall Average Segmentation Accuracy: {avg_seg:.4f} ({avg_seg*100:.2f}%)")


if __name__ == "__main__":
    main()
