"""Extract OCR results of Codex Bezae (Greek and Latin, 12 pages each)
using Churro as well as the corresponding ground truth transcription.

# Required mapping between the folios and their transcriptions:
# Verso (v) folios -> Greek manuscript (20005)
# Recto (r) folios -> Latin manuscript (VL5)

# 181r: Jean 21:9-19 (Latin)
# 180v: Jean 21:9-19 (Greek)
# 125v: Jean 6:24-33 (Greek)
# 126r: Jean 6:24-33 (Latin)
# 131v: Jean 7:22-32 (Greek)
# 132r: Jean 7:22-32 (Latin)
# 137v: Jean 8:40-51 (Greek)
# 138r: Jean 8:40-51 (Latin)
# 113v: Jean 3:26-36/ Jean 4:1 (Greek)
# 114r: Jean 3:26-36/ Jean 4:1 (Latin)
"""

import json
from pathlib import Path
from typing import Union

from churro_extract import TranscriptionExtractor

# Mapping from folio to Bible verses (chapter, start_verse, end_verse)
# For verses spanning multiple chapters, use list of tuples
FOLIO_MAPPING: dict[str, list[tuple[int, int, int]]] = {
    "181r": [(21, 9, 19)],
    "180v": [(21, 9, 19)],
    "125v": [(6, 24, 33)],
    "126r": [(6, 24, 33)],
    "131v": [(7, 22, 32)],
    "132r": [(7, 22, 32)],
    "137v": [(8, 40, 51)],
    "138r": [(8, 40, 51)],
    "113v": [(3, 26, 36), (4, 1, 1)],
    "114r": [(3, 26, 36), (4, 1, 1)],
}

# Manuscript IDs
GREEK_MS_ID = "20005"
LATIN_MS_ID = "VL5"


def compute_cer(reference: str, hypothesis: str) -> float:
    """Compute Character Error Rate between reference and hypothesis.

    Uses Levenshtein distance normalized by reference length.
    Whitespace is ignored in the comparison.

    Args:
        reference (str): The ground truth text.
        hypothesis (str): The OCR output text.

    Returns:
        float: The Character Error Rate (0.0 = perfect, 1.0 = 100% errors).
    """
    # Remove all whitespace
    reference = "".join(reference.split())
    hypothesis = "".join(hypothesis.split())

    if not reference:
        return 0.0 if not hypothesis else 1.0

    # Levenshtein distance using dynamic programming
    ref_len = len(reference)
    hyp_len = len(hypothesis)

    # Create distance matrix
    dp = [[0] * (hyp_len + 1) for _ in range(ref_len + 1)]

    for i in range(ref_len + 1):
        dp[i][0] = i
    for j in range(hyp_len + 1):
        dp[0][j] = j

    for i in range(1, ref_len + 1):
        for j in range(1, hyp_len + 1):
            if reference[i - 1] == hypothesis[j - 1]:
                dp[i][j] = dp[i - 1][j - 1]
            else:
                dp[i][j] = 1 + min(
                    dp[i - 1][j],      # deletion
                    dp[i][j - 1],      # insertion
                    dp[i - 1][j - 1]   # substitution
                )

    return dp[ref_len][hyp_len] / ref_len


def extract_ground_truth(
    ms_data: dict,
    manuscript_id: str,
    verse_ranges: list[tuple[int, int, int]]
) -> str:
    """Extract ground truth text from manuscript data.

    Args:
        ms_data (dict): The manuscript JSON data.
        manuscript_id (str): The manuscript ID (e.g., "20005" or "VL5").
        verse_ranges (list[tuple[int, int, int]]): List of (chapter, start, end)
            verse ranges to extract.

    Returns:
        str: Concatenated ground truth text.
    """
    if manuscript_id not in ms_data:
        raise ValueError(f"Manuscript {manuscript_id} not found in data")

    manuscript = ms_data[manuscript_id]
    verses = []

    for chapter, start_verse, end_verse in verse_ranges:
        chapter_str = str(chapter)
        if chapter_str not in manuscript:
            continue

        chapter_data = manuscript[chapter_str]
        for verse_num in range(start_verse, end_verse + 1):
            verse_str = str(verse_num)
            if verse_str in chapter_data:
                verses.append(chapter_data[verse_str])

    return " ".join(verses)


def is_verso(folio_name: str) -> bool:
    """Check if a folio is verso (ends with 'v').

    Args:
        folio_name (str): The folio name (e.g., "180v", "181r").

    Returns:
        bool: True if verso (Greek), False if recto (Latin).
    """
    return folio_name.endswith("v")


def run_extraction(
    images_folder: Union[str, Path],
    grc_ms_json_path: Union[str, Path],
    lat_ms_json_path: Union[str, Path],
    output_folder: Union[str, Path],
) -> dict[str, float]:
    """Run the full extraction pipeline.

    Args:
        images_folder (str | Path): Folder containing folio images.
        grc_ms_json_path (str | Path): Path to the Greek manuscript JSON file.
        lat_ms_json_path (str | Path): Path to the Latin manuscript JSON file.
        output_folder (str | Path): Folder where to save transcriptions.

    Returns:
        dict[str, float]: Dictionary mapping folio names to their CER scores.
    """
    images_folder = Path(images_folder)
    output_folder = Path(output_folder)
    output_folder.mkdir(parents=True, exist_ok=True)

    # Load manuscript data
    print("Loading manuscript data...")
    with open(grc_ms_json_path, "r", encoding="utf-8") as f:
        grc_ms_data = json.load(f)
    with open(lat_ms_json_path, "r", encoding="utf-8") as f:
        lat_ms_data = json.load(f)

    # Initialize Churro extractor
    print("Loading Churro model...")
    extractor = TranscriptionExtractor()

    cer_scores: dict[str, float] = {}

    # Process each image
    image_extensions = (".jpg", ".jpeg", ".png", ".tif", ".tiff")
    image_files = [
        f for f in images_folder.iterdir()
        if f.suffix.lower() in image_extensions
    ]

    for image_file in image_files:
        folio_name = image_file.stem

        # Determine language based on folio name
        if is_verso(folio_name):
            ms_data = grc_ms_data
            ms_id = GREEK_MS_ID
            lang = "Greek"
        else:
            ms_data = lat_ms_data
            ms_id = LATIN_MS_ID
            lang = "Latin"

        print(f"Processing {folio_name} ({lang})...")

        # Get OCR transcription
        transcription = extractor.transcribe(image_file)
        output_path = output_folder / f"{folio_name}.txt"
        output_path.write_text(transcription, encoding="utf-8")

        # Get ground truth if mapping exists
        if folio_name in FOLIO_MAPPING:
            verse_ranges = FOLIO_MAPPING[folio_name]
            ground_truth = extract_ground_truth(ms_data, ms_id, verse_ranges)
            gt_path = output_folder / f"{folio_name}_gt.txt"
            gt_path.write_text(ground_truth, encoding="utf-8")

            # Compute CER
            cer = compute_cer(ground_truth, transcription)
            cer_scores[folio_name] = cer
            print(f"  CER: {cer:.4f}")
        else:
            print(f"  No ground truth mapping for {folio_name}")

    return cer_scores


if __name__ == "__main__":
    # Paths
    script_dir = Path(__file__).parent
    images_folder = script_dir / "sample_images"
    grc_ms_json = script_dir.parent / "ocr/datasets/manuscripts.json"
    lat_ms_json = script_dir.parent / "benchmark/test_datasets/lat/ms.json"
    output_folder = script_dir / "transcriptions/churro"

    # Run extraction
    print("=" * 60)
    print("Extracting Codex Bezae transcriptions")
    print("  Verso (v) -> Greek (20005)")
    print("  Recto (r) -> Latin (VL5)")
    print("=" * 60)

    cer_scores = run_extraction(
        images_folder=images_folder,
        grc_ms_json_path=grc_ms_json,
        lat_ms_json_path=lat_ms_json,
        output_folder=output_folder,
    )

    # Print summary
    print("\n" + "=" * 60)
    print("CER Summary")
    print("=" * 60)

    # Separate by language
    greek_scores = {k: v for k, v in cer_scores.items() if is_verso(k)}
    latin_scores = {k: v for k, v in cer_scores.items() if not is_verso(k)}

    print("\nGreek (verso):")
    for folio, cer in sorted(greek_scores.items()):
        print(f"  {folio}: {cer:.4f}")
    if greek_scores:
        avg_grc = sum(greek_scores.values()) / len(greek_scores)
        print(f"  Average: {avg_grc:.4f}")

    print("\nLatin (recto):")
    for folio, cer in sorted(latin_scores.items()):
        print(f"  {folio}: {cer:.4f}")
    if latin_scores:
        avg_lat = sum(latin_scores.values()) / len(latin_scores)
        print(f"  Average: {avg_lat:.4f}")

    if cer_scores:
        avg_cer = sum(cer_scores.values()) / len(cer_scores)
        print(f"\nOverall Average CER: {avg_cer:.4f}")
