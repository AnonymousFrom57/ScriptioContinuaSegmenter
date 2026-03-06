#!/usr/bin/env python3
"""Visual check of alignment and boundary projection for noisy OCR evaluation."""

import difflib
from typing import List, Set, Tuple


def extract_boundaries(words: List[str]) -> Set[int]:
    """Extract boundary positions from word list."""
    boundaries = set()
    position = 0
    for i, word in enumerate(words):
        position += len(word)
        if i < len(words) - 1:
            boundaries.add(position)
    return boundaries


def align_texts(source: str, target: str) -> List[Tuple[str, int, int, int, int]]:
    """Align two texts using difflib."""
    matcher = difflib.SequenceMatcher(None, source, target, autojunk=False)
    return matcher.get_opcodes()


def project_boundaries(
    gt_boundaries: Set[int],
    gt_continuous: str,
    noisy_text: str,
    opcodes: List[Tuple[str, int, int, int, int]]
) -> Tuple[Set[int], dict]:
    """Project boundaries and return mapping for visualization."""
    gt_to_noisy = {}
    gt_pos = 0
    noisy_pos = 0

    for op, src_start, src_end, tgt_start, tgt_end in opcodes:
        src_len = src_end - src_start
        tgt_len = tgt_end - tgt_start

        if op == 'equal':
            for i in range(src_len):
                gt_to_noisy[gt_pos + i] = noisy_pos + i
            gt_pos += src_len
            noisy_pos += tgt_len
        elif op == 'replace':
            for i in range(src_len):
                ratio = i / src_len if src_len > 0 else 0
                gt_to_noisy[gt_pos + i] = noisy_pos + int(ratio * tgt_len)
            gt_pos += src_len
            noisy_pos += tgt_len
        elif op == 'delete':
            for i in range(src_len):
                gt_to_noisy[gt_pos + i] = noisy_pos
            gt_pos += src_len
        elif op == 'insert':
            noisy_pos += tgt_len

    gt_to_noisy[len(gt_continuous)] = len(noisy_text)

    projected = set()
    for boundary in gt_boundaries:
        if boundary in gt_to_noisy:
            projected.add(gt_to_noisy[boundary])

    return projected, gt_to_noisy


def visualize_boundaries(text: str, boundaries: Set[int], label: str) -> None:
    """Print text with boundary markers."""
    print(f"{label}:")
    print(f"  Text: '{text}'")

    # Create marker line
    markers = [' '] * (len(text) + 1)
    for b in boundaries:
        if b <= len(text):
            markers[b] = '|'

    print(f"        {''.join(markers)}")
    print(f"  Boundaries: {sorted(boundaries)}")


def visualize_alignment(gt: str, noisy: str, opcodes) -> None:
    """Print alignment visualization."""
    print("\nAlignment operations:")
    for op, i1, i2, j1, j2 in opcodes:
        gt_part = gt[i1:i2] if i2 > i1 else "∅"
        noisy_part = noisy[j1:j2] if j2 > j1 else "∅"
        print(f"  {op:8s}: GT[{i1}:{i2}]='{gt_part}' → Noisy[{j1}:{j2}]='{noisy_part}'")


def check_example(gt_words: List[str], noisy: str, pred_words: List[str]) -> None:
    """Run visual check on one example."""
    gt_continuous = "".join(gt_words)
    gt_segmented = " ".join(gt_words)
    pred_segmented = " ".join(pred_words)

    print("=" * 70)
    print(f"GT segmented:   '{gt_segmented}'")
    print(f"GT continuous:  '{gt_continuous}'")
    print(f"Noisy input:    '{noisy}'")
    print(f"Prediction:     '{pred_segmented}'")

    # Extract boundaries
    gt_boundaries = extract_boundaries(gt_words)
    pred_boundaries = extract_boundaries(pred_words)

    # Align and project
    opcodes = align_texts(gt_continuous, noisy)
    projected_boundaries, mapping = project_boundaries(
        gt_boundaries, gt_continuous, noisy, opcodes
    )

    visualize_alignment(gt_continuous, noisy, opcodes)

    print()
    visualize_boundaries(gt_continuous, gt_boundaries, "GT boundaries")
    print()
    visualize_boundaries(noisy, projected_boundaries, "Projected boundaries")
    print()
    visualize_boundaries(noisy, pred_boundaries, "Predicted boundaries")

    # Compare
    tp = projected_boundaries & pred_boundaries
    fp = pred_boundaries - projected_boundaries
    fn = projected_boundaries - pred_boundaries

    print(f"\nResults:")
    print(f"  TP (correct):  {sorted(tp)}")
    print(f"  FP (spurious): {sorted(fp)}")
    print(f"  FN (missed):   {sorted(fn)}")

    precision = len(tp) / len(pred_boundaries) if pred_boundaries else 0
    recall = len(tp) / len(projected_boundaries) if projected_boundaries else 0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0
    print(f"  Precision: {precision:.2%}, Recall: {recall:.2%}, F1: {f1:.2%}")


if __name__ == "__main__":
    # Example 1: Latin with OCR noise
    print("\n" + "=" * 70)
    print("EXAMPLE 1: Latin with OCR noise")
    check_example(
        gt_words=["in", "principio", "erat", "uerbum"],
        noisy="imprincioioeratvemum",
        pred_words=["im", "princioio", "erat", "vemum"]
    )

    # Example 2: Perfect segmentation on noisy text
    print("\n" + "=" * 70)
    print("EXAMPLE 2: Greek without noise")
    check_example(
        gt_words=["και", "ειδον", "σιμων", "πετρος"],
        noisy="καιειδονσιμωνπετρος",
        pred_words=["και", "ειδον", "σιμων", "πετρος"]
    )

    # Example 3: Deletions in noisy text
    print("\n" + "=" * 70)
    print("EXAMPLE 3: With character deletions")
    check_example(
        gt_words=["dominus", "deus", "meus"],
        noisy="dominsdesmeus",  # 'u' deleted twice
        pred_words=["domins", "des", "meus"]
    )

    # Example 4: Insertions in noisy text
    print("\n" + "=" * 70)
    print("EXAMPLE 4: With character insertions")
    check_example(
        gt_words=["pater", "noster"],
        noisy="paternnosster",  # extra 'n' and 's'
        pred_words=["pater", "nnosster"]
    )
