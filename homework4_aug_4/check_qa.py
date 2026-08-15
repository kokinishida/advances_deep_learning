"""
One-off validation script (not part of the graded homework/ package).

Checks the quality of our QA-generation logic against
data/valid_grader/balanced_qa_pairs.json. Per the homework notes: for every
entry there that shares the same (question, image_file) with our generated
data, the answer must match too.

Do NOT train on this data -- it's for checking data quality only.

Usage:
    python check_qa.py --valid_dir data/valid_grader
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from homework.generate_qa import generate_qa_pairs


def main(valid_dir: str = "data/valid_grader"):
    valid_path = Path(valid_dir)
    metafile = valid_path / "balanced_qa_pairs.json"
    # image_file entries look like "valid/00053_07_im.jpg" -- the actual images
    # and info.json files live in that referenced folder (e.g. data/valid/),
    # not necessarily alongside the metadata file itself. Resolve relative to
    # the shared data root (valid_dir's parent).
    data_root = valid_path.parent

    with open(metafile) as f:
        ground_truth = json.load(f)

    print(f"Loaded {len(ground_truth)} ground-truth QA pairs from {metafile}")

    # Cache our generated QA pairs per (info_dir, base_name, view_index) so we
    # don't regenerate for every ground-truth entry that shares an image.
    generated_cache: dict[tuple, list] = {}

    def get_generated(info_dir: Path, base_name: str, view_index: int) -> list:
        key = (str(info_dir), base_name, view_index)
        if key not in generated_cache:
            info_path = info_dir / f"{base_name}_info.json"
            if not info_path.exists():
                generated_cache[key] = []
            else:
                generated_cache[key] = generate_qa_pairs(str(info_path), view_index)
        return generated_cache[key]

    correct_count = 0
    checked_count = 0
    mismatches = []
    missing_images = set()

    for entry in ground_truth:
        image_file = entry["image_file"]
        question = entry["question"]
        expected_answer = entry["answer"]

        image_rel_path = Path(image_file)
        info_dir = data_root / image_rel_path.parent
        stem_parts = image_rel_path.stem.split("_")
        base_name = stem_parts[0]
        view_index = int(stem_parts[1])

        generated = get_generated(info_dir, base_name, view_index)
        if not generated:
            missing_images.add(image_file)
            continue

        match = next((qa for qa in generated if qa["question"] == question), None)
        checked_count += 1

        if match is None:
            mismatches.append((image_file, question, expected_answer, None))
        elif match["answer"] == expected_answer:
            correct_count += 1
        else:
            mismatches.append((image_file, question, expected_answer, match["answer"]))

    total = len(ground_truth)
    pct = 100 * correct_count / checked_count if checked_count else 0.0
    print(f"\n{correct_count}/{checked_count} matched questions had the correct answer ({pct:.1f}%)")
    print(f"({total - checked_count} ground-truth entries had no corresponding generated view -- "
          f"e.g. zero karts detected in that view, so no ego car to reference)")

    if missing_images:
        print(f"\n{len(missing_images)} distinct images had no generated QA at all:")
        for img in list(missing_images)[:5]:
            print(f"  {img}")

    if mismatches:
        print(f"\n{len(mismatches)} answer/question mismatches. Showing the first {min(5, len(mismatches))}:")
        for image_file, question, expected, got in mismatches[:5]:
            print("-" * 50)
            print(f"image_file: {image_file}")
            print(f"question:   {question}")
            print(f"expected:   {expected}")
            print(f"got:        {got}")


if __name__ == "__main__":
    import fire

    fire.Fire(main)