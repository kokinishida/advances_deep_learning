"""
One-off data-prep script (not part of the graded homework/ package).
Walks data/train/*_info.json, generates QA pairs with homework.generate_qa,
buckets them by question type, and writes a balanced sample to
data/train/generated_qa_pairs.json.
"""

import glob
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from homework.generate_qa import generate_qa_pairs

PER_VIEW_QUESTIONS = {
    "What kart is the ego car?": "ego",
    "How many karts are there in the scenario?": "total_count",
    "What track is this?": "track",
    "How many karts are to the left of the ego car?": "count_left",
    "How many karts are to the right of the ego car?": "count_right",
    "How many karts are in front of the ego car?": "count_front",
    "How many karts are behind the ego car?": "count_behind",
}


def categorize(question: str) -> str:
    if question in PER_VIEW_QUESTIONS:
        return PER_VIEW_QUESTIONS[question]
    if "left or right" in question:
        return "left_right"
    if "front of or behind" in question:
        return "front_behind"
    if "relative to" in question:
        return "relative"
    raise ValueError(f"Unrecognized question: {question}")


def main(target_per_category: int = 1600, seed: int = 0):
    random.seed(seed)

    info_files = sorted(glob.glob("data/train/*_info.json"))
    print(f"Found {len(info_files)} info files")

    buckets: dict[str, list[dict]] = {}

    for i, info_path in enumerate(info_files):
        for view_index in range(10):
            try:
                qa_pairs = generate_qa_pairs(info_path, view_index)
            except (FileNotFoundError, IndexError):
                continue

            image_file = f"train/{Path(info_path).stem.replace('_info', '')}_{view_index:02d}_im.jpg"

            for qa in qa_pairs:
                category = categorize(qa["question"])
                buckets.setdefault(category, []).append(
                    {"question": qa["question"], "answer": qa["answer"], "image_file": image_file}
                )

        if (i + 1) % 1000 == 0:
            print(f"  processed {i + 1}/{len(info_files)} info files")

    for category, items in buckets.items():
        print(f"{category}: {len(items)} available")

    sampled = []
    for category, items in buckets.items():
        random.shuffle(items)
        sampled.extend(items[:target_per_category])

    random.shuffle(sampled)

    out_path = Path("data/train/generated_qa_pairs.json")
    with open(out_path, "w") as f:
        json.dump(sampled, f, indent=2)

    print(f"Wrote {len(sampled)} QA pairs to {out_path}")


if __name__ == "__main__":
    main()
