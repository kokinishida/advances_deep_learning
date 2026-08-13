"""
One-off data-prep script (not part of the graded homework/ package).
Walks data/train/*_info.json, generates captions with homework.generate_captions,
buckets them by caption type, and writes a balanced sample to
data/train/generated_captions.json.
"""

import glob
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from homework.generate_captions import generate_caption


def main(target_per_category: int = 1600, seed: int = 0):
    random.seed(seed)

    info_files = sorted(glob.glob("data/train/*_info.json"))
    print(f"Found {len(info_files)} info files")

    buckets: dict[str, list[dict]] = {"ego": [], "count": [], "track": [], "position": []}

    for i, info_path in enumerate(info_files):
        for view_index in range(10):
            try:
                captions = generate_caption(info_path, view_index)
            except (FileNotFoundError, IndexError):
                continue
            if not captions:
                continue

            image_file = f"train/{Path(info_path).stem.replace('_info', '')}_{view_index:02d}_im.jpg"

            # First three captions are always ego / count / track (see generate_caption);
            # everything after that is a per-kart relative-position caption.
            categorized = list(zip(["ego", "count", "track"], captions[:3])) + [
                ("position", c) for c in captions[3:]
            ]
            for category, caption in categorized:
                buckets[category].append({"caption": caption, "image_file": image_file})

        if (i + 1) % 1000 == 0:
            print(f"  processed {i + 1}/{len(info_files)} info files")

    for category, items in buckets.items():
        print(f"{category}: {len(items)} available")

    sampled = []
    for category, items in buckets.items():
        random.shuffle(items)
        sampled.extend(items[:target_per_category])

    random.shuffle(sampled)

    out_path = Path("data/train/generated_captions.json")
    with open(out_path, "w") as f:
        json.dump(sampled, f, indent=2)

    print(f"Wrote {len(sampled)} captions to {out_path}")


if __name__ == "__main__":
    main()