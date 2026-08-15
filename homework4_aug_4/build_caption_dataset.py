"""
One-off data-prep script (not part of the graded homework/ package).
Walks data/train/*_info.json, generates captions with homework.generate_captions,
buckets them by caption type -- and, for relative-position captions, by the
specific (kart, front/back, left/right) combination -- and writes a sample
balanced across those sub-keys to data/train/generated_captions.json.

Why sub-bucket position captions: "{kart} is the ego car." only has as many
distinct strings as there are kart names, and a flat "position" bucket can
still end up dominated by whichever (kart, direction) combination happens to
occur most often in the raw data. Balancing on the actual (kart, fb, lr)
triple spreads coverage more evenly across the combinations you'll be tested
on.
"""

"""
One-off data-prep script (not part of the graded homework/ package).
Walks data/train/*_info.json, generates captions with homework.generate_captions,
buckets them by caption type -- and, for relative-position captions, by the
specific (kart, front/back, left/right) combination -- and writes a sample
balanced across those sub-keys to data/train/generated_captions.json.

Why sub-bucket position captions: "{kart} is the ego car." only has as many
distinct strings as there are kart names, and a flat "position" bucket can
still end up dominated by whichever (kart, direction) combination happens to
occur most often in the raw data. Balancing on the actual (kart, fb, lr)
triple spreads coverage more evenly across the combinations you'll be tested
on.
"""

import glob
import json
import random
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from homework.generate_captions import generate_caption

POSITION_FB_RE = re.compile(r"^(?P<kart>.+) is (?P<fb>in front of|behind) the ego car\.$")
POSITION_LR_RE = re.compile(r"^(?P<kart>.+) is (?P<lr>left|right) of the ego car\.$")


def categorize(index: int, caption: str) -> tuple[str, str]:
    """Returns (category, sub_key) for balancing."""
    if index == 0:
        return "ego", caption
    if index == 1:
        return "count", caption
    if index == 2:
        return "track", caption

    fb_match = POSITION_FB_RE.match(caption)
    if fb_match:
        return "position_fb", f"{fb_match['kart']}|{fb_match['fb']}"

    lr_match = POSITION_LR_RE.match(caption)
    if lr_match:
        return "position_lr", f"{lr_match['kart']}|{lr_match['lr']}"

    return "position", caption  # fallback if the template ever changes


def main(target_per_category: int = 3500, target_per_subkey: int | None = None, seed: int = 0):
    random.seed(seed)

    info_files = sorted(glob.glob("data/train/*_info.json"))
    print(f"Found {len(info_files)} info files")

    # buckets[category][sub_key] -> list of caption dicts
    buckets: dict[str, dict[str, list[dict]]] = {}

    for i, info_path in enumerate(info_files):
        for view_index in range(10):
            try:
                captions = generate_caption(info_path, view_index)
            except (FileNotFoundError, IndexError):
                continue
            if not captions:
                continue

            image_file = f"train/{Path(info_path).stem.replace('_info', '')}_{view_index:02d}_im.jpg"

            for idx, caption in enumerate(captions):
                category, sub_key = categorize(idx, caption)
                buckets.setdefault(category, {}).setdefault(sub_key, []).append(
                    {"caption": caption, "image_file": image_file}
                )

        if (i + 1) % 1000 == 0:
            print(f"  processed {i + 1}/{len(info_files)} info files")

    sampled = []
    for category, sub_buckets in sorted(buckets.items()):
        num_subkeys = len(sub_buckets)
        per_subkey_cap = target_per_subkey or max(1, target_per_category // num_subkeys)

        category_sampled = 0
        category_available = sum(len(items) for items in sub_buckets.values())
        for sub_key, items in sub_buckets.items():
            random.shuffle(items)
            take = items[:per_subkey_cap]
            sampled.extend(take)
            category_sampled += len(take)

        print(f"{category}: {num_subkeys} distinct sub-keys, {category_available} available, sampled {category_sampled}")

    random.shuffle(sampled)

    out_path = Path("data/train/generated_captions.json")
    with open(out_path, "w") as f:
        json.dump(sampled, f, indent=2)

    print(f"\nWrote {len(sampled)} captions to {out_path}")


if __name__ == "__main__":
    import fire

    fire.Fire(main)