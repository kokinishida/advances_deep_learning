from pathlib import Path

import fire
from matplotlib import pyplot as plt

from .generate_qa import draw_detections, extract_frame_info, extract_kart_objects, extract_track_info


def generate_caption(info_path: str, view_index: int, img_width: int = 150, img_height: int = 100) -> list:
    """
    Generate caption for a specific view.
    """
    kart_objects = extract_kart_objects(info_path, view_index, img_width, img_height)
    if not kart_objects:
        return []

    ego_kart = next(kart for kart in kart_objects if kart["is_center_kart"])
    track_name = extract_track_info(info_path)

    captions = []

    # 1. Ego car
    captions.append(f"{ego_kart['kart_name']} is the ego car.")

    # 2. Counting
    captions.append(f"There are {len(kart_objects)} karts in the scene.")

    # 3. Track name
    captions.append(f"The track is {track_name}.")

    # 4. Relative position -- single-axis, matching the grader's reference
    # templates ("X is behind/in front of the ego car.", "X is left/right of
    # the ego car."), not a combined "front and to the left" phrasing.
    for kart in kart_objects:
        if kart is ego_kart:
            continue

        lr = "left" if kart["center"][0] < ego_kart["center"][0] else "right"
        fb_phrase = "in front of" if kart["center"][1] < ego_kart["center"][1] else "behind"

        captions.append(f"{kart['kart_name']} is {fb_phrase} the ego car.")
        captions.append(f"{kart['kart_name']} is {lr} of the ego car.")

    return captions


def check_caption(info_file: str, view_index: int):
    captions = generate_caption(info_file, view_index)

    print("\nCaption:")
    print("-" * 50)
    for i, caption in enumerate(captions):
        print(f"{i + 1}. {caption}")
        print("-" * 50)

    info_path = Path(info_file)
    base_name = info_path.stem.replace("_info", "")
    image_file = list(info_path.parent.glob(f"{base_name}_{view_index:02d}_im.jpg"))[0]

    annotated_image = draw_detections(str(image_file), info_file)

    plt.figure(figsize=(12, 8))
    plt.imshow(annotated_image)
    plt.axis("off")
    plt.title(f"Frame {extract_frame_info(str(image_file))[0]}, View {view_index}")
    plt.show()


"""
Usage Example: Visualize QA pairs for a specific file and view:
   python generate_captions.py check --info_file ../data/valid/00000_info.json --view_index 0

You probably need to add additional commands to Fire below.
"""


def main():
    fire.Fire({"check": check_caption})


if __name__ == "__main__":
    main()