"""
Creates data.yaml, which tells YOLO where the images are.

D-Fire only:
    python prepare_data.py --dfire datasets/dfire

D-Fire + FASDD_CV (bigger):
    python prepare_data.py --dfire datasets/dfire --fasdd datasets/fasdd
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

CLASSES = ["smoke", "fire"]  # D-Fire order: 0 = smoke, 1 = fire


def find_folder(root, needed):
    """Find the folder that contains `needed` (unzipping can add extra levels)."""
    for folder in [root, *sorted(p for p in root.rglob("*") if p.is_dir())]:
        if (folder / needed).is_dir():
            return folder
    raise SystemExit(f"Could not find '{needed}' inside {root}")


def class_id(name):
    for i, ours in enumerate(CLASSES):
        if ours in name.lower():
            return i
    raise SystemExit(f"Unknown class in FASDD annotations: {name}")


def convert_fasdd(root, split):
    """
    FASDD comes with COCO (json) labels and its class numbers may differ from
    D-Fire. Write YOLO (txt) labels, matching the classes by NAME.
    """
    data = json.loads((root / "annotations" / f"{split}.json").read_text())
    ids = {c["id"]: class_id(c["name"]) for c in data["categories"]}
    print(f"FASDD {split} classes:",
          {c["name"]: CLASSES[ids[c["id"]]] for c in data["categories"]})

    boxes = defaultdict(list)
    for a in data["annotations"]:
        boxes[a["image_id"]].append(a)

    label_dir = root / "labels" / split
    label_dir.mkdir(parents=True, exist_ok=True)
    missing = 0
    for image in data["images"]:
        name = Path(image["file_name"]).name
        if not (root / "images" / split / name).exists():
            missing += 1
            continue
        w, h = image["width"], image["height"]
        lines = []
        for a in boxes[image["id"]]:
            x, y, bw, bh = a["bbox"]  # top-left corner + size, in pixels
            # clip to the image, then convert to center + size, from 0 to 1
            x1, y1 = max(x, 0), max(y, 0)
            x2, y2 = min(x + bw, w), min(y + bh, h)
            if x2 <= x1 or y2 <= y1:
                continue
            lines.append(f"{ids[a['category_id']]} {(x1 + x2) / 2 / w:.6f} "
                         f"{(y1 + y2) / 2 / h:.6f} {(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f}")
        # an empty file means "no fire or smoke here", which is useful too
        (label_dir / Path(name).with_suffix(".txt")).write_text("\n".join(lines))

    total = len(data["images"])
    print(f"FASDD {split}: {total - missing} images converted, {missing} missing")
    if missing == total:
        raise SystemExit(f"No images found in {root / 'images' / split}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dfire", required=True, help="unzipped D-Fire folder")
    parser.add_argument("--fasdd", help="unzipped FASDD_CV COCO folder (optional)")
    args = parser.parse_args()

    dfire = find_folder(Path(args.dfire).resolve(), "train/images")
    train = [dfire / "train" / "images"]

    if args.fasdd:
        fasdd = find_folder(Path(args.fasdd).resolve(), "images/train")
        convert_fasdd(fasdd, "train")
        train.append(fasdd / "images" / "train")

    # Validation and test stay D-Fire only, so you can compare both setups fairly
    lines = ["train:", *[f"  - '{p.as_posix()}'" for p in train],
             f"val: '{(dfire / 'val' / 'images').as_posix()}'",
             f"test: '{(dfire / 'test' / 'images').as_posix()}'",
             f"names: {CLASSES}"]
    Path("data.yaml").write_text("\n".join(lines) + "\n")
    print("Saved data.yaml")


if __name__ == "__main__":
    main()
