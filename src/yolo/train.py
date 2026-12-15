#!/usr/bin/env python3

import argparse
import random
import re
import shutil
from pathlib import Path

import yaml
from ultralytics import YOLO


# ---------------------------------------------------------
# Configuration
# ---------------------------------------------------------

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SCRIPT_DIR.parent.parent

DATASET_DIR = PROJECT_DIR / "src" / "synthetic" / "output"
SOURCE_DIR = DATASET_DIR

CLASS_NAMES = [
    "screw"
]

# Matches view0_scene0000, view1_scene0000, etc.
FILENAME_PATTERN = re.compile(
    r"view(\d+)_scene(\d+)"
)
def get_dataset_yaml():

    DATASET_DIR.mkdir(parents=True, exist_ok=True)

    dataset_config = {
        "path": str(DATASET_DIR.resolve()),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "names": {
            0: "screw"
        },
    }

    yaml_path = DATASET_DIR / "data.yaml"

    with open(yaml_path, "w") as f:
        yaml.safe_dump(
            dataset_config,
            f,
            sort_keys=False
        )

    return yaml_path


# ---------------------------------------------------------
# Dataset preparation
# ---------------------------------------------------------

def get_scene_id(filename):
    match = FILENAME_PATTERN.fullmatch(
        Path(filename).stem
    )

    if match is None:
        raise ValueError(
            f"Unexpected filename format: {filename}"
        )

    return int(match.group(2))


def link_or_copy(src, dst):
    """Use hardlinks to avoid duplicating image storage."""

    dst.parent.mkdir(parents=True, exist_ok=True)

    if dst.exists():
        dst.unlink()

    try:
        dst.hardlink_to(src)
    except OSError:
        shutil.copy2(src, dst)


def validate_label(label_path):
    """Check YOLO-OBB annotation structure and coordinates."""

    with open(label_path, "r") as f:
        lines = f.readlines()

    for line_number, line in enumerate(lines, start=1):

        values = line.strip().split()

        if not values:
            continue

        if len(values) != 9:
            raise ValueError(
                f"{label_path}:{line_number}: "
                f"Expected 9 values, got {len(values)}"
            )

        coords = [float(v) for v in values[1:]]

        if not all(0.0 <= v <= 1.0 for v in coords):
            raise ValueError(
                f"Coordinates outside [0,1] "
                f"in {label_path}"
            )

def convert_label_to_single_class(src, dst):

    dst.parent.mkdir(parents=True, exist_ok=True)

    with open(src, "r") as f:
        lines = f.readlines()

    converted_lines = []

    for line in lines:

        values = line.strip().split()

        if not values:
            continue

        # Replace original class ID with generic screw class.
        values[0] = "0"

        converted_lines.append(
            " ".join(values) + "\n"
        )

    with open(dst, "w") as f:
        f.writelines(converted_lines)


def prepare_dataset():
    """
    Convert all labels in yolo_dataset/labels/{train,val,test}
    to a single class (0) in place. Safe to run repeatedly.
    """

    for split in ["train", "val", "test"]:

        label_dir = DATASET_DIR / "labels" / split

        if not label_dir.exists():
            raise FileNotFoundError(f"Missing label directory: {label_dir}")

        label_files = sorted(label_dir.glob("*.txt"))

        if not label_files:
            raise RuntimeError(f"No label files found in {label_dir}")

        n_objects = 0
        n_changed = 0

        for label_path in label_files:

            with open(label_path, "r") as f:
                lines = f.readlines()

            new_lines = []

            for line_number, line in enumerate(lines, start=1):

                values = line.strip().split()

                if not values:
                    continue

                if len(values) != 9:
                    raise ValueError(
                        f"{label_path}:{line_number}: "
                        f"Expected 9 values, got {len(values)}"
                    )

                coords = [float(v) for v in values[1:]]

                # Small tolerance for float noise, then clamp.
                if not all(-1e-6 <= v <= 1.0 + 1e-6 for v in coords):
                    raise ValueError(
                        f"{label_path}:{line_number}: "
                        f"Coordinates outside [0,1]"
                    )

                coords = [min(max(v, 0.0), 1.0) for v in coords]

                if values[0] != "0":
                    n_changed += 1

                n_objects += 1

                new_lines.append(
                    "0 " + " ".join(f"{v:.6f}" for v in coords) + "\n"
                )

            # Write to a temp file, then atomically replace the original.
            tmp_path = label_path.with_suffix(".txt.tmp")

            with open(tmp_path, "w") as f:
                f.writelines(new_lines)

            tmp_path.replace(label_path)

        # Remove stale Ultralytics label cache.
        cache_path = DATASET_DIR / "labels" / f"{split}.cache"
        if cache_path.exists():
            cache_path.unlink()

        print(
            f"{split:5s}: {len(label_files):5d} files, "
            f"{n_objects:6d} objects, "
            f"{n_changed:6d} class IDs changed"
        )

    return get_dataset_yaml()


# ---------------------------------------------------------
# Training
# ---------------------------------------------------------
def train(args, yaml_path):

    print("\nInitializing YOLO-OBB...")

    if args.resume:
        last_weights = (
            PROJECT_DIR /
            "runs" /
            "screw_obb" /
            "weights" /
            "last.pt"
        )

        if not last_weights.exists():
            raise FileNotFoundError(last_weights)

        model = YOLO(str(last_weights))

        print(f"\nResuming from: {last_weights}")

        results = model.train(resume=True)

    else:
        model = YOLO(args.model)

        print("\nStarting new training...\n")

        results = model.train(

            # Dataset
            data=str(yaml_path),

            # Training
            epochs=args.epochs,
            imgsz=args.imgsz,
            batch=args.batch,
            device=args.device,
            workers=args.workers,

            # Optimization
            optimizer="auto",
            patience=200,
            pretrained=True,

            # Augmentation
            degrees=180.0,
            translate=0.1,
            scale=0.5,
            shear=2.0,

            fliplr=0.5,
            flipud=0.5,

            hsv_h=0.015,
            hsv_s=0.5,
            hsv_v=0.3,

            mosaic=0.5,
            close_mosaic=15,

            seed=args.seed,
            deterministic=True,

            project=str(PROJECT_DIR / "runs"),
            name="screw_obb",
            exist_ok=True,

            plots=True,
            save=True,
            save_period=10,
            verbose=True,
        )

    print("\nTraining complete.")

    return results

# ---------------------------------------------------------
# Testing
# ---------------------------------------------------------

def evaluate(best_weights, yaml_path):

    print("\nEvaluating on held-out test set...")

    model = YOLO(str(best_weights))

    metrics = model.val(
        data=str(yaml_path),
        split="test",
        imgsz=960,
        plots=True,
    )

    print("\nTest results:")
    print(metrics)


# ---------------------------------------------------------
# Main
# ---------------------------------------------------------

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--model",
        default="yolo26m-obb.pt",
        help="Pretrained YOLO-OBB model"
    )
    parser.add_argument("--prepare", action="store_true",
                    help="Rebuild dataset from output/ before training")
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--imgsz", type=int, default=960)
    parser.add_argument("--batch", type=int, default=-1)
    parser.add_argument("--device", default=None)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
    "--resume",
    action="store_true",
    help="Resume interrupted training"
)

    parser.add_argument(
        "--skip-test",
        action="store_true"
    )

    args = parser.parse_args()

    print("\nUsing existing YOLO dataset...")

    if args.prepare:
        yaml_path = prepare_dataset()
    else:
        yaml_path = get_dataset_yaml()

    # Verify dataset directories.
    for split in ["train", "val", "test"]:

        image_dir = DATASET_DIR / "images" / split
        label_dir = DATASET_DIR / "labels" / split

        if not image_dir.exists() or not label_dir.exists():
            raise FileNotFoundError(
                f"Missing dataset directory for {split}"
            )

        print(
            f"{split}: "
            f"{len(list(image_dir.glob('*.png')))} images"
        )

    best_weights = train(args, yaml_path)

    if not args.skip_test:
        evaluate(best_weights, yaml_path)

def evaluate_only():
    best_weights = Path("runs/screw_obb/weights/best.pt").resolve()
    yaml_path = DATASET_DIR / "data.yaml"

    if not best_weights.exists():
        raise FileNotFoundError(best_weights)

    if not yaml_path.exists():
        raise FileNotFoundError(yaml_path)

    evaluate(best_weights, yaml_path)

if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1 and sys.argv[1] == "eval":
        evaluate_only()
    else:
        main()