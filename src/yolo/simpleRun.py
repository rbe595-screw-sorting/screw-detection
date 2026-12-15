#!/usr/bin/env python3

import argparse
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO


# ---------------------------------------------------------
# Configuration
# ---------------------------------------------------------

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SCRIPT_DIR.parent

DEFAULT_WEIGHTS = (
    ...
)

CLASS_NAMES = ["screw"]

# Visualization
BOX_COLOR = (0, 255, 0)
TEXT_COLOR = (255, 255, 255)
BOX_THICKNESS = 2
FONT = cv2.FONT_HERSHEY_SIMPLEX
FONT_SCALE = 0.6


# ---------------------------------------------------------
# Annotation
# ---------------------------------------------------------

def annotate_image(
    image_path,
    model,
    output_path=None,
    imgsz=960,
    conf=0.25,
    device=None,
):
    image_path = Path(image_path)

    if not image_path.exists():
        raise FileNotFoundError(image_path)

    # Load original image
    image = cv2.imread(str(image_path))

    if image is None:
        raise RuntimeError(f"Could not read image: {image_path}")

    # Run inference
    results = model.predict(
        source=image,
        imgsz=imgsz,
        conf=conf,
        device=device,
        verbose=False,
    )

    result = results[0]

    annotated = image.copy()

    detections = 0

    if result.obb is not None and len(result.obb) > 0:

        # Extract oriented bounding boxes
        corners = result.obb.xyxyxyxy.cpu().numpy()
        confidences = result.obb.conf.cpu().numpy()
        classes = result.obb.cls.cpu().numpy().astype(int)

        for points, confidence, class_id in zip(
            corners, confidences, classes
        ):

            detections += 1

            # Convert corners to integer pixel coordinates
            points = np.round(points).astype(np.int32)

            # Draw oriented bounding box
            cv2.polylines(
                annotated,
                [points],
                isClosed=True,
                color=BOX_COLOR,
                thickness=BOX_THICKNESS,
                lineType=cv2.LINE_AA,
            )

            # Label
            class_name = CLASS_NAMES[class_id]
            label = f"{class_name} {confidence:.2f}"

            # Position label above bounding box
            x, y = points[0]

            (text_width, text_height), baseline = cv2.getTextSize(
                label,
                FONT,
                FONT_SCALE,
                1,
            )

            label_y = max(y - 8, text_height + 5)

            # Background for text
            cv2.rectangle(
                annotated,
                (x, label_y - text_height - 5),
                (x + text_width + 5, label_y + baseline),
                BOX_COLOR,
                -1,
            )

            cv2.putText(
                annotated,
                label,
                (x + 2, label_y - 2),
                FONT,
                FONT_SCALE,
                TEXT_COLOR,
                1,
                cv2.LINE_AA,
            )

    # Output path
    if output_path is None:
        output_path = image_path.with_name(
            f"{image_path.stem}_annotated{image_path.suffix}"
        )

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    cv2.imwrite(str(output_path), annotated)

    print(f"\nImage:       {image_path}")
    print(f"Detections:  {detections}")
    print(f"Confidence:  {conf}")
    print(f"Output:      {output_path}")

    return annotated


# ---------------------------------------------------------
# Main
# ---------------------------------------------------------

def main():

    parser = argparse.ArgumentParser(
        description="Annotate images using a trained YOLO-OBB model."
    )

    parser.add_argument(
        "image",
        type=Path,
        help="Path to input image",
    )

    parser.add_argument(
        "--weights",
        type=Path,
        default=DEFAULT_WEIGHTS,
        help="Path to trained YOLO weights",
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output image path",
    )

    parser.add_argument(
        "--imgsz",
        type=int,
        default=960,
        help="Inference image size",
    )

    parser.add_argument(
        "--conf",
        type=float,
        default=0.25,
        help="Detection confidence threshold",
    )

    parser.add_argument(
        "--device",
        default=None,
        help="Inference device (e.g. cpu, 0)",
    )

    args = parser.parse_args()

    if not args.weights.exists():
        raise FileNotFoundError(
            f"Model weights not found: {args.weights}"
        )

    print(f"Loading model: {args.weights}")

    model = YOLO(str(args.weights))

    annotate_image(
        image_path=args.image,
        model=model,
        output_path=args.output,
        imgsz=args.imgsz,
        conf=args.conf,
        device=args.device,
    )


if __name__ == "__main__":
    main()
