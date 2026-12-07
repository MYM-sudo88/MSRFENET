"""Run UAV-MSRFENet inference on an image, directory, or video."""

import argparse
from pathlib import Path

from ultralytics import YOLO


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="Checkpoint .pt")
    parser.add_argument("--source", required=True, help="Input image, directory, or video")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--device", help="For example 0 or cpu")
    parser.add_argument("--project", default="runs/predict")
    parser.add_argument("--name", default="uav_msrfenet")
    args = parser.parse_args()

    if not Path(args.model).is_file():
        parser.error(f"Checkpoint not found: {args.model}")
    settings = dict(
        source=args.source,
        imgsz=args.imgsz,
        conf=args.conf,
        save=True,
        project=args.project,
        name=args.name,
    )
    if args.device is not None:
        settings["device"] = args.device
    YOLO(args.model, task="detect").predict(**settings)


if __name__ == "__main__":
    main()
