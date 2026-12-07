"""Train the final UAV-MSRFENet architecture on a user-provided dataset."""

import argparse
from pathlib import Path

from ultralytics import YOLO


DEFAULT_MODEL = "ultralytics/cfg/models/11/yolo11n-msdwres_rfaconv_scdh.yaml"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, help="Ultralytics dataset YAML")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Model architecture YAML")
    parser.add_argument("--weights", help="Optional pretrained .pt checkpoint to load")
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--device", help="For example 0 or cpu; omit for automatic selection")
    parser.add_argument("--project", default="runs/train")
    parser.add_argument("--name", default="uav_msrfenet")
    parser.add_argument("--cache", action="store_true", help="Cache the dataset in memory/disk")
    parser.add_argument("--no-amp", action="store_true", help="Disable automatic mixed precision")
    args = parser.parse_args()

    if not Path(args.data).is_file():
        parser.error(f"Dataset YAML not found: {args.data}")
    if not Path(args.model).is_file():
        parser.error(f"Model YAML not found: {args.model}")

    model = YOLO(args.model)
    if args.weights:
        if not Path(args.weights).is_file():
            parser.error(f"Pretrained checkpoint not found: {args.weights}")
        model.load(args.weights)

    settings = dict(
        data=args.data,
        epochs=args.epochs,
        batch=args.batch,
        imgsz=args.imgsz,
        seed=args.seed,
        workers=args.workers,
        optimizer="SGD",
        close_mosaic=20,
        patience=0,
        deterministic=True,
        amp=not args.no_amp,
        cache=args.cache,
        project=args.project,
        name=args.name,
    )
    if args.device is not None:
        settings["device"] = args.device
    model.train(**settings)


if __name__ == "__main__":
    main()
