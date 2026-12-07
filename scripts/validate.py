"""Evaluate a checkpoint with Ultralytics mAP and framework-timed FPS."""

import argparse
from pathlib import Path

from ultralytics import YOLO


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="Checkpoint (.pt or .engine)")
    parser.add_argument("--data", required=True, help="Ultralytics dataset YAML")
    parser.add_argument("--split", default="test")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--conf", type=float, default=0.001)
    parser.add_argument("--iou", type=float, default=0.7)
    parser.add_argument("--max-det", type=int, default=300)
    parser.add_argument("--device", help="For example 0 or cpu")
    args = parser.parse_args()

    if not Path(args.model).is_file():
        parser.error(f"Checkpoint not found: {args.model}")
    if not Path(args.data).is_file():
        parser.error(f"Dataset YAML not found: {args.data}")

    settings = dict(
        data=args.data,
        split=args.split,
        imgsz=args.imgsz,
        batch=args.batch,
        conf=args.conf,
        iou=args.iou,
        max_det=args.max_det,
        rect=False,
        plots=False,
        workers=0,
    )
    if args.device is not None:
        settings["device"] = args.device
    metrics = YOLO(args.model, task="detect").val(**settings)
    speed = metrics.speed
    timed_ms = sum(speed[key] for key in ("preprocess", "inference", "postprocess"))
    print(f"mAP50: {metrics.box.map50:.4f}")
    print(f"mAP50-95: {metrics.box.map:.4f}")
    print(f"Preprocess + inference + postprocess: {timed_ms:.3f} ms/image")
    print(f"Framework-timed FPS: {1000 / timed_ms:.2f}" if timed_ms > 0 else "FPS: unavailable")


if __name__ == "__main__":
    main()
