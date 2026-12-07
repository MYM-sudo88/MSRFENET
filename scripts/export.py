"""Export a checkpoint to ONNX or a TensorRT engine."""

import argparse
from pathlib import Path

from ultralytics import YOLO


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="PyTorch checkpoint .pt")
    parser.add_argument("--format", choices=("onnx", "engine"), default="onnx")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--half", action="store_true", help="Enable FP16 export")
    parser.add_argument("--workspace", type=float, default=1, help="TensorRT workspace GiB")
    parser.add_argument("--max-det", type=int, default=300)
    parser.add_argument("--device", help="TensorRT export requires an NVIDIA GPU, e.g. 0")
    args = parser.parse_args()

    if not Path(args.model).is_file():
        parser.error(f"Checkpoint not found: {args.model}")
    settings = dict(
        format=args.format,
        imgsz=args.imgsz,
        batch=args.batch,
        half=args.half,
        max_det=args.max_det,
    )
    if args.format == "engine":
        settings["workspace"] = args.workspace
    if args.device is not None:
        settings["device"] = args.device
    output = YOLO(args.model, task="detect").export(**settings)
    print(output)


if __name__ == "__main__":
    main()
