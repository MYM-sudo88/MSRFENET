# UAV-MSRFENet

Code and selected trained checkpoints for the UAV-MSRFENet small-UAV detector. This folder contains the modified Ultralytics source needed to load the paper's custom `MSDWResBlock`, `RFAConv`, and `scdh_headv2` modules. The final model configuration is at `ultralytics/cfg/models/11/yolo11n-msdwres_rfaconv_scdh.yaml`.

## Contents

| Path | Purpose |
| --- | --- |
| `ultralytics/` | Project's modified Ultralytics implementation and model YAML files |
| `scripts/` | Portable train, validation, prediction, and export commands |
| `weights/` | All 115 `best.pt` checkpoints from the supplied `Weights` directory |
| `weights/SHA256SUMS.csv` | Relative paths, sizes, and SHA-256 checksums of the checkpoints |
| `data/dataset.example.yaml` | Dataset configuration template; no dataset images or labels are included |
| `pyproject.toml`, `LICENSE` | Package metadata and retained upstream license |

The weight directory preserves the original experiment hierarchy under `DUT-Anti-UAV/` and `TIB-Net/`. The final UAV-MSRFENet checkpoints are under each dataset's `yolo11-msdwres_rfaconv_scdh_seed1`, `seed2`, and `seed3` directories. Other `best.pt` files are the supplied ablation and comparison checkpoints. Training images, plots, `last.pt`, and large non-`best.pt` files were deliberately omitted.

After copying or downloading the repository, run `python -m scripts.verify_weights` to check all 115 checkpoints against the included checksum manifest.

## Setup

Use a Python environment with a PyTorch build suitable for your hardware. From this repository root:

```bash
python -m pip install -e .
```

This is a modified Ultralytics fork: use this local package rather than an unrelated PyPI version of `ultralytics` when loading the custom checkpoints. The dataset is not included. Copy `data/dataset.example.yaml`, set `path` to your dataset root, and check the train/val/test image subdirectories and labels before running the commands below.

## Validate and predict

```bash
python -m scripts.validate --model weights/DUT-Anti-UAV/yolo11-msdwres_rfaconv_scdh_seed1/weights/best.pt --data /path/to/dut.yaml --device 0
python -m scripts.predict --model weights/DUT-Anti-UAV/yolo11-msdwres_rfaconv_scdh_seed1/weights/best.pt --source /path/to/image.jpg --device 0
```

The validation command defaults to a 640-pixel input, batch size 1, confidence threshold 0.001, NMS IoU threshold 0.7, and `max_det=300`. Its reported FPS is computed from Ultralytics preprocessing, inference, and postprocessing times (including NMS); it excludes file loading and visualization. Reported mAP will depend on the supplied dataset split and installed software stack.

## Train the final architecture

```bash
python -m scripts.train --data /path/to/dut.yaml --seed 1 --device 0
```

The script defaults to 200 epochs, batch size 16, 640-pixel input, SGD, 20 close-mosaic epochs, and deterministic training. Use `--weights /path/to/pretrained.pt` to initialize from a compatible checkpoint. The exact original experiments may also depend on the original environment, dataset version, and other recorded settings; the included `best.pt` files are the released inference checkpoints.

## Export

```bash
python -m scripts.export --model weights/DUT-Anti-UAV/yolo11-msdwres_rfaconv_scdh_seed1/weights/best.pt --format onnx
python -m scripts.export --model weights/DUT-Anti-UAV/yolo11-msdwres_rfaconv_scdh_seed1/weights/best.pt --format engine --half --device 0
```

TensorRT export requires a compatible NVIDIA GPU, JetPack/CUDA/TensorRT environment, and matching plugins. Engine files are hardware/software-specific and are not included here.

## Attribution and license

This repository contains a modified Ultralytics codebase. Its existing `LICENSE` and package metadata have been retained. Check the licenses and terms of the DUT-Anti-UAV and TIB-Net datasets separately before redistributing their data.

## Publish to GitHub

Create an empty GitHub repository, then run the following commands from this folder (replace the remote URL with your own):

```bash
git init
git add .
git commit -m "Initial UAV-MSRFENet release"
git branch -M main
git remote add origin https://github.com/USER/REPOSITORY.git
git push -u origin main
```

Review `git status` and the staged file list before pushing. In particular, do not add a local dataset, credentials, or generated TensorRT engines.
