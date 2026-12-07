## Paper
[![Paper](https://img.shields.io/badge/Paper-Engineering%20Research%20Express-blue)](https://doi.org/10.1088/2631-8695/aeb85e)

This repository provides the official implementation and selected trained checkpoints for our paper:

**UAV-MSRFENet: A Multi-Scale Receptive-Field Enhancement Network for Robust UAV Detection**

Yimin Mao, Jiaru Shao, Yu Yang, and Zijun Zheng.

*Engineering Research Express*, 2026.

**DOI:** [10.1088/2631-8695/aeb85e](https://doi.org/10.1088/2631-8695/aeb85e)

If you use this code or the released model weights in your research, please cite our paper:

```bibtex
@article{mao2026uav,
  title={UAV-MSRFENet: a multi-scale receptive-field enhancement network for robust UAV detection},
  author={Mao, Yimin and Shao, Jiaru and Yang, Yu and Zheng, Zijun},
  journal={Engineering Research Express},
  volume={8},
  pages={215227},
  year={2026},
  doi={10.1088/2631-8695/aeb85e},
  publisher={IOP Publishing}
}
```

## Datasets

The experiments in this work were conducted on two publicly available UAV detection datasets: DUT-Anti-UAV and TIB-Net.

The original datasets are not included in this repository. Please obtain them from their respective sources and follow the original dataset terms and licenses.

### 1. DUT-Anti-UAV

- **Dataset:** [DUT-Anti-UAV](https://github.com/wangdongdut/DUT-Anti-UAV)
- **Original paper:** Jie Zhao, Jingshu Zhang, Dongdong Li, and Dong Wang, "Vision-Based Anti-UAV Detection and Tracking," *IEEE Transactions on Intelligent Transportation Systems*, vol. 23, no. 12, pp. 25323-25334, 2022.
- **DOI:** [10.1109/TITS.2022.3177627](https://doi.org/10.1109/TITS.2022.3177627)

```bibtex
@article{zhao2022dut,
  title={Vision-Based Anti-UAV Detection and Tracking},
  author={Zhao, Jie and Zhang, Jingshu and Li, Dongdong and Wang, Dong},
  journal={IEEE Transactions on Intelligent Transportation Systems},
  volume={23},
  number={12},
  pages={25323--25334},
  year={2022},
  doi={10.1109/TITS.2022.3177627}
}
```

### 2. TIB-Net

- **Dataset and original project:** [TIB-Net GitHub Repository](https://github.com/kyn0v/TIB-Net)
- **Original paper:** Han Sun, Jian Yang, Jiaquan Shen, Dong Liang, Liu Ning-Zhong, and Huiyu Zhou, "TIB-Net: Drone Detection Network With Tiny Iterative Backbone," *IEEE Access*, vol. 8, pp. 130697-130707, 2020.
- **DOI:** [10.1109/ACCESS.2020.3009518](https://doi.org/10.1109/ACCESS.2020.3009518)

```bibtex
@article{sun2020tibnet,
  title={TIB-Net: Drone Detection Network With Tiny Iterative Backbone},
  author={Sun, Han and Yang, Jian and Shen, Jiaquan and Liang, Dong and Ning-Zhong, Liu and Zhou, Huiyu},
  journal={IEEE Access},
  volume={8},
  pages={130697--130707},
  year={2020},
  doi={10.1109/ACCESS.2020.3009518}
}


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

This repository contains a modified Ultralytics codebase. The original Ultralytics license and relevant package metadata have been retained.

The DUT-Anti-UAV and TIB-Net datasets are publicly available resources maintained by their respective original authors. This repository does not redistribute the original dataset images or annotations. Please refer to the original dataset repositories and publications for data access, licensing, and usage conditions.

If you use these datasets, please cite their corresponding original publications as listed in the [Datasets](#datasets) section.

Please also respect the licensing terms of all third-party code and resources used in this repository.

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
