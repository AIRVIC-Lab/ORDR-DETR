# ORDR-DETR: Objectness-Guided Query Ranking and Detail Refinement for Fine-Grained Object Detection

Official implementation for **ORDR-DETR**.

<img src="docs/AIRVICLAB.png" width="200px">

## Updates
* ***[2026]*** Official code for ORDR-DETR is released as a standalone project based on official MMRotate 1.x and MMDetection 3.x.

## Introduction
![ordr_detr_arch](docs/ordr_detr.png)

DETR-based fine-grained object detection (FGOD) remains challenging because the shared classification score is used for both query ranking and fine-grained recognition, and decoder queries lack local details from low-level RoI features. In this paper, we present **ORDR-DETR** (Objectness-guided query Ranking and Detail Refinement DETR), which decouples query ranking from fine-grained recognition and enhances decoder queries with local detail refinement.

Specifically, **Objectness-Guided Query Ranking (OGQR)** splits the detection head into a class-agnostic ranking branch and a fine-grained classification branch: the ranking branch is trained with one-to-one supervision for quality-aware query ranking, while the classification branch adopts one-to-many supervision for fine-grained semantics. Furthermore, **Detail Query Refinement (DQR)** extracts rotation-aligned RoI features from the high-resolution C<sub>2</sub> feature map with axis-aware pooling and injects them into late decoder queries through gated residual fusion. Extensive experiments on MAR20 (85.80 AP<sub>50</sub>, 62.73 mAP), ShipRSImageNet (76.30 AP<sub>50</sub>, 60.97 mAP), and FAIR1M-v2.0 (50.97 AP<sub>50</sub>) demonstrate that ORDR-DETR surpasses strong two-stage FGOD methods within an end-to-end DETR pipeline.

## Project Structure

This repository is organized as a standalone OpenMMLab project built on official [MMRotate 1.x](https://github.com/open-mmlab/mmrotate) and [MMDetection 3.x](https://github.com/open-mmlab/mmdetection):

```none
ORDR-DETR
├── docs
├── projects
│   ├── RotatedRTDETR         # Self-contained RT-DETR-O baseline, datasets, and metrics
│   │   ├── configs
│   │   └── rotated_rtdetr
│   └── ORDR_DETR             # ORDR-DETR modules (OGQR + DQR) and experiment configs
│       ├── configs
│       └── ordr_detr
├── tools
│   ├── train.py
│   ├── test.py
│   ├── dist_train.sh
│   └── dist_test.sh
├── pyproject.toml
├── pixi.toml
└── pixi.lock
```

## Results and Models

### FAIR1M-v2.0
| Method | Backbone | Angle | lr<br>schd | Batch<br>Size | AP<sub>50</sub> | Config |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| RT-DETR-O | ResNet50-vd<br>(1024,1024,200) | le90 | 1x (12e) | 2\*4 | 49.34 | [config](projects/RotatedRTDETR/configs/rotated-rtdetr-4scale_r50_12e_fair1m.py) |
| **ORDR-DETR** | ResNet50-vd<br>(1024,1024,200) | le90 | 1x (12e) | 2\*4 | **50.97** | [config](projects/ORDR_DETR/configs/ordr-rtdetr-4scale_r50_12e_fair1m.py) |

### MAR20
| Method | Backbone | Angle | lr<br>schd | Batch<br>Size | AP<sub>50</sub> | AP<sub>75</sub> | mAP | Config |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| RT-DETR-O | ResNet50-vd<br>(800,800) | le90 | 3x (36e) | 2\*4 | 84.23 | 77.18 | 61.58 | [config](projects/RotatedRTDETR/configs/rotated-rtdetr-4scale_r50_36e_mar20.py) |
| **ORDR-DETR** | ResNet50-vd<br>(800,800) | le90 | 3x (36e) | 2\*4 | **85.80** | **78.88** | **62.73** | [config](projects/ORDR_DETR/configs/ordr-rtdetr-4scale_r50_36e_mar20.py) |

### ShipRSImageNet (Level-3)
| Method | Backbone | Angle | lr<br>schd | Batch<br>Size | AP<sub>50</sub> | AP<sub>75</sub> | mAP | Config |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| RT-DETR-O | ResNet50-vd<br>(1024,1024) | le90 | 3x (36e) | 2\*4 | 75.30 | 70.74 | 59.76 | [config](projects/RotatedRTDETR/configs/rotated-rtdetr-4scale_r50_36e_shiprs3.py) |
| **ORDR-DETR** | ResNet50-vd<br>(1024,1024) | le90 | 3x (36e) | 2\*4 | **76.30** | **71.89** | **60.97** | [config](projects/ORDR_DETR/configs/ordr-rtdetr-4scale_r50_36e_shiprs3.py) |

> Pretrained model weights will be released soon.

## Installation

This project is built on official [MMRotate 1.x](https://github.com/open-mmlab/mmrotate) (`dev-1.x`), [MMDetection 3.x](https://github.com/open-mmlab/mmdetection), [MMCV 2.x](https://github.com/open-mmlab/mmcv), and [MMEngine](https://github.com/open-mmlab/mmengine). No custom CUDA compilation is required.

### Option 1: Conda + Pip / MIM

**Step 1.** Create a conda environment and activate it.

```shell
conda create --name ordr-detr python=3.10 -y
conda activate ordr-detr
```

**Step 2.** Install PyTorch (PyTorch 2.1.0 with CUDA 12.1 is recommended).

```shell
pip install torch==2.1.0 torchvision==0.16.0 --index-url https://download.pytorch.org/whl/cu121
```

**Step 3.** Install official MMEngine, MMCV 2.x, MMDetection 3.x, and MMRotate 1.x.

```shell
pip install -U openmim
mim install mmengine==0.9.1
mim install mmcv==2.1.0
mim install mmdet==3.2.0
pip install "git+https://github.com/open-mmlab/mmrotate.git@3ff004eb21ea040455b5585db229edba4037f1bf"
```

**Step 4.** Install ORDR-DETR as a standalone project.

```shell
git clone https://github.com/AIRVIC-Lab/ORDR-DETR.git
cd ORDR-DETR
pip install -v -e .
```

### Option 2: Pixi (Locked Environment)

On Linux x86-64 with an NVIDIA GPU driver compatible with CUDA 12.1, install the locked environment directly via [Pixi](https://pixi.sh):

```shell
git clone https://github.com/AIRVIC-Lab/ORDR-DETR.git
cd ORDR-DETR
pixi install --locked
```

## Data Preparation

Download the datasets:
- [FAIR1M-v2.0 Dataset](https://www.gaofen-challenge.com/benchmark)
- [MAR20 Dataset](https://gcheng-nwpu.github.io/)
- [ShipRSImageNet Dataset](https://github.com/zzndream/ShipRSImageNet)

For FAIR1M-v2.0, crop the original images into `1024×1024` patches with an overlap of `200` (using the official MMRotate DOTA/FAIR1M split pipeline) and organize `data/` as follows:

```none
ORDR-DETR
├── projects
├── tools
├── data
│   ├── split_ss_fair1m2_0
│   │   ├── trainval
│   │   │   ├── images
│   │   │   └── annfiles
│   │   └── test
│   │       └── images
│   ├── MAR20
│   │   ├── Annotations
│   │   │   └── Oriented Bounding Boxes
│   │   ├── ImageSets
│   │   │   └── Main
│   │   └── JPEGImages
│   └── ShipRSImageNet
│       ├── COCO_Format
│       └── VOC_Format
│           └── JPEGImages
```

## Inference

Run evaluation on **MAR20** or **ShipRSImageNet**:

```shell
./tools/dist_test.sh \
  projects/ORDR_DETR/configs/ordr-rtdetr-4scale_r50_36e_mar20.py \
  weights/ordr_detr_r50_36e_mar20.pth 4
```

Evaluate on **FAIR1M-v2.0** test split and export the official submission archive:

```shell
./tools/dist_test.sh \
  projects/ORDR_DETR/configs/ordr-rtdetr-4scale_r50_12e_fair1m.py \
  weights/ordr_detr_r50_12e_fair1m.pth 4 \
  --cfg-options test_evaluator.outfile_prefix=work_dirs/FAIR1M_2.0_results
```

Then upload `work_dirs/FAIR1M_2.0_results/submission_zip/test.zip` to the [ISPRS Benchmark](https://www.gaofen-challenge.com/benchmark).

For single-GPU testing (or with Pixi), run:

```shell
python tools/test.py \
  projects/ORDR_DETR/configs/ordr-rtdetr-4scale_r50_36e_mar20.py \
  weights/ordr_detr_r50_36e_mar20.pth
```

## Training

Train **ORDR-DETR** on 4 GPUs:

```shell
# FAIR1M-v2.0
./tools/dist_train.sh projects/ORDR_DETR/configs/ordr-rtdetr-4scale_r50_12e_fair1m.py 4

# MAR20
./tools/dist_train.sh projects/ORDR_DETR/configs/ordr-rtdetr-4scale_r50_36e_mar20.py 4

# ShipRSImageNet
./tools/dist_train.sh projects/ORDR_DETR/configs/ordr-rtdetr-4scale_r50_36e_shiprs3.py 4
```

Single-GPU training (or via Pixi):

```shell
python tools/train.py projects/ORDR_DETR/configs/ordr-rtdetr-4scale_r50_36e_mar20.py
# or
pixi run train -- projects/ORDR_DETR/configs/ordr-rtdetr-4scale_r50_36e_mar20.py
```

**Notes:**
- Checkpoints and logs are saved under `work_dirs/<config_name>` by default.
- All models are trained on 4 GPUs with a total batch size of 8 (2 images per GPU) using AdamW (`lr=2e-4`, `weight_decay=1e-4`). Pass `--auto-scale-lr` when training with a different total batch size.
- Run commands from the repository root (or install via `pip install -e .`) so `projects.RotatedRTDETR` and `projects.ORDR_DETR` are importable.

## Citations

If you find this repository useful in your research, please consider citing:

```bibtex
@article{li2026ordrdetr,
  title={ORDR-DETR: Objectness-Guided Query Ranking and Detail Refinement for Fine-Grained Object Detection},
  author={Li, Wentao and Zhao, Danpei and Yuan, Bo and Li, Tian and Jiang, Zhiguo},
  journal={IEEE Geoscience and Remote Sensing Letters},
  year={2026},
  note={Under Review}
}
```

## Acknowledgement

This project is built upon [MMRotate](https://github.com/open-mmlab/mmrotate), [MMDetection](https://github.com/open-mmlab/mmdetection), [MMEngine](https://github.com/open-mmlab/mmengine), [RT-DETR](https://github.com/lyuwenyu/RT-DETR), and [ai4rs](https://github.com/wokaikaixinxin/ai4rs). We thank the authors for their open-source contributions.
