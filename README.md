# ASTRA

This repository contains the updated official code for *Adaptive Spatial-Temporal Augmentation for Critical Regions in Semantic Segmentation* by Yidan Shen, Yu Wen, Aamir Bader Shah, Xin Fu, and Renjie Hu.

[中文说明](README_zh.md)

`MVT_network` performs **offline** Cityscapes sequence segmentation. Target-frame queries attend to keys and values from a future frame. Connected regions, contour refinement, and masked cross-attention control where temporal features are fused.

## Repository layout

```text
configs/region.json        Training configuration
dataset/Dataset.py        Sequence loading, label mapping, contours
networks/MVT_network.py   Regional model, matching, masked attention
networks/DeepLabV3.py     Backbone feature extraction and ASPP
networks/resnext_modify/  ResNeXt-101 32x4d backbone
train.py                  Training, validation, resumable checkpoints
infer.py                  Inference CLI
evaluation.py             Inference implementation
compare.py                Independent NumPy evaluation of saved predictions
experiment_utils.py       Metrics, source snapshots, optimizer groups
training_core.py          Pixel-weighted gradient accumulation
scripts/                  Slurm examples and learning-curve plotting
tests/                    Data, metric, region, and attention tests
docs/                     Experiment protocol, results, and tests
```

## Environment

The environment configuration uses Python **3.8.19**, PyTorch **2.1.2+cu118**, torchvision **0.16.2+cu118**, and CuPy **10.6.0** (`cupy-cuda113`). Model execution uses an NVIDIA GPU with CUDA and CuPy.

```bash
conda env create -f environment.yml
conda activate mvseg-region
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"
```

`environment.yml` supplies the CUDA 11.3 runtime for CuPy. The PyTorch wheel includes its CUDA 11.8 dependencies.

## Data and pretrained weights

Prepare Cityscapes with the following structure and `labelIds` annotations:

```text
cityscapes/
├── gtFine/
│   ├── train/<city>/*_gtFine_labelIds.png
│   └── val/<city>/*_gtFine_labelIds.png
└── leftImg8bit_sequence/
    ├── train/<city>/*_leftImg8bit.png
    └── val/<city>/*_leftImg8bit.png
```

```bash
export MVSEG_DATA_ROOT=/absolute/path/to/cityscapes
export MVSEG_PRETRAINED=/absolute/path/to/resnext_101_32x4d.pth
```

Training uses an ImageNet checkpoint with the converted ResNeXt-101 32x4d parameter layout in `networks/resnext_modify/`. Checkpoint SHA-256:

```text
f3edcb80fe5f8875ea2c9fdc21fd488f1928ab9c0d88e9527cd854fd6fe18b64
```

Set `MVSEG_PRETRAINED` to this file for training. Inference and resume load weights directly from the complete training checkpoint.

For each labeled frame `t`, the loader reads `t`, `t+2`, and `t+4`. The model uses **t and t+4** for feature extraction and attention. Images use RGB, ImageNet normalization, and 416 × 416 resizing. Labels use nearest-neighbor resizing, 19 train IDs, and ignore ID 255.

## Training

From the repository root, with the Python environment activated:

```bash
export MVSEG_RUN="$PWD/runs/region_001"
sbatch scripts/train_slurm.sh --run_dir "$MVSEG_RUN"
```

The example requests four GPUs. Set the partition and resources for your cluster. Within an existing GPU allocation, run:

```bash
python train.py --config configs/region.json --run_dir "$MVSEG_RUN"
```

CLI flags override JSON defaults. `--batchsize 2` means **two samples per GPU**. Four GPUs give a global batch of 8, 371 updates per epoch, and 9275 updates over 25 epochs on the 2975-sample training set. Slurm supplies `CUDA_VISIBLE_DEVICES`. Training uses at least two samples per GPU and spatial dimensions divisible by 16.

Each run saves the configuration, environment information, sample identities, source snapshot, optimizer groups, step/epoch metrics, and full `last.pth` / `best_miou.pth` checkpoints in a new directory. Checkpoint selection uses validation mIoU. See the [experiment protocol](docs/PROTOCOL.md).

## Resume

Resume into a new directory using the checkpoint's source snapshot and training settings:

```bash
export MVSEG_RESUMED="$(dirname "$MVSEG_RUN")/region_001_resumed"
cd "$MVSEG_RUN/source"
python train.py --config configs/region.json \
  --resume "$MVSEG_RUN/last.pth" --run_dir "$MVSEG_RESUMED"
```

Supply the same CLI overrides used for training, if any. Recovery restores optimizer state, the epoch/update-based learning-rate schedule, random states, and the loader generator at an epoch boundary. Store `best_miou.pth` alongside `last.pth`.

## Inference and evaluation

Run inference from the source snapshot saved with the checkpoint:

```bash
cd "$MVSEG_RUN/source"
python infer.py --ckpt "$MVSEG_RUN/best_miou.pth" \
  --data_root "$MVSEG_DATA_ROOT" --split val \
  --batchsize 2 --run_dir "$MVSEG_RUN/evaluation_val"
python compare.py "$MVSEG_RUN/evaluation_val" \
  --output "$MVSEG_RUN/reference_val.json"

python infer.py --ckpt "$MVSEG_RUN/best_miou.pth" \
  --data_root "$MVSEG_DATA_ROOT" --split train \
  --batchsize 2 --run_dir "$MVSEG_RUN/evaluation_train"
python compare.py "$MVSEG_RUN/evaluation_train" \
  --output "$MVSEG_RUN/reference_train.json"
```

Inference `--batchsize` is a **global** batch size. `compare.py` reads saved integer-ID PNGs, verifies their hashes and identities, and independently rebuilds the confusion matrix. Compare its `confusion` with the matrix in `metrics.json`. Train and val are evaluated separately at the configured input resolution.

```bash
python scripts/plot_learning_curves.py "$MVSEG_RUN" \
  --output "$MVSEG_RUN/learning_curves.png"
```

## Tests

```bash
python -m unittest discover -s tests -v
# From the repository root on an HPC cluster:
sbatch scripts/test_slurm.sh
```

Region and attention tests use CUDA and CuPy. CPU tests cover sequence alignment, label mapping, metrics, prediction files, configuration, source snapshots, and gradient accumulation. See [test coverage](docs/TESTING.md).

## Experiment results

The experiment recorded on **2026-11-26** achieved **56.87544% validation mIoU** on 500 images and **73.32160% training mIoU** on 2975 images, using the same epoch-16 checkpoint and a 416 × 416 evaluation grid. [Experiment details](docs/RESULTS.md) include the configuration and checkpoint identifiers.

## Acknowledgments

See [ACKNOWLEDGMENTS.md](ACKNOWLEDGMENTS.md) for the libraries and model components used by this project.
