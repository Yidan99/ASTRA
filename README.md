# ASTRA

Updated official code for *Adaptive Spatial-Temporal Augmentation for Critical Regions in Semantic Segmentation*.

<img src="docs/astra-overview.png" alt="ASTRA workflow showing the base network, Critical Region Localizer, and Collaborative Spatial-Temporal Enhancer" width="540">

*Figure 2. The overall workflow of ASTRA.*

## Quick start

Use an NVIDIA GPU and Cityscapes with `gtFine` and `leftImg8bit_sequence`.

```bash
conda env create -f environment.yml
conda activate mvseg-region
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"
export MVSEG_DATA_ROOT=/path/to/cityscapes
export MVSEG_PRETRAINED=/path/to/resnext_101_32x4d.pth

python train.py --config configs/region.json --run_dir runs/astra
python infer.py --ckpt runs/astra/best_miou.pth --split val --run_dir runs/astra-val
```

[Experiment protocol](docs/PROTOCOL.md) · [Results](docs/RESULTS.md) · [Tests](docs/TESTING.md) · [中文说明](README_zh.md)
