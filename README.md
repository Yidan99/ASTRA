# ASTRA

Updated official code for *Adaptive Spatial-Temporal Augmentation for Critical Regions in Semantic Segmentation* by Yidan Shen, Yu Wen, Aamir Bader Shah, Xin Fu, and Renjie Hu.

<img src="docs/astra-overview.png" alt="ASTRA workflow showing the base network, Critical Region Localizer, and Collaborative Spatial-Temporal Enhancer" width="540">

*Figure 2. The overall workflow of ASTRA.*

## Overview

This implementation runs offline semantic segmentation on Cityscapes sequences. The model uses the labeled frame at `t` and a future frame at `t+4`. Region selection and masked cross-attention control where the model fuses features from the future frame. The default input size is 416 × 416.

## Setup

Use an NVIDIA GPU. The provided environment uses Python 3.8, PyTorch 2.1.2 with CUDA 11.8, and CuPy 10.6.

```bash
conda env create -f environment.yml
conda activate mvseg-region
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"
```

Place the Cityscapes `gtFine` and `leftImg8bit_sequence` directories under the same root. The loader uses `*_gtFine_labelIds.png` annotations. For training, set `MVSEG_PRETRAINED` to a converted ImageNet ResNeXt-101 32x4d checkpoint compatible with [the backbone](networks/resnext_modify).

```bash
export MVSEG_DATA_ROOT=/absolute/path/to/cityscapes
export MVSEG_PRETRAINED=/absolute/path/to/resnext_101_32x4d.pth
```

## Training

```bash
export MVSEG_RUN="$PWD/runs/region_001"
python train.py --config configs/region.json --run_dir "$MVSEG_RUN"
```

On Slurm, use `sbatch scripts/train_slurm.sh --run_dir "$MVSEG_RUN"`. The example requests four GPUs. Training batch size is per GPU, with a minimum of two samples per GPU. Runs save a source snapshot, metrics, and the `last.pth` and `best_miou.pth` checkpoints. The best checkpoint is selected by validation mIoU.

## Resume

Resume from the saved source snapshot with the same training overrides. Use a new run directory and keep `best_miou.pth` alongside `last.pth`.

```bash
cd "$MVSEG_RUN/source"
python train.py --config configs/region.json \
  --resume "$MVSEG_RUN/last.pth" --run_dir "${MVSEG_RUN}_resumed"
```

## Inference and evaluation

Run inference from the snapshot associated with the checkpoint. Inference batch size is global. Use `--split train` to evaluate the training split in a separate run directory.

```bash
cd "$MVSEG_RUN/source"
python infer.py --ckpt "$MVSEG_RUN/best_miou.pth" \
  --data_root "$MVSEG_DATA_ROOT" --split val --batchsize 2 \
  --run_dir "$MVSEG_RUN/evaluation_val"
python compare.py "$MVSEG_RUN/evaluation_val" \
  --output "$MVSEG_RUN/reference_val.json"
```

`compare.py` independently recomputes mIoU from saved predictions. The recorded experiment reached **56.88% validation mIoU** and **73.32% training mIoU** at 416 × 416. [Experiment results](docs/RESULTS.md)

## Tests and documentation

Run `python -m unittest discover -s tests -v` from the repository root. The region and attention tests require CUDA and CuPy.

[Experiment protocol](docs/PROTOCOL.md) · [Test coverage](docs/TESTING.md) · [Acknowledgments](ACKNOWLEDGMENTS.md) · [中文说明](README_zh.md)


## Citation

If you find ASTRA useful in your research, please cite our paper.

```bibtex
@article{SHEN2027135812,
  title = {Adaptive spatial-temporal augmentation for critical regions in semantic segmentation},
  journal = {Neurocomputing},
  volume = {714},
  pages = {135812},
  year = {2027},
  issn = {0925-2312},
  doi = {10.1016/j.neucom.2026.135812},
  url = {https://www.sciencedirect.com/science/article/pii/S0925231226032108},
  author = {Yidan Shen and Yu Wen and Aamir Bader Shah and Xin Fu and Renjie Hu},
  keywords = {Image segmentation, Video segmentation, Spatial-temporal, Sparse cross-attention},
  abstract = {Semantic segmentation is often challenged by occlusions, ambiguous boundaries, and poor lighting conditions when relying on a single frame. While processing auxiliary views can provide valuable spatial–temporal information, doing so naively often introduces significant computational overhead. To tackle this problem, we propose ASTRA: Adaptive Spatial–Temporal Region Augmentation—a fast, low-cost add-on module for integrating auxiliary views to enhance single-frame semantic segmentation. ASTRA’s Critical Region Localizer identifies low-confidence, high-uncertainty regions by computing the KL divergence of the segmentation probability distributions. ASTRA then adaptively fuses spatial–temporal information from auxiliary views using a Collaborative Spatial-Temporal Enhancer, which employs sparse attention to refine only those critical regions selectively. To further improve efficiency, we apply a shape-regularized Felzenszwalb algorithm to divide the critical regions into small masks and further reduce the computation required for sparse attention updates. Therefore, ASTRA is both efficient and cost-effective. As a result, ASTRA significantly boosts single-frame segmentation performance, on average improving mIoU by 0.1138 and accuracy by 7.5%, with only a 16.1% increase in runtime. Furthermore, ASTRA can be seamlessly integrated into most existing 2D segmentation architectures when auxiliary inputs are available, making it well-suited for applications such as autonomous driving, robotics, and scene monitoring. Code is available at: https://github.com/Yidan99/ASTRA.}
}
```
