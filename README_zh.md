# MVSEG 区域视频语义分割

`MVT_network` 面向 Cityscapes 序列的**离线语义分割**。目标帧提供 Q，未来帧提供 K/V；连通区域分解、contour 细分与 masked cross-attention 共同决定时序特征的融合位置。

完整目录说明与命令见 [英文 README](README.md)。

## 环境与数据

```bash
conda env create -f environment.yml
conda activate mvseg-region
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"
```

准备 Cityscapes 的 `gtFine` 和 `leftImg8bit_sequence` 目录，以及与 `networks/resnext_modify/` 参数布局对应的 ResNeXt-101 32x4d ImageNet 权重，然后设置：

```bash
export MVSEG_DATA_ROOT=/absolute/path/to/cityscapes
export MVSEG_PRETRAINED=/absolute/path/to/resnext_101_32x4d.pth
```

Dataset 读取 t/t+2/t+4，模型使用 t 和 t+4。图像采用 RGB、ImageNet 归一化和 416×416 输入；标签使用 `labelIds`，映射到 19 类，ignore ID 为 255。

## 训练

在仓库根目录提交 Slurm 作业：

```bash
export MVSEG_RUN="$PWD/runs/region_001"
sbatch scripts/train_slurm.sh --run_dir "$MVSEG_RUN"
```

根据集群设置调整脚本中的 partition 和资源参数。在已有 GPU allocation 中也可直接执行：

```bash
python train.py --config configs/region.json --run_dir "$MVSEG_RUN"
```

训练的 `--batchsize` 是每卡数量，推理的 `--batchsize` 是全局数量。标准训练配置是 4 卡 × 每卡 2 样本、25 epoch、9275 updates。命令行参数覆盖 JSON 默认值。

## 推理与评估

训练目录包含 checkpoint 对应的源码快照。进入快照目录执行推理：

```bash
cd "$MVSEG_RUN/source"
python infer.py --ckpt "$MVSEG_RUN/best_miou.pth" \
  --data_root "$MVSEG_DATA_ROOT" --split val \
  --batchsize 2 --run_dir "$MVSEG_RUN/evaluation_val"
python compare.py "$MVSEG_RUN/evaluation_val" \
  --output "$MVSEG_RUN/reference_val.json"
```

`compare.py` 从保存的整数 ID 预测独立计算 confusion，可与推理目录 `metrics.json` 中的矩阵核对。训练集推理使用 `--split train` 和独立输出目录。

## 实验记录

2026-11-26 的实验使用 416×416 评估网格，在 val500 上取得 **56.87544% mIoU**，同一 checkpoint 在 train2975 上为 **73.32160% mIoU**。配置与 checkpoint 标识见 [实验结果](docs/RESULTS.md)。

- [模型与训练协议](docs/PROTOCOL.md)
- [测试说明](docs/TESTING.md)
- [依赖与组件](ACKNOWLEDGMENTS.md)
