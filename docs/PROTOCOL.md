# 训练与评估协议

## 数据与模型

- Cityscapes train 2975 / val 500，19 个 train IDs，ignore=255。
- 读取 t/t+2/t+4；forward 使用 t 与 t+4。任务为离线分割。
- 输入 416×416，RGB、ImageNet mean/std；图像 bilinear，标签 nearest。
- contour 从目标帧生成，位于输入的 1/4 分辨率。Felzenszwalb 参数为 scale=100、sigma=0.5、min_size=150。
- ResNeXt-101 32x4d + ASPP、CBAM、初始分割、区域分解与对应、低/高层 masked cross-attention、区域融合、最终分割。
- gate 基于归一化 KL 值。候选区域预算为 2；面积超过全图 20% 时按 contour 拆分，共两轮；小于全图 1/200 的非空区域向最近区域合并；最终保留 2 个区域。
- target Q 读取未来帧 K/V；保留区域以外的位置保持原 feature。

## 优化

默认 seed=2020、25 epoch、4 GPU、每卡 batch=2、accum_steps=1。train shuffle+drop_last，每轮使用 2968 个样本，371 次更新，总计 9275 次；固定 checkpoint 完整 train 推理使用 2975 个样本。

Adam：骨干学习率 1e-5，其余参数 2e-4，betas=(0.9,0.99)，eps=6e-8，weight decay=1e-5。前 1 epoch warmup 后 cosine，按 optimizer update 计数。最终 logits 的 cross entropy 是优化目标；累计窗口按有效像素总数归一化，梯度裁剪阈值 12。计算精度为 FP32，多个可见 GPU 使用 DataParallel。

ASPP 的池化 BatchNorm 使用每卡 batch 统计，训练时每卡至少两个样本。全局 batch size 为每卡 batch size 与可见 GPU 数量的乘积。

## 保存与恢复

每轮先验证，再保存完整 last 和按验证 mIoU 选择的 best。checkpoint 包含 optimizer、epoch、update、best 记录、Python/NumPy/Torch/CUDA RNG、DataLoader generator 和源码 digest。学习率由 update/total_updates/warmup_updates 确定。

恢复训练使用 checkpoint 对应的源码、配置和训练预算，从上一个完整 epoch 继续，输出到新目录。

## 评估

同一 best checkpoint 分别推理完整 val/train，使用 eval 模式并按样本顺序遍历全部数据。全局整数 confusion 汇总后计算各类 IoU，再对非空 union 类取平均。ignore=255 不计入监督像素。预测保存为 train-ID PNG，另存颜色图用于查看。

独立 `compare.py` 使用 NumPy `add.at` 重建 confusion，与推理整数矩阵逐项核对。指标在 416×416 网格上计算，评估划分为 train 和 val。

运行目录保存样本路径、有效配置、源码快照和 checkpoint 标识。
