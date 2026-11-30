# 实验结果

实验日期：2026-11-26。模型：`MVT_network`。任务：Cityscapes 离线序列语义分割。

| 数据划分 | 样本数 | mIoU |
| --- | ---: | ---: |
| Validation | 500 | 56.87544% |
| Training | 2975 | 73.32160% |

两组指标使用同一 epoch-16 checkpoint，采用 eval 模式和 416×416 评估网格。训练共 25 epoch / 9275 updates，按验证集 mIoU 选择 checkpoint。整数 confusion 经独立 NumPy 实现复算一致。

## 实验配置

- 输入帧：t/t+2/t+4；模型使用 t 和 t+4。
- 19 类，ignore=255，RGB ImageNet 归一化。
- 4 GPU，每卡 batch=2，全局 batch=8，seed=2020。
- Adam，骨干学习率 1e-5，其余参数 2e-4，warmup 1 epoch 后 cosine。
- 候选区域数 2，保留区域数 2，contour 拆分面积阈值为全图 20%。

## 实验文件标识

Checkpoint SHA-256：

```text
67bb9b20eb0fd06ac8048900f0af31e34801bd2dee89d55b26f47d61a0c6c46e
```

运行源码 manifest SHA-256：

```text
f0fabe5139d722a9b7ec3a3ad3e2cbe7c5c462b786950732ed919df960d9b037
```
