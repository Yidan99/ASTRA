# 测试说明

运行测试：

```bash
python -m unittest discover -s tests -v
```

在 Slurm 集群中，从仓库根目录提交：

```bash
sbatch scripts/test_slurm.sh
```

## 数据与训练测试

`tests/test_pipeline.py` 包含 7 项测试：

- labelIds 到 train IDs 的映射与 ignore 处理。
- 序列帧顺序、图像与标签坐标、缺帧处理。
- 完美、错误、常量及随机预测的 confusion 和 mIoU。
- 保存预测的 manifest 与文件 hash。
- JSON 配置与命令行参数优先级。
- 按监督像素数量加权的梯度累计。
- 源码快照的文件范围。

## 区域与 attention 测试

`tests/test_regions.py` 包含 4 项测试，使用 CUDA 和 CuPy：

- 边界对应位置与独立坐标搜索一致。
- contour 区域细分与标签编号置换不变性。
- 小区域合并后的像素覆盖。
- attention 的 none/abs/cpb 模式及普通/分块计算，与独立 dense reference 对照前向输出和梯度。

GPU 不可用时，unittest 将区域与 attention 测试标记为 skipped。
