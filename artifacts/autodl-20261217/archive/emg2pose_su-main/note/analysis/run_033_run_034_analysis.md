# Run_033 & Run_034 实验分析

## 实验配置

| 项目 | run_031 (前最佳) | run_033 | run_034 |
|------|-----------------|---------|---------|
| lr | 0.0003 | **0.0001** | 0.001 |
| window_length | 8000 | 8000 | **11580** |
| right_context | 0 | **1790** | **1790** |
| 预测范围 | 6210 样本 | **4420 样本** | **8000 样本** |
| 其他 | 同 run_011 | 同 run_011 | 同 run_011 |

**关键发现：run_033 和 run_034 是首批使用 `right_context=1790` 的实验。** 代码在 commit `30ba7ea` 中将 `right_context` 从 `0` 改为对称感受野 `1790`，这意味着：

- **之前的全部 32 次实验**（run_001 ~ run_032）均使用 `right_context=0`
- run_033/run_034 使用了 `right_context=1790`，网络在预测每个时间步时可以看到右侧 1790 个 EMG 样本作为上下文
- run_034 的 `window=11580` 是刻意选择的，使得预测范围 `11580 - 1790 - 1790 = 8000` 与之前的 run_011 一致

---

## 核心结果

| 指标 | run_031 | run_033 | run_034 |
|------|---------|---------|---------|
| **val_mae** | 0.1344 | **0.1241** | 0.1399 |
| val_vel | 0.4631 | 0.4461 | 0.3698 |
| val_jerk | 0.00751 | **0.00521** | 0.00327 |
| val_fingertip_distance | 16.85 | **15.45** | 17.79 |
| **test_mae** | **0.1606** | 0.1478 | 0.1728 |
| test_jerk | 0.00952 | 0.00655 | 0.00420 |
| best epoch | - | 95 | 70 |

---

## 逐项分析

### 1. Run_033：lr=0.0001 + right_context — val_mae 大幅突破

**val_mae = 0.1241，较 run_031 下降 7.7%，是历史最大单次改进。**

- 所有手指的 MAE 均显著下降，尤其是 pinky（-7.3%）和 mid 指节（-9.0%）
- val_jerk 从 0.00751 降至 0.00521（-30.6%），平滑性大幅提升
- val_fingertip_distance 从 16.85 降至 15.45（-8.3%）
- train_mae 在 0.09~0.11 范围，train-val gap 约 20~25%，属于正常范围
- best epoch = 95，训练了 106 个 epoch 后 early stopping，学习曲线健康

**但 test_mae = 0.1478，较 run_031 的 0.1606 下降 8.0%，同样大幅改进。** val 和 test 同步提升，说明改进是真实的，不是过拟合 val 的结果。

### 2. Run_034：lr=0.001 + window=11580 + right_context — 表现退步

**val_mae = 0.1399，比 run_033 差 12.7%，甚至不如 run_031。**

- val_vel = 0.3698，显著低于 run_033 的 0.4461，说明模型学出的速度场更弱
- val_jerk = 0.00327，是所有实验中最低的，极度平滑但位置精度差
- train_mae 在 0.09~0.15 范围波动剧烈，best epoch = 70 后 early stopping
- test_mae = 0.1728，是近期最差的结果

**解读**：window=11580 + lr=0.001 的组合有问题。较高的 lr 配合较大的 window（更多的预测时间步），导致梯度信号不稳定。训练 log 显示 train_mae 大幅波动（0.098~0.150），说明优化过程不平稳。

### 3. right_context 的影响分析

这是首次启用 right_context 的实验，需要区分两个因素的贡献：

| 实验 | lr | right_context | 有效预测长度 | val_mae |
|------|-----|--------------|-------------|---------|
| run_031 | 0.0003 | 0 | 6210 | 0.1344 |
| run_033 | 0.0001 | 1790 | 4420 | 0.1241 |
| run_034 | 0.001 | 1790 | 8000 | 0.1399 |

run_033 的改进来自 **lr 和 right_context 的联合效应**，无法直接分离。但可以从 run_034 推断：
- run_034 的有效预测长度（8000）与 run_011 相同，但多了 right_context
- run_034 使用 lr=0.001（与 run_011 相同），val_mae=0.1399 比 run_011 的 0.1354 还差
- **这说明 right_context 本身并没有带来改进，甚至可能是负面的**（右侧上下文引入了额外的计算开销或噪声）

需要一个 **lr=0.0003 + right_context=1790 + window=8000** 的对照实验来分离 lr 的贡献。

---

## 实验全景（val_mae 排名，前 10）

| 排名 | run | val_mae | 关键配置 |
|------|-----|---------|---------|
| **1** | **033** | **0.1241** | lr=0.0001, right_context=1790, window=8000 |
| 2 | 031 | 0.1344 | lr=0.0003, window=8000 |
| 3 | 011 | 0.1354 | lr=0.001, window=8000 (原最佳) |
| 4 | 034 | 0.1399 | lr=0.001, right_context=1790, window=11580 |
| 5 | 012 | 0.1667 | PoseModule + vel_cumsum |
| 6 | 032 | 0.1700 | TDS channels=32 (失败) |
| 7 | 020 | 0.1710 | Scheduled Sampling (失败) |
| 8 | 007 | 0.1462 | window=11790 |
| 9 | 019 | 0.1453 | window=11790, num_workers=4 |
| 10 | 029 | 0.1529 | 深层 TDS (失败) |

---

## 关键结论

1. **run_033 是新的 SOTA**：val_mae=0.1241 和 test_mae=0.1478 均为历史最佳，且 val/test 同步提升，改进是真实的。

2. **lr=0.0001 是当前最优学习率**：从 0.001 → 0.0003 → 0.0001，val_mae 持续下降（0.1354 → 0.1344 → 0.1241），趋势明确。

3. **right_context 的作用尚不确定**：run_033 的改进可能主要来自 lr 而非 right_context。run_034 的负面结果暗示 right_context 可能无帮助。

4. **长窗口 + 高 lr 的组合不稳定**：run_034 的训练波动和退步表明，增大 window 时需要同步降低 lr。

---

## 下一步实验计划

### 核心假设

run_033 的 val_mae 大幅突破（0.1241 vs 0.1344）可能源于 **短预测窗口 + 低学习率的配合**，而非 right_context 本身：
- right_context=1790 使有效预测长度从 6210 缩短到 4420（-28.8%）
- 更短的预测窗口减少了自回归误差累积
- 低 lr（0.0001）配合更集中的梯度信号进一步优化

需要分离 **lr** 和 **预测窗口大小** 两个因素的贡献。

### 实验 A：right_context 的整体效果

**run_035**：lr=0.0003 + right_context=1790 + window=8000 (GPU 0)

- 与 run_031（lr=0.0003, right_context=0）对比，唯一变量是 right_context
- right_context 同时带来两个变化：有效预测长度缩短（6210→4420）+ 每个预测时间步可获得右侧 1790 样本的额外信息
- 如果 run_035 ≈ run_031 → right_context 整体无帮助
- 如果 run_035 < run_031 → right_context 有正向贡献（但无法区分是短窗口还是额外信息的贡献）

### 实验 B：低 lr 的单独效果

**run_036**：lr=0.0001 + right_context=0 + window=8000 (GPU 1)

- 与 run_031（lr=0.0003, right_context=0）对比，唯一变量是 lr
- 有效预测长度相同（6210），排除了窗口大小的干扰
- 如果 run_036 ≈ run_031 → 降低 lr 无帮助
- 如果 run_036 < run_031 → 低 lr 是关键因素

### 实验 C：探索更低学习率（待定）

**run_037**：lr=0.00003 + window=8000

- 取决于 run_035/036 的结论
- 如果短窗口是关键 → 在 right_context=1790 下继续降 lr
- 如果低 lr 是关键 → 在 right_context=0 下继续降 lr

### 实验 D：长窗口 + 最优配置（待定）

**run_038**：最优 lr + right_context=0 + window=11580

- 取决于 run_035/036 的结论
- 如果短窗口是关键 → 此实验意义有限
- 如果低 lr 是关键 → 用低 lr + 长窗口获取更大预测范围

### 执行顺序

**run_035 + run_036 并行** → 根据结果决定 C/D

### 判定矩阵

| run_035 vs run_031 | run_036 vs run_031 | 结论 | 下一步 |
|--------------------|--------------------|------|--------|
| 无变化 | 改进 | 低 lr 是关键，right_context 无关 | run_037 (lr=0.0001, rc=0, window=11580) |
| 改进 | 无变化 | right_context 是关键，低 lr 无关 | run_037 (lr=0.0003, rc=1790, window=11580) |
| 改进 | 改进 | 两者都有贡献 | run_037 (lr=0.0001, rc=1790, window=11580) |
| 无变化 | 无变化 | 联合效应，单独无效 | 需要进一步实验 |

---

## 实验启动命令

```bash
# 并行启动 run_035 和 run_036

# run_035: lr=0.0003 + right_context=1790 + window=8000 (GPU 0)
mamba run -n emg2pose2 python train.py gpu_id=0 optimizer.lr=0.0003 datamodule.window_length=8000 datamodule.val_test_window_length=8000

# run_036: lr=0.0001 + right_context=0 + window=8000 (GPU 1)
mamba run -n emg2pose2 python train.py gpu_id=1 optimizer.lr=0.0001 datamodule.window_length=8000 datamodule.val_test_window_length=8000 network.right_context=0
```

---

## 附录：详细指标对比

### val 指标

| 指标 | run_031 | run_033 | run_034 | run_033 vs 031 |
|------|---------|---------|---------|----------------|
| val_mae | 0.1344 | 0.1241 | 0.1399 | **-7.7%** |
| val_mae_thumb | 0.1214 | 0.1118 | 0.1304 | -7.9% |
| val_mae_index | 0.1328 | 0.1230 | 0.1358 | -7.4% |
| val_mae_middle | 0.1306 | 0.1201 | 0.1359 | -8.0% |
| val_mae_ring | 0.1318 | 0.1214 | 0.1358 | -7.9% |
| val_mae_pinky | 0.1556 | 0.1441 | 0.1615 | -7.4% |
| val_mae_proximal | 0.1146 | 0.1067 | 0.1200 | -6.9% |
| val_mae_mid | 0.1641 | 0.1494 | 0.1697 | -9.0% |
| val_mae_distal | 0.1446 | 0.1336 | 0.1498 | -7.6% |
| val_vel | 0.4631 | 0.4461 | 0.3698 | -3.7% |
| val_acc | 0.00499 | 0.00349 | 0.00317 | -30.1% |
| val_jerk | 0.00751 | 0.00521 | 0.00327 | -30.6% |
| val_fingertip_distance | 16.85 | 15.45 | 17.79 | -8.3% |
| val_landmark_distance | 10.30 | 9.47 | 10.87 | -8.1% |

### test 指标

| 指标 | run_031 | run_033 | run_034 | run_033 vs 031 |
|------|---------|---------|---------|----------------|
| test_mae | 0.1606 | 0.1478 | 0.1728 | **-8.0%** |
| test_jerk | 0.00952 | 0.00655 | 0.00420 | -31.2% |
| test_fingertip_distance | 20.55 | 18.61 | 22.47 | -9.4% |
| test_landmark_distance | 12.40 | 11.27 | 13.50 | -9.1% |
