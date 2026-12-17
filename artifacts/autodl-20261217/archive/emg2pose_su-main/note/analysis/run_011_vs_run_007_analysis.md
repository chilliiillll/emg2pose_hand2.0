# Run_011 vs Run_007 分析与下一步训练计划

日期：2026-04-22

## 背景

run_011 是基于 [run_010_vs_run_007_analysis.md](run_010_vs_run_007_analysis.md) 中"实验 A"的建议发起的——保留 StatePoseModule + LSTM 架构，将窗口从 2000 增大至 8000 以避免零速度崩溃，同时关闭了 dropout 和 weight_decay。

---

## 配置差异

| 配置项 | run_007 | run_011 | 说明 |
|--------|---------|---------|------|
| window_length | 11790 (~5.9s) | 8000 (~4.0s) | run_011 缩短窗口 |
| val_test_window_length | 11790 | 8000 | 同上 |
| optimizer.weight_decay | 0 | 0 | 一致 |
| decoder.dropout | 0 | 0 | 一致 |
| num_workers | 0 | 4 | run_011 并行加载 |
| 架构 | StatePoseModule + LSTM + TdsNetwork | 相同 | 一致 |

唯一实质性差异是 **window_length 从 11790 降至 8000**。有效预测范围从 11790-1790=10000（~200 步）变为 8000-1790=6210（~124 步）。

---

## 指标对比

### 核心指标（验证集）

| 指标 | run_007 | run_011 | 变化 | 更优 |
|------|---------|---------|------|------|
| val_loss | 0.3305 | **0.3057** | -7.5% | run_011 |
| val_mae | 0.1462 | **0.1354** | -7.4% | run_011 |
| val_vel | **0.3961** | 0.4392 | +10.9% | run_007 |
| val_acc | **0.0044** | 0.0055 | +25.0% | run_007 |
| val_jerk | **0.0046** | 0.0083 | +80.4% | run_007 |
| val_fingertip_distance | 18.43 | **17.04** | -7.5% | run_011 |
| val_landmark_distance | 11.25 | **10.41** | -7.5% | run_011 |

### 分手指 MAE

| 手指 | run_007 | run_011 | 变化 |
|------|---------|---------|------|
| thumb | 0.1342 | **0.1225** | -8.7% |
| index | 0.1430 | **0.1330** | -7.0% |
| middle | 0.1426 | **0.1317** | -7.6% |
| ring | 0.1430 | **0.1331** | -6.9% |
| pinky | 0.1683 | **0.1566** | -7.0% |

### 分关节 MAE

| 关节 | run_007 | run_011 | 变化 |
|------|---------|---------|------|
| proximal | 0.1240 | **0.1156** | -6.8% |
| mid | 0.1800 | **0.1648** | -8.4% |
| distal | 0.1568 | **0.1455** | -7.2% |

### 单 session 可视化验证（run_011）

使用 `temp_datasets/2022-04-07-1649318400-8125c-cv-emg-pose-train@2-recording-1_left.hdf5` 对 run_011 进行可视化：

| 指标 | 值 |
|---|---|
| eval_mae | 0.337 |
| eval_fingertip_distance | 33.57 mm |
| eval_landmark_distance | 19.45 mm |
| eval_vel | 0.447 |
| eval_acc | 0.178 |
| eval_jerk | 0.354 |

单 session 指标远差于验证集均值，原因：1662 帧中 494 帧 IK 失败被移除（29.7%），数据质量存在偏差。

---

## 分析

### run_011 的进步

1. **位置精度全面提升**：val_mae 降低 7.4%，所有手指、所有关节的 MAE 均有改善，说明缩短窗口确实减少了 LSTM 自回归的误差累积。
2. **fingertip/landmark distance 一致改善**：降幅均为 7.5%，误差降低是系统性的而非个别关节驱动。
3. **训练稳定性良好**：run_011 训练 91 个 epoch（vs run_007 的 64 个），无冻结现象。

### run_011 的问题：运动平滑度退化

| 平滑度指标 | run_007 | run_011 | 恶化程度 |
|---|---|---|---|
| velocity | 0.396 | 0.439 | +10.9% |
| acceleration | 0.0044 | 0.0055 | +25.0% |
| **jerk** | **0.0046** | **0.0083** | **+80.4%** |

jerk 恶化最为严重（+80%），说明 run_011 的预测轨迹在帧间存在更剧烈的抖动。可能原因：

- 窗口缩短（8000 vs 11790）使 LSTM 可用的时间上下文更少，预测更依赖局部信息
- 自回归步数减少（124 vs 200 步），但单步误差更大，导致预测在帧间跳动
- 无 dropout/weight_decay 正则化，模型可能过度拟合训练数据中的高频模式

### 核心矛盾

run_011 揭示了当前架构的一个核心矛盾：**窗口长度与运动平滑度的 trade-off**。
- 长窗口 → 更多自回归步 → 误差累积 → 位置精度差
- 短窗口 → 更少自回归步 → 误差累积减少 → 但时间连贯性差 → 轨迹抖动

这一矛盾进一步印证了 [run_010_vs_run_007_analysis.md](run_010_vs_run_007_analysis.md) 的判断：**LSTM 自回归架构本身是瓶颈**。

---

## 下一步训练计划

基于 run_007、run_010、run_011 的实验结果，建议按以下优先级推进：

### 优先级 1：Velocity Cumsum（非自回归方案）

**目的**：彻底消除 LSTM 自回归误差累积，同时利用初始姿态信息。

**原理**：
```
vel[t] = TdsNetwork(emg)[t] × scale   # 每帧独立预测速度
pos[t] = initial_pos + cumsum(vel[0:t]) # 积分为位置
```
误差增长 O(√t)，远优于 LSTM 的 O(t) 复合增长。参数量仅 2.6M（vs run_007 的 5.97M）。

```bash
CUDA_VISIBLE_DEVICES=0 mamba run -n emg2pose2 python -m emg2pose.train \
  experiment=regression_vel_cumsum \
  data_location="${HOME}/emg2pose_data"
```

### 优先级 2：非自回归基线（NeuroPose）

**目的**：建立无自回归、无速度积分的纯回归基线。

```bash
CUDA_VISIBLE_DEVICES=1 mamba run -n emg2pose2 python -m emg2pose.train \
  experiment=regression_neuropose \
  data_location="${HOME}/emg2pose_data"
```

### 优先级 3：MLP 自回归（轻量替代 LSTM）

**目的**：验证 LSTM hidden state 是否为误差累积的主因。

```bash
CUDA_VISIBLE_DEVICES=0 mamba run -n emg2pose2 python -m emg2pose.train \
  experiment=tracking_emg2pose \
  data_location="${HOME}/emg2pose_data"
```

### 优先级 4：在 velocity cumsum 基础上添加平滑损失

**目的**：若优先级 1 成功，在此基础上通过损失函数改善运动平滑度。

在 loss 中加入 velocity/acceleration/jerk 正则项：

```yaml
loss_weights:
  mae: 1
  fingertip_distance: 0.01
  vel: 0.01       # 速度平滑
  jerk: 0.001     # 最小化 jerk
```

### 判定标准

| 结果 | 判定 | 后续行动 |
|------|------|----------|
| velocity cumsum val_mae < 0.12 且 jerk < 0.008 | 方案成功 | 进入优先级 4 调优 |
| velocity cumsum val_mae < 0.12 但 jerk ≥ 0.008 | 位置精度达标，平滑度待优化 | 加入平滑损失项 |
| velocity cumsum val_mae ≥ 0.12 | 非自回归+积分仍有局限 | 尝试 NeuroPose（优先级 2）纯回归 |
