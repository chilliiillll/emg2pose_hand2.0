# Run_012 vs Run_011 分析与下一步训练计划

日期：2026-04-23

## 背景

run_012 是基于 [run_011_vs_run_007_analysis.md](run_011_vs_run_007_analysis.md) 中"优先级 1"发起的实验——采用 PoseModule + velocity cumsum 方案，用非自回归方式预测每帧速度并 cumsum 积分为位置，彻底消除 LSTM 自回归误差累积。

---

## 配置差异

| 配置项 | run_011 | run_012 | 说明 |
|--------|---------|---------|------|
| PoseModule | StatePoseModule | PoseModule | run_012 无自回归 |
| Decoder | LSTM (512×2 layers) | 无 | run_012 直接 TDS 输出 |
| predict_vel | true | true | 一致 |
| state_condition | true | — | run_012 无状态条件 |
| window_length | 8000 (~4.0s) | 11790 (~5.9s) | run_012 恢复长窗口 |
| TDS out_channels | 64 | 20 | run_012 直接输出 20 维 |
| 参数量 | ~5.97M | ~2.6M | run_012 减半 |
| provide_initial_pos | true | true | 一致 |
| scale | 0.01 (LSTM) | 0.01 (network) | 一致 |

核心区别：run_011 使用 LSTM 逐步自回归预测速度并积分，run_012 由 TDS 网络一次性输出所有时间步速度再 cumsum。

---

## 指标对比

### 核心指标（验证集）

| 指标 | run_011 | run_012 | 变化 | 更优 |
|------|---------|---------|------|------|
| val_loss | **0.3057** | 0.3837 | +25.5% | run_011 |
| val_mae | **0.1354** | 0.1667 | +23.1% | run_011 |
| val_vel | 0.4392 | **0.4310** | -1.9% | run_012 |
| val_acc | 0.0055 | **0.0048** | -12.7% | run_012 |
| val_jerk | 0.0083 | **0.0049** | -41.0% | run_012 |
| val_fingertip_distance | **17.04** | 21.70 | +27.4% | run_011 |
| val_landmark_distance | **10.41** | 13.15 | +26.3% | run_011 |

### 分手指 MAE (rad)

| 手指 | run_011 | run_012 | 变化 |
|------|---------|---------|------|
| thumb | **0.1225** | 0.1431 | +16.8% |
| index | **0.1330** | 0.1624 | +22.1% |
| middle | **0.1317** | 0.1652 | +25.4% |
| ring | **0.1331** | 0.1686 | +26.8% |
| pinky | **0.1566** | 0.1942 | +24.0% |

### 分关节 MAE (rad)

| 关节 | run_011 | run_012 | 变化 |
|------|---------|---------|------|
| proximal | **0.1156** | 0.1418 | +22.7% |
| mid | **0.1648** | 0.2087 | +26.6% |
| distal | **0.1455** | 0.1745 | +20.0% |

### 过拟合分析（best epoch）

| 指标 | run_011 (epoch 70) | run_012 (epoch 129) |
|------|--------------------|--------------------|
| train_mae | 0.0914 | 0.1303 |
| val_mae | 0.1354 | 0.1667 |
| **过拟合 gap** | **+48.1%** | **+27.9%** |
| train_loss | 0.1947 | 0.2954 |
| val_loss | 0.3057 | 0.3837 |
| **loss gap** | **+57.0%** | **+30.0%** |

---

## 分析

### run_012 的成功：平滑度大幅改善

run_012 彻底验证了"平滑度问题的根源是 LSTM 自回归"这一假设：

| 平滑度指标 | run_011 (LSTM) | run_012 (cumsum) | 改善 |
|---|---|---|---|
| velocity | 0.439 | 0.431 | -1.9% |
| acceleration | 0.0055 | 0.0048 | -12.7% |
| **jerk** | **0.0083** | **0.0049** | **-41.0%** |

jerk 降幅达 41%，甚至优于 run_007（0.0046）。这证明非自回归架构天然产生更平滑的预测——因为 cumsum 相当于对预测做了一阶低通滤波。

### run_012 的问题：位置精度显著退化

尽管平滑度达标，但精度全面恶化（val_mae +23%）。原因分析：

1. **TDS 编码器表达能力不足**：run_012 去掉了 LSTM decoder，仅靠 TDS 网络直接输出 20 维速度，从 64 维隐特征直接映射到 20 维速度，信息瓶颈更紧。

2. **严重过拟合**：train_mae=0.130 vs val_mae=0.167（gap 28%），且无任何正则化（dropout=0, weight_decay=0）。虽然过拟合 gap 比 run_011 的 48% 小，但考虑到 run_012 参数量仅 2.6M（vs 5.97M），说明模型容量相对任务仍然过大。

3. **cumsum 累积误差随窗口增长**：run_012 使用 11790 的窗口（有效预测 10000 步），误差 O(√t) 累积。对比 run_011 窗口 8000（有效预测 6210 步），run_012 的累积范围更长。

### 三个实验的综合趋势

| 实验 | 架构 | val_mae | jerk | 过拟合 gap | 特征 |
|------|------|---------|------|-----------|------|
| run_007 | LSTM, window=11790 | 0.146 | 0.0046 | — | 长窗口 LSTM，误差累积大但平滑 |
| run_011 | LSTM, window=8000 | **0.135** | 0.0083 | 48% | 短窗口 LSTM，精度好但抖动 |
| run_012 | cumsum, window=11790 | 0.167 | **0.005** | 28% | 非自回归，平滑但精度差 |

核心矛盾：**LSTM 自回归提供位置精度但牺牲平滑度；非自回归提供平滑度但牺牲精度。**

---

## 下一步训练计划

基于 run_007 → run_011 → run_012 的实验链，下一步应聚焦于**在保持非自回归平滑度优势的前提下提升位置精度**。

### 优先级 1：Velocity cumsum + 正则化 + 短窗口

**目的**：修复 run_012 的过拟合和窗口过长问题，验证 vel_cumsum 的精度上限。

**改动**：
- 添加 weight_decay=1e-4 和/或 dropout=0.1~0.2
- 窗口缩短到 8000（与 run_011 一致，减少 cumsum 累积范围）
- 增大 scale 或调整学习率，补偿正则化带来的欠拟合风险

**预期**：val_mae 降至 ~0.14，同时保持 jerk < 0.006。

**判定标准**：
- val_mae < 0.14 且 jerk < 0.006 → 方案成功，进入微调阶段
- val_mae < 0.14 但 jerk ≥ 0.006 → 精度达标，需再加平滑损失
- val_mae ≥ 0.14 → vel_cumsum 单独不够，需结合其他方案

### 优先级 2：Vel cumsum + LSTM 平滑层（混合方案）

**目的**：保留 cumsum 的核心积分路径，但用轻量 LSTM 对 TDS 输出做时序平滑后再 cumsum。

**原理**：
```
raw_vel = TdsNetwork(emg)           # 非自回归输出
smooth_vel = LSTM(raw_vel)          # 时序平滑（非自回归，仅编码器）
pos = initial_pos + cumsum(smooth_vel)
```

LSTM 不做自回归预测，仅对 TDS 的逐帧输出做序列平滑。这保留了非自回归特性（无误差累积），但借助 LSTM 的时序建模改善帧间连贯性。

**预期**：在 vel_cumsum 基础上改善精度（val_mae -5~10%），同时保持平滑度。

### 优先级 3：VEMG2Pose 混合方案

**目的**：利用已有 `VEMG2PoseWithInitialState` 类，前 N 步直接回归位置，之后切换为速度积分。

**原理**：
```python
if t < num_position_steps:
    pred[t] = decoder_position(features[t])     # 直接回归
else:
    pred[t] = pred[t-1] + decoder_velocity(features[t])  # 速度积分
```

这结合了直接回归的短期精度和速度积分的长期稳定性。

**注意**：VEMG2PoseWithInitialState 仍是自回归的（state_condition=true，LSTM decoder），可能面临与 run_011 类似的平滑度问题。建议仅在优先级 1-2 不理想时尝试。

### 优先级 4：NeuroPose 纯回归基线

**目的**：建立完全不同的架构基线（2D CNN encoder-decoder，left_context=0）。

**现有配置**：`experiment=regression_neuropose`

作为对照实验，验证精度天花板在哪里。如果 NeuroPose 的 val_mae 也 ≥ 0.15，说明当前数据/任务本身的难度限制了精度上限，继续调架构意义不大。

---

## 推荐执行命令

```bash
# 优先级 1：vel_cumsum + 正则化 + 短窗口
# 需新建实验配置或在 train.py 中通过参数覆盖
CUDA_VISIBLE_DEVICES=0 mamba run -n emg2pose2 python train.py \
  experiment=regression_vel_cumsum \
  "datamodule.window_length=8000" \
  "datamodule.val_test_window_length=8000" \
  "optimizer.weight_decay=1e-4" \
  data_location="${HOME}/emg2pose_data"
```

**注意**：优先级 1 需要确认 `train.py` 支持通过命令行覆盖上述参数。若不支持，需新建实验配置文件。
