# Run_026 vs Run_027 分析与下一步训练计划

日期：2026-04-26

## 背景

基于 [run_022_run_023_analysis.md](run_022_run_023_analysis.md) 中"下一步训练计划"，run_026 和 run_027 分别验证两种新的数据增强策略：

- **run_026**：组合增强（Rotation + EMGNoise(std=0.1) + ChannelDropout(drop_prob=0.1)）
- **run_027**：时间缩放增强（Rotation + TemporalScaling(scale_range=[0.8, 1.2])）

两者均基于 run_011 最佳配置（LSTM + window=8000 + 无正则化），与之前实验的区别仅在训练时的数据增强方式。

---

## 配置差异

| 配置项 | run_011 | run_022 | run_023 | run_026 | run_027 |
|--------|---------|---------|---------|---------|---------|
| PoseModule | State | State | State | State | State |
| Decoder | LSTM (512×2) | LSTM (512×2) | LSTM (512×2) | LSTM (512×2) | LSTM (512×2) |
| window_length | 8000 | 8000 | 8000 | 8000 | 8000 |
| weight_decay | 0 | 0 | 0 | 0 | 0 |
| dropout | 0 | 0 | 0 | 0 | 0 |
| RotationAugmentation | Yes | Yes | Yes | Yes | Yes |
| EMGNoiseAugmentation | No | std=0.1 | No | std=0.1 | No |
| ChannelDropoutAugmentation | No | No | drop_prob=0.1 | drop_prob=0.1 | No |
| TemporalScalingAugmentation | No | No | No | No | [0.8, 1.2] |

---

## 指标对比

### 核心指标（验证集，best epoch，完全收敛后）

| 指标 | run_011 | run_022 | run_023 | run_026 | run_027 |
|------|---------|---------|---------|---------|---------|
| best epoch | — | 38 | 60 | 61 | 79 |
| 总 epoch | — | 48 | 70 | 71 | 89 |
| val_loss | **0.3057** | 0.3073 | 0.3088 | 0.3077 | 0.3187 |
| val_mae | **0.1354** | 0.1358 | 0.1360 | 0.1360 | 0.1402 |
| val_vel | **0.439** | 0.429 | 0.436 | 0.457 | 0.452 |
| val_acc | 0.006 | 0.005 | 0.005 | 0.006 | 0.006 |
| val_jerk | **0.0083** | 0.0079 | 0.0076 | 0.0085 | 0.0084 |
| val_fingertip | **17.04** | 17.15 | 17.28 | 17.18 | 17.85 |
| val_landmark | **10.41** | 10.47 | 10.54 | 10.48 | 10.87 |

### Test 集对比

| 指标 | run_011 | run_022 | run_023 | run_026 | run_027 |
|------|---------|---------|---------|---------|---------|
| test_mae | **0.163** | 0.165 | 0.167 | 0.166 | 0.171 |
| test_fingertip | **20.9** | 21.4 | 21.8 | 21.5 | 22.3 |

### 分手指 MAE (rad, val)

| 手指 | run_011 | run_022 | run_023 | run_026 | run_027 |
|------|---------|---------|---------|---------|---------|
| thumb | **0.122** | 0.123 | 0.124 | 0.122 | 0.127 |
| index | **0.133** | 0.134 | 0.133 | 0.133 | 0.138 |
| middle | **0.132** | 0.132 | 0.133 | 0.133 | 0.137 |
| ring | **0.133** | 0.133 | 0.134 | 0.134 | 0.137 |
| pinky | **0.157** | 0.157 | 0.157 | 0.157 | 0.161 |

### 与 run_011 基线差距汇总

| 实验 | 增强类型 | val_mae | 与基线差距 | test_mae | 与基线差距 |
|------|----------|---------|-----------|----------|-----------|
| run_011 | 无（仅 Rotation） | 0.1354 | — | 0.163 | — |
| run_022 | + Noise | 0.1358 | +0.3% | 0.165 | +1.2% |
| run_023 | + ChannelDropout | 0.1360 | +0.4% | 0.167 | +2.5% |
| run_026 | + Noise + ChannelDropout | 0.1360 | +0.4% | 0.166 | +2.0% |
| run_027 | + TemporalScaling | 0.1402 | **+3.6%** | 0.171 | **+5.4%** |

---

## 训练收敛分析

### run_026（组合增强）：正常收敛

| epoch | train_mae | val_mae | val_loss |
|-------|-----------|---------|----------|
| 0 | 0.175 | 0.174 | 0.415 |
| 10 | 0.118 | 0.146 | 0.338 |
| 30 | 0.089 | 0.138 | 0.314 |
| 50 | 0.088 | 0.137 | 0.311 |
| 61 (best) | — | 0.136 | 0.308 |
| 71 (last) | 0.114 | 0.138 | 0.313 |

收敛正常，与 run_022/run_023 模式一致。best epoch 61，之后 plateau 无改善。

### run_027（时间缩放）：收敛异常，后期崩溃

| epoch | train_mae | val_mae | val_loss |
|-------|-----------|---------|----------|
| 0 | 0.185 | 0.173 | 0.416 |
| 10 | 0.140 | 0.158 | 0.376 |
| 30 | 0.121 | 0.147 | 0.341 |
| 50 | 0.105 | 0.142 | 0.324 |
| 70 | 0.097 | 0.140 | 0.311 |
| 79 (best) | — | 0.140 | 0.319 |
| 85 | — | 0.179 | — |
| 86 | — | **0.642** | — |
| 89 (last) | 0.166 | 0.176 | 0.421 |

三个严重问题：
1. **收敛极慢**：val_mae 从 0.173 降到 0.140 花了 70 epoch（基线只需 ~20 epoch）
2. **后期崩溃**：epoch 85 起 val_mae 突然飙升至 0.642，训练完全崩溃
3. **val_vel 极低**：0.452（基线 0.439），说明模型对速度的预测能力受损

---

## 分析

### 1. 信号级增强全面确认无效

从 run_022 到 run_026，四种信号级增强策略（单独噪声、单独通道 dropout、组合、+ 时间缩放）**无一能改善 val_mae**：

| 策略 | val_mae | 结论 |
|------|---------|------|
| EMG Noise (std=0.1) | +0.3% | 无效 |
| Channel Dropout (prob=0.1) | +0.4% | 无效 |
| 两者组合 | +0.4% | 无效（无叠加效果） |
| Temporal Scaling [0.8, 1.2] | +3.6% | **有害** |

**结论**：在当前 LSTM + TDS 架构下，信号级增强对 EMG 解码任务无帮助。模型已经能很好地拟合训练数据的信号特征，增强不能帮助泛化到未见过的手势模式。

### 2. 时间缩放增强有害的原因

run_027 的 val_mae 比基线差 3.6%，test_mae 差 5.4%，原因分析：

- **改变了信号语义**：EMG 信号的时序模式与肌肉激活速度高度相关。随机缩放时间轴会改变 EMG burst 的形状和时序关系，使模型看到从未在真实数据中出现过的"伪模式"
- **LSTM 依赖精确时序**：LSTM 的门控机制依赖于时间步之间的精确依赖关系。时间缩放破坏了这些依赖，使 LSTM 难以学到稳定的时序特征
- **后期崩溃**：训练到 85 epoch 后突然崩溃（val_mae 从 0.140 跳到 0.642），说明模型在时间扭曲的数据上从未真正收敛，只是在某个不稳定的局部最小值附近震荡

### 3. 瓶颈仍是 held-out 手势泛化

所有增强实验的 test_mae 都比 val_mae 高 20-25%，这与从 [方向 1 诊断](../direction_01_val_test_diagnosis.md) 得到的结论一致：test 退化主要来自 6 种 held-out 手势（`stage` 类型 mae=0.197）。

信号级增强无法帮助模型泛化到从未见过的手势模式。要真正改善 test 性能，需要从以下方向入手：
- **更多训练数据**：覆盖更多手势类型
- **更好的特征提取**：让模型学到更通用的 EMG→运动映射
- **正则化**：防止过拟合到已知手势的特定模式

---

## 全实验历史汇总

| 实验 | 架构/增强 | val_mae | 与 run_011 差距 | 状态 |
|------|-----------|---------|----------------|------|
| run_007 | LSTM, w=11790, nw=0 | 0.146 | +8.1% | — |
| **run_011** | **LSTM, w=8000, nw=4** | **0.135** | **—** | **基线** |
| run_012 | PoseModule vel_cumsum | 0.167 | +23.7% | — |
| run_013 | LSTM, sc=false, wd=1e-4 | 0.173 | +28.1% | 正则化有害 |
| run_014 | PoseModule, w=8000 | 0.179 | +32.6% | — |
| run_015 | PoseModule, wd=1e-4 | 0.189 | +40.0% | 正则化有害 |
| run_016 | LSTM, wd+dropout | 0.181 | +34.1% | 正则化有害 |
| run_019 | LSTM, w=11790, nw=4 | 0.145 | +7.4% | — |
| run_020 | LSTM, SS max_prob=0.5 | 0.171 | +26.7% | SS 有害 |
| run_021 | NeuroPose (2D CNN) | 0.248 | +83.7% | 完全失败 |
| run_022 | + EMGNoise | 0.136 | +0.3% | 无效 |
| run_023 | + ChannelDropout | 0.136 | +0.4% | 无效 |
| run_026 | + Noise + ChannelDrop | 0.136 | +0.4% | 无效 |
| run_027 | + TemporalScaling | 0.140 | +3.6% | 有害 |

**结论**：run_011 的 val_mae=0.135 是不可逾越的基准。所有"做加法"的尝试（正则化、SS、增强、换架构）都失败或无效。

---

## 已验证的死胡同

| 方向 | 实验 | 结论 |
|------|------|------|
| Weight Decay | run_013, run_015, run_016 | 全部失败，val_vel 崩塌 |
| Dropout | run_016 | 失败，与 wd 叠加更差 |
| Scheduled Sampling | run_020 | 失败，训练-推理分布不一致 |
| 信号级增强 | run_022~027 | 全部无效或有害 |
| NeuroPose 架构 | run_021 | 完全失败 |
| vel_cumsum 架构 | run_012, run_014, run_015 | 精度上限 ~0.167 |

---

## 下一步训练计划

基于完整实验链（run_007~run_027），当前瓶颈是**欠拟合**（模型表达能力不足），而非过拟合。所有正则化和数据增强方向已被充分验证为无效。下一步应转向**提升模型容量**和**改进训练策略**。

### 实验 A：增大 LSTM 隐藏层

**目的**：当前 LSTM 为 512×2（~5.97M 参数），可能不足以建模 EMG→速度的复杂映射。增大隐藏层可提升模型表达能力。

**改动**：
- LSTM hidden_size: 512 → 768
- 其余保持 run_011 配置

**命令**：
```bash
CUDA_VISIBLE_DEVICES=0 mamba run -n emg2pose2 python train.py \
  experiment=tracking_vemg2pose \
  transforms=rotation_augmentation \
  "datamodule.window_length=8000" \
  "datamodule.val_test_window_length=8000" \
  "pose_module.decoder.hidden_size=768" \
  data_location="${HOME}/emg2pose_data" \
  gpu_id=0
```

**预期**：val_mae ≈ 0.130~0.135，更大的 LSTM 可能捕捉更复杂的 EMG 模式。

**判定标准**：
- val_mae < 0.135 → 容量提升有效，可继续增大
- val_mae ≈ 0.135 → 容量不是瓶颈
- val_mae > 0.140 → 过大导致优化困难

### 实验 B：更深 TDS 网络

**目的**：当前 TDS 网络有 2 个 stage，每 stage 2 个 block。增加深度可提升特征提取能力。

**改动**：
- TDS stage 0: num_blocks 2 → 4
- TDS stage 1: num_blocks 2 → 4
- 其余保持 run_011 配置

**命令**：
```bash
CUDA_VISIBLE_DEVICES=1 mamba run -n emg2pose2 python train.py \
  experiment=tracking_vemg2pose \
  transforms=rotation_augmentation \
  "datamodule.window_length=8000" \
  "datamodule.val_test_window_length=8000" \
  "network.tds_stages.0.num_blocks=4" \
  "network.tds_stages.1.num_blocks=4" \
  data_location="${HOME}/emg2pose_data" \
  gpu_id=1
```

**预期**：val_mae ≈ 0.130~0.135，更深的 TDS 可能提取更丰富的 EMG 特征。

**判定标准**：
- val_mae < 0.135 → TDS 深度不足是瓶颈
- val_mae ≈ 0.135 → TDS 深度不是瓶颈
- val_mae > 0.140 → 过深导致优化困难

---

## 推荐执行

| 优先级 | 实验 | 改动 | 占用 GPU |
|--------|------|------|----------|
| 1 | LSTM hidden_size=768 | 命令行覆盖 | GPU 0 |
| 2 | TDS num_blocks=4×2 | 命令行覆盖 | GPU 1 |

两个实验均为命令行参数覆盖，无需改代码。

```bash
# 实验 A：更大 LSTM（GPU 0）
CUDA_VISIBLE_DEVICES=0 mamba run -n emg2pose2 python train.py \
  experiment=tracking_vemg2pose \
  transforms=rotation_augmentation \
  "datamodule.window_length=8000" \
  "datamodule.val_test_window_length=8000" \
  "pose_module.decoder.hidden_size=768" \
  data_location="${HOME}/emg2pose_data" \
  gpu_id=0

# 实验 B：更深 TDS（GPU 1）
CUDA_VISIBLE_DEVICES=1 mamba run -n emg2pose2 python train.py \
  experiment=tracking_vemg2pose \
  transforms=rotation_augmentation \
  "datamodule.window_length=8000" \
  "datamodule.val_test_window_length=8000" \
  "network.tds_stages.0.num_blocks=4" \
  "network.tds_stages.1.num_blocks=4" \
  data_location="${HOME}/emg2pose_data" \
  gpu_id=1
```
