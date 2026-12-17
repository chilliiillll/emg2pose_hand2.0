# Run_022 vs Run_023 分析与下一步训练计划

日期：2026-04-25

## 背景

基于 [run_021_analysis.md](run_021_analysis.md) 中"方向 A/B"的计划，run_022 和 run_023 在 run_011 最佳配置基础上分别引入数据增强：

- **run_022**：EMG 高斯噪声（std=0.1）+ Rotation
- **run_023**：通道 Dropout（drop_prob=0.1）+ Rotation

两者均保持 LSTM + 窗口 8000 + 无正则化，与 run_011 的唯一区别是训练时多了数据增强。

---

## 配置差异

| 配置项 | run_011 | run_022 | run_023 |
|--------|---------|---------|---------|
| PoseModule | State | State | State |
| Decoder | LSTM (512×2) | LSTM (512×2) | LSTM (512×2) |
| state_condition | true | true | true |
| window_length | 8000 | 8000 | 8000 |
| weight_decay | 0 | 0 | 0 |
| dropout | 0 | 0 | 0 |
| RotationAugmentation | Yes | Yes | Yes |
| EMGNoiseAugmentation | No | **std=0.1** | No |
| ChannelDropoutAugmentation | No | No | **drop_prob=0.1** |

---

## 指标对比

### 核心指标（验证集，best epoch，完全收敛后）

| 指标 | run_011 | run_022 | run_023 |
|------|---------|---------|---------|
| best epoch | — | 38 | 60 |
| 总 epoch | — | 48 | 70 |
| val_loss | **0.3057** | 0.3073 | 0.3088 |
| val_mae | **0.1354** | 0.1358 | 0.1360 |
| val_vel | **0.439** | 0.429 | 0.436 |
| val_acc | 0.006 | 0.005 | 0.005 |
| val_jerk | 0.0083 | **0.0079** | **0.0076** |
| val_fingertip | **17.04** | 17.15 | 17.28 |
| val_landmark | **10.41** | 10.47 | 10.54 |

### Test 集对比

> **注意**：test 集含 57.4% `stage` 类型样本（6 种 held-out 手势），结构性地拉低了 test 指标。test_mae 不应作为优化目标，此处仅作补充参考。详见 [direction_01_val_test_diagnosis.md](../direction_01_val_test_diagnosis.md)。

| 指标 | run_011 | run_022 | run_023 |
|------|---------|---------|---------|
| test_mae | **0.163** | 0.165 | 0.167 |
| test_fingertip | **20.9** | 21.4 | 21.8 |

### 分手指 MAE (rad, val)

| 手指 | run_011 | run_022 | run_023 |
|------|---------|---------|---------|
| thumb | **0.1225** | 0.1230 | 0.1237 |
| index | **0.1330** | 0.1339 | 0.1326 |
| middle | **0.1317** | 0.1322 | 0.1325 |
| ring | **0.1331** | 0.1332 | 0.1338 |
| pinky | **0.1566** | 0.1567 | 0.1574 |

### 训练收敛

**run_022 (EMG Noise)：** 48 epoch，best = epoch 38 (val_loss=0.3073)

| epoch | train_mae | val_mae | val_loss |
|-------|-----------|---------|----------|
| 0 | 0.164 | 0.167 | 0.397 |
| 8 | 0.134 | 0.145 | 0.334 |
| 19 | 0.130 | 0.140 | 0.316 |
| 30 | 0.084 | 0.137 | 0.312 |
| 38 (best) | 0.096 | 0.136 | 0.307 |
| 48 (last) | 0.128 | 0.137 | 0.309 |

epoch 30 后 val_loss 基本持平（0.307~0.313），early stopping 在 epoch 38 触发后继续训练到 48 epoch（无 further improvement）。

**run_023 (Channel Dropout)：** 70 epoch，best = epoch 60 (val_loss=0.3088)

| epoch | train_mae | val_mae | val_loss |
|-------|-----------|---------|----------|
| 0 | 0.171 | 0.172 | 0.413 |
| 8 | 0.140 | 0.155 | 0.362 |
| 19 | 0.137 | 0.145 | 0.336 |
| 30 | 0.118 | 0.139 | 0.318 |
| 44 | 0.115 | 0.136 | 0.309 |
| 60 (best) | — | 0.136 | 0.309 |
| 70 (last) | 0.137 | 0.137 | 0.309 |

收敛更慢（channel dropout 增加了训练难度），但最终 plateau 与 run_022 一致。

---

## 分析

### 1. 两种增强完全收敛后与 run_011 基线持平

| 实验 | val_mae | 与 run_011 差距 | best epoch | 总 epoch |
|------|---------|----------------|------------|----------|
| run_011 (基线) | 0.1354 | — | — | — |
| run_022 (Noise) | 0.1358 | +0.3% | 38 | 48 |
| run_023 (ChannelDrop) | 0.1360 | +0.4% | 60 | 70 |

完全收敛后结论明确：
- 数据增强**没有显著损害**训练（差距 <0.5%）
- 但也**没有显著改善**精度
- run_023 收敛更慢（70 epoch vs 48 epoch），说明 channel dropout 增加了训练难度但未带来精度收益

### 2. 平滑度略有改善（但幅度微弱）

run_022 和 run_023 的 val_jerk 都比 run_011 略低：
- run_011: 0.00828
- run_022: 0.00791 (-4.5%)
- run_023: 0.00762 (-8.0%)

数据增强对预测平滑度有微弱的正面效果——噪声/dropout 迫使模型学到更稳定的特征。但幅度很小，且 val_mae 并未因此改善。

### 3. 增强强度不足

当前的增强参数很保守：
- EMG 噪声 std=0.1（相对于 EMG 信号幅值很小）
- 通道 dropout prob=0.1（16 通道中平均只丢 1.6 个）

这可能解释了为什么改善不明显——增强太弱，不足以显著改变训练分布。

### 4. 瓶颈仍是 held-out 手势

从 [方向 1 诊断](../direction_01_val_test_diagnosis.md) 已知，test 退化主要来自 6 种 held-out 手势（`stage` 类型 mae=0.197）。当前的增强（噪声、通道 dropout）是**信号级别**的，不太可能帮助模型泛化到**从未见过的手势模式**。需要**语义级别**的增强（如时间缩放、手势混合）才能真正改善 held-out 手势的泛化。

---

## 下一步训练计划

### 实验 A：组合增强（Noise + ChannelDropout + Rotation）

**目的**：验证多种增强的组合效果。如果单一增强改善微弱，组合可能产生叠加效应。

**改动**：
- 在 run_011 基础上同时启用 Rotation + EMGNoise + ChannelDropout
- 需新建一个组合增强的 transform config

**命令**：
```bash
# 需先创建 config/transforms/combined_augmentation.yaml
CUDA_VISIBLE_DEVICES=0 mamba run -n emg2pose2 python train.py \
  experiment=tracking_vemg2pose \
  transforms=combined_augmentation \
  "datamodule.window_length=8000" \
  "datamodule.val_test_window_length=8000" \
  data_location="${HOME}/emg2pose_data" \
  gpu_id=0
```

**预期**：val_mae ≈ 0.133~0.137，与 run_011 持平或略优。

### 实验 B：时间缩放增强（Temporal Scaling）

**目的**：引入语义级别的增强——通过随机缩放 EMG 和 joint_angles 的时间轴，模拟不同运动速度。这是比噪声/通道 dropout 更高级的增强，可能真正改善对 held-out 手势的泛化。

**原理**：
- 训练时以随机因子（如 0.8~1.2）缩放时间轴
- EMG 和 joint_angles 同步缩放
- 模型需要学会处理不同速度的手势，而非记忆特定速度的模式

**改动**：
- 在 transforms.py 中添加 TemporalScalingAugmentation 类
- 需要在 WindowedEmgDataset 或 transform 层面同时处理 EMG 和 joint_angles
- **注意**：当前 transforms 只作用于 EMG，不作用于 joint_angles。时间缩放需要同时缩放两者，需要在数据加载层面实现

**命令**：
```bash
CUDA_VISIBLE_DEVICES=1 mamba run -n emg2pose2 python train.py \
  experiment=tracking_vemg2pose \
  transforms=temporal_scaling \
  "datamodule.window_length=8000" \
  "datamodule.val_test_window_length=8000" \
  data_location="${HOME}/emg2pose_data" \
  gpu_id=1
```

**判定标准**：
- val_mae < 0.135 且 test `stage` mae < 0.190 → 时间缩放有效
- val_mae ≈ 0.135 但 test `stage` mae 无改善 → 语义增强不够
- val_mae > 0.140 → 增强过强，需降低缩放范围

---

## 推荐执行

| 优先级 | 实验 | 改动量 | 占用 GPU |
|--------|------|--------|----------|
| 1 | 组合增强 | 新建 1 个 config 文件 | GPU 0 |
| 2 | 时间缩放增强 | 代码改动 ~40 行 + 新建 config | GPU 1 |

```bash
# 实验 A：组合增强（GPU 0）
CUDA_VISIBLE_DEVICES=0 mamba run -n emg2pose2 python train.py \
  experiment=tracking_vemg2pose \
  transforms=combined_augmentation \
  "datamodule.window_length=8000" \
  "datamodule.val_test_window_length=8000" \
  data_location="${HOME}/emg2pose_data" \
  gpu_id=0

# 实验 B：时间缩放增强（GPU 1）— 需先实现代码
CUDA_VISIBLE_DEVICES=1 mamba run -n emg2pose2 python train.py \
  experiment=tracking_vemg2pose \
  transforms=temporal_scaling \
  "datamodule.window_length=8000" \
  "datamodule.val_test_window_length=8000" \
  data_location="${HOME}/emg2pose_data" \
  gpu_id=1
```
