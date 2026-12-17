# Run_029 vs Run_030 分析与下一步训练计划

日期：2026-04-26

## 背景

基于 [run_026_run_027_analysis.md](run_026_run_027_analysis.md) 中"下一步训练计划"，run_029 和 run_030 分别验证两种提升模型容量的策略：

- **run_029**：加深 TDS num_blocks 2→4×2（更深特征提取器）
- **run_030**：增大 LSTM hidden_size 512→768（更大 LSTM decoder）

两者均保持 run_011 的最佳配置（StatePoseModule + window=8000 + 无正则化），仅改变模型容量。

---

## 配置差异

| 配置项 | run_011 | run_029 | run_030 |
|--------|---------|---------|---------|
| PoseModule | State | State | State |
| LSTM hidden_size | 512 | 512 | **768** |
| LSTM num_layers | 2 | 2 | 2 |
| TDS stage 0 num_blocks | 2 | **4** | 2 |
| TDS stage 1 num_blocks | 2 | **4** | 2 |
| window_length | 8000 | 8000 | 8000 |
| weight_decay | 0 | 0 | 0 |
| dropout | 0 | 0 | 0 |
| RotationAugmentation | Yes | Yes | Yes |

---

## 指标对比

### 核心指标（验证集，best epoch）

| 指标 | run_011 | run_029 | run_030 |
|------|---------|---------|---------|
| best epoch | — | 46 | 46 |
| val_loss | **0.3057** | 0.3959 | 0.3072 |
| val_mae | **0.1354** | 0.1641 | 0.1357 |
| val_vel | **0.439** | 0.033 | 0.437 |
| val_acc | 0.006 | 0.000 | 0.005 |
| val_jerk | 0.0083 | 0.0002 | 0.0080 |
| val_fingertip | **17.04** | 23.18 | 17.15 |
| val_landmark | **10.41** | 13.96 | 10.47 |

### Test 集对比

| 指标 | run_011 | run_029 | run_030 |
|------|---------|---------|---------|
| test_mae | **0.163** | 0.206 | 0.165 |
| test_fingertip | **20.9** | 29.5 | 21.3 |

### 分手指 MAE (rad, val)

| 手指 | run_011 | run_029 | run_030 |
|------|---------|---------|---------|
| thumb | **0.122** | 0.135 | 0.123 |
| index | **0.133** | 0.164 | 0.133 |
| middle | **0.132** | 0.167 | 0.133 |
| ring | **0.133** | 0.168 | 0.133 |
| pinky | **0.157** | 0.187 | 0.157 |

---

## 训练收敛分析

### run_030（LSTM hidden_size=768）：正常收敛，与基线持平

| epoch | train_mae | val_mae | val_loss |
|-------|-----------|---------|----------|
| 0 | 0.148 | 0.171 | 0.413 |
| 10 | 0.118 | 0.146 | 0.338 |
| 20 | 0.099 | 0.139 | 0.315 |
| 30 | 0.089 | 0.137 | 0.310 |
| 46 (best) | — | 0.136 | 0.307 |
| 56 (last) | 0.105 | 0.138 | 0.313 |

收敛正常，val_mae 从 0.171 降到 0.136，与 run_011 模式一致。best epoch 46 后 plateau。

### run_029（TDS num_blocks=4×2）：收敛到错误位置

| epoch | train_mae | val_mae | val_loss | val_vel |
|-------|-----------|---------|----------|---------|
| 0 | 0.148 | 0.171 | 0.413 | 0.029 |
| 1 | 0.176 | 0.162 | 0.388 | 0.176 |
| 4 | 0.155 | 0.156 | 0.365 | 0.238 |
| 8 | 0.128 | 0.148 | 0.341 | 0.339 |
| 46 (best) | — | 0.164 | 0.396 | 0.033 |

严重问题：
1. **val_mae 停滞在 0.164**：从 epoch 4 起就不再改善，远差于基线 0.135
2. **val_vel 崩塌**：最终 val_vel=0.033（基线 0.439），模型几乎不预测速度变化
3. **训练极度不稳定**：train_mae 从 epoch 0 的 0.148 跳到 epoch 1 的 0.176（+19%），然后 epoch 2 又降到 0.125

---

## 分析

### 1. 增大 LSTM 无效

run_030（hidden_size=768）的 val_mae=0.1357 与 run_011（hidden_size=512）的 0.1354 几乎完全一致（+0.2%）。这说明：

- **LSTM 512 已经足够**：当前任务不需要更大的 LSTM 来建模 EMG→速度映射
- **瓶颈不在 LSTM decoder**：增大 decoder 容量没有带来任何改善
- **参数量增加无意义**：hidden_size 768 的参数量比 512 多 ~50%，但精度无变化

### 2. 加深 TDS 有害

run_029（num_blocks=4×2）的 val_mae=0.1641 比基线差 21.3%，且 val_vel 崩塌到 0.033。原因分析：

- **过深导致梯度问题**：4 blocks per stage 可能导致梯度在反向传播中消失或爆炸，使模型无法有效学习
- **特征过度压缩**：更深的 TDS 可能过度压缩时序信息，丢失了 LSTM decoder 所需的关键 EMG 模式
- **训练不稳定**：train_mae 在 epoch 0→1 之间剧烈波动（0.148→0.176），说明优化过程极不稳定
- **与 run_016 的模式一致**：run_016（wd+dropout）和 run_029（深 TDS）都表现为 val_vel 崩塌、val_mae 停滞在 0.16~0.18 区间，说明这是模型"学不动"的典型表现

### 3. 完整实验链的最终结论

从 run_007 到 run_030，共 16 次实验的完整趋势：

| 实验 | 改动 | val_mae | 与基线差距 | 结论 |
|------|------|---------|-----------|------|
| run_011 | 基线 | 0.135 | — | **最优** |
| run_007 | w=11790, nw=0 | 0.146 | +8.1% | 长窗口次优 |
| run_019 | w=11790, nw=4 | 0.145 | +7.4% | 同上 |
| run_030 | LSTM 768 | 0.136 | +0.2% | 无效 |
| run_022 | + Noise | 0.136 | +0.3% | 无效 |
| run_023 | + ChannelDrop | 0.136 | +0.4% | 无效 |
| run_026 | + Noise + Drop | 0.136 | +0.4% | 无效 |
| run_027 | + TemporalScale | 0.140 | +3.6% | 有害 |
| run_020 | SS max_prob=0.5 | 0.171 | +26.7% | 有害 |
| run_013 | LSTM, wd=1e-4 | 0.173 | +28.1% | 有害 |
| run_016 | LSTM, wd+dropout | 0.181 | +34.1% | 有害 |
| run_029 | TDS blocks=4 | 0.164 | +21.3% | 有害 |
| run_012 | vel_cumsum | 0.167 | +23.7% | 受限 |
| run_014 | cumsum, w=8000 | 0.179 | +32.6% | 失败 |
| run_015 | cumsum, wd=1e-4 | 0.189 | +40.0% | 失败 |
| run_021 | NeuroPose | 0.248 | +83.7% | 完全失败 |

**核心发现**：

1. **run_011 的 val_mae=0.135 是当前架构的硬天花板**。16 次实验中，没有任何一次能突破这个值。

2. **所有"做加法"的尝试都失败**：正则化、增强、SS、换架构、增大容量、加深网络——全部无效或有害。

3. **唯一接近基线的改动是 run_030（LSTM 768）**，但差距仅 0.2%，在噪声范围内。

4. **模型瓶颈可能不在模型本身**，而在：
   - 数据质量/数量
   - EMG 信号的信息量上限
   - 当前评估指标的局限性

---

## 下一步训练计划

基于 16 次实验的完整数据链，当前架构（TDS + LSTM + StatePoseModule）已被充分探索，所有常规优化方向均已穷尽。下一步应考虑**非增量式改进**。

### 方向 1：学习率调优

当前所有实验都使用 lr=0.001 + CosineAnnealing。这是唯一未被系统调优的超参数。

**实验 A：更低学习率 lr=3e-4**

```bash
CUDA_VISIBLE_DEVICES=0 mamba run -n emg2pose2 python train.py \
  experiment=tracking_vemg2pose \
  transforms=rotation_augmentation \
  "datamodule.window_length=8000" \
  "datamodule.val_test_window_length=8000" \
  "optimizer.lr=0.0003" \
  data_location="${HOME}/emg2pose_data" \
  gpu_id=0
```

更低的学习率可能让模型在 loss landscape 中找到更好的局部最小值。

### 方向 2：更大 TDS 通道数（加宽而非加深）

run_029 证明加深 TDS 有害。但**加宽**（增加通道数）可能不同——它不增加网络深度，只增加每层的表达能力。

**实验 B：TDS channels 16→32**

```bash
CUDA_VISIBLE_DEVICES=1 mamba run -n emg2pose2 python train.py \
  experiment=tracking_vemg2pose \
  transforms=rotation_augmentation \
  "datamodule.window_length=8000" \
  "datamodule.val_test_window_length=8000" \
  "network.tds_stages.0.channels=32" \
  "network.tds_stages.0.feature_width=32" \
  "network.tds_stages.1.channels=32" \
  "network.tds_stages.1.feature_width=32" \
  data_location="${HOME}/emg2pose_data" \
  gpu_id=1
```

加宽 TDS 不增加时序压缩深度，只增加每层的特征维度，可能在不破坏时序结构的前提下提升表达能力。

### 方向 3：如果上述仍失败——考虑数据层面

如果方向 1 和 2 仍无法突破 0.135，说明瓶颈可能在**数据本身**：
- EMG 信号的信息量上限（16 通道 @ 2kHz 可能不足以编码更精细的手部运动）
- 训练数据的手势覆盖度不足
- 评估指标（MAE）可能不是最佳优化目标

此时应考虑：
- 收集更多训练数据
- 分析 EMG 信噪比与预测精度的关系
- 尝试不同的损失函数（如 Huber loss 替代 MAE）

---

## 推荐执行

| 优先级 | 实验 | 改动 | 占用 GPU |
|--------|------|------|----------|
| 1 | lr=3e-4 | 命令行覆盖 | GPU 0 |
| 2 | TDS channels=32 | 命令行覆盖 | GPU 1 |

```bash
# 实验 A：更低学习率（GPU 0）
CUDA_VISIBLE_DEVICES=0 mamba run -n emg2pose2 python train.py \
  experiment=tracking_vemg2pose \
  transforms=rotation_augmentation \
  "datamodule.window_length=8000" \
  "datamodule.val_test_window_length=8000" \
  "optimizer.lr=0.0003" \
  data_location="${HOME}/emg2pose_data" \
  gpu_id=0

# 实验 B：加宽 TDS（GPU 1）
CUDA_VISIBLE_DEVICES=1 mamba run -n emg2pose2 python train.py \
  experiment=tracking_vemg2pose \
  transforms=rotation_augmentation \
  "datamodule.window_length=8000" \
  "datamodule.val_test_window_length=8000" \
  "network.tds_stages.0.channels=32" \
  "network.tds_stages.0.feature_width=32" \
  "network.tds_stages.1.channels=32" \
  "network.tds_stages.1.feature_width=32" \
  data_location="${HOME}/emg2pose_data" \
  gpu_id=1
```
