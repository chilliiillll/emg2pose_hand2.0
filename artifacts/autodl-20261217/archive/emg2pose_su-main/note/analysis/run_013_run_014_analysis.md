# Run_013 vs Run_014 分析与下一步训练计划

日期：2026-04-23

## 背景

run_013 和 run_014 是基于 [run_012_vs_run_011_analysis.md](run_012_vs_run_011_analysis.md) 中"优先级 1"发起的两个对比实验：

- **run_013**：StatePoseModule + LSTM + state_condition=false + weight_decay=1e-4 + 窗口 8000
- **run_014**：PoseModule + vel_cumsum + weight_decay=0 + 窗口 8000

目的是验证：(1) 关闭 state_condition 是否影响 LSTM 方案；(2) 短窗口 vel_cumsum 是否可行。

---

## 配置差异（四个实验全对比）

| 配置项 | run_011 | run_012 | run_013 | run_014 |
|--------|---------|---------|---------|---------|
| PoseModule | StatePoseModule | PoseModule | StatePoseModule | PoseModule |
| Decoder | LSTM (84→20) | 无 | LSTM (64→20) | 无 |
| state_condition | **true** | — | **false** | — |
| window_length | 8000 | **11790** | 8000 | 8000 |
| TDS out_channels | 64 | 20 | 64 | 20 |
| weight_decay | 0 | 0 | **1e-4** | 0 |
| LSTM in_channels | 84 | — | 64 | — |
| 参数量 | ~5.97M | ~2.6M | ~5.93M | ~2.6M |

核心区别：
- run_013 vs run_011：关闭 state_condition（LSTM 不再接收上一帧位置），LSTM 输入从 84 降到 64
- run_014 vs run_012：窗口从 11790 缩短到 8000，其余一致

---

## 指标对比

### 核心指标（验证集，best epoch）

| 指标 | run_011 | run_012 | run_013 | run_014 |
|------|---------|---------|---------|---------|
| val_loss | **0.3057** | 0.3837 | 0.4112 | 0.4324 |
| val_mae | **0.1354** | 0.1667 | 0.1732 | 0.1792 |
| val_vel | 0.4392 | **0.4310** | 0.1786 | 0.0006 |
| val_acc | 0.0055 | 0.0048 | 0.0015 | 0.0000 |
| val_jerk | 0.0083 | **0.0049** | 0.0023 | 0.0001 |
| val_fingertip_distance | **17.04** | 21.70 | 23.81 | 25.31 |
| val_landmark_distance | **10.41** | 13.15 | 14.36 | 15.30 |

### 分手指 MAE (rad)

| 手指 | run_011 | run_012 | run_013 | run_014 |
|------|---------|---------|---------|---------|
| thumb | **0.1225** | 0.1431 | 0.1454 | 0.1472 |
| index | **0.1330** | 0.1624 | 0.1726 | 0.1784 |
| middle | **0.1317** | 0.1652 | 0.1736 | 0.1816 |
| ring | **0.1331** | 0.1686 | 0.1755 | 0.1840 |
| pinky | **0.1566** | 0.1942 | 0.1986 | 0.2051 |

### 分关节 MAE (rad)

| 关节 | run_011 | run_012 | run_013 | run_014 |
|------|---------|---------|---------|---------|
| proximal | **0.1156** | 0.1418 | 0.1511 | 0.1597 |
| mid | **0.1648** | 0.2087 | 0.2167 | 0.2225 |
| distal | **0.1455** | 0.1745 | 0.1738 | 0.1750 |

### 训练收敛情况

| 实验 | best epoch | 停止 epoch | 收敛状态 |
|------|-----------|-----------|---------|
| run_011 | 70 | ~100 | 正常收敛 |
| run_012 | 129 | ~150 | 正常收敛 |
| run_013 | 15 | 35 | epoch 15 后完全停滞 |
| run_014 | 0~3 | 25 | epoch 3 后完全停滞 |

---

## 分析

### run_013：state_condition=false 导致 LSTM 退化

run_013 关闭了 state_condition，意味着 LSTM decoder 不再接收上一帧的预测位置作为输入。结果：

1. **精度全面退化**：val_mae 从 run_011 的 0.1354 恶化到 0.1732（+28%）
2. **速度预测大幅下降**：val_vel 从 0.4392 降到 0.1786（-59%）
3. **收敛极快但立即停滞**：best epoch 仅 15，之后 20 个 epoch 无任何改善

**结论**：state_condition 是 LSTM 方案的关键组件。LSTM 需要知道"当前在哪"才能有效预测"下一步去哪"。去掉这个条件后，LSTM 退化为纯 EMG→速度的映射，丢失了位置追踪能力。

weight_decay=1e-4 的正则化不是问题的根源——run_011 没有 weight_decay 但表现远好于 run_013。

### run_014：短窗口 vel_cumsum 完全失败

run_014 是 run_012 的短窗口版本，结果极其糟糕：

1. **速度预测几乎为零**：val_vel=0.0006（run_012 是 0.431），模型完全没有学到速度
2. **位置预测退化到随机水平**：val_mae=0.1792，与初始值 0.2243 相比改善甚微
3. **epoch 3 后完全停滞**：验证指标 22 个 epoch 无任何变化

**结论**：vel_cumsum 方案对窗口长度极其敏感。长窗口（11790）提供了足够的时序上下文让网络学习速度模式，短窗口（8000）则导致网络无法捕捉有意义的速度信号。

可能的机制：
- 长窗口让网络看到更多的运动轨迹，更容易学到"EMG 变化 → 速度"的映射
- 短窗口下，每个样本的运动范围有限，速度信号的信噪比太低
- cumsum 的累积误差在短窗口下反而更严重（因为起始位置的偏差在整个窗口中占比更大）

### 四个实验的综合趋势

| 实验 | 架构 | val_mae | val_vel | jerk | 核心特征 |
|------|------|---------|---------|------|---------|
| run_011 | LSTM + state_condition | **0.135** | 0.439 | 0.0083 | 精度最优，但抖动 |
| run_012 | vel_cumsum, 长窗口 | 0.167 | 0.431 | **0.0049** | 平滑最优，精度中等 |
| run_013 | LSTM, 无 state_condition | 0.173 | 0.179 | 0.0023 | 速度预测退化 |
| run_014 | vel_cumsum, 短窗口 | 0.179 | **0.001** | 0.0001 | 完全失败 |

核心发现：
1. **state_condition 是 LSTM 方案的命脉**：去掉后精度下降 28%，速度预测下降 59%
2. **vel_cumsum 需要长窗口**：短窗口下完全无法学习
3. **精度 vs 平滑度的矛盾依然存在**：run_011 精度好但抖动，run_012 平滑但精度差

---

## 下一步训练计划

基于 run_011 → run_012 → run_013 → run_014 的实验链，下一步应聚焦于**在保持非自回归平滑度的前提下提升位置精度**。

### 优先级 1：Vel cumsum + 长窗口 + 正则化（修复 run_012 的过拟合）

**目的**：在 run_012 的基础上添加正则化，验证 vel_cumsum 的精度上限。

**改动**：
- 保持 run_012 的长窗口（11790）和 PoseModule + vel_cumsum 架构
- 添加 weight_decay=1e-4
- 添加 dropout=0.1（需修改 PoseModule 支持 dropout）

**命令**：
```bash
CUDA_VISIBLE_DEVICES=0 mamba run -n emg2pose2 python train.py \
  experiment=regression_vel_cumsum \
  "optimizer.weight_decay=1e-4" \
  data_location="${HOME}/emg2pose_data"
```

**预期**：val_mae 降至 ~0.155-0.160，同时保持 jerk < 0.006。

**判定标准**：
- val_mae < 0.16 且 jerk < 0.006 → 方案成功，继续微调
- val_mae < 0.16 但 jerk ≥ 0.006 → 需加平滑损失
- val_mae ≥ 0.16 → vel_cumsum 精度上限已到，需换方案

### 优先级 2：StatePoseModule + LSTM + state_condition=true + 正则化

**目的**：在 run_011 的基础上添加正则化，减少过拟合，验证 LSTM 方案的精度上限。

**改动**：
- 恢复 run_011 的 StatePoseModule + LSTM + state_condition=true
- 添加 weight_decay=1e-4
- 添加 dropout=0.1~0.2 到 LSTM decoder

**命令**：
```bash
CUDA_VISIBLE_DEVICES=1 mamba run -n emg2pose2 python train.py \
  experiment=tracking_vemg2pose \
  "optimizer.weight_decay=1e-4" \
  "pose_module.decoder.dropout=0.1" \
  data_location="${HOME}/emg2pose_data"
```

**预期**：val_mae 保持在 ~0.135，过拟合 gap 从 48% 降至 ~30%，jerk 可能略有改善。

**判定标准**：
- val_mae ≤ 0.137 且过拟合 gap < 35% → 正则化有效，可进一步调优
- val_mae > 0.14 → 正则化过强，需降低 weight_decay 或 dropout

---

## 推荐同时执行

两个实验分别占用一张 GPU，可同时运行：

```bash
# 终端 1：优先级 1（GPU 0）
CUDA_VISIBLE_DEVICES=0 mamba run -n emg2pose2 python train.py \
  experiment=regression_vel_cumsum \
  "optimizer.weight_decay=1e-4" \
  data_location="${HOME}/emg2pose_data" \
  gpu_id=0

# 终端 2：优先级 2（GPU 1）
CUDA_VISIBLE_DEVICES=1 mamba run -n emg2pose2 python train.py \
  experiment=tracking_vemg2pose \
  "optimizer.weight_decay=1e-4" \
  "pose_module.decoder.dropout=0.1" \
  data_location="${HOME}/emg2pose_data" \
  gpu_id=1
```
