# Run_021 分析：NeuroPose 基线实验

日期：2026-04-24

## 背景

基于 [direction_02_neuropose_baseline.md](../direction_02_neuropose_baseline.md) 的计划，run_021 使用 NeuroPose（2D CNN U-Net, 非自回归）建立基线，验证当前精度瓶颈是架构问题还是数据问题。

## 配置

| 配置项 | run_011（LSTM 最佳） | run_021（NeuroPose） |
|--------|----------------------|----------------------|
| 网络 | TdsNetwork (1D conv) | NeuroPose (2D CNN U-Net) |
| PoseModule | State (自回归 LSTM) | Pose (非自回归) |
| predict_vel | true（速度积分） | false（直接位置） |
| provide_initial_pos | true | false |
| state_condition | true | N/A |
| window_length | 8000 | 4000 |
| val_test_window_length | 8000 | 10000 |
| gradient_clip_val | 1.0 | 0 |
| left_context | 1790 | 0 |
| dropout | 0 | 0.05 |

## 指标对比

### 核心指标（验证集，best epoch）

| 指标 | run_011 | run_021 | 变化 |
|------|---------|---------|------|
| val_loss | **0.306** | 0.580 | +89.5% |
| val_mae | **0.135** | 0.248 | +83.7% |
| val_vel | **0.439** | 0.336 | -23.5% |
| val_acc | **0.006** | 0.510 | +8400% |
| val_jerk | **0.008** | 0.909 | +11263% |
| val_fingertip | **17.0** | 33.1 | +94.4% |
| val_landmark | **10.4** | 19.8 | +90.4% |

### Test 集对比

| 指标 | run_011 | run_021 | 变化 |
|------|---------|---------|------|
| test_mae | **0.163** | 0.288 | +76.7% |
| test_fingertip | **20.9** | 39.6 | +89.5% |

### 训练收敛

| epoch | train_mae | val_mae | val_loss |
|-------|-----------|---------|----------|
| 0 | 0.268 | 0.263 | 0.607 |
| 1 | 0.261 | 0.266 | 0.631 |
| 2 | 0.261 | 0.272 | 0.622 |
| **3** | **0.241** | **0.248** | **0.580** |
| 4 | 0.240 | 0.265 | 0.636 |
| 5 | 0.230 | 0.260 | 0.607 |
| ... | ↓ | 震荡 | 震荡 |
| 13 | 0.226 | 0.266 | 0.631 |

**epoch 3 即为最佳**，之后 10+ 个 epoch 验证指标在 0.248~0.272 间震荡，无改善趋势。

---

## 分析

### NeuroPose 完全失败

NeuroPose 的 val_mae=0.248 比 LSTM 最佳（run_011, 0.135）差 83.7%，是所有实验中最差的。这确认了 **TDS+LSTM 架构远优于 NeuroPose**。

### 失败原因

1. **无初始姿态输入**：NeuroPose 不接收初始手部姿态，完全从 EMG 推断绝对位置。这丢弃了一个强信号——初始姿态提供了"当前在哪"的信息，让模型只需学习"如何变化"。

2. **无时序建模**：非自回归意味着每帧独立预测，帧间没有信息传递。这导致：
   - **jerk = 0.909**（LSTM 为 0.008），预测极度不平滑
   - **acc = 0.510**（LSTM 为 0.006），帧间加速度巨大
   - 模型无法利用"上一帧预测了什么"来约束当前帧

3. **直接回归位置 vs 速度积分**：NeuroPose 直接回归 20 维关节角度，而 LSTM 通过速度积分（cumsum）天然保证了轨迹的连续性。

4. **2D CNN 不适合此任务**：NeuroPose 将 EMG 视为 2D 图像（时间 × 通道），但 EMG 的时序特性更适合 1D 时序卷积（TDS）。

### 关键结论

| 结论 | 说明 |
|------|------|
| TDS+LSTM 是正确架构 | NeuroPose 差距巨大（+83.7%），不值得继续探索 |
| 时序建模是必需的 | 非自回归的 jerk 高出 113 倍，说明帧间连贯性依赖自回归 |
| 初始姿态是关键信号 | 无初始姿态导致模型需要从零推断位置，难度倍增 |
| 瓶颈在数据泛化，不在架构 | TDS+LSTM 的 val_mae=0.135 已经很好，test 退化来自 held-out 手势 |

### 与全景实验对比

| 实验 | 架构 | val_mae | 结论 |
|------|------|---------|------|
| run_011 | LSTM, w=8000 | **0.135** | 当前最佳 |
| run_019 | LSTM, w=11790 | 0.145 | 长窗口略差 |
| run_020 | LSTM, w=8000, SS | 0.171 | SS 失败 |
| run_015 | cumsum, w=11790, wd | 0.189 | 正则化失败 |
| run_016 | LSTM, w=11790, wd+do | 0.181 | 正则化失败 |
| run_021 | NeuroPose | 0.248 | 架构失败 |

**规律**：任何偏离 run_011 配置的尝试都导致退化。run_011 的"无干预"LSTM 配置已接近当前框架的能力上限。

---

## 下一步方向

基于 run_007~run_021 的完整实验链，所有架构和训练策略的调整都失败了。下一步应聚焦于**数据层面的改进**。

### 方向 A：EMG 高斯噪声增强

**目的**：通过在训练时向 EMG 信号添加高斯噪声，提升模型对 EMG 信号变化的鲁棒性，改善泛化能力。

**原理**：当前唯一的增强是 RotationAugmentation（随机平移 1 个通道），非常有限。添加高斯噪声可以：
- 模拟传感器噪声和个体差异
- 防止模型过拟合到特定的 EMG 幅值模式
- 提升对 held-out 手势的泛化能力（不同手势的 EMG 幅值不同）

**实现**：在 transforms.py 中添加 EMGNoiseAugmentation 类，在 config 中启用。

**预期**：val_mae 可能小幅下降（噪声使训练更难），但 test `stage` 类型的 mae 应该改善。

### 方向 B：通道 Dropout 增强

**目的**：训练时随机屏蔽部分 EMG 通道，提升模型对通道丢失和个体差异的鲁棒性。

**原理**：不同用户的 EMG 信号强度和通道质量差异很大。通道 dropout 强迫模型不依赖特定通道，学到更通用的 EMG→姿态映射。

**实现**：在 transforms.py 中添加 ChannelDropoutAugmentation 类。

**预期**：与高斯噪声类似，提升泛化能力。

---

## 推荐同时执行

两个实验分别占用一张 GPU，可同时运行：

```bash
# 实验 A：EMG 高斯噪声增强（GPU 0）
# 需先在 transforms.py 中添加 EMGNoiseAugmentation
CUDA_VISIBLE_DEVICES=0 mamba run -n emg2pose2 python train.py \
  experiment=tracking_vemg2pose \
  data_location="${HOME}/emg2pose_data" \
  gpu_id=0

# 实验 B：通道 Dropout 增强（GPU 1）
# 需先在 transforms.py 中添加 ChannelDropoutAugmentation
CUDA_VISIBLE_DEVICES=1 mamba run -n emg2pose2 python train.py \
  experiment=tracking_vemg2pose \
  data_location="${HOME}/emg2pose_data" \
  gpu_id=1
```

**注意**：两个实验都需要修改代码（transforms.py + config），改动量各约 20~30 行。
