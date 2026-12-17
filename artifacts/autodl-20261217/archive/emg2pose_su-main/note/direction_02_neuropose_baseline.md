# 方向 2：NeuroPose 基线实验

日期：2026-04-24

## 目的

用完全不同的架构（NeuroPose: 2D CNN U-Net, 非自回归）建立基线，验证当前精度瓶颈是 TDS+LSTM 架构问题还是数据/任务本身的难度限制。

## NeuroPose 与 TDS+LSTM 的关键差异

| 维度 | TDS+LSTM (run_011) | NeuroPose |
|------|---------------------|-----------|
| 网络类型 | 1D 时序卷积 + LSTM 自回归 | 2D CNN U-Net（时间×通道） |
| 预测方式 | 自回归：pred[t] 依赖 pred[t-1] | 非自回归：每帧独立预测 |
| 初始姿态输入 | 提供（state_condition=true） | 不提供（provide_initial_pos=false） |
| 预测目标 | 速度积分（predict_vel=true） | 直接预测位置（predict_vel=false） |
| left_context | 1790（有效预测范围受限） | 0（整个窗口都是有效预测） |
| 参数量 | ~5.97M | ~?（需运行后确认） |
| 训练窗口 | 8000（4s） | 4000（2s） |
| 验证/测试窗口 | 8000 | 10000（5s） |
| 梯度裁剪 | 1.0 | 0（不裁剪） |

## 架构简述

NeuroPose 将 16 通道 EMG 信号视为单通道 2D 图像（时间 × 通道），通过 3 层 encoder 下采样 320 倍，5 层 residual block 处理瓶颈特征，3 层 decoder 上采样恢复分辨率，最后通过线性层投影到 20 维关节角度。

## 与现有实验的可比性

**注意**：NeuroPose 的配置与 run_011/019 有多个差异，结果不能直接对比：

1. **无初始姿态**：NeuroPose 不接收初始手部姿态，完全从 EMG 推断绝对位置
2. **不同窗口长度**：训练 4000 vs 8000，验证/测试 10000 vs 8000
3. **不同预测方式**：直接位置 vs 速度积分
4. **不同损失权重**：使用 base.yaml 默认（mae=1, fingertip=0.01），与 run_011 一致

因此 NeuroPose 的结果应该**与自身对比**（如不同 epoch 的 val/test 差距），而非直接与 run_011 的 val_mae=0.135 比较。

## 训练命令

```bash
# GPU 0
CUDA_VISIBLE_DEVICES=0 mamba run -n emg2pose2 python train.py \
  experiment=regression_neuropose \
  data_location="${HOME}/emg2pose_data" \
  gpu_id=0
```

## 预期结果与判定标准

| 情况 | val_mae 范围 | 说明 | 下一步 |
|------|-------------|------|--------|
| 优于预期 | < 0.12 | NeuroPose 架构更强 | 深入研究 NeuroPose，尝试加入初始姿态 |
| 符合预期 | 0.12 ~ 0.15 | 两种架构能力相近 | 瓶颈在数据层面，优先做数据增强 |
| 差于预期 | 0.15 ~ 0.18 | TDS+LSTM 更优 | 继续优化 TDS+LSTM 路线 |
| 显著差于预期 | > 0.18 | NeuroPose 不适合此任务 | 放弃此方向 |

## 实际结果

**val_mae = 0.248，显著差于预期。NeuroPose 不适合此任务。**

| 指标 | run_011 (LSTM) | run_021 (NeuroPose) | 变化 |
|------|----------------|---------------------|------|
| val_mae | 0.135 | 0.248 | +83.7% |
| val_jerk | 0.008 | 0.909 | +11263% |
| val_fingertip | 17.0 | 33.1 | +94.4% |

**结论**：NeuroPose 完全失败。无初始姿态、无时序建模、非自回归是致命缺陷。TDS+LSTM 确认为最优架构。详见 [run_021_analysis.md](run_021_analysis.md)。

## 关注要点

1. **收敛速度**：NeuroPose 是否比 LSTM 更快收敛？
2. **val→test 退化**：NeuroPose 的 val→test gap 是否也是 20~25%？如果是，确认问题在数据而非架构
3. **平滑度**：非自回归预测的 jerk 是否优于 LSTM？
4. **训练稳定性**：gradient_clip_val=0 是否导致训练不稳定？
