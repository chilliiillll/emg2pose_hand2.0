# Run_010 vs Run_007 分析与后续训练计划

日期：2026-04-22

## 实验对比

### 配置差异

| 配置项 | run_010 | run_007 |
|--------|---------|---------|
| window_length | 2000 (1s) | 11790 (~5.9s) |
| val_test_window_length | 2000 | 11790 |
| optimizer.weight_decay | 0.0001 | 0 (未设置) |
| decoder dropout | 0.2 | 0 (默认) |
| num_workers | 4 | 0 |
| gradient_clip_val | 1.0 | 1.0 |
| 其他 | 相同架构、相同超参 | 相同架构、相同超参 |

### 指标对比

| 指标 | run_010 (best epoch=7) | run_007 (best epoch=7) |
|------|----------------------|----------------------|
| val_mae | 0.0447 rad | 0.1462 rad |
| val_vel | **0.0004** (≈0!) | 0.396 |
| val_fingertip_distance | 6.14 | 18.43 |
| val_landmark_distance | 3.71 | 11.25 |
| val_loss | 0.1061 | 0.3305 |
| test_mae | **0.1801 rad** | **0.1801 rad** |
| test_fingertip_distance | 23.27 | 23.27 |
| test_landmark_distance | 13.98 | 13.98 |

---

## 问题诊断

### run_010：模型崩溃到零速度（致命）

从训练日志可以明确看到，run_010 的验证指标 **从 epoch 0 开始完全冻结**：

```
Epoch  0: val_mae=0.0447  val_vel=0.0004  val_loss=0.1061
Epoch  1: val_mae=0.0447  val_vel=0.0004  val_loss=0.1061
...
Epoch 15: val_mae=0.0447  val_vel=0.0004  val_loss=0.1061
```

16 个 epoch 中验证指标完全不变。模型学到了一个 **平凡解**：在每个时间步输出零速度，即预测恒等于初始位置。

**根因**：TDS 网络的 `left_context = 1790` samples。对于 window=2000 的窗口：
- 有效输出 = 2000 - 1790 = **210 samples**
- 50Hz rollout 下 = **约 4 个时间步**
- 4 步中累积零速度误差极小，模型陷入局部最优无法逃脱
- 训练指标在 0.02-0.07 间波动（网络在学习），但验证完全不响应

### run_007：正常学习但过拟合

- train_mae 从 ~0.15 降到 ~0.10
- val_mae 在 ~0.146 附近平台化（epoch 45-63 几乎无改善）
- test_mae = 0.1801，存在明显的 train→val→test 泛化退化

### 诡异现象：test 指标完全一致

两个 run 的 test_mae、test_fingertip_distance、test_landmark_distance **精确到最后一位小数完全相同**。这强烈暗示：
1. test 集上两种模型产生了本质相同的（次优）预测
2. run_010 的"零速度"策略在 test 窗口下的表现恰好等价于 run_007 的有学习预测

---

## 实验 A：修复窗口长度

### 目标

在保持 StatePoseModule + LSTM 架构不变的前提下，验证"增大窗口能否避免零速度崩溃并改善泛化"。

### 方案

沿用 run_010 的全部配置（dropout=0.2, weight_decay=0.0001），仅将窗口从 2000 调整为 8000：
- 有效输出 = 8000 - 1790 = 6210 samples → 50Hz 下约 62 个 rollout 步
- 62 步足以让零速度累积明显误差，打破平凡解
- 同时 dropout + weight_decay 抑制 run_007 观察到的过拟合

### 训练命令

```bash
mamba run -n emg2pose2 python train.py \
  experiment=tracking_vemg2pose \
  datamodule.window_length=8000 \
  datamodule.val_test_window_length=8000 \
  data_location="${HOME}/emg2pose_data"
```

### 预期效果

| 指标 | run_007 (baseline) | 实验 A 期望 |
|------|--------------------|------------|
| val_mae | 0.146 rad | < 0.12 rad |
| val_vel | 0.396 | 有意义的非零值 |
| test_mae | 0.180 rad | < 0.16 rad |
| 训练稳定性 | 正常但过拟合 | 正常，不过拟合 |

### 判定标准

- **成功**：val_mae < 0.12，test_mae < 0.16，val_vel 与 train_vel 量级相近
- **部分成功**：val_mae 改善但 test 仍差 → 说明需要更多正则化或数据增强
- **失败**：val 指标再次冻结 → 说明问题不仅是窗口长度，需重新审视架构

---

## 后续方向（视实验 A 结果决定）

### 如果实验 A 成功（泛化改善）

1. **调优窗口长度**：尝试 6000、10000、12000，找到精度-效率甜点
2. **学习率调优**：当前 lr=0.001，尝试 3e-4 或加 warmup
3. **损失函数**：增加 landmark_distance 权重或加入速度平滑项
4. **数据增强**：在 RotationAugmentation 之外加入高斯噪声、时间缩放等

### 如果实验 A 部分成功（val 好但 test 仍差）

1. **数据层面**：检查 train/val/test 划分是否存在分布差异（如不同受试者）
2. **正则化增强**：增大 dropout 至 0.3-0.4，增大 weight_decay 至 1e-3
3. **集成学习**：多 seed 训练取平均
4. **领域适应**：加入 domain adversarial loss

### 如果实验 A 失败（仍崩溃或恶化）

1. **尝试 predict_vel=False**：直接预测角度，消除速度累积问题
2. **尝试方案三（紧凑 TdsNetwork）**：将 left_context 从 1790 降至 ~142
3. **尝试方案一（NeuroPose 非自回归）**：left_context=0，完全避免感受野问题
4. **尝试方案四（velocity cumsum）**：非自回归 + cumsum 积分，误差 O(√t)
