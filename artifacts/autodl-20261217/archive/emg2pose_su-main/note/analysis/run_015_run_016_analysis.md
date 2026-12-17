# Run_015 vs Run_016 分析与下一步训练计划

日期：2026-04-23

## 背景

run_015 和 run_016 是基于 [run_013_run_014_analysis.md](run_013_run_014_analysis.md) 中"优先级 1"和"优先级 2"发起的两个正则化实验：

- **run_015**：PoseModule + vel_cumsum + weight_decay=1e-4 + 窗口 11790
- **run_016**：StatePoseModule + LSTM + state_condition=true + weight_decay=1e-4 + dropout=0.1 + 窗口 11790

目的是验证：(1) 正则化能否修复 vel_cumsum 的过拟合；(2) 正则化能否修复 LSTM 的过拟合。

---

## 配置差异（六实验全对比）

| 配置项 | run_007 | run_011 | run_012 | run_013 | run_014 | run_015 | run_016 |
|--------|---------|---------|---------|---------|---------|---------|---------|
| PoseModule | State | State | Pose | State | Pose | Pose | State |
| Decoder | LSTM | LSTM | 无 | LSTM | 无 | 无 | LSTM |
| state_condition | true | true | — | false | — | — | true |
| window_length | 11790 | 8000 | 11790 | 8000 | 8000 | 11790 | 11790 |
| weight_decay | 0 | 0 | 0 | 1e-4 | 0 | 1e-4 | 1e-4 |
| dropout | 0 | 0 | 0 | 0 | 0 | 0 | 0.1 |
| 参数量 | ~5.97M | ~5.97M | ~2.6M | ~5.93M | ~2.6M | ~2.6M | ~5.97M |

核心区别：
- run_015 = run_012 + weight_decay=1e-4（验证正则化能否修复 vel_cumsum 过拟合）
- run_016 = run_011 + weight_decay=1e-4 + dropout=0.1 + 窗口从 8000 扩到 11790（验证正则化+长窗口能否改善 LSTM）

---

## 指标对比

### 核心指标（验证集，best epoch）

| 指标 | run_007 | run_011 | run_012 | run_013 | run_014 | run_015 | run_016 |
|------|---------|---------|---------|---------|---------|---------|---------|
| val_loss | 0.331 | **0.306** | 0.384 | 0.411 | 0.432 | 0.456 | 0.437 |
| val_mae | 0.146 | **0.135** | 0.167 | 0.173 | 0.179 | 0.189 | 0.181 |
| val_vel | 0.396 | 0.439 | 0.431 | 0.179 | 0.001 | **0.0005** | 0.016 |
| val_acc | 0.004 | 0.006 | 0.005 | 0.002 | 0.000 | 0.000 | 0.000 |
| val_jerk | 0.005 | 0.008 | 0.005 | 0.002 | 0.000 | **0.0001** | 0.0001 |
| val_fingertip | 18.4 | **17.0** | 21.7 | 23.8 | 25.3 | 26.7 | 25.5 |
| val_landmark | 11.3 | **10.4** | 13.2 | 14.4 | 15.3 | 16.1 | 15.4 |

### 分手指 MAE (rad)

| 手指 | run_011 | run_012 | run_015 | run_016 |
|------|---------|---------|---------|---------|
| thumb | **0.123** | 0.143 | 0.159 | 0.152 |
| index | **0.133** | 0.162 | 0.186 | 0.178 |
| middle | **0.132** | 0.165 | 0.190 | 0.183 |
| ring | **0.133** | 0.169 | 0.194 | 0.186 |
| pinky | **0.157** | 0.194 | 0.217 | 0.208 |

### 分关节 MAE (rad)

| 关节 | run_011 | run_012 | run_015 | run_016 |
|------|---------|---------|---------|---------|
| proximal | **0.116** | 0.142 | 0.168 | 0.159 |
| mid | **0.165** | 0.209 | 0.234 | 0.228 |
| distal | **0.146** | 0.175 | 0.186 | 0.180 |

### 训练收敛情况

| 实验 | best epoch | 停止 epoch | 收敛状态 |
|------|-----------|-----------|---------|
| run_011 | 70 | ~100 | 正常收敛 |
| run_012 | 129 | ~150 | 正常收敛 |
| run_013 | 15 | 35 | epoch 15 后停滞 |
| run_014 | 0~3 | 25 | epoch 3 后停滞 |
| run_015 | 0 | 35 | epoch 0 后完全停滞 |
| run_016 | 27 | 38 | 极慢收敛，边际改善微弱 |

### 过拟合分析（best epoch）

| 实验 | train_mae | val_mae | gap | train_loss | val_loss | gap |
|------|-----------|---------|-----|------------|----------|-----|
| run_011 | 0.091 | 0.135 | +48% | 0.195 | 0.306 | +57% |
| run_012 | 0.130 | 0.167 | +28% | 0.295 | 0.384 | +30% |
| run_015 | — | 0.189 | — | — | 0.456 | — |
| run_016 | — | 0.181 | — | — | 0.437 | — |

---

## 分析

### run_015：weight_decay 彻底杀死 vel_cumsum

run_015 在 run_012 的基础上添加 weight_decay=1e-4，期望缓解过拟合并提升精度。结果完全相反：

1. **精度全面退化**：val_mae 从 run_012 的 0.167 恶化到 0.189（+13.2%）
2. **速度预测归零**：val_vel=0.0005，模型几乎不预测任何速度变化
3. **epoch 0 即为最佳**：训练 35 个 epoch，验证指标从 epoch 0 起就不再改善

**结论**：vel_cumsum 方案的学习信号本身就很微弱（run_012 的 val_vel=0.431 已经不高），weight_decay 进一步压制了模型的学习能力，导致网络退化为"输出零速度"的平凡解。正则化对 vel_cumsum 方案是致命的。

### run_016：正则化 + 长窗口严重损害 LSTM

run_016 在 run_011 的基础上添加 weight_decay=1e-4 + dropout=0.1，同时将窗口从 8000 扩大到 11790。结果：

1. **精度大幅退化**：val_mae 从 run_011 的 0.135 恶化到 0.181（+33.9%）
2. **速度预测崩塌**：val_vel 从 0.439 降到 0.016（-96.3%），LSTM 几乎丧失速度建模能力
3. **收敛极慢且边际微弱**：epoch 0 的 val_mae=0.1838，38 个 epoch 后仅改善到 0.1813（-1.4%）
4. **窗口扩大未能补偿**：长窗口（11790）本应提供更多时序上下文，但被正则化抵消

**结论**：weight_decay + dropout 对 LSTM 方案同样是负面的。LSTM decoder 需要足够的自由度来建模 EMG→速度的复杂映射，正则化限制了这个能力。长窗口（11790）本身不是问题（run_007 用同样窗口取得 0.146），问题在于正则化。

### 六个实验的综合趋势

| 实验 | 架构 | 正则化 | val_mae | val_vel | jerk | 收敛 |
|------|------|--------|---------|---------|------|------|
| run_007 | LSTM, w=11790 | 无 | 0.146 | 0.396 | 0.005 | 正常 |
| **run_011** | **LSTM, w=8000** | **无** | **0.135** | **0.439** | **0.008** | **正常** |
| run_012 | cumsum, w=11790 | 无 | 0.167 | 0.431 | 0.005 | 正常 |
| run_013 | LSTM, w=8000, sc=false | wd=1e-4 | 0.173 | 0.179 | 0.002 | 停滞 |
| run_014 | cumsum, w=8000 | 无 | 0.179 | 0.001 | 0.000 | 停滞 |
| run_015 | cumsum, w=11790 | wd=1e-4 | 0.189 | 0.0005 | 0.0001 | 停滞 |
| run_016 | LSTM, w=11790 | wd+dropout | 0.181 | 0.016 | 0.0001 | 极慢 |

### 核心发现

1. **正则化对两种方案都是负面的**：无论是 vel_cumsum（run_015）还是 LSTM（run_016），添加 weight_decay 和/或 dropout 都导致精度显著退化、速度预测崩塌。这说明当前模型的瓶颈是**欠拟合**而非过拟合。

2. **run_011 的过拟合是"良性过拟合"**：run_011 虽然有过拟合 gap（train_mae=0.091 vs val_mae=0.135，+48%），但它的 val_mae=0.135 仍然是所有实验中最好的。去掉正则化后模型能学到更强的 EMG→速度映射，即使训练集拟合更深，泛化能力也更好。

3. **vel_cumsum 方向已触及天花板**：run_012（0.167）、run_014（0.179）、run_015（0.189）——无论怎么调（加正则化、改窗口），vel_cumsum 的精度都无法突破 0.16。这个方案的根本问题是 TDS 网络直接从 EMG 特征回归速度的能力有限。

4. **LSTM + 无正则化仍是最佳路线**：run_007（0.146）和 run_011（0.135）是仅有的两个 val_mae < 0.15 的实验，共同特征是 LSTM decoder + 无正则化。

---

## 下一步训练计划

基于 run_007 → run_011 → run_012 → run_013 → run_014 → run_015 → run_016 的完整实验链，下一步应聚焦于**在 LSTM + 无正则化的最佳路线上继续深挖**。

### 实验 A：LSTM + 无正则化 + 长窗口（复现 run_007 条件，num_workers=4）

**目的**：验证 run_007 的 val_mae=0.146 是否受 num_workers=0 的数据加载瓶颈影响。run_011 改为 num_workers=4 后精度提升了 7.4%，长窗口可能也有类似收益。

**改动**：
- 恢复 run_007 的 StatePoseModule + LSTM + state_condition=true + 窗口 11790
- 关闭所有正则化（weight_decay=0, dropout=0）
- 使用 num_workers=4（run_007 用的是 0）

**与 run_007 的差异**：仅 num_workers 不同。如果 val_mae < 0.140，说明 num_workers 确实影响训练质量。

**预期**：val_mae ~0.135-0.145，可能优于 run_007 的 0.146。

**命令**：
```bash
CUDA_VISIBLE_DEVICES=0 mamba run -n emg2pose2 python train.py \
  experiment=tracking_vemg2pose \
  "optimizer.weight_decay=0" \
  "pose_module.decoder.dropout=0" \
  "datamodule.window_length=11790" \
  "datamodule.val_test_window_length=11790" \
  data_location="${HOME}/emg2pose_data" \
  gpu_id=0
```

### 实验 B：LSTM + 无正则化 + 窗口 8000 + Scheduled Sampling

**目的**：在 run_011 的最佳基础上引入 scheduled sampling，缓解 LSTM 自回归误差累积问题。

**原理**：训练时以概率 p 将真值替换为模型预测作为下一步输入，让模型学会应对自身误差。p 从 0 线性增长到 0.5。

**改动**：
- 保持 run_011 的 StatePoseModule + LSTM + state_condition=true + 窗口 8000
- 关闭所有正则化
- 添加 scheduled sampling（需修改 PoseModule 或 LightningModule 支持）

**预期**：val_mae 降至 ~0.12-0.13，同时 jerk 可能改善（因为模型学会了容忍自身误差）。

**注意**：此实验需要代码改动（添加 scheduled sampling 逻辑），改动量约 20-30 行。

**判定标准**：
- val_mae < 0.13 且 jerk < 0.008 → 方案成功，验证了自回归误差累积可通过训练策略缓解
- val_mae < 0.13 但 jerk ≥ 0.008 → 精度改善但平滑度未改善
- val_mae ≥ 0.13 → scheduled sampling 收益有限，需探索其他方向

---

## 推荐同时执行

两个实验分别占用一张 GPU，可同时运行：

```bash
# 终端 1：实验 A（GPU 0）— LSTM 长窗口无正则化
CUDA_VISIBLE_DEVICES=0 mamba run -n emg2pose2 python train.py \
  experiment=tracking_vemg2pose \
  "optimizer.weight_decay=0" \
  "pose_module.decoder.dropout=0" \
  "datamodule.window_length=11790" \
  "datamodule.val_test_window_length=11790" \
  data_location="${HOME}/emg2pose_data" \
  gpu_id=0

# 终端 2：实验 B（GPU 1）— 需先完成 scheduled sampling 代码改动
CUDA_VISIBLE_DEVICES=1 mamba run -n emg2pose2 python train.py \
  experiment=tracking_vemg2pose \
  "optimizer.weight_decay=0" \
  "pose_module.decoder.dropout=0" \
  data_location="${HOME}/emg2pose_data" \
  gpu_id=1
```

**建议**：先启动实验 A（无需代码改动），实验 B 待 scheduled sampling 实现后再启动。
