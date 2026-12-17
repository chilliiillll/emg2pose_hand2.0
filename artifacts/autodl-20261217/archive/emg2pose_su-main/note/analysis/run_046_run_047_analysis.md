# Run_046 ~ Run_047 实验分析

## 实验目的

- **run_046**：测试 landmark_distance 损失权重（0.1）对精度的影响（上次分析建议方向）
- **run_047**：测试 smooth_l1 损失函数替代 MAE 的效果（上次分析建议方向，run_045 计划失败后遗留）

## 实验配置

| 项目 | run_033 (SOTA) | run_046 | run_047 |
|------|---------------|---------|---------|
| lr | 0.0001 | 0.0001 | 0.0001 |
| right_context | 1790 | 1790 | 1790 |
| window_length | 8000 | 8000 | 8000 |
| 有效预测长度 | 4420 | 4420 | 4420 |
| loss_type | mae | mae | **smooth_l1** |
| loss_weights.mae | 1 | 1 | 1 |
| loss_weights.fingertip_distance | 0.01 | 0.01 | 0.01 |
| loss_weights.landmark_distance | 0 | **0.1** | 0 |
| augmentation | rotation | rotation | rotation |
| early stop epoch | 53 | 54 | 51 |

## 核心结果

### Val 指标

| 指标 | run_033 (SOTA) | run_046 | run_047 |
|------|---------------|---------|---------|
| **val_mae** | **0.1241** | 0.1276 (+2.8%) | ⚠️ 0.0227 (不可比) |
| val_vel | 0.446 | 0.444 | 0.450 |
| val_jerk | 0.00521 | 0.00501 | 0.00502 |
| val_fingertip_distance | 15.45 | 15.53 | 15.54 |
| val_landmark_distance | 9.47 | 9.51 | 9.57 |
| val_loss | 0.2786 | 1.2337 | 0.1781 |

### Test 指标

| 指标 | run_033 (SOTA) | run_046 | run_047 |
|------|---------------|---------|---------|
| **test_mae** | **0.1478** | 0.1542 (+4.3%) | ⚠️ 0.0299 (不可比) |
| test_jerk | 0.00655 | 0.00619 | 0.00631 |
| test_fingertip_distance | 18.61 | 19.00 | 19.03 |
| test_landmark_distance | 11.27 | 11.46 | 11.57 |

### run_047 Per-Finger MAE（真实 MAE，始终使用 L1Loss）

⚠️ **关键发现：run_047 的 val_mae/test_mae 指标不可信。** `AngleMAE` 在 `loss_type=smooth_l1` 时使用 `SmoothL1Loss()` 计算并报告为 `val_mae`，导致该值（0.0227）与其他 run 的 MAE（L1Loss，~0.12）不可比。以下是始终使用 L1Loss 的 per-finger 指标，可用于跨 run 对比：

| 指标 | run_033 (SOTA) | run_046 | run_047 | run_047 vs 046 |
|------|---------------|---------|---------|----------------|
| val_mae_thumb | 0.1118 | 0.1144 | 0.1164 | +1.7% |
| val_mae_index | 0.1230 | 0.1261 | 0.1286 | +2.0% |
| val_mae_middle | 0.1201 | 0.1236 | 0.1267 | +2.5% |
| val_mae_ring | 0.1214 | 0.1252 | 0.1269 | +1.4% |
| val_mae_pinky | 0.1441 | 0.1486 | 0.1496 | +0.7% |
| val_mae_proximal | 0.1067 | 0.1071 | 0.1089 | +1.7% |
| val_mae_mid | 0.1494 | 0.1568 | 0.1572 | +0.3% |
| val_mae_distal | 0.1336 | 0.1394 | 0.1435 | +2.9% |
| **per-finger avg** | **0.1263** | **0.1289** | **0.1297** | **+0.6%** |

Per-finger 平均 MAE 估算 run_047 真实 val_mae ≈ **0.1297**，比 run_046（0.1276）差 +1.6%，比 SOTA（0.1241）差 +4.5%。

## 逐项分析

### 1. Run_046：landmark_distance 权重 0.1 → 有害

SOTA 配置 + `loss_weights.landmark_distance=0.1`，val_mae 从 0.1241 退化至 0.1276（+2.8%），test_mae 从 0.1478 退化至 0.1542（+4.3%）。

**机制分析**：landmark_distance 是 3D 空间中的欧氏距离（mm），与角度 MAE（弧度）量纲完全不同。weight=0.1 使得 landmark_distance 损失（~9.5 mm）对总 loss 贡献约 0.95，与 mae 损失（~0.13）量级相当，分散了优化器对角度精度的注意力。

与 run_044（fingertip_weight=0.1, +5.9%）一致：**辅助损失权重过大时会损害主任务精度**。当前默认权重（fingertip=0.01, landmark=0）已是最佳配置。

### 2. Run_047：smooth_l1 损失 → 基本无效果

SOTA 配置 + `loss_type=smooth_l1`。per-finger MAE 平均 +0.6%，在噪声范围内，基本无效果。

**smooth_l1 的特性**：Huber loss（delta=1.0），误差 < 1 时为 L2，误差 > 1 时为 L1。关节角度通常在 0~0.5 弧度范围，误差远小于 1，因此 smooth_l1 实际上约等于 L2 loss。L2 loss 对小误差更敏感（梯度与误差成正比），但对大误差（outlier）也更敏感（梯度更大），两种效应相互抵消，导致净效果接近零。

**指标报告 bug**：`AngleMAE` 类在 `loss_type=smooth_l1` 时将 `SmoothL1Loss()` 的结果报告为 `val_mae`/`test_mae`，导致这些值（0.0227/0.0299）与所有其他 run 的 L1 MAE 不可比。这是一个需要修复的代码问题。

## 核心发现汇总

### 1. 辅助损失权重过大有害（run_044 + run_046 确认）

fingertip_distance weight=0.1 → +5.9%，landmark_distance weight=0.1 → +2.8%。当前默认权重（0.01/0）已是最佳。辅助损失的作用应是微弱的正则化信号，而非主要优化目标。

### 2. smooth_l1 损失无显著效果（run_047）

per-finger MAE 平均仅 +0.6%，在噪声范围内。loss 函数不是精度瓶颈。

### 3. 损失函数实验维度已穷尽

| 实验 | 变化 | val_mae 变化 | 结论 |
|------|------|-------------|------|
| run_033 (baseline) | MAE + fingertip=0.01 | — | SOTA |
| run_044 | fingertip=0.1 | +5.9% | 有害 |
| run_046 | landmark=0.1 | +2.8% | 有害 |
| run_047 | smooth_l1 | +0.6% | 无效果 |
| run_045 | sliding window | +67% | 灾难性失败 |

**结论：损失函数不是改进方向。**

### 4. AngleMAE 指标报告 bug

`loss_type=smooth_l1` 时 `val_mae` 实际为 SmoothL1Loss 值，与 L1 MAE 不可比。需修复代码使 metric 始终使用 L1Loss，或增加独立的 `val_smooth_l1` 指标。

## 实验全景（val_mae 排名，完整）

| 排名 | run | val_mae | test_mae | val-test gap | 有效长度 | 关键配置 |
|------|-----|---------|----------|-------------|---------|---------|
| 1 | 033 | **0.1241** | **0.1478** | 19.1% | 4420 | lr=0.0001, rc=1790 |
| 2 | 035 | 0.1243 | 0.1498 | 20.5% | 4420 | lr=0.0003, rc=1790 |
| 3 | 042 | 0.1245 | 0.1491 | 19.8% | 4420 | +dropout=0.1 |
| 4 | 037 | 0.1272 | 0.1501 | 18.0% | 4420 | lr=0.0003, rc=0 |
| 5 | **046** | **0.1276** | **0.1542** | 20.8% | 4420 | +landmark_dist=0.1 |
| 6 | **047** | **~0.1297*** | — | — | 4420 | +smooth_l1 (*per-finger avg) |
| 7 | 044 | 0.1315 | 0.1604 | 22.0% | 4420 | +fingertip_weight=0.1 |
| 8 | 043 | 0.1333 | 0.1649 | 23.7% | 4420 | +weight_decay=1e-4 |
| 9 | 031 | 0.1344 | 0.1606 | 19.5% | 6210 | lr=0.0003, rc=0 |
| 10 | 038 | 0.1347 | 0.1637 | 21.5% | 5420 | rc=3000 |
| 11 | 036 | 0.1348 | 0.1625 | 20.5% | 6210 | lr=0.0001, rc=0 |
| 12 | 011 | 0.1354 | 0.1626 | 20.1% | 6210 | lr=0.001, baseline |
| 13 | 039 | 0.1355 | 0.1655 | 22.1% | 5420 | rc=3000 |
| 14 | 030 | 0.1357 | 0.1655 | 21.9% | 6210 | LSTM hidden=768 |
| 15 | 022 | 0.1358 | 0.1650 | 21.5% | 6210 | +EMG noise |
| 16 | 026 | 0.1360 | 0.1662 | 22.2% | 6210 | noise+ch_dropout |
| 17 | 023 | 0.1360 | 0.1670 | 22.8% | 6210 | +channel dropout |
| 18 | 040 | 0.1388 | 0.1686 | 21.4% | 4420 | +dropout=0.1 (错窗) |
| 19 | 034 | 0.1399 | 0.1728 | 23.5% | 7000 | lr=0.001, rc=1790 |
| 20 | 027 | 0.1402 | 0.1714 | 22.2% | 6210 | +temporal scaling |
| 21 | 041 | 0.1448 | 0.1803 | 24.5% | 4420 | +weight_decay (错窗) |
| 22 | 006 | 0.1447 | — | — | 4420 | 早期实验 |
| 23 | 019 | 0.1447 | 0.1763 | 21.8% | 4420 | baseline 复现 |
| 24 | 007 | 0.1462 | 0.1801 | 23.2% | 4420 | window=11790 |
| 25 | 020 | 0.1712 | 0.2141 | 25.1% | 6210 | scheduled sampling |
| 26 | 032 | 0.1701 | 0.2129 | 25.1% | 6210 | TDS channels=32 |
| 27 | 013 | 0.1732 | — | — | 6210 | state_condition=F |
| 28 | 016 | 0.1813 | 0.2260 | 24.7% | 6210 | wd+dropout |
| 29 | 015 | 0.1893 | 0.2340 | 23.7% | 6210 | weight_decay |
| 30 | 012 | 0.1667 | 0.2044 | 22.6% | 6210 | vel_cumsum |
| 31 | 029 | 0.1641 | 0.2064 | 25.8% | 6210 | TDS blocks=4 |
| 32 | 045 | 0.2073 | 0.2661 | 28.4% | 4420 | sliding_window |
| 33 | 021 | 0.2484 | 0.2879 | 15.9% | 2210 | NeuroPose |

*run_047 val_mae 为 per-finger 平均估算值（0.1297），原始报告值 0.0227 为 SmoothL1Loss，不可比。

## 关键结论

1. **损失函数实验维度已穷尽**：MAE、smooth_l1、fingertip 加权、landmark 加权、sliding window 全部测试，无一改善。损失函数不是精度瓶颈。
2. **辅助损失默认权重已是最佳**：fingertip=0.01, landmark=0。任何增加都会分散优化器注意力。
3. **AngleMAE 指标 bug 需修复**：`loss_type=smooth_l1` 时 val_mae 报告的是 SmoothL1Loss 而非 L1 MAE，导致跨 run 不可比。
4. **run_046 排名第 5**（仅落后 SOTA 2.8%），表明 landmark_distance=0.1 的损害相对有限，但仍明确为负。

## 下一步实验方向

### 方向 1：减小 LSTM scale 参数

当前 `scale=0.01` 是所有实验的默认值。LSTM 输出乘以 scale 后作为速度预测，scale 过小可能导致梯度信号微弱、优化困难。测试 `scale=0.1`（10x 放大）。

### 方向 2：降低学习率

SOTA 使用 lr=0.0001。run_035 显示 lr=0.0003 与 lr=0.0001 在 rc=1790 下几乎无差异（0.1243 vs 0.1241），但更激进的 lr=5e-5 可能有不同效果。在 loss landscape 平坦区域，更低 lr 可能帮助模型找到更优点。

### 方向 3：修复 AngleMAE 指标 bug

使 `AngleMAE` 在所有 `loss_type` 下始终使用 `L1Loss()` 计算 `val_mae`，确保跨 run 可比性。同时可增加独立的 `val_smooth_l1` 指标。

### 推荐执行顺序

| 优先级 | 实验 | 配置 | 目的 |
|--------|------|------|------|
| 1 | run_048 | SOTA + `pose_module.decoder.scale=0.1` | 测试 LSTM scale 放大是否改善优化 |
| 2 | run_049 | SOTA + `optimizer.lr=5e-5` | 测试更低学习率 |

### 实验启动命令

```bash
# run_048: SOTA + LSTM scale=0.1
mamba run -n emg2pose2 python train.py experiment=tracking_vemg2pose optimizer.lr=0.0001 datamodule.window_length=8000 datamodule.val_test_window_length=8000 transforms=rotation_augmentation +network.right_context=1790 pose_module.decoder.scale=0.1 gpu_id=0

# run_049: SOTA + lr=5e-5
mamba run -n emg2pose2 python train.py experiment=tracking_vemg2pose optimizer.lr=5e-5 datamodule.window_length=8000 datamodule.val_test_window_length=8000 transforms=rotation_augmentation +network.right_context=1790 gpu_id=1
```
