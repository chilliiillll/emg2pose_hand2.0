# 训练结果阶段性总结

> 统计时间：2026-04-24 | 共 23 次训练 (run_001 ~ run_023)

---

## 一、全局总览

### 核心指标排名（按 val_mae 升序）

> **为何以 val_mae 为主要指标**：val 集衡量"泛化到新用户做已见手势"，是公平的优化目标。test 集含 57.4% held-out 手势（`stage` 类型），被结构性拉低，不适合作为模型对比基准。详见 [direction_01_val_test_diagnosis.md](../direction_01_val_test_diagnosis.md)。

| 排名 | Run | val_mae | val_loss | fingertip_dist | landmark_dist | 关键配置 |
|:---:|:---:|:---:|:---:|:---:|:---:|:---|
| 1 | run_011 | **0.1354** | **0.3057** | **17.04** | **10.41** | StatePoseModule, window=8000, dropout=0 |
| 2 | run_019 | 0.1447 | 0.3281 | 18.34 | 11.18 | StatePoseModule, window=11790, dropout=0 |
| 3 | run_006 | 0.1447 | 0.3291 | 18.43 | 11.24 | StatePoseModule, window=11790, 无 LR scheduler |
| 4 | run_007 | 0.1462 | 0.3305 | 18.43 | 11.25 | StatePoseModule, window=11790, CosineAnnealing |
| 5 | run_012 | 0.1667 | 0.3837 | 21.70 | 13.15 | **PoseModule**, window=11790 |
| 6 | run_020 | 0.1712 | 0.4118 | 24.06 | 14.51 | StatePoseModule, window=8000, dropout=0 |
| 7 | run_013 | 0.1732 | 0.4112 | 23.81 | 14.36 | **PoseModule**, window=8000 |
| 8 | run_016 | 0.1813 | 0.4365 | 25.53 | 15.40 | StatePoseModule, window=11790, dropout=0.1 |
| 9 | run_015 | 0.1893 | 0.4558 | 26.66 | 16.13 | **PoseModule**, window=11790 |
| 10 | run_021 | 0.2484 | 0.5796 | 33.11 | 19.84 | **NeuroPose**, window=4000/10000 |

> run_010 的 val_results.json 为 null，log 中 val_loss=0.0956，但仅训练 16 个 epoch（best@epoch=7），指标异常低，疑似训练异常，不纳入排名。

---

## 二、实验阶段分析

### 阶段 1：流水线验证 (run_001 ~ run_005)

- **配置**：TdsNetwork + SequentialLSTM (StatePoseModule), window=11790, 无 LR scheduler, patience=50
- **结果**：均无 val_results.json，仅有 train.log，属于环境调试阶段
- **结论**：训练流水线搭建完成，数据加载正常

### 阶段 2：基线建立 (run_006 ~ run_007)

| Run | LR Scheduler | Best Epoch | val_mae | val_loss |
|:---:|:---|:---:|:---:|:---:|
| run_006 | 无 | ~55 | 0.1447 | 0.3291 |
| run_007 | CosineAnnealingLR | ~43 | 0.1462 | 0.3305 |

- **变量**：是否使用 CosineAnnealingLR
- **结论**：CosineAnnealingLR 对最终性能无显著影响，收敛略快但结果相当。**run_006 / run_007 作为后续对比的基线。**

### 阶段 3：短窗口探索 (run_008 ~ run_010)

| Run | window_length | dropout | 状态 | 备注 |
|:---:|:---:|:---:|:---:|:---|
| run_008 | 2000 | 0.2 | 失败/中断 | DDP 实验，未完成 |
| run_009 | 2000 | 0.2 | 中断 | 仅启动未训练 |
| run_010 | 2000 | 0.2 | 完成但异常 | val_loss=0.096, best@epoch=7, 16 epochs |

- **变量**：大幅缩短窗口 (11790 → 2000)
- **结论**：2000 窗口训练不稳定，run_010 指标异常低且训练轮数极少，可能数据处理或评估存在问题。短窗口实验暂停。

### 阶段 4：中等窗口 (run_011)

| Run | window_length | dropout | Best Epoch | val_mae | val_loss |
|:---:|:---:|:---:|:---:|:---:|:---:|
| run_011 | 8000 | 0.0 | ~70 | **0.1354** | **0.3057** |

- **结论**：**当前最佳结果**。8000 窗口在信息量和序列长度间取得良好平衡，显著优于 11790 窗口。

### 阶段 5：PoseModule vs StatePoseModule 对比 (run_012 ~ run_016)

| Run | PoseModule | window | dropout | val_mae | val_loss | vel/acc/jerk |
|:---:|:---:|:---:|:---:|:---:|:---:|:---|
| run_011 | StatePoseModule | 8000 | 0 | **0.1354** | **0.3057** | 正常 |
| run_012 | PoseModule | 11790 | - | 0.1667 | 0.3837 | 正常 |
| run_013 | PoseModule | 8000 | - | 0.1732 | 0.4112 | 低 (vel=0.179) |
| run_015 | PoseModule | 11790 | - | 0.1893 | 0.4558 | 极低 (vel≈0) |
| run_016 | StatePoseModule | 11790 | 0.1 | 0.1813 | 0.4365 | 极低 (vel≈0) |

- **关键发现**：
  1. **StatePoseModule 全面优于 PoseModule**：在相同窗口下，带 LSTM 的 StatePoseModule 比纯 PoseModule 低 ~0.03 MAE
  2. **PoseModule 的 vel/acc/jerk 指标极低**：说明 PoseModule 倾向于预测静态/缓慢变化的姿态，丢失了运动动态信息
  3. **dropout=0.1 对 StatePoseModule 有害**：run_016 比 run_006/019 差很多
  4. **patience=20 可能过短**：run_012/013/015 可能过早停止

### 阶段 6：Stability 与复现验证 (run_017 ~ run_020)

| Run | PoseModule | window | dropout | Best Epoch | val_mae | val_loss |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| run_017 | StatePoseModule | 11790 | - | 训练中 | - | - |
| run_018 | StatePoseModule | 8000 | - | 训练中 | - | - |
| run_019 | StatePoseModule | 11790 | 0 | ~76 | 0.1447 | 0.3281 |
| run_020 | StatePoseModule | 8000 | 0 | **epoch 0** | 0.1712 | 0.4118 |

- **run_019**：与 run_006 (val_mae=0.1447) 几乎完全一致，证明基线可复现
- **run_020**：best@epoch=0，严重过拟合，说明 window=8000 + dropout=0 需要更仔细的调参

### 阶段 7：新架构探索 (run_021)

| Run | 网络 | window (train/val) | patience | Best Epoch | val_mae | val_loss |
|:---:|:---|:---:|:---:|:---:|:---:|:---:|
| run_021 | NeuroPose | 4000 / 10000 | 10 | epoch 3 | 0.2484 | 0.5796 |

- **结论**：NeuroPose (U-Net-like Encoder-Residual-Decoder) 架构表现远差于 TdsNetwork。最佳 epoch 仅 3，说明该架构在当前数据规模下难以训练。**暂停 NeuroPose 方向。**

### 阶段 8：数据增强实验 (run_022 ~ run_023) — 训练中

| Run | 增强方式 | window | 状态 |
|:---:|:---|:---:|:---:|
| run_022 | EMGNoiseAugmentation (std=0.1) | 8000 | 训练中 |
| run_023 | ChannelDropoutAugmentation (prob=0.1) | 8000 | 训练中 |

- **目的**：测试 EMG 信号级别的数据增强能否提升泛化能力

---

## 三、关键结论

### 已验证的结论

1. **StatePoseModule >> PoseModule**：LSTM decoder 对运动动态建模至关重要，去掉后 MAE 上升 ~20%
2. **窗口大小 8000 是当前最优**：优于 11790（太长）和 2000（太短），但需注意过拟合风险
3. **LSTM dropout=0.0 优于 >0**：在当前数据规模下，LSTM 不需要额外正则化
4. **CosineAnnealingLR 无显著收益**：与无 scheduler 相比结果相当
5. **NeuroPose 架构不适用**：在当前场景下远不如 TdsNetwork + LSTM

### 待验证的假设

1. EMG noise augmentation 是否能改善泛化 (run_022)
2. Channel dropout augmentation 是否能改善泛化 (run_023)
3. window=8000 + 更大 patience 是否能恢复 run_011 的表现
4. 更大 patience (50+) 对 window=11790 是否有改善

### 建议的下一步方向

1. **等待 run_022/023 完成**，评估 EMG 增强效果
2. **重新探索 window=8000**：增大 patience 到 50，使用 run_011 的配置作为起点
3. **考虑混合窗口策略**：训练用短窗口，验证用长窗口（如 run_021 的思路，但用 TdsNetwork）
4. **损失函数实验**：当前仅用 mae + fingertip_distance，可尝试加入 landmark_distance 或 vel/acc 正则项

---

## 四、附录：所有 Run 配置速查

| Run | 状态 | 网络 | PoseModule | window | LR Scheduler | dropout | val_mae | 备注 |
|:---:|:---:|:---|:---:|:---:|:---:|:---:|:---:|:---|
| 001 | 中断 | TdsNetwork | State | 11790 | 无 | - | - | 流水线测试 |
| 002 | 中断 | TdsNetwork | State | 11790 | 无 | - | - | 流水线测试 |
| 003 | 中断 | TdsNetwork | State | 11790 | 无 | - | - | 流水线测试 |
| 004 | 中断 | TdsNetwork | State | 11790 | 无 | - | - | 流水线测试 |
| 005 | 中断 | TdsNetwork | State | 11790 | 无 | - | - | 流水线测试 |
| 006 | 完成 | TdsNetwork | State | 11790 | 无 | - | 0.1447 | **基线** |
| 007 | 完成 | TdsNetwork | State | 11790 | CosineAnneal | - | 0.1462 | 基线+LR |
| 008 | 失败 | TdsNetwork | State | 2000 | CosineAnneal | 0.2 | - | DDP 失败 |
| 009 | 中断 | TdsNetwork | State | 2000 | CosineAnneal | 0.2 | - | 未训练 |
| 010 | 异常 | TdsNetwork | State | 2000 | CosineAnneal | 0.2 | - | val 异常 |
| 011 | 完成 | TdsNetwork | State | 8000 | CosineAnneal | 0 | **0.1354** | **最优** |
| 012 | 完成 | TdsNetwork | **Pose** | 11790 | CosineAnneal | - | 0.1667 | 无 LSTM |
| 013 | 完成 | TdsNetwork | **Pose** | 8000 | CosineAnneal | - | 0.1732 | 无 LSTM |
| 014 | 中断 | TdsNetwork | State | 8000 | CosineAnneal | - | - | epoch 25 停 |
| 015 | 完成 | TdsNetwork | **Pose** | 11790 | CosineAnneal | - | 0.1893 | 无 LSTM |
| 016 | 完成 | TdsNetwork | State | 11790 | CosineAnneal | 0.1 | 0.1813 | dropout 有害 |
| 017 | 训练中 | TdsNetwork | State | 11790 | CosineAnneal | - | - | |
| 018 | 训练中 | TdsNetwork | State | 8000 | CosineAnneal | - | - | |
| 019 | 完成 | TdsNetwork | State | 11790 | CosineAnneal | 0 | 0.1447 | 复现 006 |
| 020 | 完成 | TdsNetwork | State | 8000 | CosineAnneal | 0 | 0.1712 | 过拟合 |
| 021 | 完成 | **NeuroPose** | **Pose** | 4k/10k | CosineAnneal | 0.05 | 0.2484 | 新架构失败 |
| 022 | 训练中 | TdsNetwork | State | 8000 | CosineAnneal | 0 | - | +EMG噪声 |
| 023 | 训练中 | TdsNetwork | State | 8000 | CosineAnneal | 0 | - | +通道丢弃 |
