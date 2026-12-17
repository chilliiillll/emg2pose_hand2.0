# 预训练模型 vs 自研实验对比

> 对比时间：2026-04-25

test 集含 57.4% `stage` 类型样本（6 种 held-out 手势），test_mae 反映模型在未见手势上的泛化能力。详见 [direction_01_val_test_diagnosis.md](../direction_01_val_test_diagnosis.md)。

---

## 综合排名（按 test_mae 升序）

| # | 模型 | 来源 | test_mae | val_mae | val→test gap | 关键配置 |
|:-:|:----:|:----:|:-------:|:------:|:----------:|:--------|
| 1 | run_011 | 自研 | **0.1626** | **0.1354** | +20.1% | State+LSTM, window=8000, wd=0 |
| 2 | run_022 | 自研 | 0.1650 | 0.1358 | +21.5% | +EMGNoise(std=0.1) |
| 3 | run_023 | 自研 | 0.1670 | 0.1360 | +22.8% | +ChannelDropout(prob=0.1) |
| 4 | run_019 | 自研 | 0.1763 | 0.1447 | +21.8% | State+LSTM, window=11790 |
| 5 | run_007 | 自研 | 0.1801 | 0.1462 | +23.2% | State+LSTM, window=11790 |
| 6 | **tracking_vemg2pose** | **预训练** | **0.1748** | 0.1445 | +20.9% | VEMG2Pose, TdsNetwork |
| 7 | run_012 | 自研 | 0.2044 | 0.1667 | +22.6% | PoseModule(无LSTM) |
| 8 | run_020 | 自研 | 0.2141 | 0.1712 | +25.1% | 过拟合, best@epoch=0 |
| 9 | run_016 | 自研 | 0.2260 | 0.1813 | +24.7% | dropout有害 |
| 10 | run_015 | 自研 | 0.2340 | 0.1893 | +23.6% | vel≈0 |
| 11 | **tracking_emg2pose** | **预训练** | 0.2440 | 0.2085 | +17.0% | StatePoseModule, TdsNetwork |
| 12 | **regression_vemg2pose** | **预训练** | 0.2480 | 0.2234 | +11.0% | VEMG2Pose, 直接回归 |
| 13 | **regression_emg2pose** | **预训练** | 0.2490 | 0.2286 | +8.9% | StatePoseModule, MLP |
| 14 | run_021 | 自研 | 0.2879 | 0.2484 | +15.9% | NeuroPose, 最差 |
| 15 | **regression_neuropose** | **预训练** | 0.2775 | 0.2415 | +14.9% | NeuroPose, 直接回归 |

---

## 核心对比

### tracking_vemg2pose（预训练最优） vs run_011（自研最优）

| 指标 | run_011 | tracking_vemg2pose | 差距 |
|:----:|:------:|:----------------:|:----:|
| val_mae | **0.1354** | 0.1445 | run_011 好 6.3% |
| test_mae | **0.1626** | 0.1748 | run_011 好 7.0% |
| val_loss | **0.3057** | 0.3270 | run_011 好 6.5% |
| val_fingertip (mm) | **17.04** | 18.25 | run_011 好 6.6% |
| test_fingertip (mm) | **20.91** | 22.49 | run_011 好 7.0% |
| val→test gap | +20.1% | +20.9% | 相近 |
| val_vel | 0.4392 | 0.4223 | 相近 |
| val_jerk | 0.0083 | 0.0042 | tracking 更平滑 |

### 结论

**自研 run_011 在 val 和 test 上均优于预训练最优模型 tracking_vemg2pose**，差距约 6-7%。

---

## 架构维度对比

### 1. 自回归 vs 直接回归

| 类型 | 最优模型 | test_mae | 说明 |
|:----:|:--------:|:-------:|:-----|
| 自回归 (tracking) | run_011 | **0.1626** | StatePoseModule + LSTM, 逐帧预测 |
| 直接回归 | regression_vemg2pose | 0.2480 | 无自回归，直接输出姿态 |

自回归架构在未见手势泛化上显著优于直接回归（-34.4%）。

### 2. VEMG vs EMG 输入

| 输入类型 | tracking 模型 | test_mae | regression 模型 | test_mae |
|:--------:|:------------:|:-------:|:--------------:|:-------:|
| VEMG | tracking_vemg2pose | **0.1748** | regression_vemg2pose | 0.2480 |
| EMG | tracking_emg2pose | 0.2440 | regression_emg2pose | 0.2490 |

VEMG 在 tracking 架构下有明显优势（-28.4%），但在 regression 下差异不大。

### 3. TdsNetwork vs NeuroPose

| 网络 | 模型 | test_mae | val_jerk |
|:----:|:----:|:-------:|:-------:|
| TdsNetwork | run_011 | **0.1626** | 0.0083 |
| NeuroPose | regression_neuropose | 0.2775 | 0.9691 |

NeuroPose 的 jerk 异常高（117x），预测极不稳定。

---

## 自研实验的改进空间

### 已验证的优势

1. **自研 run_011 超越所有预训练模型**：在 val 和 test 上都是最优
2. **StatePoseModule + LSTM 是关键**：自回归解码比直接回归好 34%
3. **窗口 8000 优于 11790**：更短的窗口在当前数据规模下更有效

### 仍需改进的方向

1. **val→test gap 仍为 20%**：run_011 和 tracking_vemg2pose 的 gap 接近，说明这是结构性问题
2. **Held-out 手势泛化**：test `stage` 类型 mae ≈ 0.197，远高于 `user` 类型的 0.134
3. **数据增强效果有限**：EMGNoise/ChannelDropout 对 test 泛化改善微弱

### 下一步建议

1. **语义级别增强**：时间缩放、手势混合等，可能改善 held-out 手势泛化
2. **更大 patience**：run_011 用 patience=20，run_006 用 patience=50 取得相同 val_mae
3. **窗口长度调优**：8000 是当前最优，但可能不是全局最优

---

## 数据来源

- **自研实验**：`train_result/run_*/val_results.json` 和 `test_results.json`
- **预训练模型**：`pretrained_eval/results.json`（由 `scripts/eval_pretrained.py` 评估）
- **评估脚本**：`scripts/eval_pretrained.py`（加载数据集一次，评估所有预训练模型）
