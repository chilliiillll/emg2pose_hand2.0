# 实验结果总览（按 test_mae 排序）

> 统计时间：2026-04-25 | train_result/ 下所有有评估结果的实验

test 集含 57.4% `stage` 类型样本（6 种 held-out 手势），test_mae 反映模型在未见手势上的泛化能力。val_mae 是主要优化目标（新用户做已见手势）。详见 [direction_01_val_test_diagnosis.md](../direction_01_val_test_diagnosis.md)。

---

## 排名表（按 test_mae 升序）

| # | Run | test_mae | val_mae | val→test gap | val_loss | val_fingertip (mm) | test_fingertip (mm) | 关键配置 |
|:-:|:---:|:-------:|:------:|:----------:|:-------:|:-----------------:|:------------------:|:--------|
| 1 | run_011 | **0.1626** | 0.1354 | +20.1% | 0.3057 | 17.04 | 20.91 | State+LSTM, window=8000, wd=0, patience=20 |
| 2 | run_022 | 0.1650 | 0.1358 | +21.5% | 0.3073 | 17.15 | 21.38 | +EMGNoise(std=0.1) |
| 3 | run_023 | 0.1670 | 0.1360 | +22.8% | 0.3088 | 17.28 | 21.80 | +ChannelDropout(prob=0.1) |
| 4 | run_019 | 0.1763 | 0.1447 | +21.8% | 0.3281 | 18.34 | 22.86 | State+LSTM, window=11790, patience=10 |
| 5 | run_007 | 0.1801 | 0.1462 | +23.2% | 0.3305 | 18.43 | 23.27 | State+LSTM, window=11790, patience=20 |
| 6 | run_012 | 0.2044 | 0.1667 | +22.6% | 0.3837 | 21.70 | 26.97 | **PoseModule**(无LSTM), window=11790 |
| 7 | run_020 | 0.2141 | 0.1712 | +25.1% | 0.4118 | 24.06 | 30.56 | State+LSTM, window=8000, patience=10, 过拟合 |
| 8 | run_016 | 0.2260 | 0.1813 | +24.7% | 0.4365 | 25.53 | 32.26 | State+LSTM, window=11790, wd=0.0001, dropout有害 |
| 9 | run_015 | 0.2340 | 0.1893 | +23.6% | 0.4558 | 26.66 | 33.14 | PoseModule, window=11790, vel≈0 |
| 10 | run_021 | 0.2879 | 0.2484 | +15.9% | 0.5796 | 33.11 | 39.65 | **NeuroPose**, window=4k/10k, 最差 |

> run_006 (val_mae=0.1447) 和 run_013 (val_mae=0.1732) 的 test_results.json 为 null，未纳入排名。

---

## 详细指标

### 汇总指标

| Run | val_mae | val_vel | val_acc | val_jerk | test_mae | test_vel | test_acc | test_jerk |
|:---:|:------:|:------:|:------:|:-------:|:-------:|:-------:|:-------:|:--------:|
| run_011 | 0.1354 | 0.4392 | 0.005511 | 0.008285 | 0.1626 | 0.5545 | 0.007020 | 0.010547 |
| run_022 | 0.1358 | 0.4290 | 0.005259 | 0.007905 | 0.1650 | 0.5454 | 0.006736 | 0.010121 |
| run_023 | 0.1360 | 0.4364 | 0.005068 | 0.007618 | 0.1670 | 0.5535 | 0.006554 | 0.009846 |
| run_019 | 0.1447 | 0.4079 | 0.004764 | 0.004896 | 0.1763 | 0.5250 | 0.006159 | 0.006322 |
| run_007 | 0.1462 | 0.3961 | 0.004443 | 0.004573 | 0.1801 | 0.5141 | 0.005785 | 0.005946 |
| run_012 | 0.1667 | 0.4310 | 0.004760 | 0.004898 | 0.2044 | 0.5371 | 0.005915 | 0.006080 |
| run_020 | 0.1712 | 0.0262 | 0.000102 | 0.000165 | 0.2141 | 0.0347 | 0.000122 | 0.000194 |
| run_016 | 0.1813 | 0.0161 | 0.000047 | 0.000083 | 0.2260 | 0.0217 | 0.000051 | 0.000088 |
| run_015 | 0.1893 | 0.0005 | 0.000038 | 0.000074 | 0.2340 | 0.0005 | 0.000040 | 0.000079 |
| run_021 | 0.2484 | 0.3364 | 0.509630 | 0.908715 | 0.2879 | 0.3904 | 0.590418 | 1.052288 |

### 指尖距离 (mm)

| Run | val_fingertip | val_landmark | test_fingertip | test_landmark | val→test fingertip gap |
|:---:|:-----------:|:----------:|:------------:|:----------:|:--------------------:|
| run_011 | 17.04 | 10.41 | 20.91 | 12.62 | +22.7% |
| run_022 | 17.15 | 10.47 | 21.38 | 12.86 | +24.7% |
| run_023 | 17.28 | 10.54 | 21.80 | 13.10 | +26.1% |
| run_019 | 18.34 | 11.18 | 22.86 | 13.73 | +24.6% |
| run_007 | 18.43 | 11.25 | 23.27 | 13.98 | +26.3% |
| run_012 | 21.70 | 13.15 | 26.97 | 16.12 | +24.3% |
| run_020 | 24.06 | 14.51 | 30.56 | 18.18 | +27.0% |
| run_016 | 25.53 | 15.40 | 32.26 | 19.20 | +26.4% |
| run_015 | 26.66 | 16.13 | 33.14 | 19.79 | +24.3% |
| run_021 | 33.11 | 19.84 | 39.65 | 23.38 | +19.8% |

---

## 关键发现

### 1. test_mae 排名与 val_mae 排名基本一致

val_mae 最优的 run_011 (0.1354) 同时也是 test_mae 最优 (0.1626)。说明在 val 上优化的模型在未见手势上的泛化也更好。val→test gap 稳定在 20~26%。

### 2. val→test gap 的结构性原因

gap 主要来自 test 集的 `stage` 类型样本（6 种 held-out 手势，mae ≈ 0.197），而 val 集不含此类样本。run_021 的 gap 最小 (15.9%)，但这是因为其 val/test 都很差，绝对差距反而小。

### 3. 数据增强对 test 泛化改善微弱

- run_022 (+EMGNoise): test_mae=0.1650，比 run_011 的 0.1626 差 1.5%
- run_023 (+ChannelDropout): test_mae=0.1670，比 run_011 差 2.7%

信号级别的增强对 held-out 手势的泛化帮助有限，需要语义级别的增强（如时间缩放）。

### 4. 异常 run 的 test 表现

- **run_015/016/020**: val_vel ≈ 0，模型预测接近静态，test 也同样退化
- **run_021 (NeuroPose)**: val_acc/jerk 异常高（0.51/0.91），预测极不稳定，test 更差

---

## 配置速查

| Run | 网络 | PoseModule | Decoder | window (train/val) | wd | patience | 增强 | best epoch |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| run_006 | TdsNetwork | StatePoseModule | SequentialLSTM | 11790/11790 | 0 | 50 | Rotation | 55 |
| run_007 | TdsNetwork | StatePoseModule | SequentialLSTM | 11790/11790 | 0 | 20 | Rotation | 43 |
| run_011 | TdsNetwork | StatePoseModule | SequentialLSTM | 8000/8000 | 0 | 20 | Rotation | 70 |
| run_012 | TdsNetwork | PoseModule | — | 11790/11790 | 0 | 20 | Rotation | 129 |
| run_013 | TdsNetwork | PoseModule | — | 8000/8000 | 0.0001 | 20 | Rotation | 15 |
| run_015 | TdsNetwork | PoseModule | — | 11790/11790 | 0.0001 | 10 | Rotation | 24 |
| run_016 | TdsNetwork | StatePoseModule | SequentialLSTM | 11790/11790 | 0.0001 | 10 | Rotation | 27 |
| run_019 | TdsNetwork | StatePoseModule | SequentialLSTM | 11790/11790 | 0 | 10 | Rotation | 76 |
| run_020 | TdsNetwork | StatePoseModule | SequentialLSTM | 8000/8000 | 0 | 10 | Rotation | 0 |
| run_021 | NeuroPose | PoseModule | — | 4000/10000 | 0 | 10 | Rotation | 3 |
| run_022 | TdsNetwork | StatePoseModule | SequentialLSTM | 8000/8000 | 0 | 10 | Rotation+EMGNoise | 38 |
| run_023 | TdsNetwork | StatePoseModule | SequentialLSTM | 8000/8000 | 0 | 10 | Rotation+ChannelDropout | 60 |
