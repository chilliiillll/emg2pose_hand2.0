# 预训练模型评估结果

> 评估时间：2026-04-25 | 来源：emg2pose_model_checkpoints/

test 集含 57.4% `stage` 类型样本（6 种 held-out 手势），test_mae 反映模型在未见手势上的泛化能力。详见 [direction_01_val_test_diagnosis.md](../direction_01_val_test_diagnosis.md)。

---

## 排名表（按 test_mae 升序）

| # | 模型 | test_mae | val_mae | val→test gap | val_loss | test_loss | val_fingertip (mm) | test_fingertip (mm) |
|:-:|:----:|:-------:|:------:|:----------:|:-------:|:--------:|:-----------------:|:------------------:|
| 1 | tracking_vemg2pose | **0.1748** | 0.1445 | +20.9% | 0.3270 | 0.3996 | 18.25 | 22.49 |
| 2 | tracking_emg2pose | 0.2440 | 0.2085 | +17.0% | 0.4679 | 0.5612 | 25.93 | 31.72 |
| 3 | regression_vemg2pose | 0.2480 | 0.2234 | +11.0% | 0.4988 | 0.5655 | 27.54 | 31.75 |
| 4 | regression_emg2pose | 0.2490 | 0.2286 | +8.9% | 0.5102 | 0.5702 | 28.17 | 32.12 |
| 5 | regression_neuropose | 0.2775 | 0.2415 | +14.9% | 0.5513 | 0.6490 | 30.98 | 37.15 |

---

## 详细指标

### 汇总指标

| 模型 | val_mae | val_vel | val_jerk | test_mae | test_vel | test_jerk |
|:----:|:------:|:------:|:-------:|:-------:|:-------:|:--------:|
| tracking_vemg2pose | 0.1445 | 0.4223 | 0.004183 | 0.1748 | 0.5550 | 0.005428 |
| tracking_emg2pose | 0.2085 | 0.5631 | 0.009593 | 0.2440 | 0.6650 | 0.011139 |
| regression_vemg2pose | 0.2234 | 0.5766 | 0.008817 | 0.2480 | 0.7243 | 0.010846 |
| regression_emg2pose | 0.2286 | 1.1685 | 0.026331 | 0.2490 | 1.4064 | 0.031642 |
| regression_neuropose | 0.2415 | 0.3773 | 0.969081 | 0.2775 | 0.4543 | 1.164838 |

### 分手指 MAE (rad)

| 模型 | val_thumb | val_index | val_middle | val_ring | val_pinky | test_thumb | test_index | test_middle | test_ring | test_pinky |
|:----:|:-------:|:-------:|:--------:|:------:|:-------:|:--------:|:--------:|:---------:|:-------:|:--------:|
| tracking_vemg2pose | 0.1338 | 0.1409 | 0.1400 | 0.1414 | 0.1666 | 0.1531 | 0.1716 | 0.1728 | 0.1734 | 0.2030 |
| tracking_emg2pose | 0.2047 | 0.2013 | 0.2025 | 0.1993 | 0.2347 | 0.2266 | 0.2299 | 0.2408 | 0.2391 | 0.2834 |
| regression_vemg2pose | 0.2145 | 0.2148 | 0.2201 | 0.2165 | 0.2511 | 0.2248 | 0.2316 | 0.2479 | 0.2462 | 0.2893 |
| regression_emg2pose | 0.2145 | 0.2195 | 0.2275 | 0.2251 | 0.2563 | 0.2282 | 0.2322 | 0.2481 | 0.2498 | 0.2868 |
| regression_neuropose | 0.2288 | 0.2372 | 0.2353 | 0.2332 | 0.2729 | 0.2514 | 0.2688 | 0.2705 | 0.2722 | 0.3244 |

### 指尖距离 (mm)

| 模型 | val_fingertip | val_landmark | test_fingertip | test_landmark | val→test fingertip gap |
|:----:|:-----------:|:----------:|:------------:|:----------:|:--------------------:|
| tracking_vemg2pose | 18.25 | 11.14 | 22.49 | 13.53 | +23.2% |
| tracking_emg2pose | 25.93 | 15.69 | 31.72 | 18.83 | +22.3% |
| regression_vemg2pose | 27.54 | 16.68 | 31.75 | 18.90 | +15.3% |
| regression_emg2pose | 28.17 | 17.02 | 32.12 | 19.15 | +14.0% |
| regression_neuropose | 30.98 | 18.66 | 37.15 | 22.01 | +19.9% |

---

## 关键发现

### 1. tracking_vemg2pose 远优于其他预训练模型

tracking_vemg2pose 的 val_mae=0.1445 和 test_mae=0.1748 显著优于其他 4 个模型。这与自研实验中 StatePoseModule+LSTM 的优势一致——VEMG（velocity EMG）+ 自回归解码是更有效的架构。

### 2. tracking 类优于 regression 类

- tracking_vemg2pose (0.1748) vs regression_vemg2pose (0.2480): 同为 VEMG，tracking 比 regression 好 29.5%
- tracking_emg2pose (0.2440) vs regression_emg2pose (0.2490): 同为 EMG，tracking 略好

自回归解码（tracking）比直接回归（regression）在未见手势泛化上更有优势。

### 3. VEMG 优于 EMG

- tracking_vemg2pose (0.1748) vs tracking_emg2pose (0.2440): VEMG 比 EMG 好 28.4%
- regression_vemg2pose (0.2480) vs regression_emg2pose (0.2490): 基本持平

VEMG（velocity EMG）输入在 tracking 架构下有明显优势。

### 4. val→test gap 差异

- regression 模型的 gap 更小（8.9~11.0%），但这是因为其 val/test 都较差
- tracking_vemg2pose 的 gap 为 20.9%，与自研实验的 run_011 (20.1%) 接近

### 5. regression_neuropose 的 jerk 异常高

val_jerk=0.969，test_jerk=1.165，远高于其他模型。说明 NeuroPose 架构的预测极不稳定，与自研 run_021 的结论一致。

---

## 模型配置

| 模型 | 网络 | PoseModule | 预测方式 | 参数量 |
|:----:|:---:|:---:|:---:|:---:|
| tracking_vemg2pose | TdsNetwork | VEMG2PoseWithInitialState | 自回归 (velocity) | ~5.97M |
| tracking_emg2pose | TdsNetwork | StatePoseModule + LSTM | 自回归 (velocity) | ~2.95M |
| regression_vemg2pose | TdsNetwork | VEMG2PoseWithInitialState | 直接回归 | ~5.97M |
| regression_emg2pose | TdsNetwork | StatePoseModule + MLP | 直接回归 | ~2.95M |
| regression_neuropose | NeuroPose | PoseModule | 直接回归 | ~11.6M |
