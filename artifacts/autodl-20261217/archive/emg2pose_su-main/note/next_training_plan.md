# 下一次训练改进方案

## 当前问题诊断

| 实验 | 问题 | 根因 |
|---|---|---|
| run_007 (window=11790) | val_mae=0.147, 误差累积 | LSTM 自回归 250 步，误差逐步放大 |
| run_010 (window=2000) | val 完全冻结，训练失败 | left_context=1790 吞掉 90% 窗口，训练信号过弱 |

两个问题共同指向一个结构性矛盾：**TdsNetwork 的 left_context=1790 过大**，导致短窗口无法训练，长窗口又引入过长的自回归序列。

---

## 方案一（推荐）：非自回归基线 — 直接回归位置

### 思路

用 `PoseModule`（非自回归）替代 `StatePoseModule`（自回归 LSTM）。网络直接输出每个时间步的位置预测，彻底消除误差累积。

### 关键差异

```
StatePoseModule (run_007/010):
  for t in range(T):
      pred[t] = LSTM(feature[t], pred[t-1]) + pred[t-1]   # 误差传播

PoseModule (方案一):
  pred = network(emg)  # 一次性输出所有时间步，每步独立
```

### 配置

现有实验 `regression_neuropose` 已经实现了这个思路，且 **NeuroPose 的 left_context=0**（不像 TdsNetwork 的 1790），意味着整个窗口都是有效预测范围：

```bash
python -m emg2pose.train experiment=regression_neuropose \
  data_location="${HOME}/emg2pose_data"
```

其配置：
- PoseModule, predict_vel=false, 无自回归
- NeuroPose 网络（2D CNN encoder-decoder），left_context=0
- 窗口：train 4000, val/test 10000
- 无初始姿态输入

### 优势

- 每个时间步独立预测，零误差累积
- left_context=0，窗口利用率 100%
- 架构简单，训练稳定

### 劣势

- 不利用初始姿态信息
- 每帧独立预测可能缺乏时间连贯性（输出可能不平滑）

---

## 方案二：轻量自回归 — StatePoseModule + MLP decoder

### 思路

使用已有的 `tracking_emg2pose` 实验配置。用 MLP 替代 LSTM 作为 decoder，降低自回归的复杂度。

### 配置

```bash
python -m emg2pose.train experiment=tracking_emg2pose \
  data_location="${HOME}/emg2pose_data"
```

其配置：
- StatePoseModule + MLP decoder (512→512→20)
- predict_vel=false（直接预测位置，不做速度积分）
- state_condition=true（MLP 输入拼接上一步预测）
- provide_initial_pos=true
- 窗口：train 5790, val/test 11790

### 与 run_007 的区别

| | run_007 | 方案二 |
|---|---|---|
| Decoder | LSTM (hidden=512, 2 layers) | MLP (512→512) |
| predict_vel | true（速度积分） | false（直接位置） |
| 自回归隐藏状态 | LSTM hidden 跨步累积 | 无隐藏状态 |
| 窗口 | train/val=11790 | train=5790, val=11790 |

### 优势

- MLP 无隐藏状态，不会像 LSTM 那样把误差编码进 state
- predict_vel=false 避免了速度积分的累积误差
- 仍保留 state_condition（以上一步预测为条件）

### 劣势

- 仍是自回归（pred[t-1] → pred[t]），误差仍会传播
- MLP 缺乏 LSTM 的时序建模能力，可能欠拟合

---

## 方案三：缩小编码器感受野 — 紧凑 TdsNetwork

### 思路

设计一个新的 TdsNetwork 变体，大幅降低 left_context，使短窗口也能有效训练。

### 当前 left_context=1790 的构成

```
Conv1dBlock(k=11, s=5)         → +10,   stride=5
Conv1dBlock(k=5,  s=2)         → +20,   stride=10
TdsStage1 in_conv(k=17, s=4)   → +160,  stride=40
TdsStage1 TDS ×2 (k=9)         → +640
TdsStage2 in_conv(k=9,  s=2)   → +320,  stride=80
TdsStage2 TDS ×2 (k=5)         → +640
                                ────────
                                = 1790
```

### 建议修改：单 TdsStage + 更小核

移除第二个 TdsStage，减小核尺寸：

```yaml
network:
  _target_: emg2pose.networks.TdsNetwork
  conv_blocks:
    - _target_: emg2pose.networks.Conv1dBlock
      in_channels: 16
      out_channels: 256
      kernel_size: 7     # 11→7
      stride: 4          # 5→4
    - _target_: emg2pose.networks.Conv1dBlock
      in_channels: 256
      out_channels: 256
      kernel_size: 3     # 5→3
      stride: 2
  tds_stages:
    - _target_: emg2pose.networks.TdsStage
      in_channels: 256
      in_conv_kernel_width: 9   # 17→9
      in_conv_stride: 2         # 4→2
      num_blocks: 1             # 2→1
      channels: 16
      feature_width: 16
      kernel_width: 5           # 9→5
      out_channels: 64
```

预估 left_context：
```
Conv1dBlock(k=7, s=4)        → +6,    stride=4
Conv1dBlock(k=3, s=2)        → +8,    stride=8
TdsStage in_conv(k=9, s=2)   → +64,   stride=16
TdsStage TDS ×1 (k=5)        → +64
                              ────────
                              ≈ 142
```

left_context 从 1790 降至 ~142，窗口 2000 时有效预测范围从 210 提升到 ~1858。

### 优势

- 从根本上解决 left_context 过大的问题
- 短窗口也能有效训练
- 可与任何 PoseModule 组合

### 劣势

- 表达能力可能下降（更小的感受野 → 更少的时序上下文）
- 需要新建网络配置文件，改动较大

---

## 方案四：PoseModule + velocity cumsum ← 已实现

### 思路

用 PoseModule 的非自回归方式预测每帧速度，然后通过 cumsum 积分为位置。初始姿态作为积分起点。

```
vel[t] = network(emg)[t] * scale   # 每帧独立预测速度
pos[t] = initial_pos + cumsum(vel[0:t])  # 积分为位置
```

误差特性：如果每帧速度预测有独立噪声 ε，位置误差在第 t 步为 Σε_i，增长为 O(√t)。远优于 LSTM 自回归的 O(t) 复合增长。

### 已创建的配置文件

- `config/experiment/regression_vel_cumsum.yaml` — 实验配置
- `config/network/tds_out20.yaml` — 网络配置（同 TdsNetwork 但 out_channels=20）
- `emg2pose/pose_modules.py` PoseModule 新增 `scale` 参数（向后兼容，默认 1.0）

### 与 run_007 的可比性

| 维度 | run_007 | 方案四 |
|---|---|---|
| 窗口长度 | train=11790, val=11790 | train=11790, val=11790 |
| 数据集 | emg2pose_data | emg2pose_data |
| 损失函数 | mae×1 + fingertip×0.01 | mae×1 + fingertip×0.01 |
| 数据切分 | full_split | full_split |
| 增强方式 | rotation_augmentation | rotation_augmentation |
| 优化器 | Adam lr=0.001 | Adam lr=0.001 |
| left_context | 1790 | 1790 |
| 预测范围 | 10000 samples | 10000 samples |
| 验证指标 | 完全相同的 metrics | 完全相同的 metrics |

验证指标（val_mae, val_fingertip_distance, val_landmark_distance 等）可直接对比。

### 模型差异

| 维度 | run_007 | 方案四 |
|---|---|---|
| 参数量 | 5,970,068 | 2,622,548 |
| 预测方式 | LSTM 自回归 250 步 | 非自回归 + cumsum |
| 速度缩放 | LSTM decoder scale=0.01 | network output × 0.01 |
| 误差增长 | O(t) 复合累积 | O(√t) 随机游走 |

### 训练命令

```bash
mamba activate emg2pose2
python -m emg2pose.train experiment=regression_vel_cumsum \
  data_location="${HOME}/emg2pose_data"
```

### 劣势

- cumsum 仍有累积误差（虽然比 LSTM 轻得多）
- PoseModule + predict_vel 目前代码已支持，无需改代码

---

## 推荐执行顺序

| 优先级 | 方案 | 状态 | 命令 |
|---|---|---|---|
| 1 | Velocity cumsum | **已配置，可直接运行** | `python -m emg2pose.train experiment=regression_vel_cumsum data_location="${HOME}/emg2pose_data"` |
| 2 | 非自回归基线 | 现有配置 | `python -m emg2pose.train experiment=regression_neuropose data_location="${HOME}/emg2pose_data"` |
| 3 | MLP 自回归 | 现有配置 | `python -m emg2pose.train experiment=tracking_emg2pose data_location="${HOME}/emg2pose_data"` |
| 4 | 紧凑编码器 | 需新建网络配置 | — |
