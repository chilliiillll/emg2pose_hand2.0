# VEMG2Pose 技术总结

> 基于代码库 `emg2pose` 中 `tracking_vemg2pose` 实验的数据流程、网络结构和损失函数。

---

## 1. 数据流程

### 1.1 原始数据

| 属性 | 值 |
|------|-----|
| 采样率 | 2000 Hz |
| EMG 通道数 | 16 电极 / 单手 |
| 关节角度 | 20 DOF（5 指 × 4 关节） |
| 文件格式 | HDF5，包含 `emg`、`joint_angles`、`time` 三个字段 |
| 附加信息 | `no_ik_failure` 布尔掩码，标记逆运动学求解是否成功 |

20 个关节的分布（`emg2pose/constants.py`）：

```
拇指 (0-3):  CMC_FE, CMC_AA, MCP_FE, IP_FE
食指 (4-7):  MCP_AA, MCP_FE, PIP_FE, DIP_FE
中指 (8-11): MCP_AA, MCP_FE, PIP_FE, DIP_FE
无名指(12-15): MCP_AA, MCP_FE, PIP_FE, DIP_FE
小指 (16-19): MCP_AA, MCP_FE, PIP_FE, DIP_FE
```

### 1.2 数据加载：Emg2PoseSessionData

`emg2pose/data.py` 中的 `Emg2PoseSessionData` 提供对单个 HDF5 文件的只读接口：
- **懒加载**：元数据常驻内存，EMG 数据按需从磁盘读取
- **切片**：`session[start_t:end_t]` 返回时间窗口内的 `emg` / `joint_angles` / `time`
- **IK 失效掩码**：`session.no_ik_failure` 标记所有关节角 ≈ 0 的帧为 False

### 1.3 滑窗数据集：WindowedEmgDataset

将连续时序切割为等长窗口供模型训练。

**关键参数（tracking_vemg2pose 配置）**：

| 参数 | 值 | 说明 |
|------|-----|------|
| `window_length` | 11,790 采样点 | 10,000 基础 + 1,790 网络左上下文 |
| `stride` | 11,790（无重叠） | |
| `padding` | (0, 0) | 无额外填充 |
| `jitter` | 训练 True / 评估 False | 随机偏移窗口起点，增加多样性 |
| `skip_ik_failures` | True | 仅从有效 IK 的时段切窗口 |

**单个 batch 的数据形状**：

```
emg:           (B, 16, 11790)    # B=batch_size=64
joint_angles:  (B, 20, 11790)
no_ik_failure: (B, 11790)
```

### 1.4 数据增强

- **RotationAugmentation**（仅训练）：沿通道维度随机旋转 EMG 信号，偏移量 ∈ {-1, 0, 1}
- **Jitter**（仅训练）：随机偏移窗口起始位置

### 1.5 数据划分

通过 `metadata.csv` 中的 `split` 列划分 train / val / test，支持三种泛化维度：
- 跨用户（`user`）
- 跨动作（`stage`）
- 跨用户+动作（`user_stage`）

---

## 2. 网络结构

整体架构分为三部分：**TDS 编码器** → **LSTM 解码器** → **输出对齐**。

```
输入 EMG (B, 16, 11790)
       │
       ▼
┌──────────────────────┐
│   TDS Network        │  时序特征提取
│   Conv1d × 2         │  16 → 256 通道，逐步下采样
│   TDS Stage × 2      │  深度可分离卷积 + FC
│   Linear 256 → 64    │
└──────────────────────┘
       │
       ▼  (B, 64, T_net)
   线性插值上采样到 rollout 频率 50 Hz
       │
       ▼  (B, 64, 250)
┌──────────────────────┐
│   LSTM Decoder       │  自回归解码
│   SequentialLSTM     │  2 层 LSTM(84→512) + Linear(512→40)
│   state_condition    │  拼接上一时刻姿态作为输入
│   pos/vel 混合策略    │
└──────────────────────┘
       │
       ▼  (B, 20, 250)
   线性插值上采样到 2000 Hz
       │
       ▼  (B, 20, 10000)  = 最终预测
```

### 2.1 TDS Network（时序特征提取）

**配置文件**：`config/network/tds.yaml`

#### 初始卷积块

| 层 | 输入通道 | 输出通道 | kernel | stride | 输出长度 |
|----|---------|---------|--------|--------|---------|
| Conv1dBlock 0 | 16 | 256 | 11 | 5 | 2356 |
| Conv1dBlock 1 | 256 | 256 | 5 | 2 | 1176 |

每个 Conv1dBlock：`Conv1d → LayerNorm → ReLU`

#### TDS Stage 0

- **入口卷积**：Conv1d(256, 256, kernel=17, stride=4) → 输出长度 290
- **TDS Block × 2**：每块包含
  - **深度可分离卷积**：reshape (B, 256, T) → (B, 16, 16, T)，Conv2d(16, 16, kernel=(1,9))，仅沿时间维度卷积，含残差连接 + LayerNorm
  - **全连接块**：Linear(256→256) → ReLU → Linear(256→256)，含残差连接 + LayerNorm

#### TDS Stage 1

- **入口卷积**：Conv1d(256, 256, kernel=9, stride=2) → 输出长度 141
- **TDS Block × 2**：与 Stage 0 结构相同，kernel_width=5

#### 线性投影

Linear(256 → 64)

#### 左上下文计算

网络左上下文 = 1,790 个采样点（0.895 秒），计算方式：

```
ConvBlock0: (11-1)×1 = 10       stride = 5
ConvBlock1: (5-1)×5 = 20        stride = 10
TDS0 Conv:  (17-1)×10 = 160     stride = 40
TDS0 Block: (9-1)×40 × 2 = 640
TDS1 Conv:  (9-1)×40 = 320      stride = 80
TDS1 Block: (5-1)×80 × 2 = 640
                          ─────────
Total left_context  = 1,790
```

### 2.2 LSTM 解码器

**配置文件**：`config/pose_module/decoder/lstm.yaml`

| 参数 | 值 |
|------|-----|
| `in_channels` | 84（64 网络特征 + 20 上一时刻姿态） |
| `out_channels` | 40（20 位置 + 20 速度） |
| `hidden_size` | 512 |
| `num_layers` | 2 |
| `scale` | 0.01 |

结构：

```
LSTM(input=84, hidden=512, layers=2, batch_first=True)
    │
    ▼
LeakyReLU
    │
    ▼
Linear(512 → 40)
    │
    ▼
× 0.01  (scale)
```

### 2.3 VEMG2PoseWithInitialState（核心前向逻辑）

**配置文件**：`config/pose_module/vemg_with_initial_state.yaml`

| 参数 | 值 | 说明 |
|------|-----|------|
| `provide_initial_pos` | True | 使用初始姿态 |
| `predict_vel` | True | 预测速度+位置 |
| `state_condition` | True | 拼接上一步姿态 |
| `rollout_freq` | 50 Hz | LSTM 自回归频率 |
| `num_position_steps` | 500 | 在 2000Hz 下前 500 步直接使用位置预测 |

前向传播算法：

```python
# 1. 从左上下文边界获取初始姿态
initial_pos = joint_angles[..., left_context]   # (B, 20)

# 2. TDS 编码
features = network(emg)                          # (B, 64, T_net)

# 3. 重采样到 rollout 频率
seconds = (T - left_context - right_context) / 2000
n_time = round(seconds * 50)                     # ≈ 250
features = interpolate(features, n_time)          # (B, 64, 250)

# 4. 转换 num_position_steps 到 50Hz
n_pos = round(500 × 50/2000) = 12

# 5. 自回归解码
preds = [initial_pos]
for t in range(250):
    inp = concat([features[:,:,t], preds[-1]])   # (B, 84)
    output = decoder(inp)                         # (B, 40)
    pos, vel = split(output, 20)                  # 各 (B, 20)

    if t < 12:
        pred = pos          # 前 12 步直接使用位置预测
    else:
        pred = preds[-1] + vel  # 之后累加速度（速度积分）

    preds.append(pred)

# 6. 插值回 2000 Hz
predictions = interpolate(stack(preds[1:]), 10000) # (B, 20, 10000)
```

### 2.4 各阶段张量尺寸总览

| 阶段 | 形状 | 时长采样点 | 等效采样率 | 持续时间 |
|------|------|-----------|-----------|---------|
| EMG 输入 | (B, 16, 11790) | 11790 | 2000 Hz | 5.895 s |
| ConvBlock 后 | (B, 256, 1176) | 1176 | ~200 Hz | 5.88 s |
| TDS Stage 0 后 | (B, 256, 290) | 290 | ~50 Hz | 5.8 s |
| TDS Stage 1 后 | (B, 64, 141) | 141 | ~25 Hz | 5.64 s |
| 插值到 rollout | (B, 64, 250) | 250 | 50 Hz | 5.0 s |
| LSTM 输出 | (B, 20, 250) | 250 | 50 Hz | 5.0 s |
| 插值到目标 | (B, 20, 10000) | 10000 | 2000 Hz | 5.0 s |

---

## 3. 损失函数与评估指标

### 3.1 训练损失

**总损失**（`config/base.yaml`）：

$$L_{total} = 1.0 \times L_{MAE} + 0.01 \times L_{fingertip\_dist}$$

#### 3.1.1 AngleMAE — 关节角度 MAE

$$L_{MAE} = \frac{1}{N_{valid}} \sum_{i} |\hat{\theta}_i - \theta_i|$$

仅计算 `no_ik_failure=True` 的有效样本。使用 `torch.nn.L1Loss`。

#### 3.1.2 LandmarkDistances — 指尖 3D 欧氏距离

$$L_{fingertip\_dist} = \frac{1}{N_{valid}} \sum_{i} \|\hat{p}_i^{fingertip} - p_i^{fingertip}\|_2$$

通过 UmeTrack 正向运动学将关节角度转换为 3D 指尖位置后计算。为节省显存，内部以 40 倍下采样计算。

### 3.2 评估指标（`emg2pose/metrics.py`）

共 **28 项**（每个 split 阶段各算一次）：

| 类别 | 指标 | 说明 |
|------|------|------|
| 整体 | `mae` | 全部 20 关节的 MAE |
| 角度导数 | `vel` / `acc` / `jerk` | 预测的角度一/二/三阶导数均值，反映运动平滑度 |
| 按手指 | `mae_{thumb,index,middle,ring,pinky}` | 每根手指 4 个关节的 MAE |
| 按关节位置 | `mae_{proximal,mid,distal}` | 近端/中段/远端关节组的 MAE |
| 3D 距离 | `fingertip_distance` | 5 个指尖的平均 3D 欧氏误差 |
| 3D 距离 | `landmark_distance` | 17 个运动标记点的平均 3D 欧氏误差 |

### 3.3 IK 失效处理

两层过滤机制：

1. **数据集级别**：`skip_ik_failures=True` 时，`WindowedEmgDataset` 只从 `no_ik_failure` 连续为 True 的时段切窗口
2. **Batch 级别**：训练步中 `update_ik_failure_mask` 进一步排除初始姿态为零的窗口；所有指标仅在 `no_ik_failure=True` 的采样点上计算

### 3.4 训练超参数

| 参数 | 值 |
|------|-----|
| batch_size | 64 |
| max_epochs | 500 |
| early_stopping patience | 50 |
| optimizer | Adam（由 Hydra 配置） |
| seed | 42 |

---

## 4. 关键文件索引

| 文件 | 内容 |
|------|------|
| `emg2pose/data.py` | 数据加载、滑窗切分、增强 |
| `emg2pose/networks.py` | TDS 网络、Conv1dBlock、LSTM 解码器 |
| `emg2pose/pose_modules.py` | VEMG2PoseWithInitialState、BasePoseModule |
| `emg2pose/lightning.py` | PyTorch Lightning 训练/评估逻辑 |
| `emg2pose/metrics.py` | 所有损失和评估指标 |
| `emg2pose/constants.py` | 采样率、关节数、手指名称等常量 |
| `emg2pose/visualization.py` | 手部网格渲染和可视化 |
| `config/experiment/tracking_vemg2pose.yaml` | 实验配置 |
| `config/network/tds.yaml` | TDS 网络超参 |
| `config/pose_module/vemg_with_initial_state.yaml` | Pose 模块超参 |
| `config/pose_module/decoder/lstm.yaml` | LSTM 解码器超参 |
