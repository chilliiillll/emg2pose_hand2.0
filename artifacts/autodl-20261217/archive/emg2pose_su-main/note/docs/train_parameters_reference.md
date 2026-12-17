# train.py 参数配置完全参考

> **用途**：每次生成训练命令前，对照此文档检查参数是否正确。
>
> **语法**：所有参数通过 Hydra override 传入，格式为 `key=value`，嵌套用 `.` 连接。

---

## 目录

1. [配置组（Config Groups）](#1-配置组config-groups)
2. [全局参数](#2-全局参数)
3. [训练器参数 trainer.*](#3-训练器参数-trainer)
4. [优化器参数 optimizer.*](#4-优化器参数-optimizer)
5. [学习率调度器 lr_scheduler.*](#5-学习率调度器-lr_scheduler)
6. [数据模块参数 datamodule.*](#6-数据模块参数-datamodule)
7. [损失权重 loss_weights.*](#7-损失权重-loss_weights)
8. [Callbacks 参数](#8-callbacks-参数)
9. [各实验配置的覆盖值速查](#9-各实验配置的覆盖值速查)
10. [常用命令模板](#10-常用命令模板)

---

## 1. 配置组（Config Groups）

配置组通过 `group_name=option` 语法选择，**不能**用 `.` 覆盖，必须作为独立参数传入。

### 1.1 实验配置 `experiment=`

| 名称 | Pose Module | Decoder | Network | 初始姿态 | 速度预测 | 说明 |
|------|-------------|---------|---------|----------|----------|------|
| `tracking_vemg2pose` | StatePoseModule | LSTM | TDS(64) | Yes | Yes | **默认** |
| `tracking_emg2pose` | StatePoseModule | MLP | TDS(64) | Yes | No | 自回归 EMG 跟踪 |
| `regression_emg2pose` | StatePoseModule | MLP | TDS(64) | No | No | 直接位置回归 |
| `regression_vemg2pose` | VEMG2PoseWithInitialState | LSTM | TDS(64) | No | -- | VEMG 直接回归 |
| `regression_vel_cumsum` | PoseModule | -- | TDS(20) | Yes | Yes+scale | 速度预测+累积求和 |
| `regression_neuropose` | PoseModule | -- | NeuroPose | No | No | NeuroPose 直接回归 |

### 1.2 数据划分 `data_split=`

| 名称 | 说明 |
|------|------|
| `full_split` | **默认**，从 metadata.csv 加载完整数据集 |
| `mini_split` | 仅 3 个 session，用于快速调试 |

### 1.3 网络架构 `network=`

| 名称 | 说明 | left_context | right_context |
|------|------|-------------|---------------|
| `tds` | **默认**，TDS 卷积网络，输出 64 维特征 | 1790 | 0 |
| `tds_out20` | TDS 网络，直接输出 20 维姿态 | 1790 | 0 |
| `neuropose` | 2D CNN 编解码器 | 0 | 0 |

### 1.4 数据变换 `transforms=`

| 名称 | 训练时增强 | 验证/测试 |
|------|-----------|----------|
| `rotation_augmentation` | **默认**，旋转增强 | 仅 ToTensor |
| `basic` | 无增强 | 同训练 |
| `channel_downsampling` | 通道降采样 (factor=2) | 同训练 |
| `emg_noise` | 旋转 + EMG 噪声 (std=0.1) | 仅 ToTensor |
| `channel_dropout` | 旋转 + 通道 dropout (prob=0.1) | 仅 ToTensor |
| `combined_augmentation` | 旋转 + 噪声 + dropout | 仅 ToTensor |
| `temporal_scaling` | 旋转 + 时间缩放 (0.8-1.2) | 仅 ToTensor |

### 1.5 Pose Module / Decoder

一般不需要直接覆盖，由 `experiment=` 自动选择。如需手动覆盖：

```
pose_module=pose_stateful     # StatePoseModule（有状态）
pose_module=pose              # PoseModule（无状态）
pose_module=vemg_with_initial_state  # VEMG2PoseWithInitialState

pose_module/decoder=lstm      # SequentialLSTM 解码器
pose_module/decoder=mlp       # MLP 解码器
```

### 1.6 优化器

一般不需要直接覆盖，由 `experiment=` 自动选择。如需手动覆盖：

```
optimizer=adam                # Adam（默认）
```

---

## 2. 全局参数

| 参数 | 类型 | 默认值 | 命令行示例 | 说明 |
|------|------|--------|-----------|------|
| `data_location` | str | `~/emg2pose_data` | `data_location=~/emg2pose_dataset` | HDF5 数据根目录 |
| `seed` | int | `42` | `seed=123` | 随机种子 |
| `batch_size` | int | `64` | `batch_size=32` | 批大小 |
| `num_workers` | int | `4` | `num_workers=8` | 数据加载线程数 |
| `train` | bool | `True` | `train=false` | 是否执行训练 |
| `eval` | bool | `True` | `eval=false` | 是否执行验证/测试 |
| `checkpoint` | str/null | `null` | `checkpoint=train_result/run_005/checkpoints/last.ckpt` | 恢复训练的 checkpoint 路径 |
| `gpu_id` | int/null | `null` | `gpu_id=0` | 指定 GPU（null=自动选择空闲 GPU） |
| `monitor_metric` | str | `val_loss` | `monitor_metric=val_mae` | checkpoint/early stopping 监控指标 |
| `monitor_mode` | str | `min` | `monitor_mode=max` | 监控方向（min/max） |
| `provide_initial_pos` | bool | (由 experiment 决定) | `provide_initial_pos=true` | 是否向模型提供初始姿态 |
| `scheduled_sampling_max_prob` | float | `0.0` | `scheduled_sampling_max_prob=0.5` | GT-forcing 最大概率（0=禁用） |
| `scheduled_sampling_warmup_epochs` | int | `10` | `scheduled_sampling_warmup_epochs=20` | scheduled sampling 线性预热轮数 |

---

## 3. 训练器参数 `trainer.*`

| 参数 | 类型 | base 默认值 | 命令行示例 | 说明 |
|------|------|------------|-----------|------|
| `trainer.max_epochs` | int | `500` | `trainer.max_epochs=100` | 最大训练轮数 |
| `trainer.gradient_clip_val` | float | `0.5` | `trainer.gradient_clip_val=1.0` | 梯度裁剪值（0=不裁剪） |

> **注意**：各 experiment 会覆盖 `gradient_clip_val`，见第 9 节。

---

## 4. 优化器参数 `optimizer.*`

| 参数 | 类型 | base 默认值 | 命令行示例 | 说明 |
|------|------|------------|-----------|------|
| `optimizer._target_` | str | `torch.optim.Adam` | -- | 优化器类（一般不覆盖） |
| `optimizer.lr` | float | `1e-4` | `optimizer.lr=0.0005` | 学习率 |
| `optimizer.weight_decay` | float | `0.0` | `optimizer.weight_decay=1e-4` | 权重衰减 |

> **注意**：各 experiment 会覆盖 `lr`，见第 9 节。

---

## 5. 学习率调度器 `lr_scheduler.*`

| 参数 | 类型 | 默认值 | 命令行示例 | 说明 |
|------|------|--------|-----------|------|
| `lr_scheduler.scheduler._target_` | str | `CosineAnnealingLR` | -- | 调度器类 |
| `lr_scheduler.scheduler.T_max` | int | `${trainer.max_epochs}` | -- | 余弦退火周期（自动等于 max_epochs） |
| `lr_scheduler.scheduler.eta_min` | float | `1e-5` | `lr_scheduler.scheduler.eta_min=1e-6` | 最低学习率 |
| `lr_scheduler.interval` | str | `epoch` | -- | 调度步间隔 |
| `lr_scheduler.frequency` | int | `1` | -- | 调度步频率 |

---

## 6. 数据模块参数 `datamodule.*`

| 参数 | 类型 | base 默认值 | 命令行示例 | 说明 |
|------|------|------------|-----------|------|
| `datamodule._target_` | str | `WindowedEmgDataModule` | -- | 数据模块类（不覆盖） |
| `datamodule.window_length` | int | `2000` | `datamodule.window_length=5790` | 训练窗口长度（采样点，2kHz） |
| `datamodule.val_test_window_length` | int | `10000` | `datamodule.val_test_window_length=11790` | 验证/测试窗口长度 |
| `datamodule.padding` | list | `[0, 0]` | `datamodule.padding=[100,100]` | 窗口填充 [left, right] |
| `datamodule.skip_ik_failures` | bool | `True` | `datamodule.skip_ik_failures=false` | 跳过 IK 失败样本 |
| `datamodule.preprocess_cache_dir` | str/null | `null` | `datamodule.preprocess_cache_dir=/tmp/cache` | 磁盘缓存目录（null=仅内存） |

> **注意**：各 experiment 会覆盖 `window_length` 和 `val_test_window_length`，见第 9 节。

---

## 7. 损失权重 `loss_weights.*`

| 参数 | 类型 | 默认值 | 命令行示例 | 说明 |
|------|------|--------|-----------|------|
| `loss_weights.mae` | float | `1` | `loss_weights.mae=2` | MAE 损失权重 |
| `loss_weights.fingertip_distance` | float | `0.01` | `loss_weights.fingertip_distance=0` | 指尖距离损失权重（0=禁用） |
| `loss_weights.landmark_distance` | float | `0` | `loss_weights.landmark_distance=0.1` | 关键点距离损失权重（0=禁用） |

## 7b. 损失类型 `loss_type`

| 参数 | 类型 | 默认值 | 命令行示例 | 说明 |
|------|------|--------|-----------|------|
| `loss_type` | str | `mae` | `loss_type=smooth_l1` | 角度损失类型：`mae`（L1）或 `smooth_l1`（Huber） |

---

## 8. Callbacks 参数

Callbacks 在 `base.yaml` 中定义为列表，命令行覆盖较为复杂。一般通过修改 config 文件调整。

默认配置：

| Callback | 关键参数 | 说明 |
|----------|---------|------|
| `LearningRateMonitor` | -- | 记录学习率变化 |
| `ModelCheckpoint` | `monitor=${monitor_metric}`, `mode=${monitor_mode}`, `save_last=True` | 保存最佳 + 最后 checkpoint |
| `EarlyStopping` | `monitor=${monitor_metric}`, `mode=${monitor_mode}`, `patience=10` | 早停 |

---

## 9. 各实验配置的覆盖值速查

以下为各 `experiment=` 选择后，相对于 base 默认值的**实际生效值**：

### `tracking_vemg2pose`（默认）

| 参数 | 生效值 | 来源 |
|------|--------|------|
| `provide_initial_pos` | `True` | experiment |
| `pose_module` | StatePoseModule (LSTM) | experiment |
| `pose_module.predict_vel` | `True` | experiment |
| `pose_module.state_condition` | `True` | experiment |
| `network` | TDS (out_channels=64) | experiment |
| `optimizer.lr` | `0.001` | experiment |
| `datamodule.window_length` | `11790` | experiment |
| `datamodule.val_test_window_length` | `11790` | experiment |
| `trainer.gradient_clip_val` | `1` | experiment |
| `trainer.max_epochs` | `500` | base |
| `batch_size` | `64` | base |
| `transforms` | rotation_augmentation | base |

### `tracking_emg2pose`

| 参数 | 生效值 | 来源 |
|------|--------|------|
| `provide_initial_pos` | `True` | experiment |
| `pose_module` | StatePoseModule (MLP) | experiment |
| `pose_module.predict_vel` | `False` | experiment |
| `pose_module.state_condition` | `True` | experiment |
| `network` | TDS (out_channels=64) | experiment |
| `optimizer.lr` | `0.001` | experiment |
| `datamodule.window_length` | `5790` | experiment |
| `datamodule.val_test_window_length` | `11790` | experiment |
| `trainer.gradient_clip_val` | `1` | experiment |

### `regression_emg2pose`

| 参数 | 生效值 | 来源 |
|------|--------|------|
| `provide_initial_pos` | `False` | experiment |
| `pose_module` | StatePoseModule (MLP) | experiment |
| `pose_module.predict_vel` | `False` | experiment |
| `pose_module.state_condition` | `True` | experiment |
| `network` | TDS (out_channels=64) | experiment |
| `optimizer.lr` | `0.001` | experiment |
| `datamodule.window_length` | `5790` | experiment |
| `datamodule.val_test_window_length` | `11790` | experiment |
| `trainer.gradient_clip_val` | `1` | experiment |

### `regression_vemg2pose`

| 参数 | 生效值 | 来源 |
|------|--------|------|
| `provide_initial_pos` | `False` | experiment |
| `pose_module` | VEMG2PoseWithInitialState (LSTM) | experiment |
| `pose_module.state_condition` | `True` | experiment |
| `network` | TDS (out_channels=64) | experiment |
| `optimizer.lr` | `0.001` | experiment |
| `datamodule.window_length` | `11790` | experiment |
| `datamodule.val_test_window_length` | `11790` | experiment |
| `trainer.gradient_clip_val` | `0` | experiment |

### `regression_vel_cumsum`

| 参数 | 生效值 | 来源 |
|------|--------|------|
| `provide_initial_pos` | `True` | experiment |
| `pose_module` | PoseModule | experiment |
| `pose_module.predict_vel` | `True` | experiment |
| `pose_module.scale` | `0.01` | experiment |
| `network` | TDS (out_channels=20) | experiment |
| `optimizer.lr` | `0.001` | experiment |
| `optimizer.weight_decay` | `0.0` | experiment |
| `datamodule.window_length` | `11790` | experiment |
| `datamodule.val_test_window_length` | `11790` | experiment |
| `trainer.gradient_clip_val` | `1` | experiment |

### `regression_neuropose`

| 参数 | 生效值 | 来源 |
|------|--------|------|
| `provide_initial_pos` | `False` | experiment |
| `pose_module` | PoseModule | experiment |
| `pose_module.predict_vel` | `False` | experiment |
| `network` | NeuroPose (out_channels=20) | experiment |
| `optimizer.lr` | `0.001` | experiment |
| `datamodule.window_length` | `4000` | experiment |
| `datamodule.val_test_window_length` | `10000` | experiment |
| `trainer.gradient_clip_val` | `0` | experiment |

---

## 10. 常用命令模板

### 基本训练

```bash
mamba activate emg2pose2

# 使用默认配置（tracking_vemg2pose + full_split + rotation_augmentation）
python train.py

# 指定实验
python train.py experiment=tracking_vemg2pose
```

### 调整超参数

```bash
# 修改学习率和批大小
python train.py experiment=tracking_vemg2pose optimizer.lr=5e-4 batch_size=32

# 修改窗口长度
python train.py experiment=tracking_vemg2pose datamodule.window_length=5790

# 修改训练轮数
python train.py experiment=tracking_vemg2pose trainer.max_epochs=200
```

### 指定 GPU

```bash
# 使用 GPU 0
python train.py experiment=tracking_vemg2pose gpu_id=0

# 使用 GPU 1
python train.py experiment=tracking_vemg2pose gpu_id=1

# 不指定则自动选择空闲 GPU
python train.py experiment=tracking_vemg2pose
```

### 快速调试

```bash
# mini 数据集 + 少量 epoch
python train.py experiment=tracking_vemg2pose data_split=mini_split trainer.max_epochs=2

# 只跑评估不训练
python train.py experiment=tracking_vemg2pose train=false eval=true checkpoint=train_result/run_005/checkpoints/best.ckpt
```

### 从 checkpoint 恢复

```bash
python train.py experiment=tracking_vemg2pose checkpoint=train_result/run_005/checkpoints/last.ckpt
```

### 修改数据增强

```bash
# 使用 EMG 噪声增强
python train.py experiment=tracking_vemg2pose transforms=emg_noise

# 使用组合增强
python train.py experiment=tracking_vemg2pose transforms=combined_augmentation

# 无增强
python train.py experiment=tracking_vemg2pose transforms=basic
```

### 修改损失权重

```bash
# 禁用指尖距离损失
python train.py experiment=tracking_vemg2pose loss_weights.fingertip_distance=0

# 增大 MAE 权重
python train.py experiment=tracking_vemg2pose loss_weights.mae=2
```

---

## 附录：Hydra override 语法速查

| 场景 | 语法 | 示例 |
|------|------|------|
| 简单键值 | `key=value` | `seed=123` |
| 嵌套键 | `parent.child=value` | `optimizer.lr=0.001` |
| 深层嵌套 | `a.b.c=value` | `lr_scheduler.scheduler.eta_min=1e-6` |
| 布尔值 | `key=true` / `key=false` | `train=false` |
| 列表 | `key=[a,b,c]` | `datamodule.padding=[100,100]` |
| null | `key=null` | `checkpoint=null` |
| 配置组 | `group=option` | `experiment=tracking_vemg2pose` |
| 新增键（不在 base 中） | `+key=value` | `+network.right_context=1790` |
| 覆盖缺失键 | `~key` | 删除某个键 |
