# train.py 使用说明

## 功能

通过 Hydra 配置体系管理训练流程，支持多种实验配置。自动完成：GPU 选择、输出目录管理、配置备份、SwanLab 日志、checkpoint 保存、验证/测试评估。

## 用法

```bash
mamba activate emg2pose2

# 基本训练（使用 base.yaml 默认配置）
python train.py

# 指定实验配置
python train.py experiment=tracking_vemg2pose

# 覆盖多个参数
python train.py experiment=tracking_vemg2pose data_split=mini_split trainer.max_epochs=2

# 指定数据集路径
python train.py experiment=tracking_vemg2pose data_location=~/emg2pose_dataset

# 从 checkpoint 恢复训练
python train.py experiment=tracking_vemg2pose checkpoint=train_result/run_005/checkpoints/last.ckpt

# 只跑评估（跳过训练）
python train.py experiment=tracking_vemg2pose train=false eval=true
```

## 参数体系

所有参数通过 Hydra override 语法传入，格式为 `key=value`。配置文件位于 `config/` 目录，采用分层组合。

### 全局参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `data_location` | `~/emg2pose_data` | HDF5 数据根目录 |
| `seed` | `42` | 随机种子 |
| `train` | `true` | 是否执行训练 |
| `eval` | `true` | 是否执行验证/测试 |
| `checkpoint` | `null` | checkpoint 路径（用于恢复训练） |
| `gpu_id` | `null` | 指定 GPU 编号（`null` 自动选择空闲 GPU） |
| `batch_size` | `64` | 批大小 |
| `num_workers` | `4` | 数据加载线程数 |
| `monitor_metric` | `val_loss` | 监控指标名 |
| `monitor_mode` | `min` | 监控方向（min/max） |
| `loss_weights.mae` | `1` | MAE 损失权重 |
| `loss_weights.fingertip_distance` | `0.01` | 指尖距离损失权重 |
| `loss_weights.landmark_distance` | `0` | 关键点距离损失权重（0 = 禁用） |
| `loss_type` | `mae` | 角度损失类型：`mae`（L1）或 `smooth_l1`（Huber） |

### 训练器参数 (`trainer.*`)

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `trainer.max_epochs` | `500` | 最大训练轮数 |
| `trainer.gradient_clip_val` | `0.5` | 梯度裁剪值 |

### 数据模块参数 (`datamodule.*`)

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `datamodule.window_length` | `2000` | 训练窗口长度（采样点） |
| `datamodule.val_test_window_length` | `10000` | 验证/测试窗口长度 |
| `datamodule.padding` | `[0, 0]` | 窗口填充 [left, right] |
| `datamodule.skip_ik_failures` | `true` | 跳过 IK 失败样本 |
| `datamodule.preprocess_cache_dir` | `null` | 磁盘缓存目录（`null` = 仅内存缓存） |
| `datamodule.sliding_window_stride` | `null` | 滑动窗口推理步长（`null` = 禁用；设置后 val/test 使用重叠窗口 + 状态传递，自动 batch_size=1） |

## 可选配置组

通过 `group_name=config_name` 选择，各组配置文件位于 `config/<group>/` 下。

### 实验配置 (`experiment=`)

| 名称 | 说明 | Pose Module | Network |
|------|------|-------------|---------|
| `tracking_vemg2pose` | 自回归 VEMG 跟踪 | VEMG2PoseWithInitialState | TDS |
| `tracking_emg2pose` | 自回归 EMG 跟踪 | StatePoseModule + LSTM | TDS |
| `regression_emg2pose` | 直接位置回归 | StatePoseModule + MLP | TDS |
| `regression_vemg2pose` | VEMG 直接回归 | VEMG2PoseWithInitialState | TDS |
| `regression_vel_cumsum` | 速度预测 + 累积求和 | PoseModule | TDS (out20) |
| `regression_neuropose` | NeuroPose 直接回归 | StatePoseModule + MLP | NeuroPose |

### 数据划分 (`data_split=`)

| 名称 | 说明 |
|------|------|
| `full_split` | 完整数据集 |
| `mini_split` | 小数据集（用于快速测试） |

### 网络配置 (`network=`)

| 名称 | 说明 | left_context | right_context |
|------|------|-------------|---------------|
| `tds` | TDS 卷积网络 | 1790 | 0 |
| `tds_out20` | TDS 网络（20 通道输出） | 1790 | 0 |
| `neuropose` | 2D CNN 编解码器 | 0 | 0 |

### 变换配置 (`transforms=`)

| 名称 | 说明 |
|------|------|
| `basic` | 仅 ToTensor |
| `rotation_augmentation` | 训练时加旋转增强 |
| `channel_downsampling` | 通道降采样 |

## Val / Test 用途定义

| Split | 用途 | 评估角色 |
|-------|------|----------|
| **val** | held-out 用户做训练中已见过的手势（`user` 类型）+ 少量未见过的手势（`user_stage` 类型） | **主要优化目标**，驱动 early stopping 和 checkpoint 选择 |
| **test** | 含 57.4% held-out 手势（`stage` 类型：非 held-out 用户做 6 种训练中从未出现的手势） | 补充评估，**不作为优化目标** |

- `val_mae` 是衡量"泛化到新用户做已知手势"的公平指标。
- `test_mae` 被 held-out 手势严重拉低（`stage` 类型 mae ≈ 0.197 vs `user` 类型 mae ≈ 0.134），不是衡量模型真实能力的好指标。
- 详见 [direction_01_val_test_diagnosis.md](../direction_01_val_test_diagnosis.md)。

## 输出目录结构

每次运行自动创建 `train_result/run_NNN/`：

```
train_result/run_NNN/
├── config.yaml          # 本次运行的完整配置备份
├── train.log            # 训练日志（含每 epoch 指标）
├── checkpoints/
│   ├── best.ckpt -> epoch=XX-step=YYYY.ckpt  # 最佳 checkpoint 符号链接
│   ├── epoch=XX-step=YYYY.ckpt               # 保存的 checkpoint
│   └── last.ckpt                             # 最后一个 epoch
├── val_results.json     # 验证集评估结果（主要优化目标）
└── test_results.json    # 测试集评估结果（补充评估）
```

## GPU 选择

默认自动调用 `nvidia-smi` 选择显存占用最低的 GPU（编号 0 或 1）。也可通过 `gpu_id` 手动指定：

```bash
# 使用 GPU 0
python train.py gpu_id=0

# 使用 GPU 1
python train.py gpu_id=1
```

日志中会记录使用的 GPU ID 及选择方式（auto-selected / specified）。

## Callbacks

默认配置包含三个 callback：

1. **LearningRateMonitor** — 记录学习率变化
2. **ModelCheckpoint** — 保存所有 checkpoint（`save_top_k=-1`），监控 `val_loss`
3. **EarlyStopping** — patience=10，监控 `val_loss`

## 日志

- **文件日志**：`train_result/run_NNN/train.log`，每 epoch 记录训练和验证指标
- **SwanLab**：自动上传到 SwanLab 平台，实验名为 `run_NNN`，指标按 train/val/test 分组，每个 epoch 结束后上报一次（跳过 batch 级别的 step 日志）

## 数据缓存

**默认行为（内存缓存）**：每个 session 的完整数据（emg、joint_angles、no_ik_failure）在 setup 时从 HDF5 加载到内存，训练期间所有 `__getitem__` 直接从内存切片，无磁盘 I/O。同一进程内多次调用 setup（如 fit → validate → test）不会重复加载。

**可选磁盘缓存**：设置 `datamodule.preprocess_cache_dir` 为一个路径（如 `${data_location}/.cache/`），session 数据会额外保存为 `.pt` 文件，后续训练直接加载，跳过 HDF5 读取。适用于磁盘空间充足、希望跨进程复用缓存的场景。

磁盘缓存文件按 session 命名：`{session_stem}_{hash}.pt`，hash 仅基于 HDF5 路径和修改时间，因此：
- 同一 session 的 train/val/test 共享一份缓存
- 不同实验配置（窗口长度、变换等）共享一份缓存
- HDF5 文件更新后缓存自动失效

清理磁盘缓存：删除 `preprocess_cache_dir` 目录即可。

## 滑动窗口推理

设置 `datamodule.sliding_window_stride` 启用滑动窗口推理模式。在此模式下：

- **训练**：不受影响，仍使用随机窗口
- **验证/测试**：窗口以指定步长滑动，每个窗口的初始姿态来自上一个窗口的最后一个预测（而非真值）
- **batch_size**：自动强制为 1（状态必须顺序传递）
- **session 边界**：跨 session 时自动重置状态

### 原理

标准验证中每个窗口独立处理（LSTM 状态重置为零）。对于长序列，LSTM 误差累积是 val-test gap 的主因之一。滑动窗口推理通过保持短 rollout（窗口长度）并逐段覆盖长序列来缓解此问题。

### 示例

```bash
# 滑动窗口推理：窗口 8000，步长 2000，rc=1790
python train.py gpu_id=0 optimizer.lr=0.0001 +network.right_context=+1790 \
  datamodule.window_length=8000 datamodule.val_test_window_length=8000 \
  datamodule.sliding_window_stride=2000
```

### 注意事项

- 滑动窗口仅影响验证/测试指标，不影响训练过程
- 较小的步长 → 更多重叠 → 更平滑的预测，但验证时间更长
- 推荐步长：窗口长度的 25%~50%（如窗口 8000 → 步长 2000~4000）

## 注意事项

- 所有训练必须通过 `python train.py` 发起，不得绕过此入口
- 执行环境为 `mamba activate emg2pose2`
- 修改训练流程应在配置文件或 `train.py` 参数体系中进行，不得另立训练脚本
