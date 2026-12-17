# compare_runs.py 使用说明

## 功能

在验证集上评估多个训练好的 checkpoint，输出对比表格（汇总指标 + per-finger/proximal-distal 细分 + 最佳标记），可选保存 JSON。

> **为何只评估 val**：val 集衡量"泛化到新用户做已见手势"，是公平的优化目标。test 集含 57.4% held-out 手势（`stage` 类型），被结构性拉低，不适合作为模型对比基准。详见 [direction_01_val_test_diagnosis.md](../direction_01_val_test_diagnosis.md)。

## 用法

```bash
mamba activate emg2pose2

# 评估 train_result/ 下所有有 checkpoint 的 run
python compare_runs.py --data_location ~/emg2pose_dataset

# 评估指定 run
python compare_runs.py --runs run_005 run_006

# 评估任意 checkpoint，用 :label 指定实验配置
python compare_runs.py \
    --checkpoints \
        train_result/run_006/checkpoints/best.ckpt:run_006 \
        ~/models/tracking_vemg2pose.ckpt:experiment=tracking_vemg2pose

# label 支持简写（自动加 experiment= 前缀）
python compare_runs.py \
    --checkpoints \
        train_result/run_006/checkpoints/best.ckpt:run_006 \
        ~/models/tracking_vemg2pose.ckpt:tracking_vemg2pose

# 组合使用：自动发现 + 额外 checkpoint
python compare_runs.py \
    --checkpoints ~/models/baseline.ckpt:experiment=regression_emg2pose \
    --data_location ~/emg2pose_dataset

# 保存结果为 JSON
python compare_runs.py --save_json comparison_results.json
```

## CLI 参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--checkpoints` | 无 | checkpoint 路径列表，支持 `path:label` 格式 |
| `--runs` | 无 | `train_result/` 下的 run 目录名（如 `run_005 run_006`） |
| `--data_location` | `~/emg2pose_dataset` | 数据集根目录 |
| `--batch_size` | `64` | 评估批大小 |
| `--num_workers` | `4` | 数据加载线程数 |
| `--gpu` | 自动选择空闲 GPU | 指定 GPU 编号 |
| `--save_json` | 无 | 保存对比结果到 JSON 文件 |

## Checkpoint 指定方式

`--checkpoints` 的每一项格式为 `path[:label]`：

| 格式 | 示例 | 说明 |
|------|------|------|
| `path` | `train_result/run_006/checkpoints/best.ckpt` | 无 label，用文件名作为显示名 |
| `path:run_XXX` | `.../best.ckpt:run_006` | 从 `train_result/run_XXX/config.yaml` 加载配置 |
| `path:experiment=NAME` | `.../best.ckpt:experiment=tracking_vemg2pose` | 用 Hydra 组合指定实验配置 |
| `path:NAME` | `.../best.ckpt:tracking_vemg2pose` | 简写，等同于 `experiment=NAME` |

如果 `--checkpoints` 未指定，自动扫描 `train_result/run_*/checkpoints/` 下的所有 checkpoint。`--runs` 可筛选特定 run。

## 配置解析策略

对每个 checkpoint，按以下顺序解析配置：

1. label 以 `run_` 开头 → 加载 `train_result/<label>/config.yaml`
2. label 含 `=` → 作为 Hydra override（如 `experiment=tracking_vemg2pose`）
3. label 无 `=` → 自动加 `experiment=` 前缀

## Checkpoint 选择

当通过 `--runs` 或自动发现时，每个 run 目录按以下优先级选择 checkpoint：

1. `best.ckpt`
2. `last.ckpt`
3. 目录中第一个 `.ckpt` 文件

## 输出表格

### 汇总指标

| 指标 | 含义 |
|------|------|
| `val_loss` | 验证总损失 |
| `val_mae` | 整体角度 MAE |
| `val_vel` | 角速度 |
| `val_acc` | 角加速度 |
| `val_jerk` | Angular jerk |
| `val_fingertip_distance` | 指尖 3D 位置距离 |
| `val_landmark_distance` | 所有关键点 3D 位置距离 |

### 详细指标（per-finger + proximal-distal）

- `val_mae_thumb/index/middle/ring/pinky` — 每根手指的 MAE
- `val_mae_proximal/mid/distal` — 按关节层级分组的 MAE

### 最佳标记

表格末尾会列出每个指标下表现最好的 run。

## 注意事项

- 所有训练结果的对比与评估必须通过 `compare_runs.py` 进行，不得手动解析日志
- 执行环境为 `mamba activate emg2pose2`
- 需要使用 GPU，默认自动选择显存占用最低的 GPU
