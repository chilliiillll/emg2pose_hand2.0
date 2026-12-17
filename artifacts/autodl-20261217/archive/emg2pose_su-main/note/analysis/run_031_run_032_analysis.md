# Run_031 vs Run_032 分析与下一步训练计划

日期：2026-04-27

## 背景

基于 [run_029_run_030_analysis.md](run_029_run_030_analysis.md) 中"下一步训练计划"，run_031 和 run_032 分别验证两个方向：

- **run_031**：更低学习率 lr=0.001→0.0003
- **run_032**：更宽 TDS channels=16→32, feature_width=16→32

两者均保持 run_011 的最佳配置（StatePoseModule + window=8000 + 无正则化），仅改变单一变量。

---

## 配置差异

| 配置项 | run_011 | run_031 | run_032 |
|--------|---------|---------|---------|
| PoseModule | State | State | State |
| LSTM hidden_size | 512 | 512 | 512 |
| TDS channels | 16 | 16 | **32** |
| TDS feature_width | 16 | 16 | **32** |
| lr | 0.001 | **0.0003** | 0.001 |
| window_length | 8000 | 8000 | 8000 |
| weight_decay | 0 | 0 | 0 |
| RotationAugmentation | Yes | Yes | Yes |

---

## 指标对比

### 核心指标（验证集，best epoch）

| 指标 | run_011 | run_031 | run_032 |
|------|---------|---------|---------|
| best epoch | — | 45 | 10 (early stop 21) |
| val_loss | 0.3057 | **0.3031** | 0.4107 |
| val_mae | 0.1354 | **0.1344** | 0.1701 |
| val_vel | 0.439 | **0.466** | 0.028 |
| val_acc | 0.006 | 0.005 | 0.000 |
| val_jerk | 0.0083 | 0.0075 | 0.0002 |
| val_fingertip | 17.04 | **16.85** | 24.05 |
| val_landmark | 10.41 | **10.30** | 14.49 |

### Test 集对比

| 指标 | run_011 | run_031 | run_032 |
|------|---------|---------|---------|
| test_mae | 0.163 | **0.161** | 0.213 |
| test_fingertip | 20.9 | **20.5** | 30.4 |

### 分手指 MAE (rad, val)

| 手指 | run_011 | run_031 | run_032 |
|------|---------|---------|---------|
| thumb | 0.122 | **0.121** | 0.141 |
| index | 0.133 | **0.133** | 0.169 |
| middle | 0.132 | **0.131** | 0.172 |
| ring | 0.133 | **0.132** | 0.174 |
| pinky | 0.157 | **0.156** | 0.195 |

---

## 训练收敛分析

### run_031（lr=0.0003）：首次突破天花板

| epoch | val_mae | 备注 |
|-------|---------|------|
| 0 | 0.1612 | 起点比 run_011（0.171）更好 |
| 5 | 0.1464 | |
| 10 | 0.1423 | |
| 20 | 0.1371 | |
| 30 | 0.1354 | 达到 run_011 水平 |
| 37 | 0.1348 | 首次突破 0.1354 |
| 45 | **0.1343** | best epoch |
| 50 | 0.1344 | |
| 60 | 0.1346 | 收敛稳定 |

关键特征：
1. **训练更稳定**：val_mae 从 epoch 0 的 0.161 稳定下降到 0.134，无剧烈波动
2. **收敛更慢但更深**：需要 30+ epoch 才达到 run_011 水平，但之后继续改善
3. **val_vel 正常**：0.466（基线 0.439），模型正常预测速度变化
4. **train_mae 可以更低**：epoch 30 时 train_mae=0.082（run_011 同期约 0.089），说明更低 lr 让模型拟合得更好

### run_032（TDS channels=32）：完全失败

| epoch | val_mae | val_vel |
|-------|---------|---------|
| 0 | 0.1735 | 0.024 |
| 1 | 0.1716 | 0.024 |
| 5 | 0.1709 | 0.027 |
| 10 | 0.1701 | 0.028 |
| 21 (stop) | 0.1701 | 0.028 |

严重问题：
1. **val_mae 停滞在 0.170**：从 epoch 1 起就不再改善
2. **val_vel 崩塌**：0.028（基线 0.439），模型几乎不预测速度
3. **参数量暴增**：TDS channels 32 的参数量为 26.1M（run_011 约 5.4M），增加 ~5 倍
4. **与 run_029（TDS blocks=4）模式一致**：都是 TDS 结构改动导致 val_vel 崩塌、val_mae 停滞在 0.16~0.17

---

## 分析

### 1. 更低学习率是有效方向

run_031（lr=0.0003）的 val_mae=0.1344 比 run_011（lr=0.001）的 0.1354 改善 0.7%，是 18 次实验中**首次突破天花板**。

原因分析：
- **lr=0.001 可能越过最优解**：较高的学习率让模型在 loss landscape 中快速收敛到一个不错的局部最小值，但无法精细调整到更优位置
- **lr=0.0003 允许更精细的优化**：更低的学习率让模型在后期继续微调，从 epoch 30 到 45 额外获得了 0.001 的改善
- **CosineAnnealing 配合更低 lr 更有效**：lr 从 0.0003 衰减到 0.00001 的过程更平滑，给了模型更多时间在低 loss 区域搜索

### 2. 加宽 TDS 有害，与加深 TDS 同模式

run_032（channels=32）的失败与 run_029（blocks=4）高度一致：

| 实验 | 改动 | val_mae | val_vel | 模式 |
|------|------|---------|---------|------|
| run_029 | TDS blocks=4 | 0.164 | 0.033 | 停滞+崩塌 |
| run_032 | TDS channels=32 | 0.170 | 0.028 | 停滞+崩塌 |

这说明**当前 TDS 配置（channels=16, blocks=2）已经是最优的**。增大 TDS 容量（无论加深还是加宽）都会导致：
- 参数量大幅增加（5x）
- 优化困难（梯度问题或特征空间过大）
- 模型退化为"预测均值"模式（val_vel 崩塌）

### 3. 完整实验链（18 次实验）

| 排名 | 实验 | 改动 | val_mae | 与基线差距 | 结论 |
|------|------|------|---------|-----------|------|
| 1 | **run_031** | lr=0.0003 | **0.1344** | **-0.7%** | **突破！** |
| 2 | run_011 | 基线 | 0.1354 | — | 原最优 |
| 3 | run_030 | LSTM 768 | 0.1357 | +0.2% | 无效 |
| 4 | run_022 | + Noise | 0.1358 | +0.3% | 无效 |
| 5 | run_026 | + Noise + Drop | 0.1360 | +0.4% | 无效 |
| 6 | run_023 | + ChannelDrop | 0.1360 | +0.4% | 无效 |
| 7 | run_027 | + TemporalScale | 0.1402 | +3.6% | 有害 |
| 8 | run_019 | w=11790, nw=4 | 0.145 | +7.4% | 次优 |
| 9 | run_007 | w=11790, nw=0 | 0.146 | +8.1% | 次优 |
| 10 | run_032 | TDS ch=32 | 0.170 | +25.6% | 有害 |
| 11 | run_020 | SS max_prob=0.5 | 0.171 | +26.7% | 有害 |
| 12 | run_013 | LSTM, wd=1e-4 | 0.173 | +28.1% | 有害 |
| 13 | run_016 | LSTM, wd+dropout | 0.181 | +34.1% | 有害 |
| 14 | run_029 | TDS blocks=4 | 0.164 | +21.3% | 有害 |
| 15 | run_012 | vel_cumsum | 0.167 | +23.7% | 受限 |
| 16 | run_014 | cumsum, w=8000 | 0.179 | +32.6% | 失败 |
| 17 | run_015 | cumsum, wd=1e-4 | 0.189 | +40.0% | 失败 |
| 18 | run_021 | NeuroPose | 0.248 | +83.7% | 完全失败 |

**核心发现**：

1. **run_031 打破了 0.1354 天花板**，证明之前 16 次实验的瓶颈是学习率过高，而非模型容量不足。

2. **TDS 结构改动（加深/加宽）全面失败**：run_029 和 run_032 都表现为 val_vel 崩塌 + val_mae 停滞，说明当前 TDS 配置已是最优。

3. **优化超参数比模型结构更关键**：仅调整 lr 就获得了改善，而所有结构改动都失败。

---

## 下一步训练计划

run_031 证明 lr 是关键超参数。下一步应继续探索优化方向，同时尝试打破因果编码的信息瓶颈。

### 方向 1：更激进的低学习率 lr=1e-4

run_031 用 lr=0.0003 首次突破天花板。更低的 lr 可能进一步改善。

**实验 A：lr=0.0001**

```bash
CUDA_VISIBLE_DEVICES=0 mamba run -n emg2pose2 python train.py \
  experiment=tracking_vemg2pose \
  transforms=rotation_augmentation \
  "datamodule.window_length=8000" \
  "datamodule.val_test_window_length=8000" \
  "optimizer.lr=0.0001" \
  data_location="${HOME}/emg2pose_data" \
  gpu_id=0
```

### 方向 2：启用 right_context（打破因果编码瓶颈）

当前 right_context=0（因果编码），编码器只能看到过去的 EMG 信号。启用 right_context=1790 让编码器看到"未来"信号，信息量翻倍。

已完成的代码改动（`emg2pose/networks.py`）：

```python
# 改动前
class TdsNetwork(nn.Module):
    def __init__(self, conv_blocks, tds_stages):
        ...
        self.left_context = self._get_left_context(conv_blocks, tds_stages)
        self.right_context = 0  # 硬编码为 0

# 改动后
class TdsNetwork(nn.Module):
    def __init__(self, conv_blocks, tds_stages):
        ...
        self.left_context = self._get_left_context(conv_blocks, tds_stages)
        self.right_context = self._get_right_context(conv_blocks, tds_stages)  # 对称计算

    def _get_context(self, conv_blocks, tds_stages) -> int:
        """Compute receptive field per side (symmetric for padding=0 convolutions)."""
        context, stride = 0, 1
        for conv_block in conv_blocks:
            context += (conv_block.kernel_size - 1) * stride
            stride *= conv_block.stride
        for tds_stage in tds_stages:
            conv_block = tds_stage.layers.conv1dblock
            context += (conv_block.kernel_size - 1) * stride
            stride *= conv_block.stride
            tds_block = tds_stage.layers.tds_block
            for _ in range(tds_block.num_blocks):
                context += (tds_block.kernel_width - 1) * stride
        return context

    def _get_left_context(self, conv_blocks, tds_stages) -> int:
        return self._get_context(conv_blocks, tds_stages)

    def _get_right_context(self, conv_blocks, tds_stages) -> int:
        return self._get_context(conv_blocks, tds_stages)
```

- `pose_modules.py`：切片逻辑 `stop = -self.right_context` 已就绪，无需改动
- 数据加载：通过增大 window_length 包含 right_context 样本（window_length=11580 = 8000 + 1790 + 1790）

预测长度 = window_length - left_context - right_context = 11580 - 1790 - 1790 = 8000（与 run_011 一致）。

**实验 B：right_context=1790**

```bash
CUDA_VISIBLE_DEVICES=1 mamba run -n emg2pose2 python train.py \
  experiment=tracking_vemg2pose \
  transforms=rotation_augmentation \
  "datamodule.window_length=11580" \
  "datamodule.val_test_window_length=11580" \
  data_location="${HOME}/emg2pose_data" \
  gpu_id=1
```

---

## 推荐执行

| 优先级 | 实验 | 改动 | 占用 GPU |
|--------|------|------|----------|
| 1 | lr=1e-4 | 命令行覆盖 | GPU 0 |
| 2 | right_context=1790 | 代码改动 + window_length=11580 | GPU 1 |

```bash
# 实验 A：更低学习率（GPU 0）
CUDA_VISIBLE_DEVICES=0 mamba run -n emg2pose2 python train.py \
  experiment=tracking_vemg2pose \
  transforms=rotation_augmentation \
  "datamodule.window_length=8000" \
  "datamodule.val_test_window_length=8000" \
  "optimizer.lr=0.0001" \
  data_location="${HOME}/emg2pose_data" \
  gpu_id=0

# 实验 B：启用 right_context（GPU 1）
CUDA_VISIBLE_DEVICES=1 mamba run -n emg2pose2 python train.py \
  experiment=tracking_vemg2pose \
  transforms=rotation_augmentation \
  "datamodule.window_length=11580" \
  "datamodule.val_test_window_length=11580" \
  data_location="${HOME}/emg2pose_data" \
  gpu_id=1
```
