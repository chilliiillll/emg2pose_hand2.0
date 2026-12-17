# Frozen B 的 5 秒 Tracking 实验

两组均使用 B-match 第 94 轮冻结编码器，按验证集损失最小选择权重。完整 test 按 Table 5 窗口规则得到 39,806 个窗口，6,167 条记录中有 5,814 条参与计分。每个条件先按用户汇总再平均。单位为度，越低越好。

| 泛化条件 | 窗口数 | 静态首姿 | GRU | GPM |
|---|---:|---:|---:|---:|
| Stage | 24,061 | 14.891 | 13.141 | 12.972 |
| User | 12,615 | 10.542 | 9.263 | 8.929 |
| User + Stage | 3,130 | 14.262 | 12.918 | 12.693 |
| 三条件等权平均 | 39,806 | 13.232 | 11.774 | 11.531 |

GPM 的平均 MAE 低 0.243°（2.06%）。这里只比较单个种子的两种解码器。尚不能据此判断相对 0.5 秒展开的收益或连续运行 10–20 秒的误差。

## 训练与数据覆盖

- 每组独占一张 RTX 4090，PyTorch 2.3.0+cu121，Lightning 2.4.0。种子 42，BF16 混合精度，缓存冻结驱动，完整训练批使用 CUDA Graph。GPM 第一轮 272 步与普通执行的权重、优化器状态和指标逐项相同。
- 200 ms EMG 历史，40 维驱动，隐藏层 128。GPM 保持 11 个驱动时间点、4 头、注意力宽度 32。每窗口 500 帧，排除首姿后监督 499 帧。AdamW 学习率 0.0003，权重衰减 0.0001，损失为角度 MSE × 0.6 + 关节角速度 MSE × 0.2。
- 有效批量 340，每轮 272 步，166 整轮加 148 步，共 45,300 步。按短窗口基线 100 轮估算，总监督帧数多 0.21%。训练记录覆盖由 16,688 降至 14,877，验证由 1,821 降至 1,554。详见 coverage.json。
- gru 和 gpm 各自目录下的 config.json 保存实际恢复配置，路径已变量化。metrics_0.csv 和 metrics_1.csv 分别记录中断前后日志。GRU 在第 89 轮后恢复，GPM 在第 2 轮后恢复。恢复后可能重复记录验证行，未验证采样顺序与不中断训练完全一致。
- tracking.json 包含分组指标、评估协议与权重 SHA-256。GRU 最优为第 164 轮，GPM 第 157 轮。原始样本、逐用户明细、缓存和权重未入库。

## 复现

在仓库根目录执行。使用独立工作目录，将 B-match 第 94 轮权重置于 WORK/checkpoints/bestb.ckpt，DATA 下应有 metadata.csv 与 HDF5 文件。脚本会从已有 last.ckpt 续训。全新运行无需人工中断。

```bash
export WORK=/absolute/work DATA=/absolute/data
bash results/frozen_b_5s/run.sh prepare
CUDA_VISIBLE_DEVICES=0 bash results/frozen_b_5s/run.sh gru &
CUDA_VISIBLE_DEVICES=1 bash results/frozen_b_5s/run.sh gpm &
wait
```
