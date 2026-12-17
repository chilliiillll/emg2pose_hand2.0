# 冻结解码器对比与后续实验

| 实验 | 状态 | 记录 |
|---|---|---|
| Frozen B + GRU 5 秒展开 | 已部署，最近一次核查处于索引阶段 | B-match 第 94 轮，499 个监督帧，双卡全局 batch 340，45,300 次更新，窗口步幅 5 秒 |
| 快伸幅度不足诊断 | CPU 已完成 | [幅度、速度和保持期统计](extension_amplitude.json) |
| 驱动的状态依赖性 | CPU 初步验证已完成 | [逐组轨迹和原驱动对照](state_dependent_drive.json) |

5 秒实验的基线窗口步幅为 0.5 秒，长窗口实验的覆盖和采样密度随步幅变化。此处记录的是远端任务配置，训练指标待归档。

## 快伸幅度诊断

沿用 [P1 快伸统计](paired_val.json)。共有 41,271 个关节事件，每个事件在 200 ms 内净伸展至少 20°。延时恢复率使用同一批保持事件配对比较，保持期真值极差不超过 3°。

| 指标 | B-match | Frozen GRU | Frozen GPM |
|---|---:|---:|---:|
| 平均预测角速度（真值 232.2°/s） | 106.4°/s | 104.4°/s | 96.2°/s |
| 峰值角速度比 | 45.23% | 43.07% | 39.57% |
| 幅度恢复率 | 43.06% | 42.86% | 39.41% |
| 保持 100 ms，动作结束时 → 延后 | 46.81% → 52.83% | 45.71% → 50.84% | 41.30% → 46.24% |
| 保持 200 ms，动作结束时 → 延后 | 40.69% → 45.67% | 39.81% → 43.46% | 36.20% → 40.17% |

保持 100 ms 和 200 ms 的子集分别有 9,885 和 3,940 个事件。完整统计包含真实幅度分档和各屈伸关节结果。

## 驱动的状态依赖性

目标为食指 MCP 屈伸。每个模型各匹配 8 组自然状态，组内在约 20°、45°、70° 三个初始角度共享同一段 200 ms 伸展驱动，并保留各状态的原驱动对照。负差值表示共享驱动比原驱动产生更多伸展。

| 模型 | 共享驱动向伸展（20° / 45° / 70°） | 相对原驱动的平均终点差值 |
|---|---|---|
| Frozen GRU | 6/8、8/8、8/8 | −23.32°、−23.28°、−13.99° |
| Frozen GPM | 6/8、8/8、8/8 | −13.26°、−28.65°、−26.30° |

两模型分别匹配样本。自然姿态、历史驱动与隐状态共同变化，结果反映各模型内部的状态依赖响应。

## CPU 复现

从仓库根目录执行。预测目录为 P1 保存的 NPZ 文件目录，检查点使用预测生成时对应的 Frozen GRU 和 Frozen GPM 最佳权重。

```bash
python -m scripts.extension_amplitude "$PREDICTIONS" extension_amplitude.json
python -m scripts.state_dependent_drive "$PREDICTIONS" "$GRU_CKPT" "$GPM_CKPT" state_dependent_drive.json
```

## 服务器归档

- [Frozen GRU](gru) 和 [Frozen GPM](gpm) 各包含实际运行配置、数据概况、测试集自由展开汇总和 Table 5 跟踪汇总。两组模型的训练展开长度均为 50 步。评估文件保留聚合指标，逐录制和逐窗口明细保存在服务器原始输出目录。
- [姿态反馈](pose_feedback.json) 和 [隐状态重置](pose_hidden_reset.json) 记录同一批 41,271 个快伸事件的诊断结果。复现脚本见 [pose_feedback.py](../../scripts/pose_feedback.py)。
- [Frozen B 5 秒训练和跟踪归档](https://github.com/chilliiillll/emg2pose_hand2.0/tree/results/frozen-b-5s-20261217/results/frozen_b_5s) 包含另一组长窗口训练的配置和指标。

两组模型的评估均使用各自的最佳检查点。下载后可在评估命令中将检查点路径指向归档文件。[Frozen GRU](gru/best.ckpt) · [Frozen GPM](gpm/best.ckpt)
