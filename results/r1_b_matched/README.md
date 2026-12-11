# R1 B-match 实验结果

B-match 从头训练 B（共享读出的因果 Transformer＋单组 GRU），用于复核加入 C 前后的差距。实验于 2026-12-11 完成 100 轮、45,414 次优化器更新。官方划分包含 17,136 个训练录制、1,950 个验证录制和 6,167 个测试录制，训练和验证分别使用 1,564,218 和 161,306 个短窗。[数据划分](data_summary.json)

学习率为 0.0003，随机种子为 42，采用单卡 BF16 mixed precision。前两轮的 batch size 为 3,072，第 3 轮起从第 2 轮的 checkpoint 续训，batch size 为 3,456。按最低 `val/loss` 选择最佳 checkpoint。[前两轮配置](epochs-1-2.yaml) · [后 98 轮配置](epochs-3-100.yaml) · [训练代码基线](https://github.com/chilliiillll/emg2pose_hand2.0/tree/f6251454f831f3ee2543e835f6c3ad56de43a0b8)

## 0.5 秒窗口验证

| 模型或检查点 | 轮次（从 1 开始） | 验证 loss ↓ | 验证 MAE ↓ |
| --- | ---: | ---: | ---: |
| 历史 B，原训练后以 0.0003 续训 | 51 | 0.98374 | 6.831° |
| B-match | 51 | 0.97255 | 6.569° |
| B-match | 88 | 0.96554 | 6.466° |
| 历史 B+C，学习率 0.0003 | 88 | 0.96136 | 6.444° |
| B-match，最佳 checkpoint | 94 | **0.95893** | **6.356°** |
| B-match，最后一轮 | 100 | 0.96562 | 6.535° |

B-match 数字来自 Lightning 日志。日志中的 `epoch` 从 0 开始。历史 B 和 B+C 的数字来自项目实验记录 §11.5，按其原始精度引用。[前两轮指标](epochs-1-2.csv) · [后 98 轮指标](epochs-3-100.csv)

- 同看第 88 轮，C 的短窗 MAE 优势从历史表里的 0.387° 缩到 0.022°（约 0.35%）。各自取最佳 checkpoint 时，B-match 低 0.088°，约为历史 B+C 的 1.37%。这次结果表明 B 在 0.5 秒窗内可以达到历史 B+C 的水平。
- B-match 的验证 MAE 从第 2 轮的 8.525° 降至第 94 轮的 6.356°。第 100 轮回升了 0.179°，约 2.8%，最低 loss 和最低 MAE 都出现在第 94 轮。
- 两次运行共享学习率、后期全局 batch size 3,456、100 轮预算和短窗长度。历史 B+C 使用三卡 DDP，最终配置每卡 1,152，首段配置每卡 1,024，期间还有 batch 调整。B-match 使用单卡并调整了 encoder chunk size。这是单种子、近似匹配的对照，0.022° 的差距没有跨种子不确定性估计。[历史 B+C 配置](https://github.com/chilliiillll/emg2pose_hand2.0/blob/f6251454f831f3ee2543e835f6c3ad56de43a0b8/outputs/round1/bc_gru1_lr3e-4/config.json) · [历史 B+C 起始配置](https://github.com/chilliiillll/emg2pose_hand2.0/blob/f6251454f831f3ee2543e835f6c3ad56de43a0b8/outputs/round1/bc_gru1_lr3e-4/.hydra/overrides.yaml)

## 全量长序列测试

B-match 的全量测试已启动。历史 B+C 的 16.009° 和早期 B 的 16.899° 均为官方测试集整段滚动、按帧加权的 MAE。该口径在每段连续有效数据的开头给定真值姿态，此后跨推理块保留 GRU 状态至该段结束。关于长时漂移的结论仍需 B-match 的长序列结果。5 秒重置窗口、按用户等权的历史数字采用另一套评估协议。[历史整段测试实现](https://github.com/chilliiillll/emg2pose_hand2.0/blob/f6251454f831f3ee2543e835f6c3ad56de43a0b8/outputs/round1/bc_gru1_lr3e-4/full_test_resume/run.py)

本次评估使用第 94 轮的 `best.ckpt`，全局更新步 42,696，SHA-256 为 `34ac878354ae19ab56781029e36eb04960fb481a95bfd3a2da2b57b7d6ee4e84`。仓库记录训练配置、指标和 checkpoint 校验值，权重文件保存在实验机器。
