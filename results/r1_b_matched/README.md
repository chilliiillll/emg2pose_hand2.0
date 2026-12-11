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

2026-12-12 完成。覆盖官方测试集的 6,167 个录制，计入 31,599,444 帧。每段连续有效数据从真值姿态初始化，之后连续预测，跨推理块保留状态，初始化帧不计分。指标按帧加权。[汇总与各关节指标](test_summary.json)

| 测试分组 | 计分帧数 | MAE ↓ | RMSE ↓ |
| --- | ---: | ---: | ---: |
| 全量 | 31,599,444 | **15.317°** | **22.177°** |
| 新动作阶段（stage） | 18,502,192 | 16.314° | 23.335° |
| 新用户（user） | 10,695,916 | 13.387° | 19.736° |
| 新用户与新动作阶段（user_stage） | 2,401,336 | 16.230° | 23.279° |

按历史项目记录 §11.5 使用的同口径，B-match 比 B+C88 的 16.009° 低 **0.692°（4.3%）**，比旧 B97 的 16.899° 低 **1.582°（9.4%）**。这个排序反转说明，历史 B97 与 B+C88 的差距对训练设置敏感。现有对照仍混有训练实现差异，无法单独归因到 C。全量 MAE 混合了不同长度的有效片段，按预测时长分桶才能进一步判断误差随时间增长的差异。[历史整段测试实现](https://github.com/chilliiillll/emg2pose_hand2.0/blob/f6251454f831f3ee2543e835f6c3ad56de43a0b8/outputs/round1/bc_gru1_lr3e-4/full_test_resume/run.py)

## 5 秒窗口测试

取连续有效片段内互不重叠的 500 帧窗口，共 36,768 窗、178 位用户、18,347,232 个计分帧。B-match 和保持首帧姿态的静态基线使用同一窗口，排除首帧后计分。[5 秒测试汇总](test_results.5s.json)

| 口径 | B-match MAE ↓ | 静态首帧 MAE ↓ | B-match 降幅 |
| --- | ---: | ---: | ---: |
| 用户等权 | **14.330°** | 14.873° | 0.542°（3.6%） |
| 帧等权 | **13.283°** | 13.697° | 0.413°（3.0%） |

同窗口的静态对照显示，B-match 平均优于保持首姿，178 位用户中有 116 位的 MAE 更低。历史 B+C88 的 14.501° 来自官方参考窗口网格（39,806 窗），两次 5 秒结果的窗口划分不同，直接相减无法衡量模型差距。[历史 5 秒窗口实现](https://github.com/chilliiillll/emg2pose_hand2.0/blob/f6251454f831f3ee2543e835f6c3ad56de43a0b8/outputs/round1/bc_gru1_lr3e-4/test_5s_table5/run.py)

## 复现

两套测试均使用第 94 轮的 `best.ckpt`，全局更新步 42,696，SHA-256 为 `34ac878354ae19ab56781029e36eb04960fb481a95bfd3a2da2b57b7d6ee4e84`。权重文件保存在实验机器。已解析的配置中，`<DATA_ROOT>`、`<RUN_OUTPUT>` 和 `<WINDOW_CACHE>` 对应所在机器的目录。[训练完成记录](fit_result.json) · [训练吞吐量基准](benchmark.json)

将本目录的 `source/` 文件按相对路径覆盖到训练代码基线。长序列测试读取官方 HDF5，使用 256 帧推理块、64 个录制一批和 6 个读取线程。5 秒脚本使用 `prepare_window_cache.py` 生成的测试缓存和该 checkpoint 对应的归一化统计。[训练代码基线](https://github.com/chilliiillll/emg2pose_hand2.0/tree/f6251454f831f3ee2543e835f6c3ad56de43a0b8) · [整段评估脚本](source/evaluate.py) · [5 秒评估脚本](source/evaluate_5s.py)

```bash
python evaluate.py --checkpoint "$CHECKPOINT" --data-root "$DATA_ROOT" \
  --split test --device cuda --chunk-steps 256 --batch-sessions 64 --read-workers 6 \
  --output test_results.json
python evaluate_5s.py --checkpoint "$CHECKPOINT" --data-root "$DATA_ROOT" \
  --cache "$WINDOW_CACHE" --output test_results.5s.json
```
