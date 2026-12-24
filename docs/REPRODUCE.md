# CPU 验证和重跑清单

装好依赖后，在仓库根目录运行 `sh scripts/check_cpu.sh` 可一次执行归档校验、编译和下列测试。

从仓库根目录使用 Python 3.11。先按运行平台安装 PyTorch，再安装项目和研究依赖。

```bash
python -m pip install -e '.[research]'
python scripts/snapshot.py
CUDA_VISIBLE_DEVICES='' python -m unittest discover -s tests
python research/electrode5/screen50/test_history_grid.py
PYTHONPATH=research/disp200 python research/disp200/scripts/test_drift.py
```

论文入口还需原始数据、预训练权重、缓存和官方 P6/upstream。见 [原环境说明](../research/RESULT_PROVENANCE.md)。禁止混用不同版本的同名模块。下面的分类按指标和实际调用路径划分。

## 必须重评

| 使用条件 | 操作 |
|---|---|
| 使用 four、旧 896 缓存或 unified compare 的短历史对照 | 从真实历史重新生成缓存、校准并配对重评。不要将旧 compare 输出当作修正版 |
| 使用多段 drive_hook 或 horizon 漂移 | 重放受影响的干预，按段从预测重算漂移。单段且无 hook 的普通推理不受行号影响 |
| 使用 disp200 Tracking 插值 MAE | 从预测按采样时刻重算。mae_deg 为对齐值，legacy_mae_deg 为原插值值。参考路径末 19 点保持最后姿态，原生网格指标不变 |
| G8 E 名义时长 | 重新运行自适应臂，检查截止帧跳变。中指主动维持仍须单独标注 |
| G2/G3 若论文报告目标保持 | 从轨迹另算中指相对负十度目标误差。原 target_error 只说明相对自然轨迹的偏差 |
| P6 若要主张控制器对未见用户泛化 | 排除旧标定重合用户或按训练用户重新标定和评估。不能直接沿用旧控制器结果 |

## 必须重训

当前没有证据要求整批重训。若要给出严格隔离的 P6 旧 Local4 对照，且旧拟合使用测试用户，须在训练用户上重新拟合控制器或改用独立训练版本。若确认训练输入来自受影响的填充缓存，则仅重训直接消费该缓存的模型和依赖其输出的下游模型。单独的插值或评分变更无需重训编码器。

## 无需因本次改动重跑

历史归档、原始权重、未使用改动路径的基线、原生时间网格 MAE 以及仅重新整理的 P10 表。P7 至 P11 不作整体豁免，须按实际权重和缓存来源判断。缺少运行清单的结果保留历史标签。

新版结果写入独立目录 results/verified/实验名/提交号，记录命令、依赖版本、权重与缓存校验值、用户列表、随机种子、有效帧数、单位和基线版本。没有完成复现前不要覆盖历史表。
