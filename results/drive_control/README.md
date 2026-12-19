# 驱动实验归档

[原版脚本运行说明](../../docs/U7-U12.md)给出执行顺序。这里保留本机输出，重跑时使用独立目录，以便和这些基准比较。

| 实验 | 结果 | 比较方法 |
| --- | --- | --- |
| U0–U7 | [单调性](drive_ablation/U7_summary.csv) · [逐对明细](drive_ablation/U7_pairs.csv) · [原始说明](drive_ablation/README.md) | 按相同 subset 和 ms 对比斜率、严格单调率。共同样本见 U7_common.csv |
| U8–U13 | [单指选择性](control2/U12.csv) · [原始说明](control2/README.md) | 对齐 ms、source、method 和 finger 后比较目标占优率和其他手指响应 |
| P2 | [汇总](control2/P2.csv) · [分种子](control2/P2_seeds.csv) | control2 根目录的训练曲线对应 42，子目录对应 43 和 44 |

原始 SHA256SUMS 记录本机实验文件及外部权重指纹，部分路径只适用于原始布局。原始 pack.py 依赖本机权重和数组，不能单靠本归档打包。原 run.sh 对应仓库 scripts/run_u_control.sh。

[AutoDL 5 秒辅助脚本](../../scripts/autodl_5s/)按本机工作区相对路径保存，依赖独立训练工程 emg2pose_hand、原数据路径和 GPU 配置。使用前核对绝对路径和设备。仓库 scripts 下另有配对评估、缓存准备和报告合并脚本。
