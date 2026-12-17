# 冻结 B 的 0.5 s 与 5 s 配对评估

在仓库根目录用同一份官方数据重算四个模型。全流程无需 TCN、无需重新训练。两张卡各运行一个进程，GPU 0 比较 GRU 短窗与长窗，GPU 1 比较 GPM 短窗与长窗。这里的长短指训练展开。两者的 Tracking 测试窗口均为 5 秒。

## 启动

Python 3.10+，使用已装好对应 CUDA 版 PyTorch 的环境。安装项目依赖后设置以下环境变量，均由运行环境提供。

| 变量 | 含义 |
|---|---|
| WORK | 包含 run5 和 run_gpm5 的目录 |
| SHORT | 包含 gru 和 gpm 两个 0.5 秒实验子目录的目录 |
| DATA | 含 metadata.csv 的官方 HDF5 根目录 |
| OUT | 尚不存在的绝对输出目录，每次启动换新目录 |
| CACHE | P0 的缓存父目录，下有 drives/manifest.json 和编号 NPZ |
| RIDGE | P0.4b 导出的 gate.pt，包含原始门控、缩放系数和岭回归系数 |

四个实验都读取对应子目录下的 checkpoints/best.ckpt。只使用可信的 Lightning 权重。可用 GRU_GPU、GPM_GPU、PYTHON 覆盖默认卡号及解释器。

```bash
bash scripts/run_paired_4090.sh all
```

- `core` 只需 WORK、SHORT、DATA、OUT。运行验证、幅度分析、状态依赖响应、Tracking 和全量连续滚动。
- `controls` 只需 WORK、SHORT、CACHE、RIDGE、OUT。运行驱动交换、±5° 扰动和原 Ridge 闭环对照。
- `all` 一次完成两组。任一进程失败时保留 gru.log、gpm.log 和已完成的分项文件，跳过总表。
- 单项复跑可用 `python scripts/paired_eval.py --help` 查看命令。选用 `--stages interventions` 时仅需缓存，无需 gate.pt。`--limit` 只限制核心数据集，不限制 P0，冒烟结果不得作全量成绩。两个独立目录均完成后可用 `python scripts/compare_paired.py "$OUT"` 重建汇总。

## 阅读结果

1. comparison.csv 每行给出四个模型与差值。short_minus_long 为 0.5 s 减 5 s，gru5_minus_gpm5 为 GRU-5s 减 GPM-5s。误差下降时差值为正，幅度比以 1 为理想值，命中率越高越好。
2. tracking.json 含逐窗口结果、组内逐用户配对差及 95% bootstrap 区间。核查 39,806 个目标窗口的录制名、起点、用户、泛化组和静态首姿误差。cross_decoder.json 比较同展开长度的两种解码器。重跑 5 秒模型若偏离归档组均值超过 0.01°，程序停止汇总并保留明细。
3. validation.json 使用验证集前 200 条，先在录制内取桶均值再对录制等权。另报 200 ms 事件加权结果。保持极差 ≤3°，净伸展或屈曲 ≥20°，起步阈值为真实伸展幅度的 10%。核对 247,109 / 41,271 / 41,626 个事件。配对延迟仅比较各自检出事件的录制均值，需结合漏检率。amplitude.json 包含峰速、逐关节、幅度分档、100 和 200 ms 停稳子集。
4. states.json 沿用食指 MCP 三档自然状态实验。各模型独立匹配最多八组，报告原驱动与共享驱动轨迹，样本可能不同，不能当作逐事件跨模型配对。
5. full.json 在每个有效段开始给一次首姿，首帧不计分。跨模型核对录制、段长度和总覆盖。全量目标为 6,135 条、31,599,444 帧，主指标按帧加权，另列逐录制配对差。
6. swap、perturb 和 ridge 的 short / long 文件只用 P0 score 折。用原 B-match 缓存姿态匹配保持与伸展、快屈供体，分别重建模型隐状态。交换时固定接收姿态序列，保留接收端 GPM 历史，比较自交换、供体及时间置乱，观察 100 ms 响应。扰动后自由递推至 0.1、0.5、1、3 秒。Ridge 从第 11 个预测点可用，比较关闭、固定 30%、满 5 秒开启、渐增和原门控迁移。这里没有重新拟合门控，运动分层采用 P0 的 100 ms 定义。
7. 训练步数相同不等于训练覆盖相同。5 秒训练改变批量、步幅及可用录制，配对区间也不涵盖跨种子波动。

[历史汇总与数据来源](../results/frozen_b_5s/README.md) · [含 TCN 的独立流程](fusion.md)
