# L2 Direct、分层位移探针和 B 输入实验

## 四项队列

在本仓库根目录启动或中断后恢复。队列不会启动或修改 L2。

```bash
../emg2pose/bin/python scripts/run_input_queue.py --detach
cat ../experiments/b_input_queue/status.json
tail ../experiments/b_input_queue/queue.log
```

| 顺序 | 任务 | 启动条件 | 相对 ../experiments 的结果目录 |
|---|---|---|---|
| 1 | 冻结 B-match 探测 F1 至 F4 | CPU，仅用两个计算线程 | layer_probe |
| 2 | C，原始波形加 10 ms MAV | 1 完成且 L2 成功跑完 100 轮 | b_input_queue/2_b_mav |
| 3 | B，逐电极编码和注意力 | 2 训练和验证成功 | b_input_queue/3_b_electrode |
| 4 | D，同时启用两项 | 2、3 均有独立结果 | b_input_queue/4_b_mav_electrode |

第 1 项的表格在 `summary.md`。等待期间队列每分钟检查 L2 的 fit_result.json、两个检查点和训练进程。第 2 至 4 项串行用 GPU 0。队列通过文件锁防止重复运行。关机后需重新执行启动命令。中断后会复用缓存、末轮权重及已完成的评估。L2 提前退出则继续等待，其他阶段失败查看 queue.log 和对应目录的日志。

三组均从头训练，沿用 B-match 的 40 维 sigmoid 驱动、单组 GRU、数据、损失、学习率、种子和两阶段有效批量。微批量 192，前两轮累积 16 次，之后累积 18 次，CUDA 显存不足时可自动减半至 48 并保持有效批量。每组按 val/loss 选最佳权重。只用验证集做诊断。

MAV 使用已标准化的每通道 EMG，在每个 token 末端计算含当前点在内的 20 点平均绝对值，投影到 128 维后与波形特征相加。电极分支用共享线性层独立编码每路 20 点波形，加电极身份嵌入，做双头自注意力，再按电极顺序拼接投影到 128 维。它替换原有跨通道卷积。两种分支都在时间 Transformer 之前。

## 验证指标

各训练目录下的 `validation/summary.json` 与 `b_input_queue/b_match_validation/summary.json` 可直接对照。第 2 项验证时也对已有 B-match 权重计算一次。P0.1 和驱动交换复用归档脚本。交换关注 donor 的目标角度变化、伸展命中率和其余 19 个关节响应，同时检查自交换和乱序对照。不同模型匹配的交换对可能不同。

`motion.json` 用预测轨迹计算诊断指标，按录制取均值。快伸幅度偏差为正表示预测伸展过大。保持段报告姿态 MAE 和 100 ms 预测漂移。以下两项是根据轨迹定义的代理指标。

- 真值 100 ms 最大屈伸位移绝对值至少 10° 为快速动作。预测最大屈伸位移超过 2° 且对应同一手指计为命中。非目标 MAE 统计除真值最大屈伸关节以外 19 个关节的末帧姿态误差。
- 起步取过去 100 ms 屈伸净变化均不超过 2°、未来 100 ms 快速动作的连续候选中首帧。比较目标关节沿真值方向相对各自起点首次越过 2° 的时间，正值为滞后。100 ms 内未越过计入漏检率，不计入时差。

## 单项命令

在 /root/autodl-tmp/emg2pose_hand 中运行。下列命令各自手动启动，GPU 编号仅作示例。

```bash
CUDA_VISIBLE_DEVICES=0 bash scripts/run_l2.sh
CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 ../emg2pose/bin/python scripts/layer_probe.py --device cpu --workers 1 --chunk 256
```

## L2 Direct

模型从头训练，B 的 400 样本历史以 t 为终点，最后一个 128 维 token 与固定首姿拼接，经 128 维 GELU 隐层直接预测下一帧的 20 维绝对角度。第零帧不计分。没有驱动、递归或独立纠偏。GRU 与 GPM 冻结驱动的对照只能用来考察解码器，L2 衡量的是整个方案。

沿用 B-match 的官方划分、训练统计、50 帧短窗、种子 42、BF16、AdamW 和角度及速度损失。第 1 至 2 轮有效批量 3072，之后为 3456，最多 100 轮，按最低 val/loss 选择。单卡默认 MICRO_BATCH=384，梯度累积 8 或 9 次，尾批权重和浮点运算可能与大批量不同。显存不足可改为 192。直接调用 Hydra 配置只使用第二阶段预算。

输出默认在 ../experiments/l2_direct，脚本自动从 last.ckpt 续训。新种子或新实验应换 OUTPUT。默认复用 ../experiments/round1-window-cache 和旧实验的 normalization.json。可覆盖 DATA_ROOT、WINDOW_CACHE、NORMALIZATION，指定空 WINDOW_CACHE 使用原始 HDF5。正式测试默认关闭。

## 位移探针

使用 ../checkpoints/bestb.ckpt 和 results/r1_b_matched/p0_2026-12-15 的固定清单。验证录制按 100、50、150 分别拟合、选正则和评分，跨有效段不拼接。以真值姿态和上一帧位移为基线。F1 为末 patch，F2 为末 token 经 final_norm，F3 和 F4 分别取 sigmoid 前后。每层同时比较当前帧与 t-10 到 t 共 11 帧的拼接特征。目标是 t+10 减 t 的有符号位移。历史拼接使两组 128 维特征的回归输入更宽，层间差异不能直接解释为信息损失。

../experiments/layer_probe/summary.json 中 history_gain 和 current_gain 为按录制平均的 MAE 降幅，正值为改善。f4_minus_archive_deg 应接近零，先核对 641536 帧和 F4 历史增益再解释其他层。各层 JSON 含按录制配对的置信区间。--device cpu 可用 CPU 提取，--chunk 控制前向批量。特征按录制缓存，岭回归在 CPU 上运行。

## 目录

../checkpoints/SHA256SUMS 记录模型副本。../experiments 中旧实验入口链接到 ../archive，r1_b_matched 链接到本仓库归档。保留这些链接目标和缓存。历史脚本中写死的旧绝对路径仅供追溯。
