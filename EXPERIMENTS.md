# L2 Direct 和分层位移探针

在 /root/autodl-tmp/emg2pose_hand 中运行。下列命令各自手动启动，GPU 编号仅作示例。

```bash
CUDA_VISIBLE_DEVICES=0 bash scripts/run_l2.sh
CUDA_VISIBLE_DEVICES=1 ../emg2pose/bin/python scripts/layer_probe.py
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
