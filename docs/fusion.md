# GRU / GPM 闭环融合评估

本程序在 P0 的 300 条验证录制上运行。拟合、调参、留出评分各 100、50、150 条。每段仅使用一次真实首姿，之后只输入缓存驱动和模型自身状态。结果与 P1 的前 200 条验证录制和 5 秒测试分开报告。

| 解码器 | 无纠偏 | 固定 30% | 满 5 秒后 30% | 学习门控 |
|---|---|---|---|---|
| Frozen GRU | A | B | C | D |
| Frozen GPM | E | F | G | H |

每行还包含同名的 Ridge 对照（如 ridge_B、ridge_C、ridge_D）。另用原始 B-match 运行 P0.4b 的无纠偏、固定、延迟、渐增及学习门控，单列 original_ridge。为复现旧筛选，这部分仅计至少 12 帧的段。A–H 和对应 Ridge 计全部有预测的段。

## 在服务器运行

在本分支根目录执行。使用可信的 Lightning 检查点。将 TCN 指向 [4090 训练分支](https://github.com/chilliiillll/emg2pose_hand2.0/tree/d07e3f3) 的 best.ckpt。该独立仓库历史只移植了推理层，训练仍在原分支运行。

```bash
export BASE=/root/autodl-tmp
export PAIR="$BASE/emg2pose-gpm-run/outputs/decoder_comparison"
export TCN=/path/to/tcn-m/checkpoints/best.ckpt
export SOURCE="$BASE/checkpoints/bestb.ckpt"
export CACHE="$BASE/experiments/p04_rerun"
python scripts/evaluate_fusion.py \
  --cache "$CACHE" --source "$SOURCE" \
  --gru "$PAIR/gru/checkpoints/best.ckpt" \
  --gpm "$PAIR/gpm/checkpoints/best.ckpt" \
  --tcn "$TCN" --ridge "$BASE/experiments/p04b/gate.pt" \
  --device cpu --batch 16 --epochs 20 --output outputs/fusion/run01
```

路径按服务器挂载调整。也支持 `--device cuda:0`。输出目录必须是新目录，防止覆盖旧实验。程序核对 P0 录制划分、B-match 的 SHA-256 及三套冻结编码器权重。使用原始 0.5 s 对照权重，5 s 训练请另建输出目录。

缓存应含 `drives/manifest.json` 和分录制 NPZ。若需重建，在根目录设置好 DATA、SOURCE 和 CACHE 后运行下列命令。仓库中的脚本使用原归档的 P0 数据划分。已有缓存时跳过。

```bash
PYTHONPATH="$PWD:$PWD/results/r1_b_matched/p0_2026-12-15/source" \
python results/r1_b_matched/p0_2026-12-15/source/scripts/p0.py cache \
  --checkpoint "$SOURCE" --data-root "$DATA" --output "$CACHE" --device cuda:0
```

若需重建旧门控，先检查 [p04b.py](../scripts/p04b.py) 中固定的缓存、源权重及输出路径，避免覆盖已有结果。

## 如何读结果

- TCN-M 使用 61 个连续驱动，从第 61 个预测点（610 ms）开始提供下一帧角度。Ridge 用 11 帧，从 110 ms 开始。历史不足时沿用裸解码器。延迟策略在第 500 个预测点开启，断段后重新计时。两种参考的可用时间不同，建议同时检查 5 秒后误差。
- 各策略独立递推。融合角度回喂下一帧，GPM 同时携带融合位移、内部状态与过去 10 帧驱动。TCN 和 Ridge 只读驱动。拟合 TCN 门控时用裸解码轨迹，输入为分歧及速度的均值、最大值和运行时间。调参集按闭环 MAE 选择 0.01、0.03、0.1、0.3、1 中的缩放系数。
- Ridge 复用原 gate.pt 的岭回归系数、门控和缩放。自适应组比较包含门控迁移差异，判断参考分支的作用优先比较固定和延迟策略。
- summary.csv 按录制等权汇总。MAE 为度，gain 为同解码器裸模型减当前误差，ridge_B_minus_tcn 为 ridge_B 减 B，正值表示 TCN 误差较低。weight 为平均融合权重。区间按录制配对 bootstrap 1,500 次。动作分类沿用 P0.4b 未来 100 ms 屈伸位移，和 P1 的 200 ms 关节事件分开解读。
- results.json 含逐录制计分帧数、分桶结果、调参记录与输入哈希。gru_gate.pt 和 gpm_gate.pt 为新拟合的门控。正式比较前先核对 original_ridge 与历史成绩，以及 A、E 与对应同段裸解码器的轨迹。

## 测试

在 Python 3.11 环境安装 `python -m pip install -e '.[test]'`，执行 `python -m pytest -q tests`。融合测试用真实网络类和合成数据构造临时权重、缓存与录制划分，不需要下载数据集。

## 2026-12-18 冻结 5 秒模型与 TCN-M 正式评估

在 AutoDL 的 tcn-eval 工作树运行 `bash scripts/after_tcn.sh`。本次以本节为准。训练代码为 d07e3f3，GRU-5s 和 GPM-5s 来自 fcf31c7，源 B-match 的 SHA-256 见 recordings.json。训练完成标记出现后复制 best、last、配置、归一化和训练曲线。所有结果写入 results/tcn_m_20261218。重复启动由文件锁保护。保持实例和网络可用，查看 outputs/after.status 和 outputs/after.log。失败后排除原因再运行同一命令。重用已完成阶段仅适用于输入未变的同一实验。

1. 按 P0 原清单准备缓存。未找到历史 gate.pt，本次用 p04b.py 在原 fit/tune 划分重建 Ridge 和旧策略对照，保留系数及复现结果。三套主模型全部冻结。
2. **T1–T7 独立估计**。test.json 单列官方 test。两个模型都不使用首姿，统一从每个连续段第 61 帧计分（首锚点编号 0）。分段时间从首锚点计，0–5 秒不含预热。按帧汇总总 MAE、逐关节、用户和泛化类别 MAE、时段与状态，RMSE 对所有角度取均方根。T7 使用 batch 1，完整 61 窗重算，预热 10 次后测同步 100 次，不含文件读取。显存为进程内 PyTorch 峰值分配，含驻留源模型，非流式增量开销。
3. **T8–T13**。fusion/results.json 中各模型 diagnostics/complement 使用留出验证轨迹共同有效帧。以每帧 20 角 MAE 计算 Pearson、TCN 严格胜率、分状态与运动模型误差分桶，边界 5、10、20、30 度归入左桶。方向正确要求修正向量和真实残差内积为正。Oracle 逐帧取两套完整姿态 MAE 较小者，仅是已生成轨迹的离线选择上限，不回喂真值。样本为空时省略，不当零处理。
4. **A–H 闭环 Tracking**。按上表独立回喂，首姿只初始化一次，断段才重置。D/H 各重新拟合 20 轮。A/E 无纠偏，B/F 固定 30%，C/G 满 5 秒后固定 30%。Ridge 对照沿用重建的旧门控。summary.csv 按录制等权报告各时段及状态误差、权重和配对收益。重点看 10–20 秒的 gain 与 95% 区间，同时看起步和 20 秒以上覆盖。有效或有害比例仅统计实际改变姿态的帧，gain_deg 是本步混合前 MAE 减混合后 MAE，size_deg 为平均绝对修正量。
5. **P1 与保持**。沿用 paired_metrics.py 的 200 ms 屈伸关节窗，按首锚点对齐，不跨断段。独立测试和闭环留出集分别按事件加权。真值净变化至少 ±20° 定义快屈或快伸。报告带符号幅度比、终点 MAE、同向峰速与比值。首次达到真实幅度 10% 的时间差为延迟，未达到计漏检，不计入延迟。保持窗真值极差不超过 3°，报告 MAE、绝对净漂移、预测角标准差和累计绝对位移。另列 P0 的 100 ms 帧状态，快伸、快屈允许不同关节同时满足。
6. **保留条件**。对比长段误差、保持稳定性与快速幅度恢复。另需在优选融合模型上补 U7、U12，确认人工编辑 40 维驱动不会被纠偏抵消。当前成绩不能证明人工可控性。暂不运行 P0.1、P0.8、Drive Swap 和整套 U0–U13。
