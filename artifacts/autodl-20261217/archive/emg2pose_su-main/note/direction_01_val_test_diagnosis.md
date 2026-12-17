# 方向 1：诊断 val→test 分布偏移

日期：2026-04-24

## 问题背景

所有实验的 test_mae 比 val_mae 差 20~25%，且该 gap 与训练策略无关。需要诊断这是数据划分的结构性原因，还是其他因素。

## 数据划分结构

通过分析 `metadata.csv`，发现 val 和 test 的划分逻辑**根本不同**：

| Split | 样本数 | generalization 类型 | 含义 |
|-------|--------|---------------------|------|
| train | 17,136 | `none` | 158 个非 held-out 用户的所有数据 |
| val | 1,618 | `user` | held-out 用户做**训练中见过的手势** |
| val | 332 | `user_stage` | held-out 用户做**训练中未见过的手势** |
| test | 2,172 | `user` | held-out 用户做**训练中见过的手势** |
| test | 3,539 | `stage` | **非 held-out 用户做训练中未见过的手势** |
| test | 456 | `user_stage` | held-out 用户做**训练中未见过的手势** |

**核心差异**：test 集包含 3,539 个 `stage` 类型样本（6 种 held-out 手势，占 test 的 57.4%），这些手势在训练中从未出现过。val 集不包含任何 `stage` 类型样本。

6 种 held-out 手势：
- CountingUpDownFaceSideAway (702 samples)
- CountingUpDownFingerWigglingSpreading (324 samples)
- FingerFreeform (703 samples)
- HandOverHandCountingUpDownFingerWigglingSpreading (846 samples)
- HookEmHornsOKScissors (710 samples)
- ShakaVulcanPeace (710 samples)

val 和 test 的用户完全不重叠（15 vs 20+158+20 个不同用户）。

---

## 诊断结果

使用 `scripts/eval_by_generalization.py` 对 run_019 的 best checkpoint 进行分 generalization 类型评估：

### 分 generalization 类型指标

| generalization 类型 | 样本数 | mae | fingertip (mm) | landmark (mm) | vel | jerk |
|---------------------|--------|-----|-----------------|----------------|-----|------|
| `user` | 2,172 | **0.1339** | **16.58** | **10.21** | 0.386 | 0.0045 |
| `stage` | 3,539 | 0.1966 | 25.74 | 15.34 | 0.591 | 0.0072 |
| `user_stage` | 456 | 0.1923 | 26.00 | 15.52 | 0.581 | 0.0071 |

### 与 val 指标对比

| 指标 | val (run_019) | test `user` | test `stage` | test 整体 |
|------|---------------|-------------|--------------|-----------|
| mae | 0.1447 | **0.1339** | 0.1966 | 0.1763 |
| fingertip | 18.34 | **16.58** | 25.74 | 22.86 |
| landmark | 11.18 | **10.21** | 15.34 | 13.73 |

---

## 关键发现

### 1. val→test 退化完全来自 held-out 手势

- test `user` 类型（未见过的用户做已见过的手势）的 mae=0.1339，**甚至优于** val 的 0.1447
- test `stage` 类型（已见过的用户做未见过的手势）的 mae=0.1966，比 `user` 类型差 **46.8%**
- `user_stage` 类型（未见过的用户做未见过的手势）的 mae=0.1923，与 `stage` 类型接近

### 2. 手势类型是泛化的决定性因素

模型对已见过的手势类型泛化良好（mae=0.1339），但对 6 种 held-out 手势严重退化（mae=0.1966）。这说明：
- EMG→手势的映射是**手势特定**的，不同手势的 EMG 模式差异很大
- 模型没有学到"通用"的手势解码能力，而是记住了训练中见过的手势的 EMG 模式

### 3. val_mae 才是公平的泛化指标

由于 val 集只包含 `user` 和 `user_stage` 类型（不包含 `stage`），且 test `user` 类型的 mae=0.1339 与 val 的 0.1447 量级一致，说明：
- **val_mae 是衡量"泛化到新用户做已知手势"的公平指标**
- **test_mae 被 held-out 手势严重拉低**，不是衡量模型真实能力的好指标
- 之前所有实验的 val→test 退化（20~25%）都可以用这个结构性差异解释

### 4. 加权验证

test 整体 mae 的加权计算：
- (2172 × 0.1339 + 3539 × 0.1966 + 456 × 0.1923) / 6167 ≈ 0.173
- 实际 test_mae = 0.1763，吻合

---

## 对后续实验的影响

### 评估指标选择

| 指标 | 含义 | 建议用途 |
|------|------|----------|
| val_mae | 泛化到新用户做已知手势 | **主要优化目标** |
| test_mae (整体) | 被 held-out 手势拉低 | 不建议作为优化目标 |
| test `user` mae | 与 val_mae 可比 | 验证 val→test 一致性 |
| test `stage` mae | 泛化到未见手势 | 长期改进方向 |

### 下一步改进方向

1. **短期（提升 val_mae）**：继续优化架构和训练策略，目标是 val_mae < 0.13
2. **中期（提升 test `stage` mae）**：
   - 数据增强：让模型对 EMG 模式的变化更鲁棒
   - 手势无关特征：学习不依赖于特定手势的 EMG→姿态映射
   - 元学习 / few-shot：让模型快速适应新手势
3. **长期**：修改数据划分，将部分 held-out 手势加入训练集，减少 held-out 手势数量

---

## 附录：评估命令

```bash
# 对 run_019 进行分 generalization 类型评估
CUDA_VISIBLE_DEVICES=1 mamba run -n emg2pose2 python scripts/eval_by_generalization.py \
  --checkpoint train_result/run_019/checkpoints/best.ckpt \
  --data_location ~/emg2pose_data \
  --window_length 11790 \
  --gpu_id 0
```
