# Frozen B / GRU-5s 与 GPM-5s 的驱动消融

本实验只执行 CPU FP32 推理。数据来自 P0 score 折，有效段不跨录制。引用本机 paired-5s-eval 工程及其上层的 run5、run_gpm5、cache5/train、checkpoints/bestb.ckpt、p0/drives。将四个 Python 文件放入工程 scripts 目录，在工程根目录先创建 ../drive_ablation，加载 scripts/autodl_paths.sh，按顺序运行以下命令。

```bash
export OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1
python scripts/drive_mean.py
python scripts/drive_states.py
python scripts/drive_ablate.py mix common hold active
python scripts/drive_stats.py
python scripts/drive_stats.py common
```

## 取样和起点

100 Hz，从各段第 10 个零基下标起每隔 50 帧取一个锚点，保留未来 50 步完整的片段。以真实关节选择样本，无模型预测筛选。供体来自不同录制，在最近 128 个候选中选择初姿 20 关节 RMSE ≤15° 且目标关节差 ≤10° 的最近邻，允许复用。每个模型从真实段首沿原驱动重放，恢复自己的姿态、速度、隐状态和 GPM 驱动历史。每个锚点所有条件从相同快照自由运行。common 对照把两模型干预起点的姿态和速度都换成真实值，保留各自的递推记忆。不同架构的隐藏空间不直接对齐。

## U7

保持片段要求全部屈伸关节 500 ms 极差 ≤5° 且首 100 ms 净变化 ≤2°。伸展供体要求首 100 ms 绝对净变化最大的屈伸关节伸展 ≥10°，选它作目标。922 个保持锚点中 883 个匹配成功，来自 48 条接收录制，120 个不同供体片段。干预后每一帧在 40 维驱动空间按五个比例作线性插值，不钳制后续姿态。alpha=1 代表完整供体输入，不承诺复制供体动作。

主指标 target_deg 是同一时刻 alpha=0 目标角减干预目标角，正值代表额外伸展。raw_extension_deg 是相对干预起始角的伸展量。other_abs_deg 是另外 19 关节相对 alpha=0 轨迹的平均绝对变化。每对用带截距最小二乘拟合 5 档，斜率单位为度/单位 alpha。strict_up_pct 要求相邻四步全部严格增加，不设最小效应量。hit_pct 是满量相对保持额外伸展大于零的比例。比例列为百分数。区间为按接收录制与供体录制分别有放回抽样并将重复次数相乘的双向簇 Bootstrap，2000 次，种子 42。未控制同一用户跨录制相关性，未校正多重比较。

all 按匹配对等权。donor_equal 让每个不同供体片段总权重相同。sustained 是事后检查，供体在 100、200、500 ms 三个时点相对起点均伸展 ≥10°。return 表示供体在 500 ms 回到起点屈曲侧。每个模型都用相同的配对。U7_pairs 中 joint 是从 0 开始的 emg2pose 关节编号。

## U0–U6

active 的 3234 个真实运动锚点含伸展 1511 和屈曲 1723。双方首 100 ms 主运动关节相同，方向相反，幅度各 ≥10°。hold 是 U7 锚点中还能匹配同一目标关节屈曲供体的 679 对，在该子集 U6 代表相对 U7 伸展的反向干预。U0 使用原驱动；U1 重复锚点驱动；U2 使用训练数据估计的 40 维均值，每个训练窗口从 499 个有效驱动位置独立均匀抽两次，共 184834 次，两个抽样均值最大通道差 0.001512；U3 每段独立打乱 50 帧，保留每帧所有通道的对应关系，属于离线干预，可引入后续帧；U4 和 U5 分别从真实历史延迟 5 和 10 帧；U6 换入相反方向供体。U3 随机种子 42。所有干预均在锚点后生效。

MAE 为各时点相对真实姿态的绝对角误差。direction_hit_pct 是目标相对起点与原首 100 ms 动作同向的比例。opposite_effect_pct 指相对 U0 向相反方向偏移的比例，不保证运动实际反向。target_signed_effect 正值表示向相反方向偏移。其他关节变化按每个非目标关节绝对值平均。hold 无原方向，反向设为屈曲。全部指标按事件等权。以上是离线局部干预，不能外推为实时闭环控制表现。
