# 统一训练与配对评估

从仓库根目录运行。安装依赖用 `python -m pip install -e .`。只加载可信来源的检查点。下文使用 Bash 和服务器上的既有文件。

```bash
E=/root/autodl-tmp/experiments/cpu5s/electrode5
D=/root/nas-public/mzy/emg2pose_data
```

## 模型与训练

逐电极实现来自 19a3a820，启用 electrode_projection。896 ms 使用服务器 e2e896 的 1792 点历史、32 点 patch、56 个 token 和共享投影，GRU-256，双卡 BF16。训练窗口为 500 个 100 Hz 姿态点，首姿已知，499 次更新，首姿不计入误差。选模默认使用 val/mae_deg，保留 last，筛选默认关闭测试集。

```bash
python train.py experiment=e2e896 data.root="$D" data.metadata_file="$D/metadata.csv" normalization_file="$E/gru/normalization.json"
python train.py experiment=electrode5_gru source_checkpoint="$E/gru/checkpoints/best.ckpt" data.root="$D" data.metadata_file="$D/metadata.csv"
```

冻结前端训练 GPM 时改用 experiment=electrode5_gpm。按需添加 loss.event_weighting=true、loss.angle_mae_weight=0.1 或 loss.disp_200ms_weight=0.1。Event 采用 disp200 的 200 ms 位移分档，阈值 5、20、45 度，权重 1、1.5、2、3。端到端续训用 checkpoint=/path/to/last.ckpt 和更大的 trainer.max_epochs。

## C0 至 C3

共用 `config/controls.json` 和 `$E/gru/checkpoints/best.ckpt`。逐电极 GRU-128，冻结前端。使用已有 screen50/train、val 和 pairs.pt，旧缓存缺少权重指纹，请保持原配。新建缓存时选一个新的 E 目录，放好上述检查点，运行 `python -m emg2pose_hand.prepare_controls --root "$E" --data "$D"`。该命令拒绝覆盖 screen50。

| 组 | 自然 | 单调 | 方向 | 选择 | 跨状态 |
|---|---|---|---|---|---|
| C0 | 是 | 0 | 0 | 0 | 0 |
| C1 | 是 | 0.12 | 0 | 0 | 0 |
| C2 | 是 | 0.12 | 0.01 | 0.005 | 0 |
| C3 | 是 | 0.12 | 0.01 | 0.005 | 0.01 |

旧 screen50 的 C0 是原始模型，C1、C2、C3 的目标分别对应新 C0、C1、C2。旧实验权重和匹配规则不同，不能直接换名作新结果。P2 参考实现见 657d8901。自然运动损失覆盖整个窗口。干预预热 600 ms，混合比例从 0 到 1 每档 0.25，监督 100 和 200 ms。单调间隔 0.1 度，方向要求随比例线性增至 1.5 度，选择性惩罚其他四指平均绝对响应。

所有干预组使用相同的可匹配样本池。同一供体、目标关节和方向下选择姿态 RMS 差最大的另一个静止窗口，至少相差 3 度。C3 对两个预热状态输入相同的未来序列，比较各自相对零档的 20 关节响应，以平均绝对差作损失。阈值和新增系数是本版默认值，尚未调参。

```bash
python train.py controls C0 --root "$E" --device cuda:0
python train.py controls C1 --root "$E" --device cuda:1
python train.py controls C2 --root "$E" --device cuda:2
python train.py controls C3 --root "$E" --device cuda:3
```

各组可独立运行。完整缓存常驻设备，仅浮点缓存约 11.4 GiB。每轮更新 outputs/controls/组名/last.pt，原命令追加 --resume 可从完整轮次恢复。best.ckpt 供统一评估。训练与测试分开执行。

## 配对报告

```bash
python evaluate.py compare "$E/gru/checkpoints/best.ckpt" "$E/gpm/checkpoints/best.ckpt" "$E"/e2e896/checkpoints/best*.ckpt --root "$D" --device cuda --output outputs/models.json
python evaluate.py compare outputs/controls/{C0,C1,C2,C3}/best.ckpt --root "$D" --device cuda --output outputs/controls.json
```

快速检查可加 --limit 2 --calibration 8。paired-v1 按路径排序，每条测试录制取第一个合格的 500 点窗口，首姿位于有效段起点加 399 个采样点，长历史用段首 EMG 左填充。之后自由展开。按关节自身起点计算位移，每个滑动 200 ms 窗口选末端绝对位移最大的屈伸关节，达到 10 度计为事件。预测沿真值方向未过 2 度记漏检。延迟为首次达到 2 度的预测时间减真值时间，单位 ms，漏检不计延迟。

训练集前 128 条合格录制用于拟合各模型的平均雅可比岭逆。五指双向命令范数 0.25，持续 100 ms，统计 100 和 200 ms 的方向命中和串扰。五档混合取校准集中 600 至 700 ms 快伸最大的供体，持续 200 ms。供体不足 10 度时 donor 为 null，省略混合指标。此处为统一控制探针，历史 U7 多供体和 U12 留一录制协议保留在 scripts 下，不混合汇总。

JSON 的 rows 为录制逐模型结果，summary 对各指标取所有模型有值的录制等权平均。相对首个模型计算差值和 95% 分位区间，按录制配对重采样 2000 次，种子 42。

## 驱动编辑

```python
from emg2pose_hand.intervention import edit_drive
edited = edit_drive(drives, channel=14, mode="gain", value=1.5, start=60, steps=10)
prediction = model.decoder(edited, q0)["angles"]
```

通道从 0 计数。支持 gain、freeze、suppress、replace。原张量保持不变，撤销时直接复用 drives。
