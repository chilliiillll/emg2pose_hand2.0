# emg2pose_hand · 肌电驱动虚拟手

> 论文复现实验请先阅读 [评估协议](PAPER.md)。旧 P6 结果、控制器标定结果和训练速度需要重新测量。

[CPU 复核报告与重算结果](results/verified/cpu_audit/README.md)

[实验与分支索引](experiments/README.md) · [复现和重跑清单](docs/REPRODUCE.md) · [权重位置](experiments/archive/weights.tsv)

[GLMD 和 P6 至 P11 研究脚本](research/electrode5/screen50) · [代码修改与历史结果来源](research/RESULT_PROVENANCE.md)

从 16 路腕部肌电生成 40 维可编辑驱动，预测 20 个手部关节角度。`main` 收录基线代码和实验汇总。复现某次训练时，使用下表对应版本的代码及配置。

| 研究问题 | 直接查看结果 | 复现入口 |
|---|---|---|
| B-match 基线与长段跟踪 | [R1](results/r1_b_matched/README.md) · [P0 诊断](results/r1_b_matched/p0_2026-12-15/README.md) | [训练配置](config/experiment) |
| MAV、逐电极与联合前端 | [测试集 Tracking](results/b_input_20261218/test_tracking.json) | [前端实验与权重][front] |
| 冻结 B 后，GRU 和 GPM 展开 0.5 或 5 秒 | [274 项配对指标](results/paired_5s/20261217/comparison_all.csv) | [评估方法][paired] · [权重与校验][weights] |
| 人工编辑驱动能否定向控制手指 | [U7 单调性](results/drive_control/drive_ablation/U7_summary.csv) · [U12 单指](results/drive_control/control2/U12.csv) · [P2 微调](results/drive_control/control2/P2_gain.csv) | [U0–U13 与 P2][drive] |
| TCN-M 与 Ridge 能否改善跟踪 | [A–H 融合](results/tcn_m_20261218/fusion/summary.csv) | [融合方法][fusion] · [独立分支测试][test] |
| 融合后还能否编辑驱动 | [U7 与 U12 配对对照](results/fusion_u7_u12_20261219/comparison.csv) | [统计与复现][control] |

**[全部分支与版本索引](EXPERIMENTS.md)** · [安装与检查](#安装与检查) · [数据与训练](#官方数据与训练)

Tracking 每 5 秒重新提供首姿，长段滚动只在连续段开头提供首姿。U7 和 U12 测量人工编辑驱动后的响应。比较模型时请使用同一组评估窗口和聚合方式。

[front]: https://github.com/chilliiillll/emg2pose_hand2.0/tree/19a3a820b6c81e13e0f41f1652af8e0294a2a383/results/b_input_20261218
[paired]: https://github.com/chilliiillll/emg2pose_hand2.0/blob/085f2ef7f349cbb834196428c5e392515e3de3e6/docs/paired_5s.md
[weights]: https://github.com/chilliiillll/emg2pose_hand2.0/blob/fcf31c714069012ebf6f260cc9f9a6ee0a114771/WEIGHTS.md
[drive]: https://github.com/chilliiillll/emg2pose_hand2.0/tree/657d89016f3798bf74ddd54534d67fdbe4376827/results/drive_control
[fusion]: https://github.com/chilliiillll/emg2pose_hand2.0/blob/ecd0c1171d60ec7d84fd0536855a446fdc7e9f50/docs/fusion.md
[test]: https://github.com/chilliiillll/emg2pose_hand2.0/blob/ecd0c1171d60ec7d84fd0536855a446fdc7e9f50/results/tcn_m_20261218/test.json
[control]: https://github.com/chilliiillll/emg2pose_hand2.0/tree/92db76adf68ff2ed98fad65583465be7cce74e87/results/fusion_u7_u12_20261219

## 基线代码

用 emg2pose 数据集比较 CNN＋MSK、CNN＋GRU、实验三的 CNN＋激活记忆＋GRU，以及共享读出（B）和逐控制单元修正（B＋C）的因果 Transformer＋GRU。默认实验是 CNN＋MSK。

```text
官方 CSV 数据划分
    ↓
2 kHz、16 通道原始 EMG → 训练集逐通道标准化
    ↓
过去 200 ms 的 CNN 输入窗 → 40 路虚拟肌肉激活 [0, 1]
    ↓
Hill 肌肉力 → 带符号力臂 → 20 维关节力矩
    ↓
惯量、阻尼、被动恢复力矩 → 数值积分 → 角度与角速度
```

参考本机 `emg2pose_su-main/emg2pose_su-main` 的官方 HDF5 数据契约、20 维关节顺序，以及 `train.py`、`compare_runs.py`、`visualize_session.py` 入口习惯。新项目独立实现数据和训练逻辑，可在此基础上替换 encoder。

## 与论文的关系

Baseline 参考 Heng 等的 [Physiologically Constrained Musculoskeletal Neural Network for Multi-DoF Joint Kinematics Estimation from Partially Observed sEMG](https://arxiv.org/abs/2606.07476)，尤其是 Fig. 1 和 §II。这里明确采用以下适配。

| 项目 | 论文 | 本项目 |
| --- | --- | --- |
| 输入 | 特定肌肉的 MVC 归一化包络，250 Hz | 手环 16 通道原始波形，2 kHz，训练集均值/标准差 |
| CNN | Conv 32/64、kernel 5、ReLU、dropout、全局池化、残差 FC128、sigmoid | 沿用该结构，每个时刻读取过去的原始 EMG 窗口 |
| 运动对象 | 腕屈伸和桡/尺偏，2 DoF、6 块肌肉 | 官方标签中的 20 个手指 DoF，每 DoF 两个相反方向的集总肌肉单元 |
| 肌骨几何 | 特定肌肉与 OpenSim 几何 | 固定正负力臂、刚性肌腱、零羽状角、独立关节惯量 |
| 可训练力学参数 | 多种肌肉参数 | 有界最大等长肌力 Fmax |
| 损失 | 角度/速度、肌肉协同、解剖趋势 | 角度与差分角速度监督 |

这是一套论文启发的手部适配 baseline。40 个虚拟单元及其默认参数是建模假设，尚无解剖学验证。手环电极缺少已验证的逐肌肉对应，训练配置因此仅使用角度和速度损失。未来有可靠肌肉观测与对应关系后，才有依据增加论文里的肌肉协同和解剖趋势约束。

模型直接估计激活 a。兴奋度 u、内部激活 a、肌肉力 F 在含义上需要区分。本 baseline 的网络输出接口是 a，神经驱动 u 尚未单独建模。仅凭关节角度监督得到的 a 是潜在激活估计，角度准确率无法单独验证其生理真实性。

## 安装与检查

推荐 Python 3.10 以上。在项目根目录执行。

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e .
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe train.py experiment=smoke hydra.run.dir=outputs/smoke
```

当前本机 `.venv` 使用已有 `emg_hand` 环境的 PyTorch、NumPy、h5py，并独立安装 Hydra 与 Lightning。该环境用于 CPU 检查。复制项目到其他机器时按以上步骤重新安装。

`experiment=smoke` 在本次输出目录内生成独立的合成 train/val/test HDF5 文件，完整经过标准化、切窗、训练、保存检查点和会话评估。合成结果只用于检查程序能否运行。

## 官方数据与训练

使用 emg2pose 提供的 HDF5 文件和官方 metadata CSV。这里保留 CSV 的 `filename`、`split` 和 `generalization` 字段。`split` 必须是 `train`、`val`、`test`。CSV 中出现的所有文件都需要能在数据根目录下找到。文件名可包含 `.hdf5` 后缀。

```text
D:/datasets/emg2pose/
    metadata.csv
    <session_a>.hdf5
    <session_b>.hdf5
    ...
```

```powershell
.\.venv\Scripts\python.exe train.py data.root=D:/datasets/emg2pose data.metadata_file=metadata.csv
```

### CNN＋GRU 直接输出关节角

使用与 MSK 相同的官方划分、训练集标准化、采样间隔、角度及差分角速度损失。在服务器的仓库目录中执行以下命令，将数据路径替换为实际路径；对照实验沿用原运行的 batch size、设备数和其他训练设置。

```bash
python train.py experiment=cnn_gru data.root=/path/to/emg2pose data.metadata_file=metadata.csv hydra.run.dir=outputs/cnn-gru
```

第 k 帧，GRU 读取 40 维激活 `a[k]`、20 维姿态 `q[k]` 和隐藏状态。线性层从更新后的隐藏状态直接读出 `q[k+1]`（弧度）。首帧使用真实姿态，隐藏状态从零开始；之后姿态采用模型自己的预测。默认隐藏维度为 128，可用 `model.decoder_kwargs.hidden_size` 调整。CNN 与 GRU 共同训练。40 路信号在该模型内是可干预的潜在通道，其关节作用方向由训练学习。

可先用合成数据验证训练、检查点重载、整段评估及通道干预。以下示例将第 0 路激活在第 10 至 14 个输出帧乘以 0.5。第 10 帧的激活最早影响第 11 帧的角度。

```bash
python train.py experiment=smoke decoder=gru hydra.run.dir=outputs/smoke-gru
python inspect_activation.py --checkpoint outputs/smoke-gru/checkpoints/best.ckpt --prediction outputs/smoke-gru/predictions/synthetic_test.npz --channel 0 --start 10 --duration 5 --factor 0.5 --output outputs/smoke-gru/intervention.png
```

分析真实验证录制时，分别用两个模型的检查点对同一 `--split val` 运行下文的 `evaluate.py`。用 GRU 的 `--save-predictions` 生成 NPZ 后，干预脚本从共同的预测姿态和隐藏状态分支，只改变指定的激活通道。图中显示原始和干预后的激活、关节轨迹及角度差。可用 `--run-id` 指定连续片段，`--start` 相对于该片段首帧从零计数。此实验衡量模型内部响应。

### 实验 3 · CNN＋激活记忆＋GRU

CNN 从截至当前的 200 ms EMG 窗口输出 40 路驱动 `u[k]`。每个通道学习一个跨时间、跨录制共享的更新系数 `alpha = sigmoid(logit)`。第 k 帧先计算 `a[k] = a[k-1] + alpha * (u[k] - a[k-1])`，GRU 再根据 `a[k]`、`q[k]` 和隐藏状态输出下一帧的绝对关节角。每个训练窗或验证录制的连续有效段都从 `a[-1] = 0` 开始，整段评估时分块接续激活记忆。40 个系数默认从 0.5 开始，随 CNN 和 GRU 一起接受原有角度及差分角速度损失的梯度。直接传递驱动的对照是 `experiment=cnn_gru`。

在服务器上，复用上一次 CNN＋GRU 的种子、batch size、设备数、精度和训练轮数，使用新的输出目录。下面的命令先做验证集评估。`DATA` 是数据根目录，`META` 是实际元数据文件名。

```bash
python train.py experiment=cnn_gru_activation_memory data.root="$DATA" data.metadata_file="$META" evaluation.after_fit=false hydra.run.dir=outputs/exp3
python evaluate.py --checkpoint outputs/exp3/checkpoints/best.ckpt --data-root "$DATA" --metadata "$META" --split val --device cuda --output outputs/exp3/val.json --save-predictions outputs/exp3/val_predictions --prediction-session "$SESSION"
```

`SESSION` 填写此前验证录制在 metadata 的完整 `filename`。要保存五条录制，可重复传入五个 `--prediction-session`。此选项只筛选保存的 NPZ，验证指标仍覆盖全部可评分录制。指定录制时，NPZ 在输出目录内沿用 HDF5 的相对路径，后缀改为 `.npz`。评估 JSON 的 `activation_memory.alpha_by_channel` 按零起始的通道编号保存学习到的 40 个系数。用相同的 `--split val` 也评估原 GRU 检查点，即可用 `compare_runs.py` 比较两份验证报告。

在原例的同一验证录制中，设 `PRED` 为新模型生成的对应 NPZ 路径，复用连续段 252 和原来的时间窗。第 147 帧起衰减通道 3 的驱动 20%，持续 20 帧（200 ms），观察无名指 MCP 屈伸（自由度 13）。

```bash
python inspect_activation.py --checkpoint outputs/exp3/checkpoints/best.ckpt --prediction "$PRED" --run-id 252 --channel 3 --start 147 --duration 20 --factor 0.8 --joint 13 --output outputs/exp3/drive3-ring-mcp.png
```

图中依次显示原始与干预的驱动、滤波后的激活、关节角以及两条预测的角度差。将 `--factor` 改为 `1.0` 并指定另一张输出图即可检查原值重放。评价时把整段验证 MAE 与同一伸展窗口中的角度幅度和响应时间分别记录。重新训练后，相同通道编号的功能对应关系需要通过干预再检验。

在 CPU 上快速检查训练和评估入口可运行 `python train.py experiment=smoke decoder=gru_activation_memory hydra.run.dir=outputs/smoke-memory`。

### Transformer＋GRU 的 B 与 B＋C 实验

默认每帧读取过去 200 ms 的 16 路 EMG，按时间切成 20 个 10 ms 片段，每片包含 16 × 20 个原始值。波形片段投影到 128 维，经两层四头 RoPE 因果自注意力编码。

| 实验 | 当前驱动的计算 |
| --- | --- |
| `transformer_b_gru` | 用最后一个时间 token 生成 K 个分数 b，输出 u = sigmoid(b)。 |
| `transformer_bc_gru` | 沿用 B，并为每个控制单元用一个独立 query 读取整个历史 token 序列，经共享标量读出得到修正 r，输出 u = sigmoid(b + r)。 |

两版均以合并后的 K 路驱动作为 EMG 进入虚拟手的唯一入口。训练集标准化、全段自由滚动及监督损失与 CNN 实验一致。默认使用 4 组 GRU，总隐藏维度为 128，每组为 32。每组学习读取 K 路控制的组合，并接收上一帧的同一手姿，由组合后的状态预测 20 个角度。驱动数量 K 和状态组数可分别设置。K 默认取关节数的两倍，在本数据集上为 40。

服务器训练示例如下，其中 `DATA` 和 `META` 分别为数据根目录和官方元数据文件名。

```bash
python train.py experiment=cnn_gru model.gru_groups=4 model.num_drives=40 data.root="$DATA" data.metadata_file="$META" hydra.run.dir=outputs/cnn-group4
python train.py experiment=transformer_b_gru model.num_drives=40 data.root="$DATA" data.metadata_file="$META" hydra.run.dir=outputs/transformer-b
python train.py experiment=transformer_bc_gru model.num_drives=40 data.root="$DATA" data.metadata_file="$META" hydra.run.dir=outputs/transformer-bc
```

三行都用四组后端。与此前单 GRU 实验比较时，可在 Transformer 命令中添加 `model.gru_groups=1`。修改 `model.num_drives=16` 可训练 16 路版本。两版 Transformer 的累积层默认关闭；若实验三选中累积层，可在上述三个命令中统一设置 `model.activation_memory=true`，每路驱动经一个可学习的系数累积后再进入 GRU。每组实验使用独立的输出目录，保持相同的 K、状态组数、累积开关、训练预算和种子。评估和通道干预沿用上文的 `evaluate.py` 和 `inspect_activation.py`。

### 固定 B 的 40 路驱动，比较两个 decoder

`fixed_b_gru` 从同一个已训练的 B＋单 GRU 检查点初始化两组。两组沿用检查点的训练集归一化，冻结整个 encoder 并关闭其 dropout；原 GRU 和角度输出层在两组中都允许继续训练。实验组多一个 32 维逐关节注意力分支：更新后的 GRU 隐状态、当前姿态与关节身份生成 Q，当前 40 路驱动提供 key 和 value。分支输出 20 个角度修正量，与原 GRU 的绝对角度相加。修正层从零初始化，因此两组开始训练时输出一致。

在服务器的仓库目录运行。将路径替换为实际位置，数据使用原 B 训练时的路径和训练划分。

```bash
export B_CKPT=/path/to/round1/b_gru1/checkpoints/best.ckpt
export DATA=/path/to/emg2pose
export META=metadata.csv
ELECTRODES=on bash scripts/compare_fixed_b.sh
```

- **开启电极间注意力**：脚本先冻结旧 B 和 GRU，只训练一个前端残差分支。每个 10 ms 片段先逐电极投影，加入电极身份，在 16 个电极之间做注意力，再汇聚并加回 B 的时间 token。随后，两组都从同一个 `adapter/checkpoints/best.ckpt` 启动，固定这套前端。同一输入产生相同驱动。
- **关闭电极间注意力**：运行 `ELECTRODES=off bash scripts/compare_fixed_b.sh`，直接用原始 B 检查点启动两组。开关改变前端，40 路驱动的一致性是在**同一开关设置内**比较。
- **输出**：默认写入 `outputs/fixed-b-electrodes-on` 或 `outputs/fixed-b-electrodes-off`。每组输出 `gru/val.json` 和 `gru_qkv/val.json`，脚本会比较最佳检查点在整个验证集自由滚动所得的 MAE、RMSE、R²。重复实验用 `OUT=新目录`。测试集可待确定配置后用 `evaluate.py --split test` 单独评估。
- **训练配置**：默认单卡、每设备 batch size 16、最多 100 轮；`DEVICES`、`BATCH_SIZE`、`EPOCHS`、`ADAPTER_EPOCHS`、`SEED`、`ENCODER_CHUNK_SIZE` 可覆盖。脚本尾部可附加两组共用的 Hydra 参数，如 `trainer.precision=bf16-mixed`。输入窗口、模型宽度及 dropout 等需匹配源检查点；若原实验自定义了这些值，请同样传入。

## 数据与时间配置

官方分布有时将元数据命名为 `emg2pose_metadata.csv`，参数直接填写实际名称即可。文件可以预先放在其他目录，`data.metadata_file` 也接受绝对路径。项目没有自动下载完整数据集。

原始数据格式与下载地址见 [emg2pose 官方仓库](https://github.com/facebookresearch/emg2pose#data)。每个文件读取 `emg2pose/timeseries` 复合数据集，字段为 `emg[16]`、`joint_angles[20]`、`time`。角度单位是弧度。20 个标签是手指自由度，具体顺序在 `emg2pose_hand/constants.py`。

默认读取保留 2 kHz 波形。代码依据已有时间戳选择角度标签，不额外假设肌电机械延迟，不对信号整流或低通。所有标准化统计只遍历训练文件中的有限 EMG 样本，每个原始样本计入一次，窗口重叠不会重复加权。统计量保存在 `normalization.json` 和检查点中，验证与测试复用这些数值。缓存带训练文件来源指纹，数据发生变化时会拒绝复用旧统计。

默认时间配置如下。

| 参数 | 值 | 含义 |
| --- | --- | --- |
| `data.history_samples` | 400 | 每个激活估计读取过去 200 ms 的 EMG |
| `data.output_stride` | 20 | 每 10 ms 输出一个状态，即 100 Hz |
| `data.rollout_steps` | 50 | 每段训练轨迹含 50 个状态 |
| `data.window_stride` | 1000 | 相邻训练段起点间隔 0.5 秒 |
| `model.dt` | 0.01 | MSK 的状态更新间隔，必须等于 output_stride / 2000 |
| `model.decoder_kwargs.max_substep` | 0.001 | 数值积分子步最大 1 ms |

样本的原始长度为 `H + (T-1)*S`。第 k 个 EMG 窗口的末端为 `H-1+k*S`，其激活 a[k] 用于从状态 q[k] 推进到 q[k+1]。数据同时返回这些末端时刻的角度序列。每个窗口完整落在同一个连续有效区间内，IK 失败、非有限数值和时间戳间断会切断区间。

## 初始状态与评估协议

第一版采用已知初始姿态的跟踪协议。每段训练/短窗验证提供首帧真实角度 q0，并令初始角速度为零。训练损失和角度指标排除这帧初始姿态。

正式评估沿完整会话的连续有效区间自由推进。只有每个区间的第一帧使用真实角度初始化，分块时接续预测姿态和速度，GRU 同时接续隐藏状态。后续真实角度用于评分。遇到数据间断后重新初始化，报告中记录协议。这个协议需要起始姿态信息。若研究目标改为完全未知初始姿态，还需要训练初始状态估计器并增加对应评估。

训练时 `val/loss` 监控短段轨迹并选择检查点。训练结束后自动调用 `evaluate.py`，在 test 的完整连续轨迹上生成 `test_results.json`。完整会话评估更容易显现长期状态漂移。

```powershell
.\.venv\Scripts\python.exe evaluate.py --checkpoint outputs/smoke/checkpoints/best.ckpt --data-root outputs/smoke/synthetic_data --metadata metadata.csv --split test --output outputs/smoke/test_results.json --save-predictions outputs/smoke/predictions
.\.venv\Scripts\python.exe compare_runs.py outputs/smoke/test_results.json
```

正式数据评估时替换检查点和数据路径。评估报告包含样本加权 MAE、RMSE（度）、逐关节 R²，以及 metadata 的 `user`、`stage`、`user_stage` 泛化分组。恒定目标轨迹的 R² 记为 null。`--max-sessions N` 可检查一部分会话，报告会标明 subset。

## 虚拟手与中间变量

评估加上 `--save-predictions` 后，每个会话保存 NPZ，包含模型类型、预测角度、真实角度、角速度、激活、时间戳和初始化标记。MSK 额外保存肌肉力与关节力矩，GRU 的角速度由相邻预测角度计算。`visualize_session.py` 读取这些结果，输出轨迹图和可交互的手部骨架回放。回放的几何尺寸是示意值。

```powershell
.\.venv\Scripts\python.exe visualize_session.py outputs/smoke/predictions/synthetic_test.npz --output-dir outputs/smoke/visualization --html
```

手部状态由所选 decoder 逐步生成，回放再将角度变换为骨架点位置。可视化不会影响模型输出。

## 目录与扩展位置

```text
train.py                       Hydra 训练和训练后评估
config/base.yaml               全局训练配置
config/data/                   真实数据与合成数据配置
config/experiment/             CNN、实验三、Transformer B / B＋C 和 smoke 实验
config/decoder/                MSK、GRU 与激活记忆参数
emg2pose_hand/data.py           官方划分、标准化、因果切窗
emg2pose_hand/models.py         ActivationCNN / LumpedMSKDecoder / GRUAngleDecoder / CNNHand
emg2pose_hand/training.py       LightningModule / DataModule
emg2pose_hand/evaluation.py     连续状态评估与指标
emg2pose_hand/constants.py      官方 20 维角度名称
compare_runs.py                对比评估 JSON
visualize_session.py           轨迹和虚拟手回放
inspect_activation.py          GRU 激活或驱动通道干预及关节响应
```

替换 GRU 的 encoder 时，接口为 `[B,16,H] → [B,K]` 的有界驱动。MSK 使用每关节一对相反方向的单元。其力臂、肌力、最优肌纤维长度、惯量和阻尼可以独立修改。当前关节间惯性耦合、重力、外力接触以及真实跨关节肌腱走向尚未建模，扩展这些内容需要相应几何和参数依据。

MSK 用纯 PyTorch 运算和半隐式 Euler 积分，梯度通过离散运算图反向传播。数值保护包括肌纤维最短长度、缩短速度范围和被动力指数上界，具体位于 `models.py`。这些约束及固定简化参数都需要在实际数据实验中评估。

