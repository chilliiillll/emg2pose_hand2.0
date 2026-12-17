# emg2pose_hand

用 emg2pose 数据集比较 CNN＋MSK 和 CNN＋GRU 两种手部跟踪模型。两者使用同一个 CNN 结构，读取同样的因果 EMG 窗口并输出 40 路激活样信号。默认实验仍是 CNN＋MSK。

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
config/experiment/             cnn_msk、cnn_gru 和 smoke 实验
config/decoder/                MSK 与 GRU 参数
emg2pose_hand/data.py           官方划分、标准化、因果切窗
emg2pose_hand/models.py         ActivationCNN / LumpedMSKDecoder / GRUAngleDecoder / CNNHand
emg2pose_hand/training.py       LightningModule / DataModule
emg2pose_hand/evaluation.py     连续状态评估与指标
emg2pose_hand/constants.py      官方 20 维角度名称
compare_runs.py                对比评估 JSON
visualize_session.py           轨迹和虚拟手回放
inspect_activation.py          GRU 激活通道干预及关节响应
```

替换 encoder 时，接口保持 `[B,16,H] → [B,40]` 的 `[0,1]` 激活。MSK 的力臂、肌力、最优肌纤维长度、惯量和阻尼可以独立修改。当前关节间惯性耦合、重力、外力接触以及真实跨关节肌腱走向尚未建模，扩展这些内容需要相应几何和参数依据。

MSK 用纯 PyTorch 运算和半隐式 Euler 积分，梯度通过离散运算图反向传播。数值保护包括肌纤维最短长度、缩短速度范围和被动力指数上界，具体位于 `models.py`。这些约束及固定简化参数都需要在实际数据实验中评估。

