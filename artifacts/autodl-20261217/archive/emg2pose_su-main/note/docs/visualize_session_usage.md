# visualize_session.py 使用说明

## 功能

加载一个 HDF5 会话文件，用训练好的 checkpoint 进行推理，输出：

- 评估指标（MAE、per-finger MAE、proximal-distal MAE、fingertip/landmark 距离、角速度/加速度/jerk）
- 三个视频：ground truth、prediction、side-by-side comparison
- `metrics.json` 文件，方便跨 run 对比

## 用法

```bash
mamba activate emg2pose2

# 使用默认路径直接运行
python visualize_session.py

# 指定 checkpoint 和数据文件
python visualize_session.py \
    --hdf5 temp_datasets/xxx.hdf5 \
    --checkpoint train_result/run_006/checkpoints/epoch=55-step=87752.ckpt \
    --experiment tracking_vemg2pose

# 指定输出目录
python visualize_session.py \
    --output vis_result/my_experiment

# 指定推理窗口大小
python visualize_session.py \
    --window 5000
```

## CLI 参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--hdf5` | `temp_datasets/2022-04-07-..._left.hdf5` | 输入的 HDF5 会话文件 |
| `--checkpoint` | `train_result/run_006/.../epoch=55-step=87752.ckpt` | 模型 checkpoint 路径 |
| `--experiment` | `tracking_vemg2pose` | Hydra 实验配置名 |
| `--output` | 自动生成 `vis_result/run_NNN` | 输出目录 |
| `--window` | 从配置读取 `datamodule.val_test_window_length`，回退 `10000` | 推理窗口大小（采样点） |
| `--fps` | `30` | 输出视频帧率 |

## 推理流程

1. 加载 HDF5 会话（EMG + joint angles + IK failure mask）
2. 加载模型 checkpoint 到 CPU
3. 按窗口滑动推理，每个窗口的初始姿态使用上一个窗口的最终预测值（自回归衔接）
4. 计算评估指标（仅统计非 IK failure 的帧）
5. 降采样到目标帧率（2kHz → fps），过滤 IK failure 帧
6. 分块渲染视频帧（每 chunk 300 帧），通过 ffmpeg 写入 MP4

## 输出文件

| 文件 | 内容 |
|------|------|
| `metrics.json` | 所有评估指标的 JSON |
| `ground_truth.mp4` | 基于 GT joint angles 渲染的手部视频（灰色） |
| `prediction.mp4` | 基于模型预测渲染的手部视频（粉色） |
| `comparison.mp4` | 左 GT 右 Prediction 并排对比（带标签） |

## 评估指标说明

| 指标 | 含义 |
|------|------|
| `eval_mae` | 整体角度 MAE（弧度） |
| `eval_mae_{finger}` | 每根手指的角度 MAE |
| `eval_mae_{proximal\|mid\|distal}` | 按关节层级分组的 MAE |
| `eval_fingertip_distance` | 指尖 3D 位置平均欧氏距离 |
| `eval_landmark_distance` | 所有关键点 3D 位置平均欧氏距离 |
| `eval_vel / eval_acc / eval_jerk` | 角速度 / 角加速度 / jerk 的均值 |

## 比较不同 checkpoint

```bash
# 先跑一个
python visualize_session.py \
    --checkpoint train_result/run_005/checkpoints/last.ckpt \
    --output vis_result/run005_eval

# 再跑另一个
python visualize_session.py \
    --checkpoint train_result/run_006/checkpoints/epoch=55-step=87752.ckpt \
    --output vis_result/run006_eval

# 对比 metrics.json
python -c "
import json
for name in ['run005_eval', 'run006_eval']:
    m = json.load(open(f'vis_result/{name}/metrics.json'))
    print(f'{name}: MAE={m[\"eval_mae\"]:.4f}  fingertip={m[\"eval_fingertip_distance\"]:.2f}')
"
```

## 注意事项

- 所有可视化必须通过 `visualize_session.py` 进行，不得在 Jupyter Notebook 或独立脚本中重新实现可视化逻辑
- 模型在 CPU 上推理，无需 GPU
- 视频渲染依赖系统 `ffmpeg`
