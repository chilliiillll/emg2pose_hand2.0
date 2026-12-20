# Frozen B 5s Event · 2026-12-20

四组依次为 A 原版 GRU、B GRU Event、C 原版 GPM、D GPM Event。两个架构的快伸恢复率均提高，但 U7 满量响应和斜率在三个时长的配对区间均跨零。GPM Event 可以保留作运动幅度研究，跨录制单指控制需谨慎。

|指标|A|B|C|D|
|---|---:|---:|---:|---:|
|快伸恢复率 %|41.98|43.97|43.16|45.74|
|快屈恢复率 %|42.74|45.29|43.74|46.44|
|100 ms U7 满量响应 °|1.611|1.578|1.107|1.284|
|100 ms U12 跨录制占优率 %|96.04|98.75|54.58|35.00|
|全测试录制平均 MAE °|13.029|13.312|12.578|12.932|

[完整配对结果](evaluation/comparison.md) · [Excel](evaluation/comparison.xlsx) · [CSV](evaluation/comparison.csv)

## 评分与样本

新增推理使用 CPU FP32，无训练。复用历史 Frozen B 驱动、验证预测及全量逐录制结果。completed.json 中 short 对应 Event，long 对应原版。历史 Tracking 另见 historical/comparison.csv。

* 验证集前 200 条中 199 份预测。每段按 100 Hz 切 200 ms 窗，屈伸关节变化至少 20°，快伸 41271、快屈 41626。恢复率为逐事件有向位移比均值，峰速取绝对峰值比。快屈镜像快伸的 10% 起步阈值，延迟只计各自检出事件。保持窗极差至多 3°，净漂移为绝对首尾差，漂移率除以 0.2 秒。
* 验证时间桶按有效段重新计时，桶内先算每条录制 MAE 再平均。分指按每指连续四关节全部帧平均。test 为 6135 条有效测试录制等权或其子集，test_frames 按帧数加权。
* U7 固定 883 对，target 为相对零混合的目标伸展，other 为其余 19 关节平均绝对变化，后缀为混合百分比。严格单调要求四步均上升，命中要求满量响应为正。原始 U7_summary.csv 的 100 ms 斜率复现为 1.58283 和 1.07670。
* U12 固定 48 条录制各一状态，分别计算 Jacobian 和 ridge 逆，transfer 留一录制，双向五指平均。占优要求目标有向响应超过其他手指最大绝对变化，energy 为目标指四关节能量占总能量比例。
* 机器表比例用 0 到 1 表示，角度用度，延迟用 ms。B-A 和 D-C 为配对差，紧邻两列为 2000 次百分位 Bootstrap 的 95% 区间，种子 42。U7 对接收和供体录制双向重抽，其余按录制重抽。U12 区间条件于已估计的控制方向。未做多重比较校正。

## 复算

在本目录运行 sha256sum -c SHA256SUMS。仅复算报告时将 inputs 复制为 supp20，将 evaluation/records.npz 放入 supp20/evaluation，安装 numpy 和 openpyxl 后运行 python scripts/report20.py。每个编号目录沿用原适配器的 gru 文件名前缀，模型以目录编号为准。

重做推理需要服务器 disp200 目录、原模型工程、event_eval/original 和 p04_rerun 缓存。在该目录设置 PYTHONPATH=. 和空 CUDA_VISIBLE_DEVICES，使用干净的 supp20 依次运行 run20.py、score20.py、report20.py。原始数据及缓存未上传。
