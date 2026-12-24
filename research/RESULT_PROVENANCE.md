# 代码修改与历史结果来源

**2026-12-24 归档的结果来自修改前的实验。新版代码尚未重跑，不能把这些数值标成修复后的结果。**

修改前的服务器源码快照为 [887bf643](https://github.com/chilliiillll/emg2pose_hand2.0/tree/887bf643/research)。它记录复核时的文件状态。缺少逐次运行的提交号，无法证明每个文件与当时运行版本逐字相同。

| 文件或实验 | 修改与影响 | 验证状态 |
|---|---|---|
| electrode5/screen50/four.py | 同一轮模型按最长历史对齐，896 ms 模型从每段原第 70 帧（从零计）起使用真实输入，400 点模型同步起算 | 需重做校准和配对评估，初始化和有效段数可能变化 |
| electrode5/screen50/cache896.py | 保留旧 p0 缓存，另写 eval/896/full_history/drives。每段去掉前 70 帧，余下不足两帧则跳过 | 需重建缓存，旧下游脚本不会自动切换，禁止直接按行混合新旧缓存 |
| P6、P7 | 两个入口各补一个采样点。P6 加载旧控制器，旧标定与 P7 测试用户重合 18/20。P7 在训练用户上重新计算尺度 | 未改动。需按控制器及训练缓存来源判断影响 |
| [P10 汇总](historical/P10/summary.csv) 和 [区间](historical/P10/ci.csv) | 原样归档。仅 raw 组有自然轨迹累计平均 MAE | 未重算，不能据此推断新版效果 |

原始 scores.csv 留在服务器 experiments/cpu5s/electrode5/screen50/P10，共 80000 行，SHA-256 为 `4cea7cb6c5b802e999db252f713b236807ba3640dd95e00481bf6e4e637356ff`。

## 评估修订（原版本 4d27feef）

根目录和 disp200 的 horizon_curve.py 均按同段相邻时间戳计算前五秒变化率。disp200 额外要求相邻真值静止，单位为度每秒。disp200 的 _rollout.py 在同一录制内连续编号驱动行。多段干预和漂移指标尚未重算，历史表保留原值。

## 分支用途

2026-12-25 从 7b5ccec8 起修订 G8 自适应截止条件与 disp200 Tracking 插值。旧数据仍来自修订前，详见 [重跑清单](../docs/REPRODUCE.md)。

main 为整合入口。experiment、codex、integrate 保存实验实现，results 保存历史统计，artifacts、weights 保存归档和权重，review 和 server-local 系列保留审查及服务器版本。为避免下载全部归档，可用 `git clone --single-branch --branch main --depth 1 https://github.com/chilliiillll/emg2pose_hand2.0.git`。

## 使用范围

研究脚本依赖原目录布局。从 research/electrode5/screen50 工作目录运行，设置 `PYTHONPATH=../e2e896:../../disp200`。需另备数据、权重、缓存和部分脚本依赖的 P6/upstream，按本机路径调整配置。两个模型包保留各自实验版本。原环境的历史脚本可能写入同名结果，请在独立工作目录重跑。

从仓库根目录执行 `python3 research/electrode5/screen50/test_history_grid.py` 检查时间对齐。重跑后另存结果并记录源码提交、权重校验值、数据划分、缓存版本和有效样本数。尚未完成全分支复现。
