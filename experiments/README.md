# 实验与分支索引

当前实现保留原始相对路径，避免移动模块导致旧权重反序列化失败。根包对应基线，research 下两套模型分别服务于 disp200 和 e2e896。每次只在一个进程里使用一个模型版本。

| 实验 | 主线入口或归档分支 | 结果来源 |
|---|---|---|
| 基线 | [核心库](../emg2pose_hand) | [基线结果](../results/r1_b_matched) |
| 匹配前端与 5s | [disp200](../research/disp200) | results/frozen-b-5s-20261217、results/paired-5s-20261217 |
| 逐电极 | [e2e896](../research/electrode5/e2e896) | results/b-input-20261218 |
| 驱动控制与融合 | experiment/original-u7-u12、results/fusion-u7-u12-20261219 | [控制结果](../results/drive_control) |
| TCN-M、Event | results/tcn-m-20261218、results/event-5s-20261220 | 各自提交的历史表 |
| G1 至 G10、Phase C | [screen50](../research/electrode5/screen50) | artifacts/glmd-20261223 |
| P6、P6B、P7、P8、Plus、P10、P11 | [论文脚本](../research/electrode5/screen50) | [来源说明](../research/RESULT_PROVENANCE.md) |

## 归档

[分支清单](archive/branches.json) 固定了 22 个分支的提交、路径和 SHA-256。收录普通 Python、Shell、YAML、TOML 文件，config.json、requirements.txt 和小于 200000 字节、名称包含 summary、comparison、metrics 或 _gain 的 CSV。相同内容只在归档内存一份。未收录的文件按提交号回查，权重见 [索引](archive/weights.tsv)，同一权重可能出现在多个分支。

从仓库根目录恢复到新目录，例如

```bash
python scripts/snapshot.py --restore results/tcn-m-20261218 /tmp/tcn-repro
```

恢复只写文件，不运行代码。旧脚本可能包含自动关机、固定设备号和旧路径，请先检查。归档保留原始缺陷，包括 unified-5s 的单位和输入窗风险，不应作为修正版运行。
