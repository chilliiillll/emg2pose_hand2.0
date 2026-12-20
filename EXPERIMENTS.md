# 实验版本索引

[返回首页](README.md) · 2026-12-20 整理。`main` 提供基线训练代码与精选结果。下表按实验任务定位分支，提交链接固定到本次整理时的版本。

## 训练与评估

| 任务 | 分支 | 版本 |
|---|---|---|
| B-match、R1、P0 原始基线 | `main` | [90a30d8](https://github.com/chilliiillll/emg2pose_hand2.0/tree/90a30d88acc478ba7e824bdfa57977dea8ae4340) |
| MAV、逐电极、联合前端及 U7/U12 | `results/b-input-20261218` | [19a3a82](https://github.com/chilliiillll/emg2pose_hand2.0/tree/19a3a820b6c81e13e0f41f1652af8e0294a2a383) |
| L2 Direct、分层位移探针与前端训练 | `experiment/l2-layer-probes` | [b93e9ba](https://github.com/chilliiillll/emg2pose_hand2.0/tree/b93e9bac7eff62c5ac5e5135bf7adddf491ceeae) |
| 冻结 B，训练 GRU 与 GPM | `experiment/b-match-gpm` | [376efe4](https://github.com/chilliiillll/emg2pose_hand2.0/tree/376efe4428fbeb636af3f69b806505d5484b0f5a) |
| 解码器诊断与早期权重 | `review/decoder-experiment-results` | [b1f7430](https://github.com/chilliiillll/emg2pose_hand2.0/tree/b1f7430ef578c85febccf038b32e4eb1f48f579e) |
| 多卡 Tracking 评估 | `codex/5s-tracking` | [8d47309](https://github.com/chilliiillll/emg2pose_hand2.0/tree/8d47309e7bf3261257e640bdd7c03a695b80da01) |
| 5 秒训练配置与 Tracking 结果 | `results/frozen-b-5s-20261217` | [fe95eb3](https://github.com/chilliiillll/emg2pose_hand2.0/tree/fe95eb38d9d5211981bcc06d173ab8388c94726e) |
| 5 秒最佳权重与校验清单 | `weights/frozen-b-5s-20261217` | [fcf31c7](https://github.com/chilliiillll/emg2pose_hand2.0/tree/fcf31c714069012ebf6f260cc9f9a6ee0a114771) |
| 0.5 秒与 5 秒配对评估程序 | `codex/paired-5s-eval` | [085f2ef](https://github.com/chilliiillll/emg2pose_hand2.0/tree/085f2ef7f349cbb834196428c5e392515e3de3e6) |
| 配对报告、Excel 与完整指标 | `results/paired-5s-20261217` | [856a22a](https://github.com/chilliiillll/emg2pose_hand2.0/tree/856a22ac95d8251e97dcd16c9cc06b8a61fcd4d0) |
| 驱动消融 U0–U13、P2 微调 | `experiment/original-u7-u12` | [657d890](https://github.com/chilliiillll/emg2pose_hand2.0/tree/657d89016f3798bf74ddd54534d67fdbe4376827) |
| 独立 TCN-M 训练 | `experiment/b-match-tcn-m` | [d07e3f3](https://github.com/chilliiillll/emg2pose_hand2.0/tree/d07e3f30a86c7279bd7b55bf1f8a8540bbe04641) |
| A–H 与 Ridge 融合评估初版 | `codex/fusion-evaluation` | [03dfd35](https://github.com/chilliiillll/emg2pose_hand2.0/tree/03dfd350ea0c752d03acdb145e51c13fe2a95239) |
| TCN-M 独立测试、闭环融合与门控 | `results/tcn-m-20261218` | [ecd0c11](https://github.com/chilliiillll/emg2pose_hand2.0/tree/ecd0c1171d60ec7d84fd0536855a446fdc7e9f50) |
| 融合后的 U7/U12 配对评估 | `results/fusion-u7-u12-20261219` | [92db76a](https://github.com/chilliiillll/emg2pose_hand2.0/tree/92db76adf68ff2ed98fad65583465be7cce74e87) |

## 服务器存档

| 用途 | 分支 | 版本 |
|---|---|---|
| AutoDL 配置、结果及权重快照 | `artifacts/autodl-20261217` | [f13f3ad](https://github.com/chilliiillll/emg2pose_hand2.0/tree/f13f3adc05c6a4fa730425953057fb4314dfd4ce) |
| AutoDL 与固定解码器整合 | `integrate/autodl-20261214` | [f3e96ee](https://github.com/chilliiillll/emg2pose_hand2.0/tree/f3e96eee9ffc5b640ccee26baec9bf3599cf9267) |
| B-match 与三臂实验环境 | `server-local-20261214` | [8294e3b](https://github.com/chilliiillll/emg2pose_hand2.0/tree/8294e3b419ee22c5c22d853a4d9f4901eb068b40) |
| 早期 GRU 实验与训练脚本 | `server-local-c84354e-20261210` | [f625145](https://github.com/chilliiillll/emg2pose_hand2.0/tree/f6251454f831f3ee2543e835f6c3ad56de43a0b8) |

## 复现与归档

例如，已有本地仓库时，可在独立目录打开配对评估版本，按该版本的 `docs/paired_5s.md` 准备数据和权重。

```bash
git fetch origin codex/paired-5s-eval
git worktree add --detach ../emg-paired-5s 085f2ef
```

新增实验时，建议把可复用的模型、配置和评估脚本经测试后合入 `main`。每组实验在 `results/` 下保存小型汇总，记录代码提交、数据划分、随机种子、选模规则和权重位置。大型权重、逐帧预测和服务器备份独立归档。更新首页时同步登记来源版本。
