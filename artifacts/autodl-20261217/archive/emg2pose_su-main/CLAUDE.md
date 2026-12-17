# CLAUDE.md

本文件是项目的 AI 协作规范文档。Claude 在协助本项目时，**必须**以此文件为行为准则，严格遵守以下所有约定。

---

## 目录

1. [理想方法的定义](#理想方法的定义)
2. [执行环境](#1-执行环境)
3. [训练](#2-训练)
4. [可视化](#3-可视化)
5. [结果评估](#4-结果评估)
6. [可用 GPU](#5-可用-gpu)

---

## 1. 理想方法的定义

### 规范

**输入一段窗口的 EMG 信号和初始手部姿态，解码出窗口内每个时间步下的手部姿态，且每个时间步的预测都尽量接近真值。**

### 细则

- 理想方法的输入是一个窗口的 EMG 信号和初始手部姿态。
- 理想方法的输出是窗口内每个时间步下的手部姿态。
- 理想方法的目标是使每个时间步的预测尽量接近真值。
- 实时性不是我们方法的重点，准确度才是。


---

## 2. 执行环境

### 规范

**所有 Python 代码均在 `mamba` 的 `emg2pose2` 环境中执行。**

### 细则

- 禁止使用系统 Python、其他 conda/mamba 环境或 `pip` 全局安装来执行项目代码。
- Claude 在生成 shell 命令示例时，**必须**在命令前加上激活环境的步骤，或使用完整路径 `$(mamba run -n emg2pose2 python ...)` 的形式。

---

## 3. 训练

### 规范

**所有模型训练均通过 `train.py` 发起，禁止绕过此入口直接调用训练逻辑。**

### 细则

- 修改训练流程时（如新增数据增强、更换优化器、调整学习率策略），应在 `train.py` 支持的参数体系或配置文件中进行，**不得**另立训练脚本。
- 如需调试训练的某一子模块，应通过 `train.py` 的调试参数（如 `--debug`、`--fast_dev_run` 等，视项目实现而定）进入，而非单独执行子模块文件。
- **修改 `train.py` 时必须同步更新 `note/docs/train_usage.md`**，确保文档与代码保持一致。
- **需要了解 `train.py` 用法时，应从 `note/docs/train_usage.md` 直接读取**，而非每次重新分析代码。

---

## 4. 可视化

### 规范

**所有训练过程与结果的可视化均通过 `visualize_session` 进行。**

### 细则

- 禁止在 Jupyter Notebook、独立脚本或临时文件中重新实现可视化逻辑；如需扩展图表类型，应在 `visualize_session` 内部增加功能。
- 可视化的输入（如模型 checkpoint、session 数据路径）须通过 `visualize_session` 的参数传入，不得硬编码路径。
- **修改 `visualize_session.py` 时必须同步更新 `note/docs/visualize_session_usage.md`**，确保文档与代码保持一致。
- **需要了解 `visualize_session.py` 用法时，应从 `note/docs/visualize_session_usage.md` 直接读取**，而非每次重新分析代码。

---

## 5. 结果评估

### 规范

**所有训练结果的对比与评估均通过 `compare_runs` 进行。**

### 细则

- 对比多次实验时，须将所有待比较的 run ID / 路径传入 `compare_runs`，而非手动读取日志进行比较。
- 评估报告（表格、指标、图表）应由 `compare_runs` 输出，Claude **不应**自行解析日志文件来代替此工具的功能。
- **如果 `train_result/run_NNN/val_results.json` 已存在，可直接读取比较，无需重新执行 `compare_runs.py`**。
- **修改 `compare_runs.py` 时必须同步更新 `note/docs/compare_runs_usage.md`**，确保文档与代码保持一致。
- **需要了解 `compare_runs.py` 用法时，应从 `note/docs/compare_runs_usage.md` 直接读取**，而非每次重新分析代码。

---

## 6. 可用 GPU

### 规范

**有两张 RTX 4090，编号为 `0` 和 `1`。**

### 细则

- 训练时优先选择使用率较低GPU开启训练。

---


*最后更新：请在每次修改后于此处记录日期与变更摘要，例如：`2026-04-22 初始版本建立`。*

`2026-04-22` — 初始版本建立，包含执行环境、训练、可视化、结果评估四项核心规范。
`2026-04-23` — 添加训练文档同步约定：修改 train.py 需同步更新 note/train_usage.md，了解用法从文档直接读取。
`2026-04-23` — 添加可视化文档同步约定：修改 visualize_session.py 需同步更新 note/visualize_session_usage.md，了解用法从文档直接读取。
`2026-04-23` — 添加结果评估文档同步约定：修改 compare_runs.py 需同步更新 note/compare_runs_usage.md，了解用法从文档直接读取。
`2026-04-27` — 整理 note/ 目录结构：工具文档移入 docs/，实验分析与总结移入 analysis/，CLAUDE.md 路径同步更新。