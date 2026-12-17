# Experiment Analysis Skill

## Purpose

When new experiment results are available, analyze them against historical experiments, write analysis to `note/`, and propose next experiments with training commands.

## Trigger

User provides run IDs (e.g., "run_031 和 run_032") and asks for analysis + next steps.

## Workflow

### Step 1: Read ALL historical experiment results

**Critical: Always read all historical val_results.json and test_results.json files, not just the new ones.**

```bash
# List all completed runs
ls train_result/run_*/

# For each run, read results
cat train_result/run_XXX/val_results.json
cat train_result/run_XXX/test_results.json
```

This ensures:
- No duplicate experiments are missed
- Historical comparisons are accurate
- The "完整实验链" table is complete

### Step 1b: Read ALL historical analysis documents

**Critical: Before writing any analysis, read EVERY analysis file in `note/analysis/` to ground your analysis in the full experimental history.**

```bash
# List all analysis files
ls note/analysis/*.md

# Read each analysis file (use Agent to read in parallel for efficiency)
cat note/analysis/run_XXX_run_YYY_analysis.md
```

This is **mandatory** — do not skip any analysis file. The current analysis must be built on top of all historical findings, not just the most recent one.

This ensures:
- Understanding of what each historical experiment was testing and its conclusions
- Avoiding repeating failed experiments or already-explored directions
- Capturing insights about optimal configurations, failure modes, and experimental trends
- The "下一步训练计划" from previous analyses informs the current analysis
- The "实验全景" table is complete and accurate
- No loss of institutional knowledge between analysis sessions

### Step 2: Read config files for ALL new experiments

**Critical: Always read config.yaml for each new experiment to determine what was actually tested.**

Do NOT assume the config matches what was planned in the previous analysis document. Plans may have been executed incorrectly, or configs may have been modified at launch time.

```bash
# For each new run, read the actual config
cat train_result/run_XXX/config.yaml
```

Extract key parameters:
- `optimizer.lr` — learning rate
- `network.right_context` — right context size
- `datamodule.window_length` — window length
- `datamodule.val_test_window_length` — val/test window length
- `network.tds_stages` — architecture changes
- `pose_module.decoder.dropout` — regularization
- Any other changed parameters

**Verify against previous analysis's planned experiments.** If a run's config doesn't match what was planned, note this as a finding (e.g., "run_039 is a duplicate of run_038").

### Step 3: Read training logs for convergence analysis

From `train_result/run_XXX/train.log`, extract:
- `left_context` and `right_context` values (used to compute effective prediction length)
- val_mae progression at key epochs (0, 5, 10, 20, best, last)
- val_vel progression (collapsed val_vel < 0.1 indicates model failure)
- train_mae at key epochs (check for overfitting or instability)
- Early stopping behavior (did it stop early? which epoch?)

**Compute effective prediction length:**
```
effective_length = window_length - left_context - right_context
```

### Step 4: Synthesize historical context

By this point, all `note/analysis/*.md` files have been read in Step 1b. Now extract and synthesize:

- The "完整实验链" table from the most recent analysis (contains all prior experiments)
- The "下一步训练计划" from the most recent analysis (what was planned next)
- Baseline reference from `run_011_*` analysis
- Key findings and failure modes documented across all analyses
- The current best configuration and its history

### Step 5: Write analysis document

Output to `note/analysis/run_XXX_run_YYY_analysis.md` with this structure:

```markdown
# Run_XXX ~ Run_YYY 实验分析

## 实验目的
- What was being tested (reference previous analysis's "下一步训练计划")

## 实验配置
| 项目 | run_baseline | run_XXX | run_YYY |
|------|-------------|---------|---------|
| lr | ... | ... | ... |
| right_context | ... | ... | ... |
| window_length | ... | ... | ... |
| 有效预测长度 | ... | ... | ... |

**Note any duplicates or config mismatches here.**

## 核心结果
### Val 指标
| 指标 | baseline | run_XXX | run_YYY |
|------|----------|---------|---------|
| **val_mae** | ... | ... | ... |
| val_vel | ... | ... | ... |
| val_jerk | ... | ... | ... |
| val_fingertip_distance | ... | ... | ... |
| val_landmark_distance | ... | ... | ... |

### Test 指标
| 指标 | baseline | run_XXX | run_YYY |
|------|----------|---------|---------|
| **test_mae** | ... | ... | ... |
| test_jerk | ... | ... | ... |
| test_fingertip_distance | ... | ... | ... |
| test_landmark_distance | ... | ... | ... |

## 逐项分析
### 1. Run_XXX：[one-line summary]
[Detailed analysis with comparisons]

## 核心发现汇总
### 1. [Finding 1]
### 2. [Finding 2]
### 3. [Finding 3]

## 实验全景（val_mae 排名，完整）
| 排名 | run | val_mae | test_mae | 有效长度 | 关键配置 |
|------|-----|---------|----------|---------|---------|
[sorted by val_mae, include ALL historical experiments]

## 关键结论
1. ...
2. ...

## 下一步实验方向
### 方向 1：...
### 方向 2：...

### 推荐执行顺序
| 优先级 | 实验 | 配置 | 有效长度 | 目的 |
|--------|------|------|---------|------|
| 1 | run_XXX | ... | ... | ... |

### 实验启动命令
```bash
# run_XXX: ...
mamba run -n emg2pose2 python train.py ...
```
```

### Step 6: Propose next experiments

Based on analysis findings, propose 2 experiments:
- One per GPU (GPU 0 and GPU 1)
- Each changes exactly one variable vs baseline
- Provide complete `mamba run -n emg2pose2 python train.py ...` commands
- Use `window_length=8000` unless the experiment specifically tests window changes
- Use `transforms=rotation_augmentation` (current best augmentation config)

### Step 6b: Verify training commands against parameter reference

**Critical: Before finalizing any training command, read `note/docs/train_parameters_reference.md` and verify:**

1. The chosen `experiment=` exists and its override values are correct
2. All parameter names and nesting paths are valid (e.g. `optimizer.lr` not `optimizer.learning_rate`)
3. No conflicting overrides (e.g. experiment already sets `datamodule.window_length`, don't re-set to same value)
4. `network.right_context` needs `+network.right_context=VALUE` syntax (Hydra override for new keys)
5. Boolean values use `true`/`false` (not `True`/`False`)
6. Config group selections use `group=option` syntax (not `group.option=`)

If any parameter is uncertain, check the reference doc before writing the command.

### Step 7: Implement code changes (if needed)

If next experiments require code changes (e.g., new augmentation, architecture modification):
- Make the changes in the relevant source files
- Document the changes in the analysis file
- Include the changes in the training command if configurable via Hydra

## Key rules

- **val_mae is the primary metric** for comparing experiments
- **test_mae is secondary** but always report it (57.4% of test set is held-out gestures)
- **val_vel collapse (< 0.1) is a failure indicator** — model has stopped predicting velocity
- **Always compare against run_011 baseline** (val_mae=0.1354, unless surpassed)
- **Sort the "实验全景" table by val_mae** to clearly show ranking
- **Never repeat failed experiments** — check historical table before proposing
- **One variable per experiment** — don't combine multiple changes
- **Use `experiment=tracking_vemg2pose`** as the base experiment config
- **Output file naming**: `note/analysis/run_XXX_run_YYY_analysis.md` where XXX, YYY are the analyzed runs
- **Always read ALL historical results** — don't just read the new runs
- **Always read config.yaml** — don't assume configs match the plan
- **Compute effective prediction length** — use left_context from train.log, not just window_length
- **Verify every training command against `note/docs/train_parameters_reference.md`** — check parameter names, nesting paths, valid options, and experiment override values before outputting commands
- **Read ALL `note/analysis/*.md` before writing any analysis** — every new analysis must be grounded in the complete experimental history; do not skip any historical analysis file

## Current best configuration (as of run_033)

```
StatePoseModule + window=8000 + lr=0.0001 + right_context=1790 + RotationAugmentation
val_mae=0.1241, test_mae=0.1478
```

## Baseline reference (run_011)

```
StatePoseModule + window=8000 + lr=0.001 + RotationAugmentation
val_mae=0.1354, test_mae=0.163
```
