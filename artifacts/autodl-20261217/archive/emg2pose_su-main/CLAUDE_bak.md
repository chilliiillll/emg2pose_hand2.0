# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Environment

All Python commands must be run in the mamba-managed environment `emg2pose2`:

```bash
mamba activate emg2pose2
```

## Setup

```bash
mamba env create -f environment.yml -n emg2pose2
mamba activate emg2pose2
pip install -e .
pip install -e emg2pose/UmeTrack
```

## Commands

All commands below assume `mamba activate emg2pose2` is active.

**Lint:** `flake8 . --count --select=E9,F63,F7,F82 --show-source --statistics`
**Test:** `pytest emg2pose --ignore=emg2pose/fb`
**Type check:** `mypy emg2pose`

**Train (sanity check):**
```bash
python -m emg2pose.train train=True eval=True experiment=tracking_vemg2pose \
  trainer.max_epochs=5 data_split=mini_split \
  data_location="${HOME}/emg2pose_dataset_mini"
```

**Train (full):**
```bash
python -m emg2pose.train train=True eval=True experiment=tracking_vemg2pose \
  data_location="${HOME}/emg2pose_dataset"
```

**Evaluate only:**
```bash
python -m emg2pose.train train=False eval=True \
  data_location="${HOME}/emg2pose_dataset" \
  experiment=tracking_vemg2pose \
  checkpoint="${HOME}/emg2pose_model_checkpoints/tracking_vemg2pose.ckpt"
```

**Test analysis:**
```bash
python -m emg2pose.test_analysis \
  data_location="${HOME}/emg2pose_dataset" \
  experiment=tracking_vemg2pose \
  checkpoint="${HOME}/emg2pose_model_checkpoints/tracking_vemg2pose.ckpt"
```

## Architecture

This is a research project for predicting hand joint angles from surface EMG signals, built on PyTorch Lightning + Hydra.

**Data pipeline:** HDF5 files → `Emg2PoseSessionData` (data.py, read-only HDF5 interface) → `WindowedEmgDataset` (windowed torch Dataset) → `WindowedEmgDataModule` (Lightning DataModule)

**Model architectures** (networks.py):
- **TDS Network**: Time-Depth Separable conv encoder with Conv1d downsampling + TDS blocks
- **NeuroPose**: 2D CNN encoder-decoder with residual blocks

**Pose modules** (pose_modules.py) combine an encoder with a decoder strategy:
- `PoseModule`: frame-wise position prediction
- `StatePoseModule`: stateful tracking with LSTM decoder
- `VEMG2PoseWithInitialState`: hybrid position/velocity prediction with initial state

**Training** (lightning.py, train.py): `Emg2PoseModule` is the Lightning module. `train.py` is the Hydra entry point that composes all configs.

**Evaluation** (metrics.py): Angle MAE, per-finger angle MAE, landmark distances, angular derivatives.

**Kinematics** (kinematics.py, UmeTrack/): Forward kinematics (joint angles → 3D positions) via embedded UmeTrack library.

**Visualization** (visualization.py): 3D hand mesh rendering via Plotly + UmeTrack forward kinematics.

## Configuration

Hydra configs live in `config/`. The base config (`config/base.yaml`) composes defaults from subdirectories:
- `datamodule/` — data loading params (window size, padding)
- `data_split/` — train/val/test splits (`full_split`, `mini_split`)
- `experiment/` — model + training combos (`tracking_vemg2pose`, `tracking_emg2pose`, `regression_vemg2pose`, `regression_emg2pose`, `regression_neuropose`)
- `network/` — architecture configs (`tds`, `neuropose`)
- `optimizer/` — optimizer settings
- `pose_module/` — pose module configs
- `transforms/` — data augmentation (rotation augmentation)

All params are overridable via CLI: `python -m emg2pose.train key=value`.

## Key Domain Constants

- EMG sample rate: 2000 Hz, 16 electrode channels
- 20 joint angles per hand (5 fingers × 4 DOF), 21 landmarks for 3D vis
- Training window: 2000 samples (1 second)

## Code Style

- Black formatting (88 char line length)
- Copyright headers on all source files (Meta Platforms)
- UmeTrack is excluded from flake8 (`setup.cfg`)
- Type hints with mypy checking

## Package Structure

`emg2pose/` is the main package installed in editable mode. `emg2pose/UmeTrack/` is an embedded forward kinematics library also installed separately.
