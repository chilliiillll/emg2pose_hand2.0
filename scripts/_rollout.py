"""Shared rollout helper with intervention hooks.

Same anchor grid, chunk hand-off and scoring convention as
``emg2pose_hand.evaluation.predict_session``, plus two hook points:

* ``emg_hook`` on the standardised EMG before windowing
* ``drive_hook`` on encoder output before the GRU, receiving output-row indices

Windows from every valid run in a session are encoded in one batched pass; only
the recurrent decoder loop stays per-run. Sessions here contain hundreds of
short runs, so per-run encoding would leave the GPU almost idle.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Callable

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import h5py
import numpy as np
import torch

from emg2pose_hand.data import (
    load_splits,
    valid_runs,
    validate_standardizer,
    validate_timeseries,
)
from emg2pose_hand.training import HandModule

OUTPUTS = ("angles", "velocities", "activations", "target", "timestamps",
           "initialized", "run_id", "drives")


def load_model(checkpoint: str | Path, device: str = "cpu"):
    checkpoint = Path(checkpoint)
    blob = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if "normalization" not in blob:
        raise ValueError(f"{checkpoint} has no training-only normalization block")
    stats = blob["normalization"]
    validate_standardizer(stats)
    module = HandModule.load_from_checkpoint(str(checkpoint), map_location="cpu")
    model = module.model.to(device).eval()
    if model.decoder_type != "gru":
        raise ValueError(f"{checkpoint} is decoder_type={model.decoder_type!r}; "
                         "these probes require the plain GRU decoder")
    return model, stats


def _plan_runs(runs, history: int, stride: int):
    plans = []
    for run_id, (start, end) in enumerate(runs):
        anchors = np.arange(start + history - 1, end, stride)
        if len(anchors) >= 2:
            plans.append((run_id, anchors))
    return plans


def _encode_all(model, normalized, plans, history, stride, device, batch_windows=1024):
    """Encode every window of every run in large batches, returning per-run drives."""
    offsets = np.arange(history)
    index_blocks, owners = [], []
    for position, (_, anchors) in enumerate(plans):
        base = anchors - history + 1
        index_blocks.append(base[:, None] + offsets[None, :])
        owners.append(np.full(len(anchors), position, dtype=np.int32))
    indices = np.concatenate(index_blocks, axis=0)
    owners = np.concatenate(owners, axis=0)

    drives = []
    with torch.inference_mode():
        for begin in range(0, len(indices), batch_windows):
            block = indices[begin:begin + batch_windows]
            windows = normalized[block]                      # [n, history, 16]
            tensor = torch.as_tensor(
                np.ascontiguousarray(windows.transpose(0, 2, 1)), device=device)
            drives.append(model.encoder(tensor).cpu().numpy())
    drives = np.concatenate(drives, axis=0)
    return [drives[owners == position] for position in range(len(plans))]


def run_session(
    model,
    stats,
    session_path,
    *,
    device: str = "cpu",
    chunk_steps: int = 256,
    emg_hook: Callable[[np.ndarray], np.ndarray] | None = None,
    drive_hook: Callable[[torch.Tensor, np.ndarray, np.ndarray], torch.Tensor] | None = None,
):
    """Roll out every valid run in one session. Returns dict of concatenated arrays."""
    if chunk_steps < 2:
        raise ValueError("chunk_steps must be at least 2")

    with h5py.File(session_path, "r") as handle:
        dataset = validate_timeseries(handle)
        runs = valid_runs(dataset)
        data = dataset[:]

    emg = np.asarray(data["emg"], dtype=np.float32)
    target = np.asarray(data["joint_angles"], dtype=np.float32)
    timestamps = np.asarray(data["time"], dtype=np.float64)
    mean = np.asarray(stats["mean"], dtype=np.float32)
    sdev = np.asarray(stats["std"], dtype=np.float32)

    normalized = (emg - mean) / sdev
    if emg_hook is not None:
        normalized = emg_hook(normalized)
        if normalized.shape != emg.shape:
            raise ValueError("emg_hook must preserve the [samples, channels] shape")

    history = model.history_samples
    stride = model.output_stride
    plans = _plan_runs(runs, history, stride)
    if not plans:
        return None

    encoded = _encode_all(model, normalized, plans, history, stride, device)
    result = {key: [] for key in OUTPUTS}

    with torch.inference_mode():
        for (run_id, anchors), drive_block in zip(plans, encoded):
            drives_all = torch.as_tensor(drive_block, device=device).unsqueeze(0)
            angle = torch.as_tensor(target[anchors[0]], device=device).unsqueeze(0)
            velocity = torch.zeros_like(angle)
            hidden = None
            offset = 0
            row_cursor = 0
            while offset < len(anchors) - 1:
                stop = min(offset + chunk_steps, len(anchors))
                drives = drives_all[:, offset:stop]

                if drive_hook is not None:
                    keep_here = 0 if offset == 0 else 1
                    drive_rows = row_cursor + np.arange(stop - offset) - keep_here
                    drives = drive_hook(drives, drive_rows, target)

                prediction = model.decoder(
                    drives, angle, velocity, model.dt, hidden=hidden)
                angle = prediction["angles"][:, -1]
                velocity = prediction["velocities"][:, -1]
                hidden = prediction.get("final_hidden")

                keep = 0 if offset == 0 else 1
                current = anchors[offset + keep: stop]
                for key in ("angles", "velocities", "activations"):
                    result[key].append(prediction[key][0, keep:].cpu().numpy())
                result["drives"].append(drives[0, keep:].cpu().numpy())
                result["target"].append(target[current])
                result["timestamps"].append(timestamps[current])
                initialized = np.zeros(len(current), dtype=bool)
                if offset == 0:
                    initialized[0] = True
                result["initialized"].append(initialized)
                result["run_id"].append(np.full(len(current), run_id, dtype=np.int32))
                row_cursor += len(current)
                offset = stop - 1

    if not result["angles"]:
        return None
    return {key: np.concatenate(values, axis=0) for key, values in result.items()}


def split_records(data_root, metadata, split: str, limit: int | None = None):
    splits = load_splits(data_root, metadata)
    records = splits[split]
    if limit is not None:
        records = records[: int(limit)]
    return records
