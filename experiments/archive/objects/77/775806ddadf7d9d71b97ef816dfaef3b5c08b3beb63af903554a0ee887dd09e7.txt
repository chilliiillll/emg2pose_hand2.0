"""Shared rollout helper with intervention hooks.

Mirrors ``emg2pose_hand.evaluation.predict_session`` (same anchor grid, same
chunk hand-off, same exclusion of the initialising pose from scoring) but
exposes two hook points:

* ``emg_hook`` runs on the standardised EMG before windowing  -> input ablations
* ``drive_hook`` runs on the encoder output before the GRU    -> drive ablations

Keeping the loop identical to the official evaluator is deliberate: numbers
produced here are comparable with ``evaluate.py`` output without a caveat.
"""
from __future__ import annotations

from pathlib import Path
from typing import Callable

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
    result = {key: [] for key in OUTPUTS}

    with torch.inference_mode():
        for run_id, (start, end) in enumerate(runs):
            anchors = np.arange(start + history - 1, end, stride)
            if len(anchors) < 2:
                continue
            angle = torch.as_tensor(target[anchors[0]], device=device).unsqueeze(0)
            velocity = torch.zeros_like(angle)
            hidden = None
            offset = 0
            while offset < len(anchors) - 1:
                stop = min(offset + chunk_steps, len(anchors))
                raw = normalized[anchors[offset] - history + 1: anchors[stop - 1] + 1]
                raw_tensor = torch.as_tensor(
                    np.ascontiguousarray(raw.T), device=device).unsqueeze(0)

                # --- encoder, chunked on the window axis exactly like CNNHand.forward
                windows = raw_tensor.unfold(-1, history, stride)          # [1,16,S,history]
                batch, channels, steps, _ = windows.shape
                per_chunk = max(1, model.encoder_chunk_size // batch)
                activations = []
                for begin in range(0, steps, per_chunk):
                    finish = min(begin + per_chunk, steps)
                    block = windows[:, :, begin:finish, :].permute(0, 2, 1, 3)
                    block = block.reshape(-1, channels, history)
                    activations.append(
                        model.encoder(block).reshape(batch, finish - begin, -1))
                drives = torch.cat(activations, dim=1)

                if drive_hook is not None:
                    drives = drive_hook(drives, anchors[offset:stop], target)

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
