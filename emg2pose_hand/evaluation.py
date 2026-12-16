"""Stateful evaluation of an EMG-driven hand, initialized once per valid run."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import math

import h5py
import numpy as np
import torch

from emg2pose_hand.data import valid_runs, validate_standardizer, validate_timeseries


@dataclass
class AngleMetrics:
    """Sample-weighted degree errors and per-joint R² without storing trajectories."""

    num_joints: int = 20
    count: int = 0
    absolute_error: np.ndarray = field(init=False)
    squared_error: np.ndarray = field(init=False)
    target_sum: np.ndarray = field(init=False)
    target_squared_sum: np.ndarray = field(init=False)

    def __post_init__(self):
        self.absolute_error = np.zeros(self.num_joints, dtype=np.float64)
        self.squared_error = np.zeros(self.num_joints, dtype=np.float64)
        self.target_sum = np.zeros(self.num_joints, dtype=np.float64)
        self.target_squared_sum = np.zeros(self.num_joints, dtype=np.float64)

    def update(self, predicted, target):
        predicted = np.asarray(predicted, dtype=np.float64)
        target = np.asarray(target, dtype=np.float64)
        if predicted.shape != target.shape or target.ndim != 2 or target.shape[1] != self.num_joints:
            raise ValueError("Expected matching [time, joint] prediction and target arrays")
        if not np.isfinite(predicted).all() or not np.isfinite(target).all():
            raise ValueError("Non-finite prediction or target encountered during evaluation")
        difference = np.rad2deg(predicted - target)
        target_degrees = np.rad2deg(target)
        self.count += len(target)
        self.absolute_error += np.abs(difference).sum(axis=0)
        self.squared_error += np.square(difference).sum(axis=0)
        self.target_sum += target_degrees.sum(axis=0)
        self.target_squared_sum += np.square(target_degrees).sum(axis=0)

    def result(self, joint_names):
        if self.count == 0:
            return {"samples": 0, "mae_deg": None, "rmse_deg": None, "mean_r2": None, "per_joint": {}}
        denominator = self.target_squared_sum - self.target_sum**2 / self.count
        r_squared = np.full(self.num_joints, np.nan)
        valid = denominator > 1e-10
        r_squared[valid] = 1 - self.squared_error[valid] / denominator[valid]
        per_joint = {}
        for index, name in enumerate(joint_names):
            per_joint[name] = {
                "mae_deg": float(self.absolute_error[index] / self.count),
                "rmse_deg": float(math.sqrt(self.squared_error[index] / self.count)),
                "r2": float(r_squared[index]) if valid[index] else None,
            }
        return {
            "samples": self.count,
            "mae_deg": float(self.absolute_error.sum() / (self.count * self.num_joints)),
            "rmse_deg": float(math.sqrt(self.squared_error.sum() / (self.count * self.num_joints))),
            "mean_r2": float(r_squared[valid].mean()) if valid.any() else None,
            "per_joint": per_joint,
        }


def predict_session(model, session_path, stats, *, device="cpu", chunk_steps=256):
    """Score each contiguous valid run using the decoder's inference protocol.

    Rollout decoders carry their state across chunks. TCN chunks overlap by
    the receptive field and score only predictions with complete histories.
    """
    if chunk_steps < 2:
        raise ValueError("chunk_steps must be at least 2 to advance the state")
    validate_standardizer(stats)
    if not np.isclose(model.dt, model.output_stride / 2000.0):
        raise ValueError("Checkpoint dynamics dt does not match its EMG output stride")
    with h5py.File(session_path, "r") as handle:
        dataset = validate_timeseries(handle)
        runs = valid_runs(dataset)
        data = dataset[:]
    emg = np.asarray(data["emg"], dtype=np.float32)
    target = np.asarray(data["joint_angles"], dtype=np.float32)
    timestamps = np.asarray(data["time"], dtype=np.float64)
    mean = np.asarray(stats["mean"], dtype=np.float32)
    standard_deviation = np.asarray(stats["std"], dtype=np.float32)
    normalized = (emg - mean) / standard_deviation
    history = model.history_samples
    stride = model.output_stride
    outputs = ("angles", "velocities", "activations")
    if model.decoder_type == "msk":
        outputs += ("forces", "torques")
    if model.decoder_type == "gru_activation_memory":
        outputs += ("drives",)
    result = {key: [] for key in (*outputs, "target", "timestamps", "initialized", "run_id")}
    model.eval()
    if model.decoder_type == "independent_tcn":
        return _predict_tcn_runs(model, normalized, target, timestamps, runs, device, chunk_steps)
    with torch.inference_mode():
        for run_id, (start, end) in enumerate(runs):
            anchors = np.arange(start + history - 1, end, stride)
            if len(anchors) < 2:
                continue
            angle = torch.as_tensor(target[anchors[0]], device=device).unsqueeze(0)
            velocity = torch.zeros_like(angle)
            hidden = None
            memory = {}
            offset = 0
            while offset < len(anchors) - 1:
                stop = min(offset + chunk_steps, len(anchors))
                raw = normalized[anchors[offset] - history + 1 : anchors[stop - 1] + 1]
                raw_tensor = torch.as_tensor(np.ascontiguousarray(raw.T), device=device).unsqueeze(0)
                prediction = model(raw_tensor, angle, velocity, hidden=hidden, **memory)
                angle = prediction["angles"][:, -1]
                velocity = prediction["velocities"][:, -1]
                hidden = prediction.get("final_hidden")
                if "final_previous_activation" in prediction:
                    memory["previous_activation"] = prediction["final_previous_activation"]
                if "final_drive_history" in prediction:
                    memory["drive_history"] = prediction["final_drive_history"]
                keep = 0 if offset == 0 else 1
                current_anchors = anchors[offset + keep : stop]
                for key in outputs:
                    values = prediction[key][0, keep:].cpu().numpy()
                    if not np.isfinite(values).all():
                        raise FloatingPointError(f"Non-finite {key} in {session_path}, run {run_id}")
                    result[key].append(values)
                result["target"].append(target[current_anchors])
                result["timestamps"].append(timestamps[current_anchors])
                initialized = np.zeros(len(current_anchors), dtype=bool)
                if offset == 0:
                    initialized[0] = True
                result["initialized"].append(initialized)
                result["run_id"].append(np.full(len(current_anchors), run_id, dtype=np.int32))
                offset = stop - 1
    if not result["angles"]:
        return None
    return {key: np.concatenate(values, axis=0) for key, values in result.items()}


@torch.inference_mode()
def _predict_tcn_runs(model, emg, target, timestamps, runs, device, chunk_steps):
    result = {key: [] for key in (
        "angles", "velocities", "activations", "target", "timestamps", "initialized", "run_id",
    )}
    history, stride = model.history_samples, model.output_stride
    first_target = model.decoder.context_steps + 1
    for run_id, (start, end) in enumerate(runs):
        anchors = np.arange(start + history - 1, end, stride)
        previous = None
        for offset in range(first_target, len(anchors), chunk_steps):
            stop = min(offset + chunk_steps, len(anchors))
            first_sample = anchors[offset - first_target] - history + 1
            raw = np.ascontiguousarray(emg[first_sample:anchors[stop - 1] + 1].T)
            prediction = model(torch.as_tensor(raw, device=device).unsqueeze(0))
            angles = prediction["angles"][0].cpu().numpy()
            drives = prediction["activations"][0, model.decoder.context_steps:].cpu().numpy()
            if not np.isfinite(angles).all() or not np.isfinite(drives).all():
                raise FloatingPointError(f"Non-finite TCN prediction in run {run_id}")
            current = anchors[offset:stop]
            predicted_poses = np.concatenate((angles[:1] if previous is None else previous, angles))
            result["angles"].append(angles)
            result["velocities"].append(np.diff(predicted_poses, axis=0) / model.dt)
            result["activations"].append(drives)
            result["target"].append(target[current])
            result["timestamps"].append(timestamps[current])
            result["initialized"].append(np.zeros(len(current), dtype=bool))
            result["run_id"].append(np.full(len(current), run_id, dtype=np.int32))
            previous = angles[-1:]
    if not result["angles"]:
        return None
    return {key: np.concatenate(values, axis=0) for key, values in result.items()}


def save_prediction(path, prediction, session_id, *, decoder_type=None, encoder_type=None):
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    metadata = {"session_id": np.asarray(session_id)}
    if decoder_type is not None:
        metadata["decoder_type"] = np.asarray(decoder_type)
    if encoder_type is not None:
        metadata["encoder_type"] = np.asarray(encoder_type)
    np.savez_compressed(destination, **prediction, **metadata)
