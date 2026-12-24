"""Batch independent GRU rollouts without crossing valid-run boundaries."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from itertools import islice
from multiprocessing import get_context

import h5py
import numpy as np
import torch

from emg2pose_hand.data import valid_runs, validate_standardizer, validate_timeseries


@dataclass
class Session:
    emg: np.ndarray
    target: np.ndarray
    timestamps: np.ndarray
    runs: list[tuple[int, np.ndarray]]
    parts: list[dict[str, np.ndarray]] = field(default_factory=list)

    def prediction(self):
        if not self.parts:
            return None
        return {
            key: np.concatenate([part[key] for part in self.parts], axis=0)
            for key in self.parts[0]
        }


@dataclass
class Rollout:
    session: Session
    remaining_runs: object
    run_id: int = 0
    anchors: np.ndarray | None = None
    offset: int = 0
    angle: torch.Tensor | None = None
    velocity: torch.Tensor | None = None
    hidden: torch.Tensor | None = None

    def advance_run(self, device):
        run = next(self.remaining_runs, None)
        if run is None:
            return False
        self.run_id, self.anchors = run
        self.offset = 0
        self.angle = torch.as_tensor(self.session.target[self.anchors[0]], device=device)
        self.velocity = torch.zeros_like(self.angle)
        self.hidden = None
        return True


def _load_session(path, mean, std, history, stride):
    with h5py.File(path, "r") as handle:
        data = validate_timeseries(handle)[:]
    runs = []
    for run_id, (start, end) in enumerate(valid_runs(data)):
        anchors = np.arange(start + history - 1, end, stride)
        if len(anchors) >= 2:
            runs.append((run_id, anchors))
    normalized = (np.asarray(data["emg"], dtype=np.float32) - mean) / std
    return Session(normalized, data["joint_angles"].astype(np.float32),
                   data["time"].astype(np.float64), runs)


@torch.inference_mode()
def _rollout_batch(model, sessions, device, chunk_steps):
    active = []
    for session in sessions:
        rollout = Rollout(session, iter(session.runs))
        if rollout.advance_run(device):
            active.append(rollout)

    history, stride = model.history_samples, model.output_stride
    keys = ("angles", "velocities", "activations")
    widths = (model.num_joints, model.num_joints, model.num_drives)
    while active:
        stops = [min(run.offset + chunk_steps, len(run.anchors)) for run in active]
        steps = max(stop - run.offset for run, stop in zip(active, stops))
        raw = np.zeros((len(active), 16, history + (steps - 1) * stride), dtype=np.float32)
        for row, (run, stop) in enumerate(zip(active, stops)):
            emg = run.session.emg[run.anchors[run.offset] - history + 1 : run.anchors[stop - 1] + 1]
            raw[row, :, :len(emg)] = emg.T
        angle = torch.stack([run.angle for run in active])
        velocity = torch.stack([run.velocity for run in active])
        zero_hidden = angle.new_zeros(model.decoder.cell.hidden_size)
        hidden = torch.stack([zero_hidden if run.hidden is None else run.hidden for run in active])
        prediction = model(torch.from_numpy(raw).to(device), angle, velocity, hidden=hidden)
        values = torch.cat([prediction[key] for key in keys], dim=-1).cpu().numpy()

        continuing = []
        for row, (run, stop) in enumerate(zip(active, stops)):
            keep = int(run.offset != 0)
            anchors = run.anchors[run.offset + keep : stop]
            actual = values[row, keep : stop - run.offset]
            if not np.isfinite(actual).all():
                raise FloatingPointError(f"Non-finite prediction in batch row {row}, run {run.run_id}")
            initialized = np.zeros(len(anchors), dtype=bool)
            initialized[0] = keep == 0
            part = dict(zip(keys, np.split(actual, np.cumsum(widths)[:-1], axis=1)))
            part.update(target=run.session.target[anchors], timestamps=run.session.timestamps[anchors],
                        initialized=initialized, run_id=np.full(len(anchors), run.run_id, dtype=np.int32))
            run.session.parts.append(part)
            if stop < len(run.anchors):
                # Every continuing row consumed the full, unpadded chunk.
                run.offset = stop - 1
                run.angle = prediction["angles"][row, -1]
                run.velocity = prediction["velocities"][row, -1]
                run.hidden = prediction["final_hidden"][row]
                continuing.append(run)
            elif run.advance_run(device):
                continuing.append(run)
        active = continuing


def predict_sessions(model, records, stats, *, device, chunk_steps, batch_size, workers):
    """Yield predictions in metadata order while prefetching one group from disk."""
    if model.decoder_type != "gru":
        raise ValueError("Batched evaluation requires the GRU decoder")
    if not np.isclose(model.dt, model.output_stride / 2000.0):
        raise ValueError("Checkpoint dynamics dt does not match its EMG output stride")
    validate_standardizer(stats)
    load_args = (np.asarray(stats["mean"], dtype=np.float32),
                 np.asarray(stats["std"], dtype=np.float32),
                 model.history_samples, model.output_stride)
    records = iter(records)
    with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as pool:
        pending = [pool.submit(_load_session, record.path, *load_args)
                   for record in islice(records, batch_size)]
        while pending:
            sessions = [future.result() for future in pending]
            pending = [pool.submit(_load_session, record.path, *load_args)
                       for record in islice(records, batch_size)]
            _rollout_batch(model, sessions, device, chunk_steps)
            yield from (session.prediction() for session in sessions)
