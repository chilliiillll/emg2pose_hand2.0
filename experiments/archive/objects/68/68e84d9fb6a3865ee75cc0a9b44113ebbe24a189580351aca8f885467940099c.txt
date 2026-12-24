"""Official split loading, train-only normalization, and causal EMG sequences."""
from __future__ import annotations

import bisect
import csv
import hashlib
import json
import os
import tempfile
from collections import OrderedDict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset

SAMPLE_RATE = 2000
NUM_CHANNELS = 16
NUM_JOINTS = 20


@dataclass(frozen=True)
class SessionRecord:
    path: Path
    split: str
    generalization: str = ""
    filename: str = ""


def load_splits(data_root: str | Path, metadata_file: str | Path,
                *, allow_missing: bool = False) -> dict[str, list[SessionRecord]]:
    """Use the CSV's existing split column. Never randomly split sessions/windows.

    Missing files raise by default. ``allow_missing`` is an explicit subset-data
    option and retains the published split assignments for files that are present.
    """
    root = Path(data_root).expanduser().resolve()
    metadata = Path(metadata_file).expanduser()
    if not metadata.is_absolute():
        metadata = root / metadata
    splits: dict[str, list[SessionRecord]] = {name: [] for name in ("train", "val", "test")}
    seen: set[Path] = set()
    with metadata.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if not {"filename", "split"}.issubset(reader.fieldnames or []):
            raise ValueError("Metadata CSV must contain filename and split columns")
        for row in reader:
            split = row["split"].strip()
            if split not in splits:
                raise ValueError(f"Unsupported official split {split!r}")
            name = row["filename"].strip()
            if not name:
                raise ValueError("Metadata contains an empty filename")
            relative = Path(name)
            if not relative.suffix:
                relative = relative.with_suffix(".hdf5")
            path = (root / relative).resolve()
            if not path.is_relative_to(root):
                raise ValueError(f"Session path leaves data_root: {name}")
            if path in seen:
                raise ValueError(f"Duplicate session, possibly across splits: {name}")
            seen.add(path)
            if not path.is_file():
                if allow_missing:
                    continue
                raise FileNotFoundError(path)
            splits[split].append(SessionRecord(path, split, row.get("generalization", ""), name))
    for records in splits.values():
        records.sort(key=lambda record: str(record.path))
    return splits


def validate_timeseries(handle: h5py.File) -> h5py.Dataset:
    dataset = handle["emg2pose/timeseries"]
    fields = dataset.dtype.fields or {}
    if not {"emg", "joint_angles", "time"}.issubset(fields):
        raise ValueError(f"{handle.filename}: expected compound emg/joint_angles/time fields")
    if fields["emg"][0].shape != (NUM_CHANNELS,):
        raise ValueError(f"{handle.filename}: expected {NUM_CHANNELS} EMG channels")
    if fields["joint_angles"][0].shape != (NUM_JOINTS,):
        raise ValueError(f"{handle.filename}: expected {NUM_JOINTS} joint angles")
    sample_rate = handle["emg2pose"].attrs.get("sample_rate", SAMPLE_RATE)
    if not np.isclose(float(sample_rate), SAMPLE_RATE):
        raise ValueError(f"{handle.filename}: expected {SAMPLE_RATE} Hz EMG")
    return dataset


def _fingerprint(records: Sequence[SessionRecord]) -> str:
    sources = []
    for record in sorted(records, key=lambda item: str(item.path.resolve())):
        stat = record.path.stat()
        sources.append([str(record.path.resolve()), record.split, stat.st_size, stat.st_mtime_ns])
    return hashlib.sha256(json.dumps(sources, ensure_ascii=True).encode()).hexdigest()


def _train_records(records: Sequence[SessionRecord]) -> None:
    if not records or any(record.split != "train" for record in records):
        raise ValueError("Standardization requires nonempty, exclusively train-split records")
    if len({record.path.resolve() for record in records}) != len(records):
        raise ValueError("Duplicate training sessions would bias normalization")


def _check_stats(stats: dict) -> None:
    if stats.get("version") != 1 or stats.get("sample_rate") != SAMPLE_RATE:
        raise ValueError("Unsupported normalization statistics")
    mean = np.asarray(stats.get("mean"), dtype=np.float64)
    std = np.asarray(stats.get("std"), dtype=np.float64)
    if mean.shape != (NUM_CHANNELS,) or std.shape != (NUM_CHANNELS,):
        raise ValueError("Statistics must contain 16 channel means and standard deviations")
    if not np.isfinite(mean).all() or not np.isfinite(std).all() or (std <= 0).any():
        raise ValueError("Normalization statistics must be finite with positive standard deviations")
    if stats.get("count", 0) <= 0 or stats.get("fitted_split") != "train":
        raise ValueError("Normalization must have been fitted on the training split")


def fit_standardizer(train_records: Sequence[SessionRecord], output_path: str | Path,
                     *, chunk_size: int = 65536) -> dict:
    """Fit population mean/std over finite raw training EMG rows, once per sample.

    Overlapping windows never reweight samples. All-zero variance channels get
    a scale of one. Atomic replacement prevents a partial JSON cache on failure.
    """
    _train_records(train_records)
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    fingerprint = _fingerprint(train_records)
    count = 0
    mean = np.zeros(NUM_CHANNELS, dtype=np.float64)
    squared = np.zeros(NUM_CHANNELS, dtype=np.float64)
    for record in train_records:
        with h5py.File(record.path, "r") as handle:
            dataset = validate_timeseries(handle)
            for start in range(0, len(dataset), chunk_size):
                emg = np.asarray(dataset.fields("emg")[start:start + chunk_size], dtype=np.float64)
                emg = emg[np.isfinite(emg).all(axis=1)]
                size = len(emg)
                if not size:
                    continue
                batch_mean = emg.mean(axis=0)
                batch_squared = ((emg - batch_mean) ** 2).sum(axis=0)
                delta = batch_mean - mean
                total = count + size
                squared += batch_squared + delta ** 2 * count * size / total
                mean += delta * size / total
                count = total
    if not count:
        raise ValueError("Training data contains no finite EMG samples")
    if _fingerprint(train_records) != fingerprint:
        raise RuntimeError("Training files changed while normalization was being fitted")
    std = np.sqrt(np.maximum(squared / count, 0))
    std[std < 1e-8] = 1.0
    stats = {
        "version": 1, "fitted_split": "train", "sample_rate": SAMPLE_RATE,
        "count": count, "mean": mean.tolist(), "std": std.tolist(),
        "source_fingerprint": fingerprint,
        "source_files": [str(record.path.resolve()) for record in train_records],
        "population": "finite raw EMG rows, once per training sample",
    }
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=destination.name, suffix=".tmp", dir=destination.parent)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            json.dump(stats, handle, indent=2)
            handle.write("\n")
        os.replace(temporary, destination)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)
    return stats


def validate_standardizer(stats: dict, train_records: Sequence[SessionRecord] | None = None) -> None:
    """Validate serialized statistics, optionally checking their training sources."""
    _check_stats(stats)
    if train_records is not None:
        _train_records(train_records)
        if stats.get("source_fingerprint") != _fingerprint(train_records):
            raise ValueError("Normalization cache does not match the current training files/split")


def load_standardizer(path: str | Path, train_records: Sequence[SessionRecord] | None = None) -> dict:
    with Path(path).open(encoding="utf-8-sig") as handle:
        stats = json.load(handle)
    validate_standardizer(stats, train_records)
    return stats


def valid_runs(dataset: h5py.Dataset, chunk_size: int = 65536) -> list[tuple[int, int]]:
    """Return half-open finite, IK-valid, contiguous 2 kHz runs."""
    count = len(dataset)
    valid = np.empty(count, dtype=bool)
    timestamps = np.empty(count, dtype=np.float64)
    for start in range(0, count, chunk_size):
        end = min(start + chunk_size, count)
        chunk = dataset[start:end]
        angles = chunk["joint_angles"]
        timestamps[start:end] = chunk["time"]
        valid[start:end] = (np.isfinite(chunk["emg"]).all(axis=1)
                            & np.isfinite(angles).all(axis=1)
                            & ~np.isclose(angles, 0).all(axis=1)
                            & np.isfinite(chunk["time"]))
    if not count:
        return []
    # The absolute tolerance accommodates float64 epoch timestamp quantization.
    continuous = np.isclose(np.diff(timestamps), 1 / SAMPLE_RATE, rtol=0.05, atol=1e-6)
    connected = valid[:-1] & valid[1:] & continuous
    starts = np.flatnonzero(valid & ~np.concatenate(([False], connected)))
    ends = np.flatnonzero(valid & ~np.concatenate((connected, [False]))) + 1
    return list(zip(starts.tolist(), ends.tolist()))


def _session_runs(record):
    with h5py.File(record.path, "r") as handle:
        return valid_runs(validate_timeseries(handle))


class EMGWindowDataset(Dataset):
    """Causal windows with aligned multi-step labels and an explicit initial pose.

    Every encoder window ends exactly at its target timestamp. The first target
    is the supplied initial pose, with zero initial angular velocity. Later labels
    supervise the decoder rollout. HDF5 handles are lazy and bounded per worker.
    """
    def __init__(self, records: Sequence[SessionRecord], stats: dict,
                 history_samples: int = 400, output_stride: int = 20,
                 rollout_steps: int = 50, window_stride: int = 2000,
                 max_open_files: int = 2, index_workers: int = 0):
        for name, value in (("history_samples", history_samples), ("output_stride", output_stride),
                            ("rollout_steps", rollout_steps), ("window_stride", window_stride),
                            ("max_open_files", max_open_files)):
            if not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if rollout_steps < 2:
            raise ValueError("rollout_steps must be at least two for dynamics supervision")
        _check_stats(stats)
        self.records = list(records)
        self.history_samples = history_samples
        self.output_stride = output_stride
        self.rollout_steps = rollout_steps
        self.window_stride = window_stride
        self.max_open_files = max_open_files
        self.sample_length = history_samples + (rollout_steps - 1) * output_stride
        self.mean = np.asarray(stats["mean"], dtype=np.float32)
        self.std = np.asarray(stats["std"], dtype=np.float32)
        self._blocks: list[tuple[int, int, int]] = []
        self._cumulative: list[int] = []
        self._handles: OrderedDict[int, h5py.File] = OrderedDict()
        self._pid = os.getpid()
        if index_workers > 1:
            with ProcessPoolExecutor(max_workers=index_workers) as pool:
                self._index_runs(pool.map(_session_runs, self.records, chunksize=8))
        else:
            self._index_runs(map(_session_runs, self.records))

    def _index_runs(self, session_runs):
        total = 0
        for session_index, runs in enumerate(session_runs):
            for start, end in runs:
                windows = (end - start - self.sample_length) // self.window_stride + 1
                if windows > 0:
                    self._blocks.append((session_index, start, windows))
                    total += windows
                    self._cumulative.append(total)

    def __len__(self) -> int:
        return self._cumulative[-1] if self._cumulative else 0

    def _dataset(self, session_index: int) -> h5py.Dataset:
        if self._pid != os.getpid():
            self.close()
            self._pid = os.getpid()
        if session_index in self._handles:
            self._handles.move_to_end(session_index)
        else:
            self._handles[session_index] = h5py.File(self.records[session_index].path, "r")
            while len(self._handles) > self.max_open_files:
                _, handle = self._handles.popitem(last=False)
                handle.close()
        return self._handles[session_index]["emg2pose/timeseries"]

    def __getitem__(self, index: int) -> dict:
        if index < 0:
            index += len(self)
        if not 0 <= index < len(self):
            raise IndexError(index)
        block_index = bisect.bisect_right(self._cumulative, index)
        session_index, block_start, _ = self._blocks[block_index]
        previous = self._cumulative[block_index - 1] if block_index else 0
        start = block_start + (index - previous) * self.window_stride
        rows = self._dataset(session_index)[start:start + self.sample_length]
        indices = self.history_samples - 1 + np.arange(self.rollout_steps) * self.output_stride
        angles = np.asarray(rows["joint_angles"][indices], dtype=np.float32).copy()
        times = np.asarray(rows["time"][indices], dtype=np.float64).copy()
        emg = (np.asarray(rows["emg"], dtype=np.float32) - self.mean) / self.std
        record = self.records[session_index]
        return {
            "emg": torch.from_numpy(np.ascontiguousarray(emg.T)),
            "joint_angles": torch.from_numpy(angles),
            "timestamps": torch.from_numpy(times),
            "dt": torch.from_numpy(np.diff(times).astype(np.float32)),
            "q0": torch.from_numpy(angles[0].copy()),
            "v0": torch.zeros(NUM_JOINTS),
            "session_id": record.path.stem,
            "generalization": record.generalization,
            "start_index": start,
        }

    def close(self) -> None:
        for handle in self._handles.values():
            handle.close()
        self._handles.clear()

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_handles"] = OrderedDict()
        return state

    def __del__(self):
        if hasattr(self, "_handles"):
            self.close()
