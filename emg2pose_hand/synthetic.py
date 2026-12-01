"""Small official-schema fixtures for exercising the complete entry points."""
from __future__ import annotations

import csv
from pathlib import Path

import h5py
import numpy as np


def make_smoke_data(root: str | Path, seed: int = 42) -> Path:
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    rows = []
    dtype = np.dtype([("time", "<f8"), ("joint_angles", "<f8", (20,)), ("emg", "<f4", (16,))])
    for split_index, split in enumerate(("train", "val", "test")):
        name = f"synthetic_{split}"
        data = np.zeros(1200, dtype=dtype)
        time = np.arange(len(data)) / 2000.0
        data["time"] = time
        phase = np.arange(20)[None, :] * 0.1 + split_index * 0.2
        data["joint_angles"] = 0.2 + 0.1 * np.sin(2 * np.pi * time[:, None] + phase)
        data["emg"] = rng.normal(size=(len(data), 16))
        destination = root / f"{name}.hdf5"
        unchanged = False
        if destination.exists():
            with h5py.File(destination, "r") as handle:
                unchanged = np.array_equal(handle["emg2pose/timeseries"][:], data)
        if not unchanged:
            with h5py.File(destination, "w") as handle:
                group = handle.create_group("emg2pose")
                group.create_dataset("timeseries", data=data)
                group.attrs.update(sample_rate=2000.0, num_channels=16, side="right", user=f"smoke_{split}")
        rows.append({"filename": name, "split": split, "generalization": "user"})
    metadata = root / "metadata.csv"
    with metadata.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["filename", "split", "generalization"])
        writer.writeheader()
        writer.writerows(rows)
    return metadata

