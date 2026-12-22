"""Build screen50-compatible frozen drives from the training and validation splits."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from scipy.spatial import cKDTree
from torch.utils.data import DataLoader

from .controls import load_model, save
from .data import EMGWindowDataset, load_splits, validate_standardizer


def pair_holds(poses, sessions):
    fe = [0, 2, 3, 5, 6, 7, 9, 10, 11, 13, 14, 15, 17, 18, 19]
    q = poses[:, 0]
    d = poses[:, 10, fe] - q[:, fe]
    still = np.ptp(poses[:, :, fe], axis=1).max(1) <= 5
    holds = np.flatnonzero(still & (abs(d).max(1) <= 2))
    joint = abs(d).argmax(1)
    peak = d[np.arange(len(d)), joint]
    pairs = []
    for sign in (-1, 1):
        src = np.flatnonzero(sign * peak >= 10)
        if not len(src):
            continue
        tree = cKDTree(q[src])
        for chunk in np.array_split(holds, 32):
            if not len(chunk):
                continue
            dist, k = tree.query(q[chunk], k=list(range(1, min(64, len(src)) + 1)))
            donor = src[k]
            target = np.asarray(fe)[joint[donor]]
            valid = (sessions[chunk, None] != sessions[donor]) & (dist <= 15 * np.sqrt(20))
            valid &= abs(q[chunk[:, None], target] - q[donor, target]) <= 10
            r = np.flatnonzero(valid.any(1))
            c = valid.argmax(1)[r]
            pairs.extend(zip(chunk[r], donor[r, c], target[r, c], np.full(len(r), sign)))
    if not pairs:
        raise ValueError("No compatible hold and motion pairs")
    return torch.tensor(np.asarray(pairs), dtype=torch.long)


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch", type=int, default=32)
    args = parser.parse_args()
    source = args.root / "gru/checkpoints/best.ckpt"
    model, ck = load_model(source, args.device)
    records = load_splits(args.data, args.data / "metadata.csv")
    validate_standardizer(ck["normalization"], records["train"])
    folder = args.root / "screen50"
    folder.mkdir()
    marker = folder / "incomplete"
    marker.touch()
    poses, sessions = [], []
    manifest = {"sha256": hashlib.sha256(source.read_bytes()).hexdigest()}
    for split in ("train", "val"):
        ds = EMGWindowDataset(records[split], ck["normalization"], history_samples=400,
                              output_stride=20, rollout_steps=500, window_stride=10000)
        (folder / split).mkdir()
        manifest[split] = len(ds)
        for i, batch in enumerate(DataLoader(ds, batch_size=args.batch)):
            u = model._encode_windows(batch["emg"].to(args.device))
            y = batch["joint_angles"]
            save((u.cpu(), y), folder / split / f"{i * args.batch:06}.pt")
            if split == "train":
                poses.append(y[:, 60:111].rad2deg().numpy())
                sessions.extend(batch["session_id"])
        ds.close()
    pairs = pair_holds(np.concatenate(poses), np.asarray(sessions))
    save(pairs, folder / "pairs.pt")
    (folder / "manifest.json").write_text(json.dumps(manifest, indent=2))
    marker.unlink()


if __name__ == "__main__":
    main()
