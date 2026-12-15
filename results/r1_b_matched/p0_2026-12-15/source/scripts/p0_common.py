"""Shared B-match validation data, causal drive cache and paired statistics."""
from concurrent.futures import ThreadPoolExecutor
from collections import deque
from hashlib import sha256
from io import BytesIO
import csv
import json
from pathlib import Path

import h5py
import numpy as np
import torch

from emg2pose_hand.constants import JOINT_NAMES
from emg2pose_hand.data import valid_runs, validate_timeseries
from scripts._rollout import load_model

HISTORY = 400
STRIDE = 20
DT = 0.01
HORIZON = 10
SEED = 20261215
FLEXION = np.array([i for i, name in enumerate(JOINT_NAMES) if name.endswith("_FE")])
# Motion strata use peak absolute flexion displacement over the following 100 ms.
HOLD = 2.0
FAST = 10.0
ALPHAS = (0.01, 0.1, 1.0, 10.0, 100.0)


def write_json(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def setup(args):
    cache = args.output / "drives"
    cache.mkdir(parents=True, exist_ok=True)
    return cache


def read_record(root, name):
    path = root / name
    if not path.suffix:
        path = path.with_suffix(".hdf5")
    if not path.resolve().is_relative_to(root.resolve()):
        raise ValueError(f"Invalid recording path {name}")
    with h5py.File(BytesIO(path.read_bytes()), "r") as handle:
        data = validate_timeseries(handle)[:]
    runs = []
    for start, end in valid_runs(data):
        anchors = np.arange(start + HISTORY - 1, end, STRIDE)
        if len(anchors) >= 2:
            emg = np.ascontiguousarray(data["emg"][start:anchors[-1]+1].T, dtype=np.float32)
            target = np.ascontiguousarray(data["joint_angles"][anchors], dtype=np.float32)
            runs.append((emg, target))
    return runs


def prefetch(entries, root, workers):
    pending = deque()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for entry in entries:
            pending.append((entry, pool.submit(read_record, root, entry["filename"])))
            if len(pending) >= 2 * workers:
                record, job = pending.popleft()
                yield record, job.result()
        while pending:
            record, job = pending.popleft()
            yield record, job.result()


def step(decoder, drive, pose, hidden):
    hidden = decoder.cell(torch.cat((drive, pose), dim=-1), hidden)
    prediction = decoder.readout(hidden)
    if decoder.joint_qkv is not None:
        prediction = prediction + decoder.joint_qkv(hidden, pose, drive)
    return prediction.to(pose.dtype), hidden


@torch.inference_mode()
def encode_recordings(model, stats, batch, device, chunk):
    lengths = [len(q) for _, runs in batch for _, q in runs]
    if not lengths:
        return [(entry, []) for entry, _ in batch]
    mean = torch.as_tensor(stats["mean"], device=device, dtype=torch.float32)[None, :, None]
    std = torch.as_tensor(stats["std"], device=device, dtype=torch.float32)[None, :, None]
    windows = []
    for _, runs in batch:
        for raw, _ in runs:
            signal = (torch.from_numpy(raw).to(device)[None] - mean) / std
            windows.append(signal[0].unfold(-1, HISTORY, STRIDE).transpose(0, 1))
    # Concatenate small blocks so even a long recording stays within the encoder limit.
    blocks = []
    pending = []
    count = 0
    for sequence in windows:
        for block in sequence.split(chunk):
            if count + len(block) > chunk:
                blocks.append(model.encoder(torch.cat(pending)).cpu())
                pending, count = [], 0
            pending.append(block)
            count += len(block)
    if pending:
        blocks.append(model.encoder(torch.cat(pending)).cpu())
    drive_arrays = np.split(torch.cat(blocks).numpy(), np.cumsum(lengths)[:-1])
    # Batch similar run lengths and stop at each group's longest actual run.
    items = [(u, q) for u, (_, q) in zip(drive_arrays, (run for _, runs in batch for run in runs), strict=True)]
    results = [None] * len(items)
    order = sorted(range(len(items)), key=lambda i: len(items[i][1]))
    for offset in range(0, len(order), 32):
        group = order[offset:offset+32]
        length = max(len(items[i][1]) for i in group)
        driven = np.zeros((len(group), length, items[group[0]][0].shape[1]), dtype=np.float32)
        initial = np.stack([items[i][1][0] for i in group])
        for row, i in enumerate(group):
            driven[row, :len(items[i][0])] = items[i][0]
        u = torch.as_tensor(driven, device=device)
        pose = torch.as_tensor(initial, device=device)
        hidden = pose.new_zeros((len(group), model.decoder.cell.hidden_size))
        poses = [pose]
        states = [hidden]
        for drive in u[:, :-1].unbind(dim=1):
            pose, hidden = step(model.decoder, drive, pose, hidden)
            poses.append(pose)
            states.append(hidden)
        poses = torch.stack(poses, dim=1).cpu().numpy()
        states = torch.stack(states, dim=1).cpu().numpy()
        for row, i in enumerate(group):
            drive, target = items[i]
            results[i] = (drive, target, poses[row, :len(target)], states[row, :len(target)])
    result = iter(results)
    return [(entry, [next(result) for _ in runs]) for entry, runs in batch]


def build_cache(args):
    cache = setup(args)
    checkpoint_hash = sha256(args.checkpoint.read_bytes()).hexdigest()
    metadata = args.data_root / "metadata.csv"
    with metadata.open(encoding="utf-8-sig", newline="") as handle:
        rows = [row for row in csv.DictReader(handle) if row["split"].strip() == "val"]
    rows.sort(key=lambda row: row["filename"])
    if not 6 <= args.sessions <= len(rows):
        raise ValueError(f"Choose between 6 and {len(rows)} validation recordings")
    rng = np.random.default_rng(SEED)
    ids = rng.permutation(len(rows))[:args.sessions]
    fit_end = args.sessions // 3
    tune_end = fit_end + args.sessions // 6
    entries = []
    for index, row_id in enumerate(ids):
        row = rows[row_id]
        fold = "fit" if index < fit_end else "tune" if index < tune_end else "score"
        entries.append(dict(id=index, filename=row["filename"].strip(), user=row["user"].strip(), fold=fold))
    if len({entry["filename"] for entry in entries}) != len(entries):
        raise ValueError("Validation metadata has duplicate recordings")
    protocol = dict(version=1, checkpoint_sha256=checkpoint_hash, device=args.device,
                    metadata_sha256=sha256(metadata.read_bytes()).hexdigest(), entries=entries)
    manifest = cache / "manifest.json"
    if manifest.exists() and json.loads(manifest.read_text()) != protocol:
        raise ValueError(f"Existing cache has a different configuration: {cache}")
    write_json(manifest, protocol)
    pending = [entry for entry in entries if not (cache / f"{entry['id']:04d}.npz").is_file()]
    if not pending:
        print("Drive cache complete", flush=True)
        return
    model, stats = load_model(args.checkpoint, args.device)
    if (model.history_samples, model.output_stride, model.dt) != (HISTORY, STRIDE, DT):
        raise ValueError("Checkpoint uses a different causal output grid")
    batch = []
    completed = len(entries) - len(pending)
    for entry, runs in prefetch(pending, args.data_root, args.read_workers):
        batch.append((entry, runs))
        if len(batch) < 24 and entry != pending[-1]:
            continue
        for record, encoded in encode_recordings(model, stats, batch, args.device, args.encoder_chunk):
            path = cache / f"{record['id']:04d}.npz"
            lengths = [len(run[0]) for run in encoded]
            arrays = {name: np.concatenate(values) for name, values in zip(
                ("drive", "truth", "gru", "hidden"), zip(*encoded)
            )}
            tmp = path.with_suffix(".partial")
            with tmp.open("wb") as handle:
                np.savez(handle, lengths=lengths, **arrays)
            tmp.replace(path)
            completed += 1
        batch.clear()
        print(f"Drive cache: {completed}/{len(entries)} recordings", flush=True)


def recordings(args, folds, *, hidden=False):
    cache = args.output / "drives"
    manifest = json.loads((cache / "manifest.json").read_text())
    for entry in manifest["entries"]:
        if entry["fold"] not in folds:
            continue
        with np.load(cache / f"{entry['id']:04d}.npz") as data:
            lengths = data["lengths"]
            names = ("drive", "truth", "gru", "hidden") if hidden else ("drive", "truth", "gru")
            arrays = [np.split(data[name], np.cumsum(lengths)[:-1]) for name in names] if len(lengths) else []
            yield entry, list(zip(*arrays))


def motion(truth, anchors):
    delta = np.rad2deg(truth[anchors + HORIZON] - truth[anchors])
    peak = np.abs(delta[:, FLEXION]).max(axis=1)
    return np.where(peak <= HOLD, "hold", np.where(peak < FAST, "slow", "fast")), delta


def paired_ci(values):
    """Bootstrap means of paired recording-level differences."""
    data = np.asarray(values, dtype=np.float64)
    if not len(data):
        return dict(recordings=0, mean=None, ci95=None)
    rng = np.random.default_rng(SEED)
    means = data[rng.integers(len(data), size=(1500, len(data)))].mean(axis=1)
    return dict(recordings=len(data), mean=float(data.mean()),
                ci95=np.quantile(means, [0.025, 0.975]).tolist() if len(data) > 1 else None)


def grouped(rows, by, metrics):
    groups = {}
    for row in rows:
        key = tuple(row[k] for k in by)
        groups.setdefault(key, {}).setdefault(row["file"], []).append(row)
    result = []
    for key, files in sorted(groups.items()):
        metrics_by_file = {}
        for name in metrics:
            metrics_by_file[name] = paired_ci([
                np.mean([row[name] for row in group]) for group in files.values()
            ])
        result.append(dict(zip(by, key), samples=sum(map(len, files.values())), **metrics_by_file))
    return result
