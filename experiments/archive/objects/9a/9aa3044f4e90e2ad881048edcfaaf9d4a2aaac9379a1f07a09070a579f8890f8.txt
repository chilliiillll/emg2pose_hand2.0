"""Paired 100 Hz natural and closed-loop drive evaluation."""
import argparse
import json
from pathlib import Path

import h5py
import numpy as np
import torch
from torch.nn.functional import normalize

from .controls import load_model
from .data import load_splits, valid_runs, validate_timeseries

JOINTS = [2, 5, 9, 13, 17]
FE = [0, 2, 3, 5, 6, 7, 9, 10, 11, 13, 14, 15, 17, 18, 19]


def windows(records, frames, limit):
    count = 0
    for rec in sorted(records, key=lambda r: str(r.path)):
        with h5py.File(rec.path, "r") as f:
            ds = validate_timeseries(f)
            for a, b in valid_runs(ds):
                end = a + 400 + 20 * (frames - 1)
                if end <= b:
                    rows = ds[a:end]
                    yield str(rec.path), a + 399, rows["emg"], rows["joint_angles"][399::20]
                    count += 1
                    if count == limit:
                        return
                    break


@torch.no_grad()
def encode(model, stats, raw):
    x = (raw.astype("f") - np.asarray(stats["mean"], "f")) / np.asarray(stats["std"], "f")
    x = np.pad(x, ((model.history_samples - 400, 0), (0, 0)), mode="edge")
    return model._encode_windows(torch.tensor(x.T.copy(), device=next(model.parameters()).device)[None])


def fit(decoder, x, q):
    # A constant 100 ms pulse following 600 ms of natural motion.
    d = torch.zeros_like(x[:, 0], requires_grad=True)
    pulse = torch.cat([x[:, :60], x[:, 60:70] + d[:, None], x[:, 70:71]], 1)
    y = decoder(pulse, q)["angles"][:, -1].rad2deg()
    k = torch.stack([torch.autograd.grad(v.sum(), d, retain_graph=True)[0] for v in y.T], 1).mean(0).double()
    ridge = .01 * k.square().sum() / len(k)
    b = torch.linalg.solve(k @ k.T + ridge * torch.eye(len(k), device=k.device), k)
    return .25 * normalize(b[JOINTS].float(), dim=1)


@torch.no_grad()
def response(decoder, x, q, directions):
    signs = x.new_tensor([-1, 1]).repeat_interleave(5)
    commands = directions.repeat(2, 1) * signs[:, None]
    trials = x[:, :81].repeat(11, 1, 1)
    trials[1:, 60:70] += commands[:, None]
    z = decoder(trials, q.expand(11, -1))["angles"][:, [70, 80]].rad2deg()
    delta = z[1:] - z[:1]
    target = delta[torch.arange(10), :, JOINTS * 2] * signs[:, None]
    out = {}
    other = torch.arange(20, device=x.device)[None] // 4 != x.new_tensor(JOINTS * 2)[:, None] // 4
    for i, ms in enumerate((100, 200)):
        out[f"response_{ms}ms_deg"] = target[:, i].mean().item()
        out[f"hit_{ms}ms"] = (target[:, i] > 0).float().mean().item()
        out[f"other_{ms}ms_deg"] = delta[:, i].abs()[other].mean().item()
    return out


def donor_index(calibration):
    # Select by observed extension only. All models see the same recording and joint.
    motion = np.stack([np.rad2deg(q[60, FE] - q[70, FE]) for _, _, _, q in calibration])
    i, j = np.unravel_index(motion.argmax(), motion.shape)
    return (int(i), FE[j]) if motion[i, j] >= 10 else None


@torch.no_grad()
def strength(decoder, x, q, donor, joint):
    alpha = torch.linspace(0, 1, 5, device=x.device)[:, None, None]
    trials = x[:, :81].repeat(5, 1, 1)
    trials[:, 60:80] = torch.lerp(x[:, 60:80], donor[None, 60:80], alpha)
    z = decoder(trials, q.expand(5, -1))["angles"][:, [70, 80], joint]
    curve = (z[:1] - z).rad2deg()
    out = {}
    for i, ms in enumerate((100, 200)):
        out[f"strict_up_{ms}ms"] = float((curve[:, i].diff() > 0).all())
        for level, value in enumerate(curve[:, i]):
            out[f"mix_{level * 25}_{ms}ms_deg"] = value.item()
    return out


def events(q, pred):
    # Use each trajectory's own onset pose as the displacement reference.
    def displacement(x):
        w = np.lib.stride_tricks.sliding_window_view(x[:, FE], 21, axis=0)
        return w - w[..., :1]
    truth, estimate = displacement(q), displacement(pred)
    j = np.abs(truth[:, :, -1]).argmax(1)
    idx = np.arange(len(j)), j
    out = {}
    for name, sign in (("extension", -1), ("flexion", 1)):
        mask = truth[idx][:, -1] * sign >= 10
        actual = truth[idx][mask] * sign >= 2
        detected = estimate[idx][mask] * sign >= 2
        hit = detected.any(1)
        out[name + "_count"] = int(mask.sum())
        out[name + "_miss_rate"] = float(1 - hit.mean()) if hit.size else None
        delay = detected[hit].argmax(1) - actual[hit].argmax(1)
        out[name + "_delay_ms"] = float(10 * delay.mean()) if delay.size else None
    return out


def summary(rows):
    result = {}
    for key in rows[0][0]:
        x = np.array([[r[key] for r in row] for row in rows], dtype=float)
        x = x[np.isfinite(x).all(1)]
        if not len(x):
            result[key] = None
            continue
        delta = x - x[:, :1]
        rng = np.random.default_rng(42)
        boot = np.stack([delta[rng.integers(len(x), size=len(x))].mean(0) for _ in range(2000)])
        result[key] = dict(n=len(x), mean=x.mean(0).tolist(), difference=delta.mean(0).tolist(),
                           ci95=np.percentile(boot, [2.5, 97.5], axis=0).tolist())
    return result


def main(argv):
    p = argparse.ArgumentParser()
    p.add_argument("models", nargs="+")
    p.add_argument("--root", required=True, type=Path)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--device", default="cpu")
    p.add_argument("--limit", type=int)
    p.add_argument("--calibration", type=int, default=128)
    args = p.parse_args(argv)
    records = load_splits(args.root, args.root / "metadata.csv")
    models = []
    for path in args.models:
        m, ck = load_model(path, args.device)
        if m.output_stride != 20 or m.history_samples < 400 or m.decoder_type not in ("gru", "gpm"):
            raise ValueError(f"Incompatible model {path}")
        models.append((m.requires_grad_(False), ck["normalization"]))
    calibration = list(windows(records["train"], 81, args.calibration))
    if not calibration:
        raise ValueError("No calibration windows")
    q0 = torch.tensor(np.stack([q[0] for _, _, _, q in calibration]), device=args.device, dtype=torch.float)
    donor = donor_index(calibration)
    maps = []
    for m, stats in models:
        x = torch.cat([encode(m, stats, raw) for _, _, raw, _ in calibration])
        maps.append((fit(m.decoder, x, q0), x[donor[0]] if donor else None))
    data, ids = [], []
    with torch.no_grad():
        for path, anchor, raw, q in windows(records["test"], 500, args.limit):
            ids.append((path, anchor))
            row = []
            for (m, stats), (direction, drive) in zip(models, maps):
                x = encode(m, stats, raw)
                initial = torch.tensor(q[:1].copy(), device=args.device, dtype=torch.float)
                pred = m.decoder(x, initial)["angles"][0].cpu().numpy()
                metrics = events(np.rad2deg(q), np.rad2deg(pred))
                metrics.update(response(m.decoder, x, initial, direction))
                if donor:
                    metrics.update(strength(m.decoder, x, initial, drive, donor[1]))
                metrics["mae_deg"] = float(np.rad2deg(abs(q[1:] - pred[1:])).mean())
                row.append(metrics)
            data.append(row)
    if not data:
        raise ValueError("No test windows")
    report = dict(protocol="paired-v1", models=args.models, test=ids, rows=data, donor=donor,
                  bootstrap=dict(seed=42, replicates=2000, unit="recording"),
                  calibration=[w[:2] for w in calibration], summary=summary(data))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False))
    print(args.output)
