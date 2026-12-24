"""Train a causal scalar correction gate on the cached P0 validation folds."""
import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
P0 = ROOT / "results/r1_b_matched/p0_2026-12-15"
sys.path[:0] = [str(ROOT), str(P0 / "source")]
from scripts.p0_common import recordings, step, grouped, write_json, SEED
from scripts.p0_probes import features, Ridge, FIT_STRIDE, LAGS, category_masks, extend_sums
from emg2pose_hand.training import HandModule

CACHE = ROOT.parent / "experiments/p04_rerun"
OUT = ROOT.parent / "experiments/p04b"
CKPT = ROOT.parent / "checkpoints/bestb.ckpt"
START = LAGS + 1


def inputs(raw, aux, previous, seconds):
    gap = (raw - aux).abs().rad2deg()
    speed = (raw - previous).abs().rad2deg() * 100
    return torch.stack([gap.mean(-1), gap.amax(-1), speed.mean(-1),
                        speed.amax(-1), seconds], -1).log1p()


def load(fold):
    return [(r["filename"], u, q, g) for r, runs in recordings(SimpleNamespace(output=CACHE), {fold})
            for u, q, g in runs if len(q) > START]


def ridge(rows):
    xs, ys = [], []
    for _, u, q, _ in rows:
        t = np.arange(LAGS, len(q)-1, FIT_STRIDE)
        xs.append(features(u, q, t, False)[0])
        ys.append(q[t+1])
    return Ridge(np.concatenate(xs), np.concatenate(ys)).fit(100.)


def independent(u, model):
    x, = features(u, None, np.arange(LAGS, len(u)-1), False)
    return torch.from_numpy(x @ model[0] + model[1])


def train(rows):
    # Out-of-fold predictions prevent in-sample ridge errors from biasing the gate.
    names = sorted({r[0] for r in rows})
    blocks = []
    for part in range(5):
        held = set(names[part::5])
        model = ridge([r for r in rows if r[0] not in held])
        for name, u, q, g in rows:
            if name not in held:
                continue
            raw = torch.from_numpy(g[START:])
            aux = independent(u, model)
            x = inputs(raw, aux, torch.from_numpy(g[START-1:-1]),
                       torch.arange(START, len(q)) / 100.)
            blocks.append((x, raw, aux, torch.from_numpy(q[START:])))
    x, raw, aux, truth = map(torch.cat, zip(*blocks))
    gate = nn.Sequential(nn.Linear(5, 24), nn.SiLU(), nn.Linear(24, 1), nn.Sigmoid())
    opt = torch.optim.AdamW(gate.parameters(), lr=.003)
    losses = []
    for epoch in range(20):
        total = 0.
        for idx in torch.randperm(len(x)).split(4096):
            pred = raw[idx].lerp(aux[idx], gate(x[idx]))
            loss = (pred - truth[idx]).abs().mean().rad2deg()
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)
        losses.append(total / len(x))
        print("Epoch", epoch+1, "train MAE", losses[-1], flush=True)
    return gate.eval(), losses


@torch.inference_mode()
def evaluate(rows, decoder, ridge_model, gate, policies):
    totals = {}
    rows.sort(key=lambda r: len(r[2]))
    pad = nn.utils.rnn.pad_sequence
    k = len(policies)
    for offset in range(0, len(rows), 32):
        group = rows[offset:offset+32]
        n = len(group)
        drives = pad([torch.from_numpy(r[1]) for r in group])
        estimates = pad([independent(r[1], ridge_model) for r in group])
        pose = torch.from_numpy(np.stack([r[2][0] for r in group])).repeat(k, 1)
        hidden = torch.zeros(k*n, decoder.cell.hidden_size)
        predictions, weights = [], []
        for t in range(1, len(drives)):
            raw, hidden = step(decoder, drives[t-1].repeat(k, 1), pose, hidden)
            w = raw.new_zeros(k, n)
            if t >= START:
                aux = estimates[t-START].repeat(k, 1)
                x = inputs(raw, aux, pose, raw.new_full((k*n,), t/100))
                learned = gate(x).view(k, n)
                for i, scale in enumerate(policies.values()):
                    if scale is None:
                        w[i] = {"none": 0., "fixed": .3, "delay": .3 * (t >= 500),
                                "ramp": .3 * min(t/500, 1.)}[list(policies)[i]]
                    else:
                        w[i] = scale * learned[i]
                raw = raw.lerp(aux, w.reshape(-1, 1))
            pose = raw
            predictions.append(pose.view(k, n, -1))
            weights.append(w)
        pred = torch.stack(predictions).numpy()
        weight = torch.stack(weights).numpy()
        for j, (name, _, q, _) in enumerate(group):
            t = np.arange(1, len(q))
            masks = dict(all=t>0, first_second=t<100, first_5s=t<500, over_5s=t>=500,
                         s1_3=(t>=100)&(t<300), s3_5=(t>=300)&(t<500))
            for label, mask in category_masks(q, t[:-10]).items():
                if label in ("hold", "fast_extension"):
                    masks[label] = np.pad(mask, (0, 10))
            errors = np.rad2deg(np.abs(pred[:len(t), :, j] - q[1:, None])).mean(-1)
            extend_sums(totals.setdefault(name, {}), masks,
                        np.column_stack((errors, weight[:len(t), :, j])))
    stats = []
    for name, segments in totals.items():
        for segment, (count, sums) in segments.items():
            row = dict(file=name, segment=segment, frames=count)
            means = sums/count
            for i, key in enumerate(policies):
                row[key] = means[i]
                row[key+"_gain"] = means[0] - means[i]
                row[key+"_weight"] = means[k+i]
            stats.append(row)
    return stats


def main():
    torch.manual_seed(SEED)
    OUT.mkdir(exist_ok=True)
    manifest = json.loads((CACHE/"drives/manifest.json").read_text())
    reference = json.loads((P0/"recordings.json").read_text())
    assert manifest["entries"] == reference["entries"]
    assert manifest["checkpoint_sha256"] == hashlib.sha256(CKPT.read_bytes()).hexdigest()
    decoder = HandModule.load_from_checkpoint(str(CKPT), map_location="cpu").model.decoder.eval()
    fit = load("fit")
    gate, losses = train(fit)
    model = ridge(fit)
    scales = {"x0.01": .01, "x0.03": .03, "x0.1": .1, "x0.3": .3, "x1": 1.}
    tune = evaluate(load("tune"), decoder, model, gate, scales)
    mae = {key: float(np.mean([r[key] for r in tune if r["segment"] == "all"])) for key in scales}
    scale = scales[min(mae, key=mae.get)]
    print("Tune MAE", mae, "selected", scale, flush=True)
    torch.save(dict(gate=gate.state_dict(), scale=scale, ridge=[torch.from_numpy(v) for v in model],
                    checkpoint_sha256=manifest["checkpoint_sha256"]), OUT/"gate.pt")
    policies = dict(none=None, fixed=None, delay=None, ramp=None, adaptive=scale)
    rows = evaluate(load("score"), decoder, model, gate, policies)
    metrics = [key + suffix for key in policies for suffix in ("", "_gain", "_weight")]
    summary = grouped(rows, ("segment",), metrics)
    write_json(OUT/"results.json", dict(seed=SEED, train_mae=losses, tune_mae=mae,
               policies=policies, summary=summary, rows=rows))
    for s in summary:
        print(s["segment"], s["samples"], [round(s[k]["mean"], 5) for k in policies],
              s["adaptive_gain"], "mean weight", s["adaptive_weight"]["mean"])


if __name__ == "__main__":
    main()
