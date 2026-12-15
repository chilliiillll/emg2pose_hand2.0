"""Frozen B-match features on the exact December 15 P0.1 validation split."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
P0 = ROOT / "results/r1_b_matched/p0_2026-12-15"
sys.path[:0] = [str(ROOT), str(P0 / "source")]
from emg2pose_hand.training import HandModule
from scripts.p0_common import ALPHAS, HORIZON, grouped, prefetch, write_json
from scripts.p0_probes import FIT_STRIDE, LAGS, Ridge, category_masks, extend_sums, features, predict

LAYERS = ("F1_patch", "F2_transformer", "F3_logits", "F4_drive")


@torch.inference_mode()
def extract(encoder, windows):
    # Capture the exact endpoints from the same forward pass, including F4.
    values = {}
    def patch(module, inputs, output):
        values[LAYERS[0]] = output[:, :, -1].contiguous()

    def head(module, inputs, output):
        values[LAYERS[1]] = inputs[0].contiguous()
        values[LAYERS[2]] = output

    hooks = [encoder.patch_projection.register_forward_hook(patch),
             encoder.shared_head.register_forward_hook(head)]
    try:
        values[LAYERS[3]] = encoder(windows)
    finally:
        for hook in hooks:
            hook.remove()
    return torch.cat([values[k] for k in LAYERS], dim=1).cpu().numpy()


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def cache(args, manifest):
    if digest(args.checkpoint) != manifest["checkpoint_sha256"] or (
        digest(args.data_root / "metadata.csv") != manifest["metadata_sha256"]
    ):
        raise ValueError("P0.1 checkpoint or metadata mismatch")
    directory = args.output / "features"
    directory.mkdir(parents=True, exist_ok=True)
    protocol = dict(source=manifest, extractor=digest(Path(__file__)), device=args.device,
                    chunk=args.chunk, encoder=digest(ROOT / "emg2pose_hand/transformer.py"))
    path = directory / "manifest.json"
    if path.exists() and json.loads(path.read_text()) != protocol:
        raise ValueError("Different feature cache protocol, choose another --output")
    write_json(path, protocol)
    module = HandModule.load_from_checkpoint(str(args.checkpoint), map_location="cpu")
    module.eval().requires_grad_(False)
    encoder = module.model.encoder.to(args.device)
    mean, std = [torch.as_tensor(module.stats[k], dtype=torch.float32, device=args.device)[:, None]
                 for k in ("mean", "std")]
    pending = [r for r in manifest["entries"] if not (directory / f"{r['id']}.npz").exists()]
    for row, runs in prefetch(pending, args.data_root, args.workers):
        blocks = []
        for raw, truth in runs:
            signal = (torch.from_numpy(raw).to(args.device) - mean) / std
            windows = signal.unfold(-1, 400, 20).transpose(0, 1)
            blocks.extend(extract(encoder, block) for block in windows.split(args.chunk))
        lengths = [len(q) for _, q in runs]
        arrays = {}
        if lengths:
            arrays.update(zip(LAYERS, np.split(np.concatenate(blocks), [128, 256, 296], axis=1)))
            arrays["truth"] = np.concatenate([q for _, q in runs])
        dest = directory / f"{row['id']}.npz"
        tmp = dest.with_suffix(".tmp.npz")
        np.savez(tmp, lengths=lengths, **arrays)
        tmp.replace(dest)
        print("Cached", row["id"], flush=True)


def examples(directory, entries, layer, fold):
    for row in entries:
        if row["fold"] != fold:
            continue
        with np.load(directory / "features" / f"{row['id']}.npz") as data:
            if not len(data["lengths"]):
                continue
            ends = np.cumsum(data["lengths"])[:-1]
            for x, q in zip(np.split(data[layer], ends), np.split(data["truth"], ends), strict=True):
                t = np.arange(LAGS, len(q) - HORIZON, 1 if fold == "score" else FIT_STRIDE)
                if len(t):
                    yield row["filename"], features(x, q, t, True), q[t + HORIZON] - q[t], q, t


def evaluate(directory, entries, layer):
    batches = list(examples(directory, entries, layer, "fit"))
    target = np.concatenate([b[2] for b in batches])
    choices = []
    for column in zip(*(b[1] for b in batches)):
        ridge = Ridge(np.concatenate(column), target)
        choices.append([ridge.fit(alpha) for alpha in ALPHAS])
    del batches, column, ridge
    losses = np.zeros((3, len(ALPHAS)))
    for _, columns, y, _, _ in examples(directory, entries, layer, "tune"):
        for i, x in enumerate(columns):
            for j, model in enumerate(choices[i]):
                losses[i, j] += np.abs(predict(x, model) - y).sum(dtype=np.float64)
    best = losses.argmin(axis=1)
    models = [c[j] for c, j in zip(choices, best)]
    totals = {}
    frames = 0
    for name, columns, y, q, t in examples(directory, entries, layer, "score"):
        errors = np.stack([predict(x, model) - y for x, model in zip(columns, models)], axis=1)
        extend_sums(totals.setdefault(name, {}), category_masks(q, t),
                    np.rad2deg(np.abs(errors)).mean(axis=2))
        frames += len(t)
    rows = []
    for name, strata in totals.items():
        for motion, (count, sums) in strata.items():
            base, history, current = sums / count
            rows.append(dict(file=name, motion=motion, frames=count, baseline=base,
                             history=history, current=current, history_gain=base-history,
                             current_gain=base-current))
    metrics = ("baseline", "history", "current", "history_gain", "current_gain")
    return dict(alphas=dict(zip(metrics[:3], [ALPHAS[j] for j in best])), scored_frames=frames,
                summaries=grouped(rows, ("motion",), metrics), rows=rows)


def write_table(output, summary, delta):
    motions = ("all", "hold", "fast_extension", "fast_flexion")
    lines = ["# 未来 100 ms 位移 MAE 改善（度）", "",
             "按录制平均，使用 t−10 至 t 的特征。正值表示误差下降。", "",
             "| 特征位置 | 整体 | 保持 | 快伸 | 快屈 |", "|---|---:|---:|---:|---:|"]
    for label, scores in [*((name, summary[name]) for name in LAYERS), ("F4 与归档差值", delta)]:
        values = [f"{scores[key]['history_gain']:+.6f}" for key in motions]
        lines.append("| " + " | ".join([label, *values]) + " |")
    (output / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=ROOT.parent / "checkpoints/bestb.ckpt")
    parser.add_argument("--data-root", type=Path, default=Path("/root/host-share/mzy/emg2pose_data"))
    parser.add_argument("--output", type=Path, default=ROOT.parent / "experiments/layer_probe")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--chunk", type=int, default=1024)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    if min(args.chunk, args.workers) < 1:
        parser.error("chunk and workers must be positive")
    manifest = json.loads((P0 / "recordings.json").read_text())
    reference = json.loads((P0 / "03_p01_future_displacement.json").read_text())
    cache(args, manifest)
    summary = {}
    for layer in reversed(LAYERS):
        result = evaluate(args.output, manifest["entries"], layer)
        if result["scored_frames"] != reference["scored_frames"]:
            raise ValueError("Different number of P0.1 frames")
        write_json(args.output / (layer + ".json"), result)
        summary[layer] = {s["motion"]: {k: s[k]["mean"] for k in ("history_gain", "current_gain")}
                          for s in result["summaries"]}
        print(layer, summary[layer], flush=True)
    delta = {s["motion"]: {k: summary["F4_drive"][s["motion"]][k] - s[k]["mean"]
                           for k in ("history_gain", "current_gain")} for s in reference["summaries"]}
    write_table(args.output, summary, delta)
    write_json(args.output / "summary.json", dict(gains_deg=summary, f4_minus_archive_deg=delta,
                                                 scored_frames=reference["scored_frames"]))


if __name__ == "__main__":
    main()
