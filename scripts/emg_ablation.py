"""P0.2 - does the model use the EMG time correspondence at all?

Four frozen-weight input ablations, applied to the standardised EMG before it
is windowed. Each one destroys a different property, so the pattern of damage
says which property mattered:

    zero            removes all EMG content
    reverse         keeps spectrum and amplitude, destroys temporal direction
    channel_permute keeps timing, destroys the electrode-to-muscle mapping
    shift_ms +-     keeps everything, moves the waveform in time
                    (a coarse answer to "is the 20-50 ms electromechanical
                     delay actually aligned")

Reported per motion class as well as overall. A model that only loses accuracy
under `zero` but not under `reverse`/`shift` is reading a slowly varying
envelope, not the transient - which is the hypothesis F2 in plan.md raises.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _rollout import load_model, run_session, split_records  # noqa: E402
from hold_drift_probe import motion_class, summarise  # noqa: E402


def make_hook(kind: str, param, sample_rate: int = 2000):
    def hook(emg: np.ndarray) -> np.ndarray:
        if kind == "zero":
            return np.zeros_like(emg)
        if kind == "reverse":
            return emg[::-1].copy()
        if kind == "channel_permute":
            order = np.random.default_rng(param).permutation(emg.shape[1])
            return emg[:, order].copy()
        if kind == "shift":
            return np.roll(emg, int(round(param * sample_rate / 1000.0)), axis=0)
        raise ValueError(kind)

    return hook


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", action="append", required=True, type=Path)
    parser.add_argument("--names", nargs="*", default=None)
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--metadata", type=Path)
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--max-sessions", type=int)
    parser.add_argument("--chunk-steps", type=int, default=256)
    parser.add_argument("--shifts", nargs="*", type=float, default=[-100, -50, 50, 100])
    args = parser.parse_args()

    if args.names and len(args.names) != len(args.checkpoint):
        parser.error("--names must match --checkpoint one for one")
    names = args.names or [f"model{i}" for i in range(len(args.checkpoint))]
    metadata = args.metadata or args.data_root / "metadata.csv"
    records = split_records(args.data_root, metadata, args.split, args.max_sessions)
    report = {"split": args.split, "sessions": len(records), "models": {}}
    print(f"[emg-ablation] {len(records)} sessions from split={args.split}", flush=True)

    variants = [("baseline", None), ("zero", "zero"), ("reverse", "reverse"),
                ("channel_permute", "channel_permute")]
    variants += [(f"shift{int(s):+d}ms", ("shift", s)) for s in args.shifts]

    for name, checkpoint in zip(names, args.checkpoint):
        model, stats = load_model(checkpoint, args.device)
        window = model.history_samples // model.output_stride
        rows: dict[str, list[dict]] = {label: [] for label, _ in variants}

        for index, record in enumerate(records, 1):
            reference = run_session(model, stats, record.path, device=args.device,
                                    chunk_steps=args.chunk_steps)
            if reference is None:
                continue
            classes = motion_class(reference["target"], window)
            rows["baseline"].append(summarise(reference, classes))

            for label, spec in variants[1:]:
                if isinstance(spec, tuple):
                    hook = make_hook(spec[0], spec[1])
                else:
                    hook = make_hook(spec, 0)
                out = run_session(model, stats, record.path, device=args.device,
                                  chunk_steps=args.chunk_steps, emg_hook=hook)
                if out is not None:
                    rows[label].append(summarise(out, classes))
            if index % 20 == 0:
                print(f"[emg-ablation] {name}: {index}/{len(records)} sessions", flush=True)

        def aggregate(group, key):
            values = [row[key] for row in group if row.get(key) is not None]
            return float(np.mean(values)) if values else None

        report["models"][name] = {
            label: {key: aggregate(group, key) for key in
                    ("overall_mae", "hold_mae", "slow_mae", "fast_mae")}
            for label, group in rows.items()
        }
        base = report["models"][name]["baseline"]["overall_mae"]
        print(f"[emg-ablation] {name} baseline overall {base:.3f}", flush=True)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n",
                           encoding="utf-8")
    print(f"[emg-ablation] wrote {args.output}", flush=True)


if __name__ == "__main__":
    main()
