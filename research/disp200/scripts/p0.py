"""Prepare frozen B-match drives and run the four P0 diagnostic experiments."""
import argparse
import json
from pathlib import Path

from scripts.p0_common import FAST, HOLD, SEED, build_cache, write_json
from scripts.p0_interventions import perturb, swap
from scripts.p0_probes import motion_probe, pose_probe

STAGES = {
    "perturb": ("01_pose_perturbation.json", perturb),
    "swap": ("02_drive_swap.json", swap),
    "p01": ("03_p01_future_displacement.json", motion_probe),
    "p04": ("04_p04_pose_complementarity.json", pose_probe),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("cache", *STAGES))
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--sessions", type=int, default=300)
    parser.add_argument("--read-workers", type=int, default=6)
    parser.add_argument("--encoder-chunk", type=int, default=32768)
    args = parser.parse_args()
    if args.read_workers < 1 or not 1 <= args.encoder_chunk < 65536:
        parser.error("Read workers must be positive and encoder chunk must be below 65536")
    if args.stage == "cache":
        build_cache(args)
        return
    manifest = json.loads((args.output / "drives" / "manifest.json").read_text())
    name, experiment = STAGES[args.stage]
    result = experiment(args)
    folds = {fold: sum(entry["fold"] == fold for entry in manifest["entries"])
             for fold in ("fit", "tune", "score")}
    protocol = dict(checkpoint_sha256=manifest["checkpoint_sha256"], recording_folds=folds,
                    seed=SEED, motion_horizon_ms=100, hold_max_deg=HOLD, fast_min_deg=FAST,
                    ci="95% paired bootstrap by recording")
    write_json(args.output / name, dict(protocol=protocol, **result))
    print(f"Saved {args.output / name}", flush=True)


if __name__ == "__main__":
    main()
