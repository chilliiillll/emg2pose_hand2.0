"""Measure the horizon effect on identical held-out windows without rerunning the networks."""
from collections import defaultdict
import json
from pathlib import Path

import h5py
import numpy as np

from intervention_data import OUT as INPUT, digest, save_json


def main():
    manifest = json.loads((INPUT / "windows.json").read_text())
    names = ("B97", "BC88")
    cached = {name: json.loads((INPUT / f"{name}_baseline.json").read_text()) for name in names}
    sums = defaultdict(lambda: np.zeros((2, 3), dtype=np.float64))
    counts = defaultdict(int)
    # A native 100 Hz window contains its anchor and 499 forecast steps.
    endpoints = (49, 499)
    with h5py.File(INPUT / "windows.h5") as source:
        for row in manifest["windows"]:
            i = row["index"]
            q = source[str(i)]["q"][:]
            predictions = [q[:1]]
            for name in names:
                with np.load(INPUT / cached[name]["directory"] / f"{i:04d}.npz") as features:
                    predictions.append(features["q"])
            assert q.shape == (500, 20)
            for column, prediction in enumerate(predictions):
                np.testing.assert_allclose(prediction[0], q[0], atol=2e-5, rtol=0)
                error = np.rad2deg(np.abs(prediction - q))
                for band, end in enumerate(endpoints):
                    sums[row["user"]][band, column] += error[1:end+1].mean(dtype=np.float64)
            counts[row["user"]] += 1
    scores = np.mean([v / counts[u] for u, v in sums.items()], axis=0)
    result = {
        "split": "val", "windows": len(manifest["windows"]), "users": len(counts),
        "manifest_sha256": digest(INPUT / "windows.json"),
        "checkpoints_sha256": {n: cached[n]["checkpoint_sha256"] for n in names},
        "protocol": "Same windows, same true initial pose and zero GRU state; native 100 Hz angle targets, first pose excluded. Per-window absolute angular errors averaged within users, then across users. Results describe this validation sample.",
        "horizons": {f"first_{end}_forecast_frames": dict(zip(("q0", *names), scores[b].tolist()))
                     for b, end in enumerate(endpoints)},
        "full_minus_short_deg": dict(zip(("q0", *names), (scores[1]-scores[0]).tolist())),
    }
    dest = INPUT.parent / "phase0_long" / "validation_matched_horizons.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    save_json(dest, result)
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
