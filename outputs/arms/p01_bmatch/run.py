import hashlib
import json
import sys
from pathlib import Path
import numpy as np
import torch

out = Path(__file__).resolve().parent
root = out.parents[2]
sys.path[:0] = [str(root), str(root / "phase0")]
import truth_probe_extract as extract
import truth_probe_fit as fit

extract.DATA = Path("/root/host-share/mzy/emg2pose_data")
manifest = json.loads((extract.OUT / "selection.json").read_text())
assert extract.digest(extract.DATA / "metadata.csv") == manifest["metadata_sha256"]
checkpoint = root.parent / "bestb.ckpt"
manifest["checkpoint_sha256"] = {"Bmatch": extract.digest(checkpoint)}
manifest["signature"] = hashlib.sha256((manifest["signature"] + manifest["checkpoint_sha256"]["Bmatch"]).encode()).hexdigest()
manifest["device"] = "cuda"
extract.atomic_json(out / "selection.json", manifest)
module = extract.HandModule.load_from_checkpoint(str(checkpoint), map_location="cpu")
model = module.model.eval().requires_grad_(False).cuda()
models = {"Bmatch": (model, *[np.asarray(module.stats[k], dtype=np.float32) for k in ("mean", "std")])}
features = out / "features"
features.mkdir(exist_ok=True)
records = manifest["records"]
for i, record in enumerate(records):
    dest = features / f"{i:04d}.npz"
    if not dest.exists():
        values = extract.extract(*extract.inputs(record["filename"], record["starts"]), models, "cuda")
        tmp = dest.with_suffix(".tmp.npz")
        np.savez(tmp, **values)
        tmp.replace(dest)
    if i % 25 == 0:
        print(i + 1, "/", len(records), flush=True)
extract.atomic_json(out / "extraction_progress.json", dict(done=len(records), total=len(records), complete=True))
fit.MODELS = ("Bmatch",)
fit.fit_all(out)
