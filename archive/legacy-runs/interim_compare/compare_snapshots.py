"""Paired validation examples selected by outcome-blind hash ordering."""
import csv
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import torch

from emg2pose_hand.constants import JOINT_NAMES
from emg2pose_hand.data import load_splits
from emg2pose_hand.evaluation import AngleMetrics, predict_session
from emg2pose_hand.training import HandModule

out = Path(__file__).resolve().parent
root = Path("/root/host-share/mzy/emg2pose_data")
meta = root / "metadata.csv"
torch.set_num_threads(2)
torch.set_num_interop_threads(1)
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

rows = [r for r in csv.DictReader(meta.open()) if r["split"] == "val"]
records = {r.filename:r.path for r in load_splits(root, meta)["val"]}
# Three different participants and movement labels per holdout stratum when available.
selected = []
for group in sorted({r["generalization"] for r in rows}):
    bucket = sorted([r for r in rows if r["generalization"] == group],
                    key=lambda r: hashlib.sha256(("paired-42/"+r["filename"]).encode()).digest())
    users, stages = set(), set()
    for r in bucket:
        if r["user"] in users or r["stage"] in stages:
            continue
        selected.append(r)
        users.add(r["user"])
        stages.add(r["stage"])
        if len(users) == 3:
            break
    assert len(users) == 3

models, stats, provenance = {}, {}, {}
for name in ("b","cnn"):
    path = out/"snapshots"/f"{name}.ckpt"
    ck = torch.load(path,map_location="cpu",weights_only=False)
    model = HandModule.load_from_checkpoint(str(path),map_location="cpu").model.cpu().eval()
    models[name], stats[name] = model, ck["normalization"]
    provenance[name] = {"file":str(path),"sha256":sha(path),"epoch_1_based":int(ck["epoch"])+1,
                        "global_step":int(ck["global_step"]),"model_config":ck["hyper_parameters"]["config"]["model"]}
    print(name,provenance[name],flush=True)
assert stats["b"]["source_fingerprint"] == stats["cnn"]["source_fingerprint"]
assert np.array_equal(stats["b"]["mean"],stats["cnn"]["mean"])
assert np.array_equal(stats["b"]["std"],stats["cnn"]["std"])
print("Rows:", [(r["generalization"],r["stage"],r["filename"]) for r in selected],flush=True)
summary = dict(split="val",split_sessions=1950,selection="3 from each validation stratum, SHA256('paired-42/'+filename) sorted, different participant and stage within each stratum, model-output-blind", units="degrees", normalization_train_source=stats["b"]["source_fingerprint"],metadata_sha256=sha(meta), checkpoints=provenance,chunk_steps=256,protocol="100 Hz whole-session rollout; at each contiguous valid run first true pose, zero velocity and GRU state; carry state across chunks. Exclude initialized frames from every score.",sessions=[])
(out/"selection.json").write_text(json.dumps({"checkpoints":provenance,"selected":selected},indent=2))
pooled = {k:AngleMetrics() for k in models}
for i,row in enumerate(selected,1):
    x = {k:predict_session(model,records[row["filename"]],stats[k],device="cpu",chunk_steps=256)
         for k,model in models.items()}
    assert all(a is not None for a in x.values()), row
    for key in ("target","timestamps","initialized","run_id"):
        np.testing.assert_array_equal(x["cnn"][key],x["b"][key])
    ref=x["b"]
    scored=~ref["initialized"]
    session=dict(id=f"session{i:02}",filename=row["filename"],generalization=row["generalization"],stage=row["stage"],side=row["side"],user=row["user"],frames=int(scored.sum()),valid_segments=int(ref["initialized"].sum()))
    for name in models:
        acc=AngleMetrics()
        for m in (acc,pooled[name]):
            m.update(x[name]["angles"][scored],ref["target"][scored])
        session[name]=acc.result(JOINT_NAMES)
    fname=out/"predictions"/f"session{i:02}.npz"
    tmp=fname.with_suffix(".part.npz")
    np.savez_compressed(tmp,b=x["b"]["angles"],cnn=x["cnn"]["angles"],
                        b_drives=x["b"]["activations"],cnn_drives=x["cnn"]["activations"],
                        joint_names=np.asarray(JOINT_NAMES),**{k:ref[k] for k in ("target","timestamps","initialized","run_id")},
                        **{k:row[k] for k in ("filename","generalization","stage","side")})
    tmp.replace(fname)
    summary["sessions"].append(session)
    print(fname,session["frames"],session["b"]["mae_deg"],session["cnn"]["mae_deg"],flush=True)
summary["overall"]={name:acc.result(JOINT_NAMES) for name,acc in pooled.items()}
(out/"summary.json").write_text(json.dumps(summary,indent=2,allow_nan=False))
with (out/"session_metrics.csv").open("w",newline="") as f:
    w=csv.writer(f);w.writerow(["session","filename","generalization","stage","side","scored_frames","B_MAE_deg","CNN_MAE_deg","B_minus_CNN_MAE_deg","B_RMSE_deg","CNN_RMSE_deg"])
    for r in summary["sessions"]:
        b,cnn = r["b"],r["cnn"]
        w.writerow([r["id"],r["filename"],r["generalization"],r["stage"],r["side"],r["frames"],b["mae_deg"],cnn["mae_deg"],b["mae_deg"]-cnn["mae_deg"],b["rmse_deg"],cnn["rmse_deg"]])
with (out/"joint_metrics.csv").open("w",newline="") as f:
    w=csv.writer(f);w.writerow(["joint","B_MAE_deg","CNN_MAE_deg","B_minus_CNN_MAE_deg","B_RMSE_deg","CNN_RMSE_deg"])
    for name in JOINT_NAMES:
        b,cnn=[summary["overall"][k]["per_joint"][name] for k in ("b","cnn")]
        w.writerow([name,b["mae_deg"],cnn["mae_deg"],b["mae_deg"]-cnn["mae_deg"],b["rmse_deg"],cnn["rmse_deg"]])
