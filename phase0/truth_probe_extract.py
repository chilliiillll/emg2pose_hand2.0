"""Cache frozen model features for the 100 ms displacement probe."""

import argparse
import csv
import hashlib
import json
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch

PROJECT = Path(__file__).resolve().parents[1]
RUNS = PROJECT / "outputs/round1"
OUT = PROJECT / "outputs/plan_v2/phase0_truth_probe"
DATA = Path(json.loads((RUNS / "b_gru1/config.json").read_text())["data"]["root"])
CHECKPOINTS = {"B97": "b_gru1", "BC88": "bc_gru1_lr3e-4"}
sys.path[:0] = [str(PROJECT), str(RUNS / "b_gru1/test_5s_table5")]
from emg2pose.data import WindowedEmgDataset
from emg2pose_hand.training import HandModule

SEED = 20261209
ANCHORS = np.arange(1, 490, 5)  # Last valid t is 489. All targets are t+10 minus t.


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def seeded(key):
    return np.random.default_rng(int.from_bytes(hashlib.sha256(f"{SEED}/{key}".encode()).digest()[:8], "big"))


def atomic_json(path, result):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def choose_records(smoke):
    by_user = defaultdict(list)
    with (DATA / "metadata.csv").open() as handle:
        for row in csv.DictReader(handle):
            if row["split"] in ("train", "val"):
                by_user[row["split"], row["user"]].append(row)
    assert not ({u for s,u in by_user if s=="train"} & {u for s,u in by_user if s=="val"})
    counts = Counter()
    for (split, user), rows in sorted(by_user.items()):
        if smoke and counts[split] >= 2:
            continue
        wanted = 1 if smoke else (4 if split == "train" else 12)
        rng = seeded(split + user)
        by_stage = defaultdict(list)
        for i in rng.permutation(len(rows)):
            by_stage[rows[i]["stage"]].append(rows[i])
        stages = list(by_stage)
        rng.shuffle(stages)
        sessions = set()
        while len(sessions) < wanted and any(by_stage.values()):
            for stage in stages:
                if not by_stage[stage] or len(sessions) == wanted:
                    continue
                row = by_stage[stage].pop()
                if row["session"] in sessions:
                    continue
                filename = row["filename"]
                ds = WindowedEmgDataset(DATA / (filename+".hdf5"), window_length=11790, stride=None,
                                        padding=(0,0), jitter=False, skip_ik_failures=True, use_cache=False)
                with ds.session:
                    starts = [int(s) for s,_ in ds.windows]
                if not starts:
                    continue
                subset = sorted(int(s) for s in seeded(filename).choice(starts, min(2,len(starts)), replace=False))
                sessions.add(row["session"])
                yield {k:row[k] for k in ("split","user","session","side","stage","filename")}, subset
        if not sessions:
            raise RuntimeError(f"No valid data for {split}/{user}")
        counts[split] += 1


def inputs(filename, starts):
    import h5py
    with h5py.File(DATA / (filename+".hdf5")) as f:
        ts = f["emg2pose/timeseries"]
        raw = [ts[s:s+11790] for s in starts]
    emg = np.stack([r["emg"][1391:11771] for r in raw]).astype("float32")
    truth = np.rad2deg(np.stack([r["joint_angles"][1790::20] for r in raw]).astype("float32"))
    assert np.isfinite(emg).all() and np.isfinite(truth).all() and truth.shape==(len(starts),500,20)
    return emg, truth


@torch.inference_mode()
def extract(emg, truth, models, device):
    anchors = ANCHORS
    # Chronological future samples are used only to define supervised targets and strata.
    future = truth[:,anchors[:,None] + np.arange(11)]
    features = {"y":truth[:,anchors+10]-truth[:,anchors], "span":np.ptp(future,axis=2),
                "true_pose":np.concatenate((truth[:,anchors],truth[:,anchors]-truth[:,anchors-1]),axis=-1)}
    for name,(model,mean,std) in models.items():
        data = np.ascontiguousarray(((emg-mean)/std).transpose(0,2,1))
        output = model(torch.from_numpy(data).to(device),torch.from_numpy(np.deg2rad(truth[:,0])).to(device))
        q = output["angles"].rad2deg().cpu().numpy()
        u = output["activations"].cpu().numpy()
        assert q.shape==truth.shape and u.shape==(len(emg),500,40)
        np.testing.assert_allclose(q[:,0],truth[:,0],atol=3e-5)
        assert np.isfinite(q).all() and np.isfinite(u).all() and u.min()>=0 and u.max()<=1
        features[name+"_u"] = u[:,anchors]
        features[name+"_mean"] = u[:,:-1].mean(axis=1)  # offline, includes future within this window
        features[name+"_pose"] = np.concatenate((q[:,anchors],q[:,anchors]-q[:,anchors-1]),axis=-1)
    return features


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device",choices=["cpu","cuda"],default="cpu")
    parser.add_argument("--smoke",action="store_true")
    options=parser.parse_args()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    out=OUT/"smoke" if options.smoke else OUT
    cache=out/"features"
    cache.mkdir(parents=True,exist_ok=True)
    models={}
    hashes={}
    for name,run in CHECKPOINTS.items():
        checkpoint=RUNS/run/"checkpoints/best.ckpt"
        hashes[name]=digest(checkpoint)
        assert hashes[name]==json.loads((RUNS/run/"test_5s_table5/comparison.json").read_text())["sha256"]
        module=HandModule.load_from_checkpoint(str(checkpoint),map_location="cpu")
        net=module.model.requires_grad_(False).eval().to(options.device)
        assert (net.output_stride,net.history_samples,net.dt)==(20,400,0.01)
        models[name]=(net,*[np.asarray(module.stats[k],dtype=np.float32) for k in ("mean","std")])
    metadata_hash=digest(DATA/"metadata.csv")
    signature=hashlib.sha256((metadata_hash+str(hashes)+digest(Path(__file__))+options.device).encode()).hexdigest()
    manpath=out/"selection.json"
    if manpath.exists():
        manifest=json.loads(manpath.read_text())
        assert manifest["signature"]==signature, "Existing features were generated with a different extractor."
    else:
        rows=[dict(**row,starts=starts) for row,starts in choose_records(options.smoke)]
        manifest=dict(signature=signature,seed=SEED,device=options.device,metadata_sha256=metadata_hash,
                      checkpoint_sha256=hashes,anchors=ANCHORS.tolist(),records=rows)
        atomic_json(manpath,manifest)
    records=manifest["records"]
    print(f"{len(records)} recordings selected. Computing both checkpoints on {options.device}.",flush=True)
    for i,row in enumerate(records):
        path=cache/f"{i:04d}.npz"
        if not path.exists():
            values=extract(*inputs(row["filename"],row["starts"]),models,options.device)
            temp=path.with_suffix(".tmp")
            with temp.open("wb") as f:
                np.savez(f,**values)
            os.replace(temp,path)
        if i%25==0 or i+1==len(records):
            atomic_json(out/"extraction_progress.json",dict(done=i+1,total=len(records),complete=i+1==len(records)))
            print(f"{i+1}/{len(records)} recordings",flush=True)


if __name__=="__main__":
    main()
