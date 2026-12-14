"""Deterministic, stratified validation windows shared by P0.7 and P0.2."""
import csv
import hashlib
import json
import os
from pathlib import Path
import sys
from collections import defaultdict

import h5py
import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
RUNS = PROJECT / "outputs/round1"
OUT = PROJECT / "outputs/plan_v2/phase0_interventions"
B_RUN = RUNS / "b_gru1"
BC_RUN = RUNS / "bc_gru1_lr3e-4"
sys.path[:0] = [str(PROJECT), str(B_RUN / "test_5s_table5")]
from emg2pose.data import WindowedEmgDataset

DATA = Path(json.loads((B_RUN / "config.json").read_text())["data"]["root"])
SEED = 20261209

def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def save_json(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+"\n")
    tmp.replace(path)

def prepare():
    OUT.mkdir(parents=True, exist_ok=True)
    manifest_path = OUT / "windows.json"
    tmp = OUT / "windows.tmp.h5"
    cache = OUT / "windows.h5"
    fingerprint = digest(DATA / "metadata.csv")
    if manifest_path.exists() and cache.exists():
        m = json.loads(manifest_path.read_text())
        assert m["metadata_sha256"] == fingerprint and m["script_sha256"] == digest(Path(__file__))
        return
    with (DATA / "metadata.csv").open() as f:
        rows = [r for r in csv.DictReader(f) if r["split"] == "val"]
    groups = defaultdict(list)
    for r in rows:
        groups[r["user"],r["side"],r["generalization"]].append(r)
    rng = np.random.default_rng(SEED)
    infos = []
    with h5py.File(tmp, "w") as dest:
        for key, records in sorted(groups.items()):
            indices = []
            for ri in rng.permutation(len(records)):
                row = records[ri]
                ds = WindowedEmgDataset(DATA / (row["filename"]+".hdf5"), window_length=11790,
                                        stride=None, padding=(0,0), jitter=False, skip_ik_failures=True, use_cache=False)
                with ds.session as session:
                    if not len(ds):
                        continue
                    j = int(rng.integers(len(ds)))
                    start = int(ds.windows[j][0])
                    assert session.no_ik_failure[start+1790:start+11790].all()
                    raw = session.timeseries[start:start+11790]
                i = len(infos)
                src = dest.create_group(str(i))
                src.create_dataset("emg",data=raw["emg"][1391:11771].astype(np.float32))
                src.create_dataset("q",data=raw["joint_angles"][1790::20].astype(np.float32))
                info = {k:row[k] for k in ("filename","session","user","side","generalization")}
                infos.append(dict(**info, index=i, source_start=start, window_index=j))
                indices.append(i)
                if len(indices)==4:
                    break
            # Within-stratum cyclic derangement, retaining near-identical input domains.
            if len(indices)>1:
                for i,d in zip(indices,indices[1:]+indices[:1]):
                    assert infos[i]["filename"]!=infos[d]["filename"]
                    infos[i]["donor"]=d
            else:
                for i in indices:
                    infos[i]["donor"]=None
        assert {i["user"] for i in infos}=={r["user"] for r in rows}
        assert len({i["filename"] for i in infos})==len(infos)
    os.replace(tmp,cache)
    save_json(manifest_path,dict(seed=SEED,metadata_sha256=fingerprint,script_sha256=digest(Path(__file__)),
        policy="Up to 4 distinct recordings per validation user/side/generalization, one uniformly selected eligible Table5 window each. 500 native 100 Hz anchors. Donor is another recording of same user, hand side, generalization and length.",
        validation_recordings=len(rows),selected_windows=len(infos),users=len({r["user"] for r in infos}),windows=infos))
    print("Prepared",len(infos),"validated paired windows",flush=True)

if __name__=="__main__":
    prepare()
