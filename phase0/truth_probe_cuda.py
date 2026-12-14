"""Accelerate remaining frozen-probe feature shards, sharing the CPU extractor's selection."""
import fcntl
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
from truth_probe_extract import CHECKPOINTS, OUT, RUNS, HandModule, atomic_json, digest, extract, inputs


def load_models(selection):
    models = {}
    for name, run in CHECKPOINTS.items():
        path = RUNS / run / "checkpoints/best.ckpt"
        assert digest(path) == selection["checkpoint_sha256"][name]
        module = HandModule.load_from_checkpoint(str(path), map_location="cpu")
        stats = [np.asarray(module.stats[k], np.float32) for k in ("mean", "std")]
        models[name] = (module.model.eval().requires_grad_(False).cuda(), *stats)
    return models


def read_batch(records, ids):
    data = [inputs(records[i]["filename"], records[i]["starts"]) for i in ids]
    return np.concatenate([v[0] for v in data]), np.concatenate([v[1] for v in data])


def main():
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    manifest = json.loads((OUT/"selection.json").read_text())
    records = manifest["records"]
    cache = OUT/"features"
    paths = [cache/f"{i:04d}.npz" for i in range(len(records))]
    models = load_models(manifest)
    refs = [i for i,p in enumerate(paths) if p.exists() and len(records[i]["starts"])==2][:16]
    assert len(refs)==16
    emg, truth = read_batch(records, refs)
    extract(emg[:2],truth[:2],models,"cuda")
    trials = []
    for n in (4,8,16,32):
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        start = time.perf_counter()
        for repeat in range(3):
            values = extract(emg[:n],truth[:n],models,"cuda")
        torch.cuda.synchronize()
        trials.append(dict(windows=n, windows_per_s=3*n/(time.perf_counter()-start),
                           peak_mib=torch.cuda.max_memory_allocated()/1024**2))
    maxdiff = {}
    for j, idx in enumerate(refs):
        with np.load(paths[idx]) as cpu:
            for key in cpu.files:
                value = values[key][2*j:2*j+2]
                d = float(np.max(np.abs(cpu[key]-value)))
                maxdiff[key] = max(maxdiff.get(key,0.), d)
                if key in ("y","true_pose","span"):
                    np.testing.assert_array_equal(value, cpu[key])
                else:
                    tol = .005 if key.endswith("_pose") else .00005
                    np.testing.assert_allclose(value,cpu[key],atol=tol,rtol=0)
    target = max(trials,key=lambda t:t["windows_per_s"])["windows"]
    progress_path = OUT/"cuda_acceleration.json"
    status = dict(device=torch.cuda.get_device_name(), selection=manifest["signature"],
                  compared_recordings=refs,max_abs_diff_from_cpu=maxdiff,
                  timing="Frozen forward and feature extraction with already loaded EMG, both checkpoints.",
                  batch_trials=trials,batch_windows=target, pid=os.getpid(), additions={})
    atomic_json(progress_path,status)
    print(json.dumps({k:status[k] for k in ["batch_trials","batch_windows","max_abs_diff_from_cpu"]}),flush=True)
    ids = []
    window_count = 0
    completed = 0
    started = time.perf_counter()
    for idx in reversed(range(len(paths))):
        if not paths[idx].exists():
            ids.append(idx)
            window_count += len(records[idx]["starts"])
        if not ids or (window_count<target and idx!=0):
            continue
        emg,truth=read_batch(records,ids)
        values=extract(emg,truth,models,"cuda")
        offset=0
        for i in ids:
            stop=offset+len(records[i]["starts"])
            temporary=paths[i].with_suffix(f".{os.getpid()}.cuda.tmp")
            with temporary.open("wb") as f:
                np.savez(f,**{k:v[offset:stop] for k,v in values.items()})
            try:
                os.link(temporary,paths[i])
            except FileExistsError:
                pass
            else:
                status["additions"][str(i)]=digest(temporary)
                completed+=stop-offset
            finally:
                temporary.unlink()
            offset=stop
        status["published_windows"]=completed
        status["end_to_end_windows_per_s"]=completed/(time.perf_counter()-started)
        atomic_json(progress_path,status)
        ids=[]
        window_count=0
    status["finished"]=True
    atomic_json(progress_path,status)
    print("CUDA feature publication complete",completed,"windows",status.get("end_to_end_windows_per_s"),"windows/s",flush=True)


if __name__=="__main__":
    with Path("/tmp/emg-plan-v2-cuda.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        main()
