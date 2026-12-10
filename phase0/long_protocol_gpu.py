"""Validated, length-bucketed CUDA companion to the resumable CPU P0.3 run."""
import argparse
import fcntl
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import h5py
import numpy as np
import torch
from torch.nn.functional import pad

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
from emg2pose_hand.data import validate_timeseries, valid_runs

OUT = PROJECT / "outputs/plan_v2/phase0_long"
BUCKET = 32
SCORED_STEPS = 255


def read_runs(record, mean, std):
    with h5py.File(record.path, "r") as handle:
        dataset = validate_timeseries(handle)
        raw = dataset[:]
    output = []
    for lo, hi in valid_runs(raw):
        anchors = np.arange(lo + 399, hi, 20)
        if len(anchors) < 2:
            continue
        signal = (raw["emg"][lo:anchors[-1]+1] - mean) / std
        q = np.array(raw["joint_angles"][anchors], dtype=np.float32, copy=True)
        output.append(dict(raw=np.ascontiguousarray(signal.T), target=q, times=raw["time"][anchors].copy(),
                           pred=[np.empty_like(q), np.empty_like(q)]))
    return output


@torch.inference_mode()
def infer_bucket(networks, runs, device):
    streams = [torch.from_numpy(s["raw"]).to(device) for s in runs]
    q0 = torch.as_tensor(np.stack([s["target"][0] for s in runs]),device=device)
    poses = [q0, q0]
    hidden = [None,None]
    for j in (0,1):
        for s in runs:
            s["pred"][j][0]=s["target"][0]
    # Runs are in descending length order, so all still-active rows form a prefix.
    for start in range(0,len(runs[0]["target"])-1,SCORED_STEPS):
        steps = [min(SCORED_STEPS,len(s["target"])-1-start) for s in runs]
        n = sum(t>0 for t in steps)
        stop = steps[0]
        data = torch.stack([pad(streams[i][:,start*20:start*20+400+20*steps[i]], (0,20*(stop-steps[i])))
                            for i in range(n)])
        for j,net in enumerate(networks):
            carry = None if hidden[j] is None else hidden[j][:n]
            out=net(data,poses[j][:n],hidden=carry)
            assert out["angles"].shape==(n,stop+1,20)
            trajectory=out["angles"][:,1:].cpu().numpy()
            if not np.isfinite(trajectory).all():
                raise RuntimeError("non-finite CUDA predictions")
            for i in range(n):
                runs[i]["pred"][j][start+1:start+steps[i]+1] = trajectory[i,:steps[i]]
            poses[j]=out["angles"][:,-1]
            hidden[j]=out["final_hidden"]


def process(indices,records,networks,stats,refs):
    mean,std=(np.asarray(stats[k],dtype=np.float32) for k in ("mean","std"))
    sessions={i:read_runs(records[i],mean,std) for i in indices}
    runs=sorted((r for slices in sessions.values() for r in slices), key=lambda v:len(v["target"]),reverse=True)
    for k in range(0,len(runs),BUCKET):
        infer_bucket(networks,runs[k:k+BUCKET],"cuda")
    result={}
    for i, parts in sessions.items():
        c=cpu.totals()
        for run in parts:
            cpu.measure_run(run["target"],*run["pred"],run["times"],c)
        n=int(c["frames"][0])
        key=records[i].filename
        assert n==refs[0][key]["samples"]==refs[1][key]["samples"] and c["elements"].sum()==n*20
        np.testing.assert_allclose(c["classes"].sum(axis=0),c["errors"],atol=1e-5)
        diff=[float(c["errors"][j+1]/(20*n)-refs[j][key]["mae_deg"]) if n else 0. for j in (0,1)]
        if max(abs(x) for x in diff)>.01:
            raise RuntimeError(f"Historical session comparison failed: {key}, {diff}")
        result[i]=dict(session=key,group=records[i].generalization,backend="cuda_batched_float32",
                       reference_mae_diff_deg=diff, **{k:v.tolist() for k,v in c.items()})
    return result


def compare(row,ref):
    # Convert absolute sums to degree means using their exact denominator.
    for key in ("frames","elements","hold_blocks","horizon_sessions","horizon_runs"):
        np.testing.assert_array_equal(row[key],ref[key])
    for field,den in [("errors",int(ref["frames"][0])*20),("classes",np.asarray(ref["elements"])[:,None]),
                      ("horizons",np.asarray(ref["horizon_runs"])[:,:,None]*2000),
                      ("hold_rates",ref["hold_blocks"][0])]:
        delta=np.abs(np.array(row[field])-np.array(ref[field]))/np.maximum(1,den)
        np.testing.assert_array_less(delta,.01)


def main():
    global cpu
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pack",type=int,default=32)
    ap.add_argument("--benchmark",type=int,default=24)
    ap.add_argument("--validate-only",action="store_true")
    opts=ap.parse_args()
    assert opts.pack>0 and opts.benchmark>=4
    guard=(OUT/"long_gpu.lock").open("a")
    fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
    shared=Path("/tmp/emg-plan-v2-cuda.lock").open("a")
    print("waiting for phase0 CUDA slot",flush=True)
    fcntl.flock(shared,fcntl.LOCK_EX)
    # The legacy CPU entrypoint sets visibility while importing Lightning.
    # Initialize the CUDA runtime before loading its shared metric functions.
    visibility=os.environ.get("CUDA_VISIBLE_DEVICES")
    torch.cuda.init()
    import long_protocol_eval as cpu
    if visibility is None:
        os.environ.pop("CUDA_VISIBLE_DEVICES",None)
    else:
        os.environ["CUDA_VISIBLE_DEVICES"]=visibility
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    assert torch.cuda.is_available()
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    manifest=json.loads((OUT/"long_manifest.json").read_text())
    cache=OUT/manifest["cache"]
    cfg=json.loads((cpu.RUNS/"b_gru1/config.json").read_text())
    records=cpu.load_splits(cfg["data"]["root"],cfg["data"]["metadata_file"])["test"]
    networks=[]; refs=[]
    for exp in cpu.EXPERIMENTS:
        path=cpu.RUNS/exp/"checkpoints/best.ckpt"
        assert cpu.digest(path)==manifest["sha256"][str(path)]
        module=cpu.HandModule.load_from_checkpoint(str(path),map_location="cpu")
        if networks:
            for key in ("mean","std"):
                np.testing.assert_array_equal(stats[key],module.stats[key])
        stats=module.stats
        networks.append(module.model.requires_grad_(False).eval().to("cuda"))
        refs.append({r["session"]:r for r in json.loads((cpu.RUNS/exp/"test_results.json").read_text())["sessions"]})
    order=np.random.default_rng(20261209).permutation(len(records)).tolist()
    def cached(i):
        return cache/f"{i:05d}.json"
    validated=[i for i in order if cached(i).exists() and not json.loads(cached(i).read_text()).get("backend")][:opts.benchmark]
    assert len(validated)==opts.benchmark
    sample_path=OUT/"long_gpu_samples.csv"
    with sample_path.open("a",buffering=1) as f:
        monitor=subprocess.Popen(["nvidia-smi","--query-gpu=timestamp,index,utilization.gpu,memory.used",
                                  "--format=csv,noheader,nounits","--loop-ms=1000"],stdout=f)
        try:
            started=time.monotonic()
            test=process(validated,records,networks,stats,refs)
            duration=time.monotonic()-started
            for i,row in test.items():
                compare(row,json.loads(cached(i).read_text()))
            frames=sum(r["frames"][0] for r in test.values())
            cpu_progress=json.loads((OUT/"long_progress.json").read_text())
            cpu_paths=list(cache.glob("*.json"))
            # Clock of the running CPU job is measured from its pool creation.
            cpu_files=[p for p in cpu_paths if not json.loads(p.read_text()).get("backend")]
            cpu_done_frames=sum(json.loads(p.read_text())["frames"][0] for p in cpu_files)
            cpu_time=max(p.stat().st_mtime for p in cpu_files)-min(p.stat().st_mtime for p in cpu_files)
            cpu_fps=cpu_done_frames/max(1.,cpu_time)
            record=dict(backend="float32 CUDA, 32 runs, 255 output transitions per chunk",
                        signature=manifest["signature"],gpu_script_sha256=cpu.digest(Path(__file__)),
                        device=torch.cuda.get_device_name(),pid=os.getpid(),checked_records=len(test),
                        checked_frames=frames,benchmark_seconds=duration,benchmark_frames_s=frames/duration,
                        benchmark_records_s=len(test)/duration,cpu_reference_frames_s=cpu_fps,
                        peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
                        peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20)
            cpu.save(OUT/"long_gpu_benchmark.json",record)
            print(record,flush=True)
            if opts.validate_only or frames/duration<cpu_fps:
                print("GPU companion stopping after benchmark",flush=True)
                return
            # The CPU pool works forwards. Keep a buffer before its current
            # queue position. At the meeting point the CPU completes aggregation.
            completed=0; done_frames=0; ts=time.monotonic()
            pending=[(rank,i) for rank,i in reversed(list(enumerate(order))) if not cached(i).exists()]
            for offset in range(0,len(pending),opts.pack):
                cpu_progress=json.loads((OUT/"long_progress.json").read_text())
                pack=[i for rank,i in pending[offset:offset+opts.pack]
                      if rank>int(cpu_progress["done"])+128 and not cached(i).exists()]
                if not pack:
                    break
                for i,row in process(pack,records,networks,stats,refs).items():
                    path=cached(i); tmp=path.with_suffix(".gpu.tmp")
                    tmp.write_text(json.dumps(row,allow_nan=False)+"\n")
                    try:
                        os.link(tmp,path)
                        completed+=1; done_frames+=row["frames"][0]
                    except FileExistsError:
                        compare(row,json.loads(path.read_text()))
                    finally:
                        tmp.unlink()
                state=dict(committed_sessions=completed,committed_frames=done_frames,
                           frames_s=done_frames/max(1.,time.monotonic()-ts),sessions_s=completed/max(1.,time.monotonic()-ts),
                           pid=os.getpid(),finished=False)
                cpu.save(OUT/"long_gpu_progress.json",state)
                print(state,flush=True)
                # Give waiting higher-priority experiments both the device and
                # the allocator's reserved memory at each completed pack.
                for net in networks:
                    net.cpu()
                torch.cuda.empty_cache()
                fcntl.flock(shared,fcntl.LOCK_UN)
                time.sleep(.5)
                fcntl.flock(shared,fcntl.LOCK_EX)
                for net in networks:
                    net.cuda()
            cpu.save(OUT/"long_gpu_progress.json",dict(committed_sessions=completed,committed_frames=done_frames,
                     elapsed_s=time.monotonic()-ts,pid=os.getpid(),finished=True))
        finally:
            monitor.terminate()
            monitor.wait(timeout=10)


if __name__=="__main__":
    main()
