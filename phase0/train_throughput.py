"""Benchmark two original training paths on identical real cached train windows, one GPU."""
import argparse
import csv
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import numpy as np
import torch

PROJECT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(PROJECT))
from emg2pose_hand.training import HandModule
from emg2pose_hand.window_cache import window_dtype, normalization_id

OUT=PROJECT/"outputs/plan_v2/train_throughput"
RUNS=PROJECT/"outputs/round1"
MODEL_RUNS={"B97":"b_gru1","BC88":"bc_gru1_lr3e-4"}

def save(name,value):
    target=OUT/name
    tmp=target.with_suffix(".tmp")
    tmp.write_text(json.dumps(value,indent=2,allow_nan=False)+"\n")
    os.replace(tmp,target)

def real_windows(total,seed):
    config=json.loads((RUNS/"b_gru1/config.json").read_text())
    data=config["data"]
    train=Path(data["window_cache"])/"train"
    index=json.loads((train/"index.json").read_text())
    stats=json.loads(Path(config["normalization_file"]).read_text())
    assert index["normalization"]==normalization_id(stats)
    dtype=window_dtype(data)
    shards=index["shards"]
    rng=np.random.default_rng(seed)
    blocks=[]
    provenance=[]
    remaining=total
    for i in rng.permutation(len(shards)):
        filename,count=shards[i]
        take=min(64,count,remaining)
        if take==0:
            continue
        start=int(rng.integers(count-take+1))
        source=np.memmap(train/filename,mode="r",dtype=dtype)
        blocks.append(np.array(source[start:start+take]))
        provenance.append([filename,start,take])
        del source
        remaining-=take
        if remaining==0:
            break
    assert remaining==0
    rows=np.concatenate(blocks)
    order=rng.permutation(total)
    emg=torch.from_numpy(np.ascontiguousarray(rows["emg"][order])).pin_memory()
    angles=torch.from_numpy(np.ascontiguousarray(rows["angles"][order])).pin_memory()
    dt=torch.from_numpy(np.diff(rows["times"][order],axis=1).astype(np.float32)).pin_memory()
    assert np.isfinite(emg.numpy()).all() and np.isfinite(angles.numpy()).all()
    assert torch.allclose(dt,torch.full_like(dt,.01),rtol=.05,atol=1e-6)
    assert emg.shape[1:]==(16,1380) and angles.shape[1:]==(50,20)
    return (emg,angles,dt),dict(seed=seed,unique_windows=total,train_cache=str(train),shard_blocks=provenance)

class Monitor:
    def __init__(self):
        self.rows=[]
        self.proc=subprocess.Popen(["nvidia-smi","-i","0",
            "--query-gpu=utilization.gpu,memory.used,power.draw","--format=csv,noheader,nounits",
            "--loop-ms=250"],text=True,bufsize=1,stdout=subprocess.PIPE,stderr=subprocess.DEVNULL)
        self.thread=threading.Thread(target=self.collect,daemon=True)
        self.thread.start()

    def collect(self):
        for line in self.proc.stdout:
            fields=line.strip().split(",")
            if len(fields)==3:
                try:
                    self.rows.append((time.monotonic(),*[float(v.strip()) for v in fields]))
                except ValueError:
                    pass

    def stop(self):
        self.proc.terminate()
        self.proc.wait(timeout=5)
        self.thread.join(timeout=2)

def benchmark(name,micro,effective,host,monitor,warm,minimum_steps,minimum_seconds):
    ck=RUNS/MODEL_RUNS[name]/"checkpoints/best.ckpt"
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    module=HandModule.load_from_checkpoint(str(ck),map_location="cpu").cuda().train()
    # _step performs the exact angle+velocity loss and excludes the provided initial pose.
    # Lightning scalar logging is omitted in this standalone measurement.
    module.log=lambda *args,**kwargs: None
    optim=module.configure_optimizers()
    accumulation=effective//micro
    emg,angles,dt=host

    def step(index):
        start=(index*effective)%len(emg)
        optim.zero_grad(set_to_none=True)
        for k in range(accumulation):
            sl=slice(start+k*micro,start+(k+1)*micro)
            truth=angles[sl].cuda(non_blocking=True)
            batch={"emg":emg[sl].cuda(non_blocking=True),"joint_angles":truth,
                   "dt":dt[sl].cuda(non_blocking=True),"q0":truth[:,0],"v0":torch.zeros_like(truth[:,0])}
            with torch.autocast("cuda",dtype=torch.bfloat16):
                loss=module._step(batch,"train")/accumulation
            loss.backward()
        torch.nn.utils.clip_grad_norm_(module.parameters(),module.config["trainer"]["gradient_clip_val"])
        optim.step()
        return loss.detach()*accumulation
    for i in range(warm):
        step(i)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    times=[]
    started=time.monotonic()
    while len(times)<minimum_steps or sum(times)<minimum_seconds:
        start=time.monotonic()
        loss=step(warm+len(times))
        torch.cuda.synchronize()
        times.append(time.monotonic()-start)
    ended=time.monotonic()
    telemetry=[r for r in monitor.rows if started<=r[0]<=ended]
    util=[r[1] for r in telemetry]
    result=dict(model=name,status="ok",microbatch=micro,accumulation=accumulation,effective_batch=effective,
            train_windows_scored=effective*len(times),warmup_updates=warm,measured_updates=len(times),
            elapsed_s=ended-started,windows_per_second=effective*len(times)/(ended-started),
            median_step_seconds=float(np.median(times)),p90_step_seconds=float(np.quantile(times,.9)),
            step_seconds=times,last_microbatch_loss=float(loss),smi_samples=len(telemetry),
            max_allocated_MiB=torch.cuda.max_memory_allocated()/2**20,
            max_reserved_MiB=torch.cuda.max_memory_reserved()/2**20,
            mean_gpu_utilization_percent=float(np.mean(util)) if util else None,
            min_gpu_utilization_percent=min(util,default=None),max_gpu_utilization_percent=max(util,default=None),
            smi_peak_memory_MiB=max((r[2] for r in telemetry),default=None),
            smi_mean_power_W=float(np.mean([r[3] for r in telemetry])) if telemetry else None)
    return result,telemetry

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--effective-batch",type=int,default=512)
    parser.add_argument("--micro",type=int,nargs="+",default=[64,128,256,512])
    args=parser.parse_args()
    assert all(0<m<=args.effective_batch and args.effective_batch%m==0 for m in args.micro)
    OUT.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    begin=time.monotonic()
    host,provenance=real_windows(4*args.effective_batch,42)
    print("real windows ready",provenance["unique_windows"],"waiting for GPU",flush=True)
    with Path("/tmp/emg-plan-v2-cuda.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        summary=dict(device=torch.cuda.get_device_name(0),torch=torch.__version__,provenance=provenance,
            protocol="Identical preloaded, pinned real train windows. Includes H2D, bf16 AMP, native 50 frame rollout and original HandModule._step loss, backward, gradient accumulation, clip and AdamW update. Excludes disk and data-loader time, validation and Lightning logging. Checkpoint weights are reloaded for each condition and all updates are in memory only. Each setting is warmed twice, then runs at least 5 full updates and 6 measured seconds. Each measured optimizer step ends with CUDA synchronization.",
            preload_seconds=time.monotonic()-begin,effective_batch=args.effective_batch,results=[],recommended={})
        monitor=Monitor()
        try:
            with (OUT/"gpu_samples.csv").open("w") as f:
                writer=csv.writer(f)
                writer.writerow(["model","microbatch","seconds_from_first_sample","utilization_percent","used_MiB","power_W"])
                for name in MODEL_RUNS:
                    for micro in args.micro:
                        torch.cuda.empty_cache()
                        try:
                            result,samples=benchmark(name,micro,args.effective_batch,host,monitor,2,5,6.)
                        except torch.cuda.OutOfMemoryError:
                            result=dict(model=name,status="out_of_memory",microbatch=micro)
                            samples=[]
                        if samples:
                            t0=samples[0][0]
                            writer.writerows([[name,micro,t-t0,util,mem,power] for t,util,mem,power in samples])
                            f.flush()
                        summary["results"].append(result)
                        print(name,micro,result["status"],round(result.get("windows_per_second",0),1),"windows/s",flush=True)
                        save("progress.json",summary)
                    good=[r for r in summary["results"] if r["model"]==name and r["status"]=="ok"]
                    if good:
                        best=max(good,key=lambda r:r["windows_per_second"])
                        summary["recommended"][name]={k:best[k] for k in ("microbatch","accumulation","effective_batch","windows_per_second","mean_gpu_utilization_percent","max_allocated_MiB")}
        finally:
            monitor.stop()
    save("summary.json",summary)

if __name__=="__main__":
    main()
