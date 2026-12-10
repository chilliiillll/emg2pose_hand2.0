"""Run the two matched three-GPU experiments from the project root."""
import json
import os
import signal
import socket
import subprocess
import sys
import time
from contextlib import ExitStack
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs/round1"
CACHE = ROOT / "outputs/round1-window-cache"
DATA = Path("/root/host-share/mzy/emg2pose_data")
STATS = ROOT.parent / "emg2pose_hand2.0-main/outputs/cnn-gru-full-4090x3-54b4cf9/normalization.json"
# End epoch (inclusive, 1-based), local batch, accumulation.
STAGES = [(2, 128, 4), (13, 256, 2), (100, 1024, 1)]
ENV = {**os.environ, "CUDA_VISIBLE_DEVICES": "0,1,2", "OMP_NUM_THREADS": "2",
       "OPENBLAS_NUM_THREADS": "1", "NCCL_P2P_DISABLE": "1", "HYDRA_FULL_ERROR": "1",
       "PYTHONUNBUFFERED": "1", "CUBLAS_WORKSPACE_CONFIG": ":4096:8"}

def train(experiment, out, end, batch, accumulation, checkpoint):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = str(sock.getsockname()[1])
    args = [sys.executable, "-u", "train.py", f"experiment={experiment}",
            f"data.root={DATA}", "data.metadata_file=metadata.csv", f"+data.window_cache={CACHE}",
            f"normalization_file={STATS}", f"batch_size={batch}", "num_workers=8",
            f"trainer.max_epochs={end}", "trainer.devices=3", "trainer.accelerator=gpu",
            "+trainer.strategy=ddp", "trainer.precision=bf16-mixed",
            f"+trainer.accumulate_grad_batches={accumulation}", "trainer.enable_progress_bar=false",
            "evaluation.after_fit=false", f"hydra.run.dir={out}"]
    if checkpoint:
        args.append(f"checkpoint={checkpoint}")
    print(experiment, "training", " ".join(args[3:]), flush=True)
    with ExitStack() as files:
        telemetry = files.enter_context((out / f"to-epoch{end}-gpu.csv").open("a"))
        monitor = subprocess.Popen(["nvidia-smi",
            "--query-gpu=timestamp,index,utilization.gpu,memory.used", "--format=csv,noheader,nounits", "-l", "5"],
            stdout=telemetry)
        files.callback(monitor.wait)
        files.callback(monitor.terminate)
        ranks = []
        try:
            for rank in range(3):
                log = files.enter_context((out / f"to-epoch{end}-rank{rank}.log").open("a"))
                env = dict(ENV, MASTER_ADDR="127.0.0.1", MASTER_PORT=port, WORLD_SIZE="3",
                           RANK=str(rank), LOCAL_RANK=str(rank))
                ranks.append(subprocess.Popen(args, cwd=ROOT, env=env, stdout=log,
                                              stderr=subprocess.STDOUT, start_new_session=True))
            while any(p.poll() is None for p in ranks):
                if any(p.returncode not in (0, None) for p in ranks):
                    raise RuntimeError(f"DDP training failed, inspect logs in {out}")
                time.sleep(2)
            if any(p.returncode for p in ranks):
                raise RuntimeError(f"DDP training failed, inspect logs in {out}")
        finally:
            for p in ranks:
                if p.poll() is None:
                    os.killpg(p.pid, signal.SIGTERM)
    return json.loads((out / "fit_result.json").read_text())

def main():
    import fcntl
    OUT.mkdir(exist_ok=True)
    lock = (OUT / "run.lock").open("w")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    for experiment in ("b_gru1", "bc_gru1"):
        out = OUT / experiment
        out.mkdir(exist_ok=True)
        checkpoint = None
        for end, batch, accumulation in STAGES:
            done = out / f"stage-{end}.json"
            if done.exists():
                result = json.loads(done.read_text())
            else:
                result = train(experiment, out, end, batch, accumulation, checkpoint)
                if not all(Path(result[k]).is_file() for k in ("best", "last")):
                    raise RuntimeError(f"Missing checkpoint in {out}")
                done.write_text(json.dumps(result, indent=2))
            checkpoint = result["last"]
            if result["epochs"] < end:
                break
        # Score the best validation checkpoint with full-session state carry.
        evaluation = out / "test_results.json"
        if not evaluation.exists():
            with (out / "evaluate.log").open("a") as log:
                subprocess.run([sys.executable, "-u", "evaluate.py", "--checkpoint", result["best"],
                                "--data-root", str(DATA), "--metadata", "metadata.csv", "--split", "test",
                                "--device", "cuda", "--chunk-steps", "256", "--output", str(evaluation)],
                               cwd=ROOT, env=ENV, stdout=log, stderr=subprocess.STDOUT, check=True)
        print(experiment, "finished", evaluation, flush=True)

if __name__ == "__main__":
    main()
