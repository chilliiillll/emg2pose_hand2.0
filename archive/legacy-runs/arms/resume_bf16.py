import csv
import os
import re
import shutil
import signal
import subprocess
import time
from pathlib import Path


repo = Path(__file__).resolve().parents[2]
arms = repo / "outputs/arms"
python = "/root/miniconda3/bin/python"
runs = {"aux": 2450301, "linear": 2450302, "delta": 2450303}
target_epoch = 9
original = {}
for name, pid in runs.items():
    args = (Path("/proc") / str(pid) / "cmdline").read_bytes().decode().strip("\0").split("\0")
    if f"experiment=bc_gru_{name}" not in args:
        raise RuntimeError(f"Unexpected PID for {name}: {pid}")
    env = dict(item.split("=", 1) for item in (Path("/proc") / str(pid) / "environ")
               .read_bytes().decode().strip("\0").split("\0"))
    original[name] = (args[1:], env)

def checkpoint_ready(name):
    folder = arms / f"bc_gru_{name}"
    with (folder / "metrics/version_1/metrics.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    return any(int(row["epoch"]) >= target_epoch for row in rows if row.get("val/loss"))

def alive(pid):
    try:
        return (Path("/proc") / str(pid) / "stat").read_text().rsplit(")", 1)[1].split()[0] != "Z"
    except FileNotFoundError:
        return False

def launch(name, batch, precision, cache, checkpoint):
    folder = arms / f"bc_gru_{name}"
    label = f"{precision}-{batch}" + ("-cache" if cache else "")
    log = arms / f"bc_gru_{name}.resume-{label}.log"
    args, env = original[name]
    args = [arg for arg in args if not arg.startswith(("batch_size=", "trainer.accumulate_grad_batches="))]
    args += [f"checkpoint={checkpoint}", f"batch_size={batch}",
             f"trainer.accumulate_grad_batches={1024 // batch}",
             f"trainer.precision={precision}", "trainer.enable_progress_bar=false"]
    if cache:
        args.append(f"+data.window_cache={arms.parent / 'round1-window-cache'}")
    with log.open("ab") as stream:
        process = subprocess.Popen([python, *args], env=env, cwd=repo, stdin=subprocess.DEVNULL,
                                   stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
    print(f"{name} started PID {process.pid}, {label}, log {log}", flush=True)
    return process, log

print("Waiting for epoch 10 validation and checkpoint", flush=True)
while not all(checkpoint_ready(name) for name in runs):
    if not all(alive(pid) for pid in runs.values()):
        raise RuntimeError("Original trainer exited before the scheduled switch")
    time.sleep(2)

# Confirm the checkpoint epoch itself before stopping any trainer.
import torch

backups = {}
for name in runs:
    folder = arms / f"bc_gru_{name}/checkpoints"
    checkpoint = folder / "last.ckpt"
    while True:
        try:
            state = torch.load(checkpoint, map_location="cpu", weights_only=False)
            if state["epoch"] >= target_epoch - 1:
                break
        except (RuntimeError, EOFError):
            pass
        time.sleep(1)
    backup = folder / "before-bf16"
    backup.mkdir(exist_ok=True)
    shutil.copy2(checkpoint, backup / "last.ckpt")
    shutil.copy2(folder / "best.ckpt", backup / "best.ckpt")
    backups[name] = backup / "last.ckpt"
    print(f"{name} saved epoch {state['epoch'] + 1}, step {state['global_step']}", flush=True)

for pid in runs.values():
    os.kill(pid, signal.SIGTERM)
deadline = time.monotonic() + 90
while any(alive(pid) for pid in runs.values()):
    if time.monotonic() > deadline:
        raise RuntimeError("Original trainers still exiting")
    time.sleep(1)

env = dict(os.environ)
env.pop("CUDA_VISIBLE_DEVICES", None)
env["DEVICES"] = "0,1,2"
with (arms / "resume-keepalive.log").open("ab") as stream:
    keepalive = subprocess.Popen([python, "-u", str(repo.parent / "gpu_keepalive.py")],
                                 env=env, stdout=stream, stderr=subprocess.STDOUT,
                                 start_new_session=True)
print(f"Keepalive started PID {keepalive.pid}", flush=True)
try:
    settings = [(1024, "bf16-mixed", True), (512, "bf16-mixed", True),
                (512, "32-true", False)]
    pending = {name: (*launch(name, *settings[0], backups[name]), 0) for name in runs}
    while pending:
        for name, (process, log, attempt) in list(pending.items()):
            if process.poll() is not None:
                if attempt + 1 == len(settings):
                    print(f"{name} exited with {process.returncode}; see {log}", flush=True)
                    pending.pop(name)
                    continue
                next_attempt = attempt + 1
                pending[name] = (*launch(name, *settings[next_attempt], backups[name]), next_attempt)
                continue
            tail = log.read_text(errors="replace")
            rates = re.findall(r"epoch=(\d+) batch=(\d+) step=(\d+) windows/s=(\d+)", tail)
            if len(rates) >= 2:
                print(f"{name} training verified: epoch, batch, step, windows/s {rates[-2:]}", flush=True)
                pending.pop(name)
        if pending:
            time.sleep(2)
finally:
    if keepalive.poll() is None:
        keepalive.terminate()
        keepalive.wait(timeout=15)
    print("Keepalive stopped", flush=True)
