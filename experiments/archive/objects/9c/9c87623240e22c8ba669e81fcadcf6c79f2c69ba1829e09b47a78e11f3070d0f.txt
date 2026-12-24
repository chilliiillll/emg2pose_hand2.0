"""Run the CPU probe, then the three B-GRU input ablations after L2."""
import argparse
import fcntl
import json
import os
import shutil
from pathlib import Path
import subprocess
import sys
import time


ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT.parent / "experiments"
OUT = RUNS / "b_input_queue"
L2 = RUNS / "l2_direct"
DATA = Path("/root/host-share/mzy/emg2pose_data")
STATS = RUNS / "emg2pose_hand2.0-c84354e/round1/b_gru1/normalization.json"
CACHE = RUNS / "round1-window-cache"
ARMS = ("b_mav", "b_electrode", "b_mav_electrode")
STANDALONE = os.environ.get("INPUT_STANDALONE") == "1"
assignment = OUT / "assignment.json"
selected = json.loads(assignment.read_text()) if assignment.exists() else list(ARMS)
if not selected or selected != [name for name in ARMS if name in selected]:
    raise ValueError("Invalid input experiment assignment")
ORDER = tuple(selected) if STANDALONE else ("layer_probe", *selected)
THREADS = dict(OMP_NUM_THREADS="2", MKL_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2")


def read(path):
    return json.loads(path.read_text())


def status(stage, **details):
    value = dict(pid=os.getpid(), order=ORDER, stage=stage, updated=time.time(), **details)
    tmp = OUT / "status.tmp"
    tmp.write_text(json.dumps(value, indent=2) + "\n")
    tmp.replace(OUT / "status.json")
    print(time.strftime("%F %T"), stage, details, flush=True)


def fit_result(directory, epochs=100):
    try:
        result = read(directory / "fit_result.json")
    except (FileNotFoundError, json.JSONDecodeError):
        return None
    if result["epochs"] < epochs:
        return None
    for name in ("best", "last"):
        path = Path(result[name])
        if path.resolve().parent != (directory / "checkpoints").resolve() or not path.is_file():
            return None
    return result


def l2_active():
    for path in Path("/proc").glob("[0-9]*/cmdline"):
        try:
            args = path.read_bytes().split(b"\0")
        except (PermissionError, ProcessLookupError, FileNotFoundError):
            continue
        if b"experiment=l2_direct" in args and any(s.endswith(b"train.py") for s in args):
            return True
    return False


def run(command, logfile, lock, *, cpu=False):
    env = dict(os.environ, **THREADS, CUDA_VISIBLE_DEVICES="" if cpu else "0")
    with logfile.open("a") as log:
        print(*command, file=log, flush=True)
        subprocess.run(command, env=env, cwd=ROOT, check=True, pass_fds=(lock.fileno(),),
                       stdout=log, stderr=subprocess.STDOUT)


def probe(lock):
    status("layer_probe", device="cpu")
    directory = RUNS / "layer_probe"
    with (RUNS / "layer_probe.lock").open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        summary = directory / "summary.json"
        if not summary.is_file():
            run(["nice", "-n", "10", sys.executable, "-u", "scripts/layer_probe.py",
                 "--device", "cpu", "--workers", "1", "--chunk", "256"],
                RUNS / "layer_probe.log", lock, cpu=True)
        result = read(summary)
        if result["scored_frames"] != 641536 or len(result["gains_deg"]) != 4:
            raise ValueError("Incomplete P0.1 results")
        print("F4 minus archived P0.1", result["f4_minus_archive_deg"], flush=True)


def train_args(name, directory, epoch, batch):
    warmup = epoch < 2
    effective = 3072 if warmup else 3456
    args = [sys.executable, "-u", "train.py", f"experiment={name}",
            f"data.root={DATA}", f"data.metadata_file={DATA}/metadata.csv",
            f"normalization_file={STATS}",
            f"hydra.run.dir={directory}", f"batch_size={batch}",
            f"trainer.accumulate_grad_batches={effective // batch}",
            f"trainer.max_epochs={2 if warmup else 100}"]
    if not STANDALONE:
        args.append(f"++data.window_cache={CACHE}")
    elif all((CACHE / split / "index.json").is_file() for split in ("train", "val")):
        args.extend([f"++data.window_cache={CACHE}", "++data.fit_only=true", "num_workers=8"])
    if os.environ.get("INPUT_GRU_GRAPH") == "1":
        args.append("++gru_graph=true")
        if os.environ.get("INPUT_FULL_GRAPH") == "1":
            args.extend(["++full_graph=true", "++data.pread=true"])
    if epoch:
        args.append(f"checkpoint={directory}/checkpoints/last.ckpt")
    return args


def train(name, directory, lock):
    import torch
    batch = 192
    last = directory / "checkpoints/last.ckpt"
    while not (result := fit_result(directory)):
        epoch = 0
        if last.exists():
            saved = torch.load(last, map_location="cpu", weights_only=False)
            epoch = saved["epoch"] + 1
            del saved
        status(name, phase="train", completed_epochs=epoch, batch=batch)
        log = directory / f"train_{epoch}_{batch}.log"
        try:
            run(train_args(name, directory, epoch, batch), log, lock)
        except subprocess.CalledProcessError:
            if os.environ.pop("INPUT_FULL_GRAPH", None) == "1":
                print("Retrying from checkpoint with GRU graph only", flush=True)
                continue
            if os.environ.pop("INPUT_GRU_GRAPH", None) == "1":
                print("Retrying from checkpoint without GRU graph", flush=True)
                continue
            with log.open("rb") as stream:
                stream.seek(max(0, log.stat().st_size - 8192))
                if b"cuda out of memory" not in stream.read().lower() or batch <= 48:
                    raise
            batch //= 2
            continue
        if not fit_result(directory, 2 if epoch < 2 else 100):
            raise RuntimeError(f"Incomplete training in {directory}")
    return result


def check_space():
    if STANDALONE and shutil.disk_usage(OUT).free < 20 * 1024**3:
        raise RuntimeError("Less than 20 GiB free on the output filesystem")


def queue(lock):
    if not STANDALONE:
        probe(lock)
        status("waiting_for_l2", required_epochs=100, next=selected[0])
        while not fit_result(L2) or l2_active():
            time.sleep(60)
    else:
        status("starting")
    for index, name in enumerate(ARMS, 2):
        if name not in selected:
            continue
        directory = OUT / f"{index}_{name}"
        directory.mkdir(exist_ok=True)
        check_space()
        result = train(name, directory, lock)
        status(name, phase="validation", best=result["best"])
        checks = [(result["best"], directory / "validation")]
        if index == 2:
            checks.append((ROOT.parent / "checkpoints/bestb.ckpt", OUT / "b_match_validation"))
        for checkpoint, output in checks:
            check_space()
            run([sys.executable, "-u", "scripts/input_metrics.py", "--checkpoint", str(checkpoint),
                 "--output", str(output), "--data-root", str(DATA)],
                directory / "validation.log", lock)
            read(output / "summary.json")
    status("complete")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--detach", action="store_true")
    parser.add_argument("--handover", action="store_true")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.detach:
        with (OUT / "queue.log").open("a") as log:
            proc = subprocess.Popen([sys.executable, "-u", str(Path(__file__).resolve()),
                                     *(["--handover"] if args.handover else [])],
                                    cwd=ROOT, start_new_session=True, stdin=subprocess.DEVNULL,
                                    stdout=log, stderr=subprocess.STDOUT)
            try:
                sys.exit(proc.wait(timeout=2))
            except subprocess.TimeoutExpired:
                print(f"Queue PID {proc.pid}, status in {OUT}/status.json")
        return
    with (OUT / "queue.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            if not args.handover:
                sys.exit("Input queue already active")
            status("handover", current=selected[0])
            fcntl.flock(lock, fcntl.LOCK_EX)
        try:
            queue(lock)
        except Exception as exc:
            current = read(OUT / "status.json")["stage"]
            status("failed", stopped_at=current, error=str(exc))
            raise


if __name__ == "__main__":
    main()
