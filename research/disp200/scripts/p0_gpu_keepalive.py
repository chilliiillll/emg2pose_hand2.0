import argparse
import fcntl
import subprocess
import time
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

IDLE_SAMPLES = 5
POLL_SECONDS = 2
PULSE_SECONDS = 2
PULSE_INTERVAL = 45


def log(message):
    stamp = datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(timespec="seconds")
    print(f"[{stamp}] {message}", flush=True)


def identity(pid):
    try:
        fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
    except FileNotFoundError:
        return None
    return fields[19] if fields[0] != "Z" else None


def gpu_busy():
    result = subprocess.run(
        ["nvidia-smi", "-i", "0", "--query-gpu=utilization.gpu",
         "--format=csv,noheader,nounits"],
        capture_output=True, text=True, timeout=5, check=True,
    )
    return int(result.stdout.strip()) > 0


def main():
    parser = argparse.ArgumentParser(description="Pulse an idle GPU while a data preparation job is alive")
    parser.add_argument("job_pid", type=int)
    parser.add_argument("lock_file", type=Path)
    parser.add_argument("--cache-log", type=Path, help="Stop once both train and val GPU caches are ready")
    args = parser.parse_args()
    job_pid = args.job_pid
    job_identity = identity(job_pid)
    if job_identity is None:
        log("Evaluation process has exited.")
        return
    with args.lock_file.open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        log(f"Watching PID {job_pid}.")
        matrices = None
        idle_samples = 0
        next_pulse = 0
        while identity(job_pid) == job_identity:
            if args.cache_log is not None:
                progress = args.cache_log.read_text(errors="replace")
                if all(f"{split} drive cache ready" in progress for split in ("train", "val")):
                    log("Both GPU caches ready. Stopping keepalive.")
                    return
            now = time.monotonic()
            try:
                idle_samples = 0 if gpu_busy() else idle_samples + 1
            except (subprocess.SubprocessError, ValueError) as error:
                log(f"GPU utilization unavailable: {error}")
                idle_samples = 0
            if idle_samples >= IDLE_SAMPLES and now >= next_pulse:
                if matrices is None:
                    import torch

                    device = "cuda:0"
                    left = torch.full((4096, 4096), 0.25, device=device, dtype=torch.bfloat16)
                    right = torch.full_like(left, 0.125)
                    matrices = (left, right, torch.empty_like(left))
                if identity(job_pid) != job_identity:
                    break
                if gpu_busy():
                    idle_samples = 0
                    continue
                start = time.monotonic()
                while time.monotonic() - start < PULSE_SECONDS and identity(job_pid) == job_identity:
                    torch.mm(matrices[0], matrices[1], out=matrices[2])
                    torch.cuda.synchronize()
                log(f"Completed GPU pulse after idle samples ({time.monotonic() - start:.1f}s).")
                next_pulse = start + PULSE_INTERVAL
                idle_samples = 0
            time.sleep(POLL_SECONDS)
        log(f"Evaluation PID {job_pid} exited. Stopping GPU keepalive.")


if __name__ == "__main__":
    main()
