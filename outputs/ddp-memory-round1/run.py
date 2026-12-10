import os,subprocess,sys,socket,time
from pathlib import Path
with socket.socket() as s:
    s.bind(("127.0.0.1",0))
    port=s.getsockname()[1]
procs=[]
here=Path("outputs/ddp-memory-round1").resolve()
env=dict(os.environ,CUDA_VISIBLE_DEVICES="0,1,2",OMP_NUM_THREADS="2",OPENBLAS_NUM_THREADS="1",
         NCCL_P2P_DISABLE="1",MASTER_ADDR="127.0.0.1",MASTER_PORT=str(port),WORLD_SIZE="3",
         CUBLAS_WORKSPACE_CONFIG=":4096:8",PYTHONPATH=str(Path.cwd()))
try:
    for i in range(3):
        with (here/("-".join(sys.argv[1:])+f"-rank{i}.log")).open("w") as f:
            procs.append(subprocess.Popen([sys.executable,"-u",str(here/"probe.py"),*sys.argv[1:]],env=dict(env,RANK=str(i),LOCAL_RANK=str(i)),stdout=f,stderr=subprocess.STDOUT))
    deadline=time.monotonic()+55
    while any(p.poll() is None for p in procs):
        if any(p.returncode not in (0,None) for p in procs) or time.monotonic()>deadline:
            raise RuntimeError("DDP probe failed or timed out")
        time.sleep(.5)
finally:
    for p in procs:
        if p.poll() is None: p.terminate()
    for p in procs:
        try: p.wait(timeout=4)
        except subprocess.TimeoutExpired: p.kill();p.wait()
