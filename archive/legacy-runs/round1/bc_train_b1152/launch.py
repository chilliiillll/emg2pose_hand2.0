import fcntl,json,os,shlex,subprocess,sys
from pathlib import Path
job=Path(__file__).resolve().parent
root=job.parents[2]
os.chdir(root)
run=root/'outputs/round1/bc_gru1_lr3e-4'
def mark(stage,**kw):
    (job/'status.json.tmp').write_text(json.dumps(dict(stage=stage,**kw)))
    (job/'status.json.tmp').replace(job/'status.json')
with (root/'outputs/b48_lr_sweep/run.lock').open() as lock:
    fcntl.flock(lock,fcntl.LOCK_EX)
    try:
        env=dict(os.environ,PYTHONPATH=str(root),CUDA_VISIBLE_DEVICES='0,1,2',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1',NCCL_P2P_DISABLE='1',CUBLAS_WORKSPACE_CONFIG=':4096:8',HYDRA_FULL_ERROR='1',PYTHONUNBUFFERED='1')
        mark('training')
        with (job/'training.log').open('a') as log:
            subprocess.run(shlex.split((job/'command.txt').read_text()),env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
        mark('comparing_fixed_validation')
        subprocess.run([sys.executable,str(root/'outputs/round1/bc_launch_lr3e-4/compare.py'),str(root/'outputs/round1/b_gru1/checkpoints/best.ckpt'),str(run/'checkpoints/best.ckpt')],env=env,check=True)
        mark('complete')
    except Exception as e:
        mark('failed',error=repr(e))
        raise
