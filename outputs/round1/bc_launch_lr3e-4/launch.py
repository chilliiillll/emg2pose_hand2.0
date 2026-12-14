"""Launch the requested Hydra command once the existing three-GPU sweep releases its lock."""
import fcntl
import json
import os
import shlex
import subprocess
import sys
from pathlib import Path

import yaml

job = Path(__file__).resolve().parent
root = job.parents[2]
os.chdir(root)
prev = Path(os.environ['B_RUN'])
out = Path(os.environ['BC_RUN'])
replace = {'experiment', 'experiment_name', 'model.encoder_type', 'model.gru_groups', 'model.num_drives',
           'model.activation_memory', 'checkpoint', 'output_dir', 'hydra.run.dir'}

def status(stage, **info):
    p = job/'status.json.tmp'
    p.write_text(json.dumps(dict(stage=stage, **info), indent=2))
    p.replace(job/'status.json')

def run():
    if out.exists():
        raise FileExistsError(out)
    old = yaml.safe_load((prev/'.hydra/overrides.yaml').read_text()) or []
    keep = [s for s in old if s.split('=',1)[0].lstrip('+~') not in replace]
    cmd = [sys.executable, 'train.py', 'experiment=transformer_bc_gru', *keep, 'model.gru_groups=1',
           'model.num_drives=40', 'model.activation_memory=false', 'checkpoint=null', 'optimizer.lr=0.0003', f'hydra.run.dir={out}']
    env = dict(os.environ, PYTHONPATH=str(root), CUDA_VISIBLE_DEVICES='0,1,2', OMP_NUM_THREADS='2',
               OPENBLAS_NUM_THREADS='1', NCCL_P2P_DISABLE='1', CUBLAS_WORKSPACE_CONFIG=':4096:8',
               HYDRA_FULL_ERROR='1', PYTHONUNBUFFERED='1')
    composed = subprocess.check_output([*cmd, '--cfg', 'job'], env=env, text=True)
    new = yaml.safe_load(composed)
    ref = yaml.safe_load((prev/'.hydra/config.yaml').read_text())
    for key in ['batch_size','trainer','loss','seed','data','num_workers','normalization_file']:
        assert ref[key] == new[key], key
    assert new['optimizer'] == dict(ref['optimizer'], lr=0.0003)
    assert new['checkpoint'] is None and new['model']['encoder_type']=='transformer_bc'
    for key,value in dict(decoder_type='gru', gru_groups=1, num_drives=40, activation_memory=False).items():
        assert new['model'][key]==value
    (job/'resolved_job.yaml').write_text(composed)
    (job/'command.txt').write_text(shlex.join(cmd)+'\n')
    status('queued_after_lr_sweep')
    print('Verified configuration. Waiting for sweep.',flush=True)
    with (root/'outputs/b48_lr_sweep/run.lock').open('r') as sweep:
        fcntl.flock(sweep,fcntl.LOCK_EX)
        if out.exists():
            raise FileExistsError(out)
        status('training')
        with (job/'training.log').open('a') as log:
            subprocess.run(cmd,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
        best=out/'checkpoints/best.ckpt'
        if not best.is_file():
            raise FileNotFoundError(best)
        status('comparing_fixed_validation')
        subprocess.run([sys.executable,str(job/'compare.py'),str(prev/'checkpoints/best.ckpt'),str(best)],
                       env=env,check=True)
        status('complete',best=str(best))
with (job/'launch.lock').open('a') as lock:
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    try:
        run()
    except Exception as exc:
        status('failed',error=repr(exc))
        raise
