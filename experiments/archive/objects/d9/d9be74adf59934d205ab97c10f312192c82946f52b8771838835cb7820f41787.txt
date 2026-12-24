"""Three matched continuations, using the same batch, world size and seed as epoch 48."""
import csv
import fcntl
import hashlib
import json
import os
from pathlib import Path
import socket
import time
import signal
import subprocess
import sys

import torch

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
ORIGINAL = ROOT / 'outputs/interim_compare/snapshots/b.ckpt'
EVAL = ROOT / 'outputs/round1/b_gru1/test_results.json'
BRANCHES = [('lr3e-5', .00003), ('lr1e-4', .0001), ('lr3e-4', .0003)]

def write_json(path, value):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value, indent=2, allow_nan=False))
    temp.replace(path)

def run_branch(name, lr):
    dest = OUT / name
    dest.mkdir(exist_ok=True)
    derived = dest / 'start.ckpt'
    last = dest / 'checkpoints/epoch51-final.ckpt'
    if not derived.exists():
        ck = torch.load(ORIGINAL, map_location='cpu', weights_only=False)
        assert ck['epoch'] == 47 and ck['global_step'] == 31097 and not ck['lr_schedulers']
        ck['hyper_parameters']['config']['optimizer']['lr'] = lr
        for opt in ck['optimizer_states']:
            assert all('exp_avg' in s and 'exp_avg_sq' in s for s in opt['state'].values())
            for group in opt['param_groups']:
                group['lr'] = lr
        # Start a fresh best-checkpoint ranking and early-stopping history for each fork.
        ck['callbacks'] = {}
        tmp = derived.with_suffix('.tmp')
        torch.save(ck, tmp)
        tmp.replace(derived)
    if not (dest/'fit_result.json').exists():
        ckpath = last if last.exists() else derived
        options = ['experiment=b_gru1','data.root=/root/host-share/mzy/emg2pose_data','data.metadata_file=metadata.csv',
                   f'+data.window_cache={ROOT}/outputs/round1-window-cache', f'checkpoint={ckpath}',
                   'batch_size=1024','num_workers=8','trainer.max_epochs=51','trainer.devices=3',
                   'trainer.accelerator=gpu','+trainer.strategy=ddp','trainer.precision=bf16-mixed',
                   '+trainer.accumulate_grad_batches=1','trainer.enable_progress_bar=false','evaluation.after_fit=false',
                   f'optimizer.lr={lr}',f'hydra.run.dir={dest}']
        with (dest/'training.log').open('a') as log:
            with socket.socket() as sock:
                sock.bind(('127.0.0.1',0))
                port=str(sock.getsockname()[1])
            ranks=[]
            try:
                for rank in range(3):
                    env=dict(os.environ,MASTER_ADDR='127.0.0.1',MASTER_PORT=port,WORLD_SIZE='3',
                             LOCAL_RANK=str(rank),RANK=str(rank))
                    ranks.append(subprocess.Popen([sys.executable,'-u',str(OUT/'train_branch.py'),*options],env=env,
                                  cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,start_new_session=True))
                while any(p.poll() is None for p in ranks):
                    if any(p.returncode not in (None,0) for p in ranks):
                        raise RuntimeError(f'DDP worker failed, see {dest}/training.log')
                    time.sleep(2)
                assert all(p.returncode==0 for p in ranks)
            finally:
                for p in ranks:
                    if p.poll() is None:
                        os.killpg(p.pid,signal.SIGTERM)
                for p in ranks:
                    p.wait()
    final = torch.load(last,map_location='cpu',weights_only=False)
    groups = [g['lr'] for opt in final['optimizer_states'] for g in opt['param_groups']]
    # Post-fit Lightning checkpoints may expose the next zero-based cursor (51).
    # Require both the completed epoch count and the exact three-epoch update count.
    fit=json.loads((dest/'fit_result.json').read_text())
    assert fit['epochs']==51 and fit['steps']==final['global_step']==32627
    assert final['epoch'] in (50,51) and all(x==lr for x in groups)
    steps = final['global_step'] - 31097
    metrics = sorted(dest.glob('metrics/version_*/metrics.csv'))
    rows = [r for p in metrics for r in csv.DictReader(p.open()) if r['val/loss'] and int(r['epoch'])==50]
    return dict(branch=name,lr=lr,epochs=3,added_steps=steps,checkpoint=str(last),
                val_loss=float(rows[-1]['val/loss']),val_mae_deg=float(rows[-1]['val/mae_deg']))

def main():
    torch.set_num_threads(1)
    report=json.loads(EVAL.read_text())
    assert report['split']=='test' and not report['subset'] and len({s['session'] for s in report['sessions']})==report['selected_sessions']==6167
    assert hashlib.sha256(ORIGINAL.read_bytes()).hexdigest()==json.loads((ROOT/'outputs/interim_compare/selection.json').read_text())['checkpoints']['b']['sha256']
    env=dict(PYTHONPATH=str(ROOT),CUDA_VISIBLE_DEVICES='0,1,2',NCCL_P2P_DISABLE='1',
             OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1',CUBLAS_WORKSPACE_CONFIG=':4096:8',HYDRA_FULL_ERROR='1',PYTHONUNBUFFERED='1')
    os.environ.update(env)
    summaries=[]
    for name,lr in BRANCHES:
        write_json(OUT/'status.json',dict(status='training',active=name,finished=summaries))
        summaries.append(run_branch(name,lr))
        assert summaries[-1]['added_steps']==summaries[0]['added_steps']>0
    write_json(OUT/'status.json',dict(status='scoring',finished=summaries))
    subprocess.run([sys.executable,str(OUT/'score.py')],cwd=ROOT,check=True)
    write_json(OUT/'status.json',dict(status='complete',finished=summaries))
if __name__=='__main__':
    with (OUT/'run.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if (OUT/'status.json').exists() and json.loads((OUT/'status.json').read_text()).get('status')=='complete':
            sys.exit(0)
        try:
            main()
        except Exception as exc:
            write_json(OUT/'error.json',dict(error=repr(exc)))
            raise
