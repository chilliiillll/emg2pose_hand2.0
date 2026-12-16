import sys
from pathlib import Path
import fcntl
import numpy as np
import torch

out = Path(__file__).resolve().parent
root = out.parents[2]
sys.path[:0] = [str(root), str(root / 'scripts')]
from _rollout import load_model
from emg2pose_hand.data import load_splits
from emg2pose_hand.evaluation import predict_session

data = Path('/root/host-share/mzy/emg2pose_data')
records = load_splits(data, data / 'metadata.csv')['val'][:200]
arms = ['aux', 'linear', 'delta', 'BC88']
slot = int(sys.argv[1])
for arm in arms[slot:3] + arms[:slot] + ['BC88']:
    directory = out / arm
    directory.mkdir(exist_ok=True)
    ckpt = root / ('outputs/round1/bc_gru1_lr3e-4' if arm == 'BC88' else 'outputs/arms/bc_gru_' + arm) / 'checkpoints/best.ckpt'
    model, stats = load_model(ckpt, 'cuda')
    for i, rec in enumerate(records):
        dest = directory / f'{i:03}.npz'
        with dest.with_suffix('.lock').open('a') as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                continue
            if dest.exists():
                continue
            roll = predict_session(model, rec.path, stats, device='cuda')
            values = {} if roll is None else {k: roll[k] for k in ('angles','target','timestamps','run_id')}
            tmp = dest.with_suffix('.tmp.npz')
            np.savez(tmp, session=rec.filename, **values)
            tmp.replace(dest)
            if i % 10 == 0:
                print(arm, i, flush=True)
