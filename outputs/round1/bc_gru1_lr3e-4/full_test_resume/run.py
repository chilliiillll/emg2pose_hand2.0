from pathlib import Path
import fcntl
import hashlib
import json
import os
import subprocess
import sys

import numpy as np
import torch
from emg2pose_hand.constants import JOINT_NAMES
from emg2pose_hand.data import load_splits
from emg2pose_hand.evaluation import AngleMetrics, predict_session
from emg2pose_hand.training import HandModule

here = Path(__file__).resolve().parent
out = here.parent
checkpoint = out / 'checkpoints/best.ckpt'
data_root = Path('/root/host-share/mzy/emg2pose_data')
metadata = data_root / 'metadata.csv'
records = load_splits(data_root, metadata)['test']
assert len(records) == 6167
key = hashlib.sha256(checkpoint.read_bytes() + metadata.read_bytes() + b'test_chunk256_v1').hexdigest()
cache = here / key
cache.mkdir(exist_ok=True)
fields = ('absolute_error', 'squared_error', 'target_sum', 'target_squared_sum')

def atomic(path, data):
    temp = path.with_suffix('.tmp')
    with temp.open('w') as stream:
        json.dump(data, stream, allow_nan=False)
        stream.flush()
        os.fsync(stream.fileno())
    temp.replace(path)

def worker(rank):
    torch.set_num_threads(1)
    ck = torch.load(checkpoint, map_location='cpu', weights_only=False)
    model = HandModule.load_from_checkpoint(str(checkpoint), map_location='cpu').model.to('cuda').eval()
    for i in range(rank, len(records), 3):
        record = records[i]
        path = cache / f'{i:05}.json'
        if path.exists():
            continue
        pred = predict_session(model, record.path, ck['normalization'], device='cuda', chunk_steps=256)
        acc = AngleMetrics()
        if pred is not None:
            mask = ~pred['initialized']
            acc.update(pred['angles'][mask], pred['target'][mask])
        atomic(path, dict(session=record.filename, count=acc.count, **{k:getattr(acc,k).tolist() for k in fields}))
        print(i+1, record.filename, acc.count, flush=True)

def finish():
    overall, groups, sessions = AngleMetrics(), {}, []
    for i, record in enumerate(records):
        row = json.loads((cache / f'{i:05}.json').read_text())
        assert row['session'] == record.filename
        if row['count'] == 0:
            sessions.append(dict(session=record.filename, samples=0, reason='No valid run with at least two output samples'))
            continue
        group = record.generalization or 'unspecified'
        acc = AngleMetrics()
        for obj in [acc, overall, groups.setdefault(group, AngleMetrics())]:
            obj.count += row['count']
            for k in fields:
                getattr(obj,k)[:] += np.asarray(row[k])
        sessions.append(dict(session=record.filename, generalization=group, **acc.result(JOINT_NAMES)))
    assert overall.count > 0
    ck = torch.load(checkpoint,map_location='cpu',weights_only=False)
    model = HandModule.load_from_checkpoint(str(checkpoint),map_location='cpu').model
    atomic(out/'test_results.json', dict(checkpoint=str(checkpoint), metadata=str(metadata), split='test', subset=False,
        selected_sessions=len(records), encoder_type=model.encoder_type, num_drives=model.num_drives,
        decoder_type=model.decoder_type, gru_groups=model.gru_groups, emg_sample_rate_hz=2000,
        output_sample_rate_hz=2000/model.output_stride, config=ck['hyper_parameters']['config'],
        protocol='Initial GT pose per valid run, zero initial velocity and GRU state, state carried across chunks, initialized frames excluded',
        overall=overall.result(JOINT_NAMES), generalization={k:v.result(JOINT_NAMES) for k,v in groups.items()}, sessions=sessions))

if __name__ == '__main__':
    if len(sys.argv)>1:
        worker(int(sys.argv[1]))
    else:
        with (here/'run.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            workers=[]
            for rank in range(3):
                with (here/f'gpu{rank}.log').open('a') as log:
                    workers.append(subprocess.Popen([sys.executable,'-u',__file__,str(rank)],
                        env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(rank)),stdout=log,stderr=subprocess.STDOUT))
            status=[p.wait() for p in workers]
            if any(status):
                raise SystemExit(f'Worker exit codes {status}')
            finish()
            print('Finished',len(records),flush=True)
