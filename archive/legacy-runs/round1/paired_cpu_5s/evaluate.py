"""CPU-only paired 5 s tracking on the original B evaluation grid."""
import csv
import fcntl
import hashlib
import json
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

os.environ['CUDA_VISIBLE_DEVICES'] = ''
import numpy as np
import torch
from torch.nn.functional import interpolate

OUT = Path(__file__).resolve().parent
RUNS = OUT.parent
PROJECT = RUNS.parent.parent
B_RUN = RUNS / 'b_gru1'
BC_RUN = RUNS / 'bc_gru1_lr3e-4'
sys.path[:0] = [str(PROJECT), str(B_RUN/'test_5s_table5')]
from emg2pose.data import WindowedEmgDataset
from emg2pose_hand.constants import JOINT_NAMES
from emg2pose_hand.training import HandModule

DATA = Path(json.loads((B_RUN/'config.json').read_text())['data']['root'])
NAMES = ('q0', 'B', 'BC')
MOTION = ('hold', 'slow_extension', 'fast_extension')
FLEX = [i for i, name in enumerate(JOINT_NAMES) if name.endswith('_FE')]
REFERENCE = json.loads((B_RUN/'test_5s_table5/comparison.json').read_text())
CHECKPOINTS = [p/'checkpoints/best.ckpt' for p in (B_RUN, BC_RUN)]
MODELS = []
STATS = []
CACHE = None
BASE_CACHE = None


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, value):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False))
    tmp.replace(path)


def write_csv(path, rows):
    with path.open('w', newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def load_models():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    for path, architecture in zip(CHECKPOINTS, ('transformer_b','transformer_bc')):
        module = HandModule.load_from_checkpoint(str(path), map_location='cpu')
        model = module.model.eval()
        assert model.encoder_type == architecture and model.decoder_type == 'gru'
        assert model.output_stride == 20 and model.history_samples == 400
        MODELS.append(model)
        STATS.append(tuple(np.asarray(module.stats[k],dtype=np.float32) for k in ('mean','std')))
    for a, b in zip(*STATS):
        np.testing.assert_array_equal(a,b)


def score(record):
    i,row = record
    path = CACHE/f'{i:04d}.json'
    if path.exists():
        result = json.loads(path.read_text())
        assert result['file'] == row['filename']
        return result
    ds = WindowedEmgDataset(DATA/(row['filename']+'.hdf5'),window_length=11790,stride=None,
                             padding=(0,0),jitter=False,skip_ik_failures=True,use_cache=False)
    horizon = np.zeros((3,50), dtype=np.float64)
    motion = np.zeros((3,3), dtype=np.float64)
    counts = np.zeros(3, dtype=np.int64)
    with torch.inference_mode(), ds.session as session:
        for offset in range(0,len(ds),4):
            starts = [int(s) for s,_ in ds.windows[offset:offset+4]]
            data = [session.timeseries[s:s+11790] for s in starts]
            assert all(session.no_ik_failure[s+1790:s+11790].all() for s in starts)
            truth = torch.from_numpy(np.stack([r['joint_angles'][1790:] for r in data]).astype(np.float32))
            raw = np.stack([r['emg'][1391:11771] for r in data]).astype(np.float32)
            x = torch.from_numpy(np.ascontiguousarray(((raw-STATS[0][0])/STATS[0][1]).transpose(0,2,1)))
            pose = truth[:,0].contiguous()
            flex = truth.reshape(-1,25,400,20)[:,:,:,FLEX]
            span = (flex.amax(dim=2)-flex.amin(dim=2)).rad2deg()
            ext = (flex[:,:,0]-flex[:,:,-1]).rad2deg()
            masks = [span <= 3, (ext > 3) & (ext < 20), ext >= 20]
            counts += [int(m.sum()) * 400 for m in masks]
            for k in range(3):
                if k == 0:
                    prediction = pose[:,None]
                else:
                    p = MODELS[k-1](x,pose)['angles']
                    assert p.shape == (len(starts),500,20) and torch.equal(p[:,0],pose)
                    prediction = interpolate(p.transpose(1,2),size=10000,mode='linear',align_corners=False).transpose(1,2)
                error = (prediction-truth).abs().rad2deg()
                horizon[k] += error.reshape(-1,50,200,20).sum(dim=(0,2,3),dtype=torch.float64).numpy()
                joint_sums = error.reshape(-1,25,400,20).sum(dim=2,dtype=torch.float64)[:,:,FLEX]
                for j,mask in enumerate(masks):
                    motion[k,j] += float(joint_sums[mask].sum())
    previous = json.loads((BASE_CACHE/f'{i:04d}.json').read_text())
    assert (previous['filename'],previous['windows']) == (row['filename'],len(ds))
    assert previous['elements'] == len(ds)*200000
    if len(ds):
        discrepancy = abs(horizon[1].sum()-previous['absolute_error_degrees'])/previous['elements']
        assert discrepancy < .0001, (i,discrepancy)
    result = dict(file=row['filename'],group=row['generalization'],user=row['user'],windows=len(ds),
                  horizon=horizon.tolist(),motion=motion.tolist(),counts=counts.tolist())
    save(path,result)
    return result


def aggregate(rows, manifest):
    overall, horizons, motions, user_rows = [], [], [], []
    for group in ('user','stage','user_stage','all'):
        subset = [r for r in rows if r['group']==group or group=='all']
        users = {}
        for r in subset:
            if not r['windows']:
                continue
            u = users.setdefault(r['user'], [0,np.zeros((3,50)),np.zeros((3,3)),np.zeros(3)])
            u[0] += r['windows']
            u[1] += r['horizon']
            u[2] += r['motion']
            u[3] += r['counts']
        windows = sum(u[0] for u in users.values())
        h = np.array([u[1]/(u[0]*4000) for u in users.values()])
        user_mae = h.mean(axis=2)
        for user, values in zip(users, user_mae):
            user_rows.append(dict(group=group,user=user,**dict(zip(NAMES,values))))
        macro = user_mae.mean(axis=0)
        if group != 'all':
            assert windows==REFERENCE['table'][group]['windows']
            assert abs(macro[1]-REFERENCE['table'][group]['B_5s_deg'])<.0001
        overall.append(dict(group=group,users=len(users),sessions=len(subset),windows=windows,
                            **dict(zip(NAMES,macro)),BC_minus_B=macro[2]-macro[1]))
        for i,v in enumerate(h.mean(axis=0).T):
            horizons.append(dict(group=group,start_s=round(i*.1,1),end_s=round((i+1)*.1,1),**dict(zip(NAMES,v))))
        for j,name in enumerate(MOTION):
            matched = [u for u in users.values() if u[3][j]>0]
            if not matched:
                continue
            m = np.mean([u[2][:,j]/u[3][j] for u in matched],axis=0)
            motions.append(dict(group=group,motion=name,users=len(matched),
                                joint_blocks=int(sum(u[3][j] for u in matched)//400),
                                **dict(zip(NAMES,m)),BC_minus_B=m[2]-m[1]))
    write_csv(OUT/'overall.csv',overall)
    write_csv(OUT/'horizon.csv',horizons)
    write_csv(OUT/'motion.csv',motions)
    write_csv(OUT/'per_user.csv',user_rows)
    save(OUT/'summary.json',dict(**manifest,overall=overall,motion=motions,
        motion_definition='Nonoverlapping 200 ms ground-truth blocks within each tracking window, flexion/extension joints only. Hold: range <=3 degrees. Slow extension: net extension >3 and <20 degrees. Fast extension: net extension >=20 degrees. Remaining blocks excluded from motion strata only. Per-stratum mean over users with observations.',
        horizon_definition='Mean absolute error in consecutive 100 ms intervals after true initial pose, native 2 kHz error grid. Average within each user before averaging users. All group pools a user across all their test strata before averaging.'))
    print(json.dumps(overall),flush=True)


def main():
    global CACHE, BASE_CACHE
    hashes = [digest(p) for p in CHECKPOINTS]
    meta = DATA/'metadata.csv'
    metahash = digest(meta)
    assert hashes[0]==REFERENCE['sha256'] and metahash==REFERENCE['metadata_sha256']
    basekey = hashlib.sha256((hashes[0]+metahash+REFERENCE['protocol']).encode()).hexdigest()
    BASE_CACHE = B_RUN/'test_5s_table5'/basekey
    assert BASE_CACHE.is_dir()
    key = hashlib.sha256((''.join(hashes)+metahash+digest(Path(__file__))).encode()).hexdigest()
    CACHE = OUT/('sessions_'+key[:16])
    CACHE.mkdir(exist_ok=True)
    manifest = dict(cpu_only=True, cpu_workers=int(os.environ.get('PAIRED_WORKERS','20')),
        protocol=REFERENCE['protocol'],checkpoints=dict(zip(NAMES[1:],map(str,CHECKPOINTS))),
        model_sha256=dict(zip(NAMES[1:],hashes)),metadata_sha256=metahash, cache=CACHE.name,
        epoch_1_based=[int(torch.load(p,map_location='cpu',weights_only=False)['epoch'])+1 for p in CHECKPOINTS])
    with meta.open() as f:
        records = [r for r in csv.DictReader(f) if r['split']=='test']
    assert len(records)==len({r['filename'] for r in records})==6167
    order = np.random.default_rng(42).permutation(len(records))
    load_models()
    rows = []
    started = time.monotonic()
    save(OUT/'manifest.json',manifest)
    save(OUT/'progress.json',dict(done=0,total=len(records)))
    with mp.get_context('fork').Pool(manifest['cpu_workers']) as pool:
        for row in pool.imap_unordered(score,((int(i),records[i]) for i in order)):
            rows.append(row)
            if len(rows)==1 or len(rows)%50==0:
                save(OUT/'progress.json',dict(done=len(rows),total=len(records),windows=sum(r['windows'] for r in rows),elapsed_s=round(time.monotonic()-started)))
    assert sum(r['windows'] for r in rows)==39806
    aggregate(rows,manifest)
    save(OUT/'progress.json',dict(done=len(rows),total=len(rows),windows=39806,elapsed_s=round(time.monotonic()-started),finished=True))


if __name__=='__main__':
    with (OUT/'run.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        main()
