"""Evaluate B+C on the reference vemg2pose tracking window grid. Only angular MAE."""
import csv
import fcntl
import hashlib
import json
import multiprocessing as mp
import os
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from emg2pose.data import WindowedEmgDataset
from emg2pose_hand.training import HandModule

out=Path(__file__).resolve().parent
best=out.parent/'checkpoints/best.ckpt'
root=Path('/root/host-share/mzy/emg2pose_data')
paper={'user':7.7,'stage':11.2,'user_stage':11.0}
protocol='vemg2pose_table5_window_grid_v1'
def save(path, obj):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj,indent=2,allow_nan=False))
    tmp.replace(path)

def worker_init(key):
    global model, mean, std, cache
    torch.set_num_threads(1)
    module=HandModule.load_from_checkpoint(str(best),map_location='cpu')
    model=module.model.eval()
    assert model.encoder_type=='transformer_bc' and model.decoder_type=='gru' and model.history_samples==400 and model.output_stride==20
    mean=np.asarray(module.stats['mean'],np.float32)
    std=np.asarray(module.stats['std'],np.float32)
    cache=out/key

@torch.inference_mode()
def score(record):
    index,row=record
    result_file=cache/f'{index:04d}.json'
    if result_file.exists():
        cached=json.loads(result_file.read_text())
        assert cached['filename']==row['filename']
        return cached
    path=root/(row['filename']+'.hdf5')
    ds=WindowedEmgDataset(path,window_length=11790,stride=None,padding=(0,0),jitter=False,skip_ik_failures=True,use_cache=False)
    count=0
    total=0.
    with ds.session as session:
        for i in range(0,len(ds),4):
            starts=[int(s) for s,_ in ds.windows[i:i+4]]
            raw=[session.timeseries[s:s+11790] for s in starts]
            mask=np.stack([session.no_ik_failure[s+1790:s+11790] for s in starts])
            assert mask.shape==(len(raw),10000) and mask.all()
            # B+C needs the current sample and 399 prior ones at each 100 Hz output.
            emg=np.stack([r['emg'][1790-399:1790+9980+1] for r in raw]).astype(np.float32)
            targets=np.stack([r['joint_angles'][1790:] for r in raw]).astype(np.float32)
            q=torch.from_numpy(targets[:,0].copy())
            x=torch.from_numpy(np.ascontiguousarray(((emg-mean)/std).transpose(0,2,1)))
            poses=model(x,q)['angles']
            assert poses.shape==(len(raw),500,20) and torch.equal(poses[:,0],q)
            # Use the reference BasePoseModule.align_predictions interpolation convention.
            aligned=F.interpolate(poses.transpose(1,2),size=10000,mode='linear',align_corners=False).transpose(1,2)
            errors=(aligned-torch.from_numpy(targets)).abs().rad2deg()
            total+=errors[torch.from_numpy(mask)].sum(dtype=torch.float64).item()
            count+=int(mask.sum())*20
    entry=dict(filename=row['filename'],group=row['generalization'],user=row['user'],windows=len(ds),elements=count,absolute_error_degrees=total)
    save(result_file,entry)
    return entry

def aggregate(rows):
    sums=defaultdict(lambda:[0.,0])
    for row in rows:
        if row['elements']:
            acc=sums[row['group'],row['user']]
            acc[0]+=row['absolute_error_degrees']
            acc[1]+=row['elements']
    return {g:{u:s/n for (group,u),(s,n) in sums.items() if group==g} for g in paper}

def main():
    digest=hashlib.sha256(best.read_bytes()).hexdigest()
    meta=root/'metadata.csv'
    meta_hash=hashlib.sha256(meta.read_bytes()).hexdigest()
    key=hashlib.sha256((digest+meta_hash+protocol).encode()).hexdigest()
    (out/key).mkdir(exist_ok=True)
    with meta.open() as f:
        records=[r for r in csv.DictReader(f) if r['split']=='test']
    assert len(records)==6167 and len({r['filename'] for r in records})==6167
    # Shuffle input order for a mix of recording lengths across CPU workers.
    order=np.random.default_rng(42).permutation(len(records))
    rows=[]
    with mp.get_context('fork').Pool(6,initializer=worker_init,initargs=(key,)) as pool:
        for item in pool.imap_unordered(score,((int(i),records[i]) for i in order)):
            rows.append(item)
            if len(rows)==1 or len(rows)%25==0:
                save(out/'progress.json',dict(done=len(rows),selected=len(records),windows=sum(r['windows'] for r in rows)))
    by_user=aggregate(rows)
    # Re-aggregate the long-rollout metrics over users as a secondary reference.
    old=json.loads((out.parent/'test_results.json').read_text())
    lookup={r['filename']:r for r in records}
    long_rows=[]
    for r in old['sessions']:
        if r['samples']:
            info=lookup[r['session']]
            long_rows.append(dict(group=info['generalization'],user=info['user'],elements=r['samples']*20,
                                  absolute_error_degrees=r['mae_deg']*r['samples']*20))
    long_users=aggregate(long_rows)
    table={}
    for group,users in by_user.items():
        vals=list(users.values())
        table[group]=dict(users=len(vals),windows=sum(r['windows'] for r in rows if r['group']==group),
                          BC_5s_deg=float(np.mean(vals)),BC_5s_population_sd=float(np.std(vals)),
                          paper_tracking_deg=paper[group],delta_from_paper_deg=float(np.mean(vals))-paper[group],
                          BC_long_user_macro_deg=float(np.mean(list(long_users[group].values()))),
                          BC_long_original_frame_micro_deg=old['generalization'][group]['mae_deg'])
    save(out/'comparison.json',dict(protocol=protocol,checkpoint=str(best),sha256=digest,metadata_sha256=meta_hash,
                                    sessions=len(rows),windows=sum(r['windows'] for r in rows),table=table,per_user=by_user))
    save(out/'progress.json',dict(done=len(rows),selected=len(records),finished=True))
    print(json.dumps(table,indent=2),flush=True)
if __name__=='__main__':
    with (out/'run.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        main()
