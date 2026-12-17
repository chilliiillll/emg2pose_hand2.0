"""Paired independent predictions on official test sessions without initial pose."""
import csv
import json
import sys
import time
from pathlib import Path
import numpy as np
import torch
from evaluate_fusion import checkpoint, digest, masks, references, Stats
from scripts.p0_common import prefetch
from scripts._rollout import load_model
from emg2pose_hand.constants import JOINT_NAMES


@torch.inference_mode()
def run(source, tcn, data, dest, device, limit=0, ridge_file=None):
    model, stats = load_model(source, device)
    decoder = checkpoint(tcn, 'independent_tcn', model.encoder.state_dict())[0].to(device)
    for file in (tcn,):
        other = torch.load(file, map_location='cpu', weights_only=False)['normalization']
        for k in ('mean', 'std'):
            np.testing.assert_allclose(stats[k], other[k], rtol=1e-6)
    ridge = None
    if ridge_file:
        old = torch.load(ridge_file, map_location='cpu', weights_only=True)
        assert old['checkpoint_sha256'] == digest(source)
        ridge = [v.to(device, torch.float32) for v in old['ridge']]
    mean, std = (torch.as_tensor(stats[k], device=device, dtype=torch.float32)[:, None] for k in ('mean','std'))
    meta = data/'metadata.csv'
    with meta.open(encoding='utf-8-sig') as f:
        entries = [r for r in csv.DictReader(f) if r['split'].strip()=='test']
    if limit:
        entries = entries[:limit]
    assert len(entries) == len(set(r['filename'] for r in entries))
    report = dict(sessions=len(entries), subset=bool(limit), tcn=digest(tcn), source=digest(source),
                  metadata=digest(meta), device=device, params=sum(p.numel() for m in (model.encoder,decoder) for p in m.parameters()))
    if ridge:
        report['ridge'] = digest(ridge_file)
    x = torch.zeros(61,16,400,device=device)
    def sync():
        if device.startswith('cuda'):
            torch.cuda.synchronize()
    if device.startswith('cuda'):
        torch.cuda.reset_peak_memory_stats()
        report['gpu'] = torch.cuda.get_device_name()
    latency = []
    for _ in range(110):
        sync()
        start = time.perf_counter()
        decoder(model.encoder(x)[None])
        sync()
        latency.append(1000*(time.perf_counter()-start))
    report['uncached_ms_p50_p95'] = np.percentile(latency[10:], [50,95]).tolist()
    if device.startswith('cuda'):
        report['peak_allocated_bytes'] = torch.cuda.max_memory_allocated()
    measures = Stats()
    skipped = 0
    for i,(row,runs) in enumerate(prefetch(entries,data,4),1):
        valid = False
        for raw,q in runs:
            start = decoder.context_steps+1
            if len(q)<=start:
                continue
            valid = True
            x = (torch.from_numpy(raw).to(device)-mean)/std
            windows = x.unfold(-1,400,20).transpose(0,1)
            u = torch.cat([model.encoder(v.contiguous()) for v in windows.split(2048)])[None]
            refs = references(u,decoder,ridge) if ridge else {'tcn':(start,decoder(u[:,:-1]))}
            y = np.rad2deg(q[start:].astype(float))
            groups = masks(q)
            for name,(first,v) in refs.items():
                p = np.rad2deg(v[0,start-first:].cpu().numpy().astype(float))
                error = abs(p-y)
                mae = error.mean(1)
                measures.add(name+'/mse',error**2)
                for j,joint in enumerate(JOINT_NAMES):
                    measures.add(name+'/joint/'+joint,error[:,j])
                for key in ('user','generalization'):
                    measures.add(name+'/'+key+'/'+row[key],mae)
                for key,m in groups.items():
                    measures.add(name+'/mae/'+key,mae[m[start-1:]])
                offset = (-start) % 20
                measures.events(name,y[offset:],p[offset:])
        skipped += int(not valid)
        if i%50==0 or i==len(entries):
            print('test',i,len(entries),flush=True)
    report['empty_sessions'] = skipped
    report['metrics'] = measures.result()
    if skipped == len(entries):
        raise ValueError("No scorable sessions")
    for name in refs:
        report[name+'_rmse_deg'] = report['metrics'][name+'/mse']['mean']**.5
    dest.write_text(json.dumps(report,indent=2,allow_nan=False))


if __name__=='__main__':
    source,tcn,data,dest,device,limit,*ridge = sys.argv[1:]
    run(Path(source),Path(tcn),Path(data),Path(dest),device,int(limit),Path(ridge[0]) if ridge else None)
