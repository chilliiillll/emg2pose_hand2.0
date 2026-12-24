from pathlib import Path
import sys
import json
import numpy as np
import pandas as pd
import time as clock

out = Path(__file__).resolve().parent
sys.path.insert(0, str(out.parents[2]))
from emg2pose_hand.constants import JOINT_NAMES

fe = np.flatnonzero([s.endswith('_FE') for s in JOINT_NAMES])
edges = [0,.1,.25,.5,1,2,3,5,10,20,30,60]
models = ['BC88','q0','aux','linear','delta','B-match']
rows = []
parts = []
for i in range(200):
    predictions = {}
    for model in ['BC88','aux','linear','delta','B-match']:
        while not (out / model / f'{i:03}.npz').exists():
            clock.sleep(1)
        with np.load(out / model / f'{i:03}.npz') as z:
            if model == 'BC88':
                session = str(z['session'])
                valid = 'angles' in z
                if valid:
                    q, time, ids = (z[key] for key in ('target','timestamps','run_id'))
            assert session == str(z['session']) and valid == ('angles' in z)
            if valid:
                for key, ref in zip(('target','timestamps','run_id'), (q,time,ids)):
                    np.testing.assert_array_equal(ref,z[key])
                predictions[model] = z['angles']
    if not valid:
        continue
    starts = np.r_[0,np.flatnonzero(np.diff(ids))+1]
    ends = np.r_[starts[1:],len(ids)]
    seconds = time - np.repeat(time[starts],ends-starts)
    predictions['q0'] = np.repeat(q[starts],ends-starts,axis=0)
    degrees = np.rad2deg(q.astype(float))
    for model in models:
        p = np.rad2deg(predictions[model].astype(float))
        error = np.abs(p-degrees)
        for a,b in zip(edges,edges[1:]):
            mask = (seconds>=a)&(seconds<b)
            if mask.any():
                rows.append(dict(session=session,window=f'{a:g}-{b:g}',model=model,mae=error[mask].mean()))
        for start,end in zip(starts,ends):
            n = (end-start-1)//20
            if not n:
                continue
            left = start + 20*np.arange(n)
            right = left+20
            blocks = left[:,None]+np.arange(21)
            qfe = degrees[blocks][:,:,fe]
            hold = np.ptp(qfe,axis=1)<=3
            fast = qfe[:,0]-qfe[:,-1]>=20
            k,j = np.where(fast)
            target = fe[j]
            endpoint = error[right[k],target]
            non_target = (error[right[k]].sum(1)-endpoint)/19
            drift = np.abs((p[right]-p[left])[:,fe])/(time[right]-time[left])[:,None]
            residual = np.abs(((p[right]-p[left])-(degrees[right]-degrees[left]))[:,fe])/(time[right]-time[left])[:,None]
            parts.append([model,hold.sum(),fast.sum(),error[blocks[:,1:]][:,:,fe].mean(1)[hold].sum(),drift[hold].sum(),residual[hold].sum(),endpoint.sum(),non_target.sum(),error[blocks[:,1:]][k,:,target].mean(1).sum()])
long = pd.DataFrame(rows).pivot(index=['session','window'],columns='model',values='mae')[models]
for m in models[2:]:
    for ref in ['BC88','q0','B-match']:
        if m == ref: continue
        long[m+' minus '+ref] = long[m]-long[ref]
long.to_csv(out/'paired_six.csv')
table = long.groupby('window').mean()
table.insert(0,'recordings',long.groupby('window').size())
table = table.loc[[f'{a:g}-{b:g}' for a,b in zip(edges,edges[1:]) if f'{a:g}-{b:g}' in table.index]]
table.to_csv(out/'horizon_six.csv')
base = json.loads((out.parents[1]/'queue/p03_horizon_n200.json').read_text())['table']
for m,key in [('q0','static_q0'),('BC88','BC88')]:
    for window in table.index:
        assert abs(table.loc[window,m]-base[key][window]) < .01
motion = pd.DataFrame(parts,columns=['model','hold_events','fast_events','hold_mae','hold_drift_deg_s','hold_residual_deg_s','fast_endpoint_mae','other19_endpoint_mae','fast_segment_mae']).groupby('model').sum()
for col in motion.columns[2:]:
    motion[col] /= motion['hold_events' if col.startswith('hold') else 'fast_events']
motion = motion.loc[models]
motion.to_csv(out/'motion_six.csv')
print(table.round(3).to_string(), motion.round(3).to_string(),sep='\n')
