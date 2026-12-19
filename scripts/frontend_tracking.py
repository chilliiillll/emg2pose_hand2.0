"""P0.3 matched200, same run boundaries and weighting as score_six.py."""
from collections import Counter
import json
import numpy as np
from emg2pose_hand.constants import JOINT_NAMES
from emg2pose_hand.data import load_splits
from emg2pose_hand.evaluation import predict_session
from scripts._rollout import load_model

FE = np.flatnonzero([s.endswith('_FE') for s in JOINT_NAMES])


def score(roll):
    q,p = [np.rad2deg(roll[k].astype(float)) for k in ('target','angles')]
    time = roll['timestamps']
    starts = np.r_[0,np.flatnonzero(np.diff(roll['run_id']))+1]
    ends = np.r_[starts[1:],len(q)]
    age = time - np.repeat(time[starts],ends-starts)
    err = abs(q-p)
    totals = Counter()
    for a,b in [(0.5,1),(3,5),(5,10),(10,20)]:
        mask = (age>=a)&(age<b)
        if mask.any():
            totals[f'{a}-{b}s'] = float(err[mask].mean())
            totals[f'n_{a}-{b}s'] = 1
    for start,end in zip(starts,ends):
        left = np.arange(start,end-20,20)
        if not len(left):
            continue
        right = left+20
        blocks = left[:,None]+np.arange(21)
        flex = q[blocks][:,:,FE]
        hold = np.ptp(flex,axis=1)<=3
        totals['hold'] += int(hold.sum())
        totals['hold_mae'] += float(err[blocks[:,1:]][:,:,FE].mean(1)[hold].sum())
        drift = abs(p[right]-p[left])[:,FE]/(time[right]-time[left])[:,None]
        totals['hold_drift_deg_s'] += float(drift[hold].sum())
        k,j = np.where(flex[:,0]-flex[:,-1]>=20)
        target = FE[j]
        ep = err[right[k],target]
        totals['fast'] += len(k)
        totals['fast_endpoint_mae'] += float(ep.sum())
        totals['other19_mae'] += float(((err[right[k]].sum(1)-ep)/19).sum())
        ix = blocks[k]
        true,est = [x[left[k],target,None]-x[ix,target[:,None]] for x in (q,p)]
        totals['shortfall_deg'] += float(np.maximum(0,true[:,-1]-est[:,-1]).sum())
        seen = (est>2).any(1)
        totals['miss_rate'] += int((~seen).sum())
        totals['detected'] += int(seen.sum())
        offsets = [time[ix[np.arange(len(k)),(x>2).argmax(1)]] for x in (true,est)]
        totals['delay_ms'] += float(1000*(offsets[1]-offsets[0])[seen].sum())
    return totals


def tracking(args):
    records = load_splits(args.data_root,args.data_root/'metadata.csv')['val'][:200]
    assert len(records)==200
    directory = args.output/'matched200'
    directory.mkdir(exist_ok=True)
    model,stats = load_model(args.checkpoint,args.device)
    sums = Counter()
    for i,rec in enumerate(records):
        path = directory/f'{i:03}.json'
        if not path.exists():
            roll = predict_session(model,rec.path,stats,device=args.device)
            row = dict(session=rec.filename, totals=score(roll) if roll is not None else {})
            tmp = path.with_suffix('.tmp')
            tmp.write_text(json.dumps(row,allow_nan=False))
            tmp.replace(path)
        row = json.loads(path.read_text())
        assert row['session']==rec.filename
        sums.update(row['totals'])
        if (i+1)%10==0:
            print('P0.3',i+1,'/200',flush=True)
    denom = {key:'n_'+key for key in ('0.5-1s','3-5s','5-10s','10-20s')}
    denom.update(hold_mae='hold',hold_drift_deg_s='hold',fast_endpoint_mae='fast',
                 other19_mae='fast',shortfall_deg='fast',miss_rate='fast',delay_ms='detected')
    return dict(summaries={k:sums[k]/sums[n] if sums[n] else None for k,n in denom.items()},
                counts={n:sums[n] for n in set(denom.values())})
