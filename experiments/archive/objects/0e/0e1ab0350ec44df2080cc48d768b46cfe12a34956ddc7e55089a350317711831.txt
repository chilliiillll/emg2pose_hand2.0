"""Recording-paired CIs for joint minus reference. Run from any directory."""
import json
from pathlib import Path
import numpy as np

root = Path(__file__).resolve().parent
joint = 'b_mav_electrode'
refs = ['b_match', 'b_electrode']
def read(arm, name):
    return json.loads((root / arm / (name+'.json')).read_text())

def estimate(diff, draws):
    return dict(delta=float(diff), ci95=np.quantile(draws,[.025,.975]).tolist())

def paired(left, right):
    ids = sorted(left.keys() & right.keys())
    values = np.array([left[k] for k in ids])-np.array([right[k] for k in ids])
    draws = np.random.default_rng(42).choice(values,(10000,len(ids))).mean(1)
    return dict(recordings=len(ids), **estimate(values.mean(),draws))

def probe(arm, motion):
    return {r['file']:r['history_gain'] for r in read(arm,'p01')['rows'] if r['motion']==motion}

def tracking(arm, key, count, weights):
    rows=read(arm,'p03_by_recording')
    assert len(rows)==200
    a,b=np.array([(r.get(key,0),r.get(count,0)) for r in rows],float).T
    return np.r_[a.sum()/b.sum(),(weights@a)/(weights@b)]

weights=np.random.default_rng(42).multinomial(200,[1/200]*200,size=10000)
counts={k:'n_'+k for k in ('0.5-1s','3-5s','5-10s','10-20s')}
counts.update(hold_mae='hold',hold_drift_deg_s='hold',fast_endpoint_mae='fast',
              other19_mae='fast',shortfall_deg='fast',miss_rate='fast',delay_ms='detected')
results={}
for ref in refs:
    result=results[ref]={}
    for row in read(joint,'p01')['summaries']:
        motion=row['motion']
        a,b=probe(joint,motion),probe(ref,motion)
        assert a.keys()==b.keys()
        result['history_gain_'+motion]=paired(a,b)
    if (root/joint/'p03.json').exists():
        for key,count in counts.items():
            diff=tracking(joint,key,count,weights)-tracking(ref,key,count,weights)
            result[key]=estimate(diff[0],diff[1:])
    if (root/ref/'swap_by_recording.json').exists():
        a,b=[read(k,'swap_by_recording') for k in (joint,ref)]
        for metric in ('extension_deg','extension_hit','other_mae_deg'):
            result['swap_'+metric]=paired({k:v[metric] for k,v in a.items()},
                                          {k:v[metric] for k,v in b.items()})
(root/'joint_ci95.json').write_text(json.dumps(results,indent=2,allow_nan=False)+'\n')
