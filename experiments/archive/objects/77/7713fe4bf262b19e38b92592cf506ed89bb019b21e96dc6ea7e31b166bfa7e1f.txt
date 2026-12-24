"""Run from the archive directory with NumPy. No model or training data required."""
import csv
import numpy as np
from pathlib import Path
weights=np.random.default_rng(42).multinomial(48,np.full(48,1/48),size=10000)
rows=[]
def add(metric,values):
    def estimate(pair):
        a,b=pair
        return a.sum()/b.sum(),(weights@a)/(weights@b)
    x,a=estimate(values[0])
    y,b=estimate(values[1])
    lo,hi=np.quantile(b-a,[.025,.975])
    rows.append(dict(experiment=exp,model=k,ms=t,source=src,method=method,metric=metric,
        unit='pp' if metric.endswith('_pct') else 'deg',clusters=48,n=883 if exp=='U7' else 480,
        original=x,adaptive=y,delta=y-x,low95=lo,high95=hi,excludes_zero=int(lo>0 or hi<0)))
def aggregate(z):
    rec=z['rec'].ravel()
    def total(a):
        return np.bincount(rec,weights=a.reshape(len(rec),-1).sum(1),minlength=48)
    def mean(a):
        return total(a),total(np.ones_like(a,dtype=float))
    if exp=='U7':
        p=z['pred'][np.arange(len(rec)),:,h+1,z['joint']]
        r=p[:,:1]-p
        return {'strict_up_pct':mean(100.*(np.diff(r,axis=1)>0).all(1)),
                'hit_pct':mean(100.*(r[:,-1]>0))}
    name={'local':'scan','transfer':'transfer','original_transfer':'fixed'}[src]
    if name not in z:name='transfer'
    a=z[name][:,im,:,:,h,:].astype(float)
    assert a.shape==(48,2,5,20)
    y=np.stack([a[:,:,f,j] for f,j in enumerate([2,5,9,13,17])],-1)*np.array([-1,1])[None,:,None]
    other=np.stack([np.delete(a[:,:,f],np.s_[4*f:4*f+4],axis=-1) for f in range(5)],2)
    energy=total(a*a)
    return {'hit_pct':mean(100.*(y>0)),'dominant_pct':mean(100.*(y>abs(other).max(-1))),
            'finger_energy_pct':(100*(energy-total(other*other)),energy),
            'other_finger_joint_deg':mean(abs(other))}
for exp in ['U7','U12']:
 for k in ['gru','gpm']:
    data=[dict(np.load(Path('predictions')/f'{k}_{stage}_{exp}.npz')) for stage in ['original','adaptive']]
    for key in (['rec','joint','anchors','source'] if exp=='U7' else ['rec','ids']):
        assert np.array_equal(data[0][key],data[1][key])
    assert np.array_equal(np.unique(data[0]['rec']),np.arange(48))
    if exp=='U12':assert len(data[0]['rec'])==48
    for h,t in enumerate([100,200,500]):
        for src in (['all'] if exp=='U7' else ['transfer','local','original_transfer']):
            for im,method in enumerate(['mix'] if exp=='U7' else ['gradient','ridge']):
                a,b=map(aggregate,data)
                for metric in a:add(metric,[a[metric],b[metric]])
with open('comparison.csv') as fp:
    lookup={(r['experiment'],r['model'],int(r['ms']),r['condition'],r['metric']):r for r in csv.DictReader(fp)}
with open('U12_fixed.csv') as fp:
    fixed={(r['model'],int(r['ms']),r['method']):r for r in csv.DictReader(fp) if r['finger']=='all'}
for r in rows:
    e,k,t,s,m,q=[r[a] for a in ['experiment','model','ms','source','method','metric']]
    condition='all' if e=='U7' else s.replace('original_','')+'/'+m+'/all'
    base=lookup[e,k,t,condition,q]
    for side in ['original','adaptive']:
        expected=fixed[k,t,m][q] if s=='original_transfer' and side=='adaptive' else base[side]
        assert abs(float(expected)-r[side])<.0001,(r,expected)
for file,subset in [('bootstrap_all.csv',rows),('bootstrap_primary.csv',[r for r in rows if r['experiment']=='U7' or (r['source']=='transfer' and r['method']=='ridge')])]:
    with open(file,'w') as fp:
        w=csv.DictWriter(fp,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(subset)
    print(file,len(subset))
for r in subset:
 if r['model']=='gru' or r['excludes_zero']:print(r['model'],r['ms'],r['metric'],*(round(r[k],4) for k in ['delta','low95','high95']))
