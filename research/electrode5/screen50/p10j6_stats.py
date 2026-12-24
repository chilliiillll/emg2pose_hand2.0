import os,sys
os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np,pandas as pd
from multiprocessing import Pool
from pathlib import Path
root=Path(sys.argv[1] if len(sys.argv)>1 else 'Plus/pilot')
P=root/'J6'
keys=['user','id','finger','amp']
def read(path):
    d=pd.read_csv(path/'samples.csv')
    d=d[d.arm.isin(['J2m','J3','J4'])].copy()
    assert len(d)==24000 and not d.duplicated(keys+['arm']).any()
    d['total']=d.cost+d.calibration+d.injection
    return d.set_index(keys).sort_index()
orig=read(root/'Jrev')
eq=read(P)
assert orig.index.equals(eq.index)
for key,tol in [('total',1e-5),('release',.001),('injection',1e-7)]:
    g=eq.groupby(level=keys)[key]
    gap=(g.max()-g.min()).max()
    print(key,gap)
    assert gap<tol
print('adjusted', (pd.read_csv(P/'audit.csv').original4>pd.read_csv(P/'audit.csv').original2).sum())
w=np.random.default_rng(42).multinomial(20,[.05]*20,size=10000)/20
def calc(args):
    phase,ms=args
    d=eq if phase=='matched' else orig
    frames={}
    for code,label in [('J3','J6-A'),('J4','J6-B'),('J2m','J2m')]:
        x=d[d.arm==code]
        assert x.release.abs().min()>1e-4
        y=x.assign(R=x[f'y{ms}']/x.release,other=x[f'other{ms}'])[['R','other','total']]
        frames[label]=y.groupby(level='user').mean()
    frames['J3']=frames['J6-A']
    frames['J4']=frames['J6-B']
    out=[]
    for a,b in [('J6-A',''),('J6-B',''),('J2m',''),('J6-A','J3'),('J6-B','J2m'),('J6-A','J6-B'),('J6-A','J2m')]:
        v=frames[a] if not b else frames[a]-frames[b]
        assert len(v)==20 and np.isfinite(v.values).all()
        lo,hi=np.percentile(w@v.values,[2.5,97.5],axis=0)
        out.append(pd.DataFrame(dict(protocol=phase,ms=ms,arm=a,minus=b,metric=v.columns,mean=v.mean().values,low=lo,high=hi)))
    return pd.concat(out)
with Pool(10) as pool:
    ci=pd.concat(pool.map(calc,[(p,m) for p in ['original','matched'] for m in [100,200,500,1000,2000]]))
ci.to_csv(P/'paired.csv',index=False)
print(ci.query("protocol=='matched' and ms==1000").round(7).to_string(index=False))
