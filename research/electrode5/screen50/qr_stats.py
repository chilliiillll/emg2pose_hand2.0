import os,sys
os.environ['OPENBLAS_NUM_THREADS']='1'
import pandas as pd,numpy as np
from pathlib import Path
from multiprocessing import Pool
P=Path(sys.argv[1] if len(sys.argv)>1 else 'Plus/pilot')/'QR'
q=pd.read_csv(P/'Q.csv')
r=pd.read_csv(P/'R.csv')
assert len(q)==182000 and len(r)==144000
print(q.groupby('model').maxh.max())
print(q.query('ms==0').groupby('model').release.apply(lambda v:(v.abs()-15).abs().max()))
w=np.random.default_rng(42).multinomial(20,[.05]*20,size=10000)/20
def stats(args):
    job,ms,gate,label,v=args
    assert len(v)==20 and np.isfinite(v.values).all()
    lo,hi=np.percentile(w@v.values,[2.5,97.5],axis=0)
    return pd.DataFrame(dict(job=job,ms=ms,gate=gate,label=label,metric=v.columns,mean=v.mean().values,low=lo,high=hi))
tasks=[]
for (ms,g),d in q.groupby(['ms','gate']):
    u=d.groupby(['model','user'])[['R','other','cost','pre','initial']].mean()
    for m in d.model.unique():
        tasks.append(('Q',ms,g,m,u.loc[m]))
        if m!='GLMD':
            tasks.append(('Q',ms,g,m+'-GLMD',u.loc[m]-u.loc['GLMD']))
for (ms,a),d in r.groupby(['ms','arm']):
    tasks.append(('R',ms,-1,a,d.groupby('user')[['R','J4','gap','abs_deg','hidden']].mean()))
with Pool(10) as pool:
    out=pd.concat(pool.map(stats,tasks))
out.to_csv(P/'paired.csv',index=False)
print(out.query("ms==1000 and (metric=='gap' or (gate==0 and metric in ['other','pre']))").round(7).to_string(index=False))
