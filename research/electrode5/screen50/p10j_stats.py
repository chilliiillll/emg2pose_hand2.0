import os,sys
os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np,pandas as pd
from multiprocessing import Pool
os.chdir(sys.argv[1] if len(sys.argv)>1 else 'Plus/pilot/Jrev')
d=pd.read_csv('samples.csv')
keys=['user','id','finger','amp']
assert len(d)==56000 and not d.duplicated(keys+['arm']).any()
assert d.groupby('arm').user.nunique().eq(20).all()
p=d.pivot(index=keys,columns='arm',values='release')
print('match',(p[['J1','J2m','J3']].sub(p.J4,axis=0)).abs().max())
assert p[['J1','J2m','J3']].sub(p.J4,axis=0).abs().max().max()<.001
d['exhausted']=d.exhaust_ms>=0
d['early']=d.exhausted&(d.exhaust_ms<500)
d['abs0']=d.release*np.sign(d.amp)
print(d.groupby('arm')[['cost','exhausted','early','last_ms','abs0']].mean().round(5))
d.groupby(['arm','amp'])[['cost','exhausted','early','last_ms','abs0']].mean().to_csv('budget.csv')
w=np.random.default_rng(42).multinomial(20,[.05]*20,size=10000)/20
def stats(t):
    ms,last=t
    x=d.copy()
    x['start']=x.last_angle if last else x.release
    x['end']=x[('last_y' if last else 'y')+str(ms)]
    x['R']=x.end/x.start.where(x.start.abs()>.0001)
    x['start']*=np.sign(x.amp)
    x['end']*=np.sign(x.amp)
    x['other']=x['other'+str(ms)] if not last else 0
    out=[]
    for key in [None,'amp','state','finger']:
        for label,g in ([(0,x)] if key is None else x.groupby(key)):
            u=g.groupby(['arm','user'])[['start','end','R','other']].mean()
            for a in u.index.unique(0):
                y=u.loc[a]
                assert len(y)==20
                for b in (['J1','J2','J2m','J3','J5',''] if a=='J4' else ['']):
                    v=y-u.loc[b] if b else y
                    z=v.to_numpy()
                    lo,hi=np.percentile(w@z,[2.5,97.5],axis=0)
                    r=g.loc[g.arm==a,'R']
                    out.append(dict(clock='last' if last else '500',ms=ms,group=key or 'all',value=label,
                        arm=a,minus=b,ratio=y.end.mean()/y.start.mean() if not b else np.nan,
                        median=r.median() if not b else np.nan,n=r.count(),start=z[:,0].mean(),
                        end=z[:,1].mean(),R=z[:,2].mean(),low=lo[2],high=hi[2],
                        other=z[:,3].mean() if not last else np.nan))
    return pd.DataFrame(out)
with Pool(10) as pool:
    s=pd.concat(pool.map(stats,[(i,b) for i in (100,200,500,1000,2000) for b in (False,True)]))
s.to_csv('paired.csv',index=False)
a=s.query("clock=='500' and group=='all'")
print(a.query("minus==''").pivot(index='arm',columns='ms',values='R').round(4))
print(a.query("ms==1000").round(5).to_string(index=False))
