import os
os.environ['OPENBLAS_NUM_THREADS']='1'
from pathlib import Path
from multiprocessing import Pool
import numpy as np
import pandas as pd
P=Path('P11/transition')
d=pd.read_csv(P/'quality.csv')
old=pd.read_csv(P.parent/'quality.csv')
assert len(d)==20800
pd.testing.assert_frame_equal(d[d.arm!='I3b_smooth'].reset_index(drop=True),old,atol=1e-5,rtol=1e-5)
with np.load(P/'angles.npz') as archive:
    tr=dict(archive)
nat=tr['natural'].astype(float)
def measure(args):
    arm,n=args
    y=tr[f'{arm}_{n}'].astype(float)
    labels=d[(d.arm==arm)&(d.pulse==n)][['id','user','state','amp']].reset_index(drop=True)
    assert len(labels)==1600
    windows=([('full',0,140),('on',0,10),('withdraw',10,40),('edge',35,45),('after',40,60)] if n==0 else [('release',n,n+30),('early',n,n+10),('edge',n+25,n+35)])
    out=[]
    for window,l,r in windows:
        for joints in (['index','both'] if n==0 else ['index']):
            sl=np.s_[:,l:r+1,:1 if joints=='index' else 2]
            a,b=y[sl],nat[sl]
            m=labels.assign(arm=arm,pulse=n,window=window,joints=joints)
            values={}
            for key,v in [('total',a),('natural',b),('edit',a-b)]:
                m[key+'_jump']=abs(np.diff(v,axis=1)).max((1,2))
                values[key]=np.diff(v,n=3,axis=1)*1e6
                m[key+'_ms']=np.mean(values[key]**2,axis=(1,2))
                m[key+'_jerk']=np.sqrt(m[key+'_ms'])
            m['cross']=2*(values['natural']*values['edit']).mean((1,2))
            np.testing.assert_allclose(m.total_ms,m.natural_ms+m.edit_ms+m.cross,rtol=1e-10,atol=.1)
            out.append(m)
    return pd.concat(out)
jobs=[(a,n) for a,n in d.groupby(['arm','pulse']).groups if a!='natural']
with Pool(10) as pool:
    z=pd.concat(pool.map(measure,jobs))
z.to_csv(P/'windows.csv.gz',index=False)
w=np.random.default_rng(42).multinomial(20,[.05]*20,size=10000)/20
cols=['total_jump','total_jerk','natural_jump','natural_jerk','edit_jump','edit_jerk','total_ms','natural_ms','edit_ms','cross']
out=[]
for group,g in [('all',z),('dynamic',z[z.state=='dynamic'])]:
    for (n,window,joints),part in g.groupby(['pulse','window','joints']):
        u=part.groupby(['arm','user'])[cols].mean()
        for arm in part.arm.unique():
            for ref in (['','I3b_smooth'] if arm!='I3b_smooth' else ['']):
                v=u.loc[arm]
                if ref:v=v-u.loc[ref]
                assert len(v)==20 and np.isfinite(v.values).all()
                low,high=np.percentile(w@v.values,[2.5,97.5],axis=0)
                out.append(pd.DataFrame(dict(group=group,pulse=n,window=window,joints=joints,arm=arm,minus=ref,metric=cols,mean=v.mean().values,low=low,high=high)))
ci=pd.concat(out)
ci.to_csv(P/'ci.csv',index=False)
s=z.groupby(['pulse','window','joints','arm'])[cols].mean()
s.to_csv(P/'summary.csv')
print(s.loc[0,'full','both'][['natural_ms','edit_ms','cross']].div(s.loc[0,'full','both'].total_ms,axis=0))
print(s.xs('index',level='joints').loc[0][cols[:6]].round(3).to_string())
print(s.xs(('release','index'),level=['window','joints'])[cols[:6]].round(3).to_string())
