import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np,pandas as pd
d=pd.read_csv('P10/scores.csv')
info=pd.read_csv('P7/test.csv')
assert len(d)==80000 and info.id.tolist()==list(range(200))
d=d.merge(info[['id','user','state']],on='id',validate='many_to_one')
assert not d.duplicated(['arm','id','finger','ms']).any()
a=d.pivot(index=['user','id','finger'],columns=['arm','ms'],values='R')
assert a.shape==(1000,80)
b=d.groupby(['arm','ms']).cost.apply(lambda x:(x>=1-1e-6).sum())
w=np.random.default_rng(42).multinomial(20,[.05]*20,size=10000)/20
r=[]
for arm in d.arm.unique():
    x,y=a[arm,500],a[arm,1000]
    z=y/x
    mean=z.groupby(level=0).mean()
    lo,hi=np.percentile(w@mean,[2.5,97.5])
    r.append(dict(arm=arm,R500=x.mean(),R1000=y.mean(),ratio=y.mean()/x.mean(),sample=z.mean(),
                  median=z.median(),lo=lo,hi=hi,**{f'exhaust_{ms}':b[arm,ms] for ms in [100,200,500]}))
pd.DataFrame(r).to_csv('Plus/pilot/audit.csv',index=False)
print(pd.DataFrame(r).query("arm in ['gate1','strong','FG']").round(6))
delta=a['strong',1000]/a['strong',500]-a['FG',1000]/a['FG',500]
print(delta.mean(),np.percentile(w@delta.groupby(level=0).mean(),[2.5,97.5]))
