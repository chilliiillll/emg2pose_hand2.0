import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np,pandas as pd
os.chdir('P8/extra')
x=pd.read_csv('M.csv')
assert len(x)==75000 and x.valid.all()
assert (x.initial-10).abs().max()<.01
x["user"]=pd.read_csv("../test.csv").user.values[x.id]
metrics=['R','other','cost','reverse','val']
g=x.groupby(['ms','model','seed','user'])[metrics].mean()
s=g.groupby(level=[0,1,2]).mean()
s.to_csv('seeds.csv')
print(s.loc[1000].groupby(level=0).agg(['mean','std']).round(5).to_string())
print(s.loc[1000].R.unstack().round(4))
w=np.random.default_rng(42).multinomial(20,[.05]*20,size=10000)/20
out=[]
for ms in x.ms.unique():
    z=g.loc[ms].groupby(level=['model','user']).mean()
    for k in ['B1','cut','shuffle','shared']:
        d=z.loc[k]-z.loc['full']
        assert d.shape==(20,5)
        lo,hi=np.percentile(w@d.values,[2.5,97.5],axis=0)
        out.append(pd.DataFrame(dict(ms=ms,model=k,metric=metrics,delta=d.mean().values,low=lo,high=hi)))
pd.concat(out).to_csv('M_paired.csv',index=False)
print(pd.read_csv('m_resume_gpu.csv').max())
