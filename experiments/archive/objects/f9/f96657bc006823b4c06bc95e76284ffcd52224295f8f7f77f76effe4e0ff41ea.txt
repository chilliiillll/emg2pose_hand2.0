import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import pandas as pd,numpy as np
from multiprocessing import Pool
os.chdir('P10')
d=pd.read_csv('scores.csv')
assert len(d)==80000 and not d.duplicated(['arm','ms','id','finger']).any()
d['user']=pd.read_csv('../P8/test.csv').user.values[d.id]
g=d.groupby(['arm','ms','user'])[['R','other','cost','error','hit','mae']].mean()
assert len(g)==1600
s=g.groupby(level=[0,1]).mean()
s.to_csv('summary.csv')
print(s.xs(1000,level=1).round(5))
w=np.random.default_rng(42).multinomial(20,[.05]*20,size=10000)/20
def calc(pair):
    a,b=pair
    x=(g.loc[a]-g.loc[b]).dropna(axis=1)
    result=[]
    for ms,z in x.groupby(level=0):
        lo,hi=np.percentile(w@z.values,[2.5,97.5],axis=0)
        result.append(pd.DataFrame(dict(a=a,b=b,ms=ms,metric=z.columns,delta=z.mean().values,low=lo,high=hi)))
    return pd.concat(result)
pairs=[(a,'raw1' if a.startswith('raw') else 'gate1') for a in d.arm.unique()]
pairs+= [('joint','gate0'),('FG','strong'),('FG','hold0'),('FG','G'),('FG','F'),('hold0','hold1')]
with Pool(10) as pool:
    ci=pd.concat(pool.map(calc,pairs))
ci.to_csv('ci.csv',index=False)
print(ci.query('ms==1000 and a=="FG" and metric=="R"'))
