import os,sys
os.environ['OPENBLAS_NUM_THREADS']='1'
from multiprocessing import Pool
import pandas as pd,numpy as np
os.chdir('Plus/'+sys.argv[1])
d=pd.read_csv('scores.csv')
assert not d.duplicated(['job','arm','id','f','ms']).any()
g=d.drop(columns=['id','f','state']).groupby(['job','ms','arm','user']).mean()
s=g.groupby(level=[0,1,2]).mean()
s.to_csv('means.csv')
w=np.random.default_rng(42).multinomial(20,[.05]*20,size=10000)/20
def calc(args):
    job,ms,x=args
    base={'B9':'clean','I':'off','L':'stop','J':'fixed','M':'fixed','K':'fixed','N':'fixed','C9':'original'}[job]
    out=[]
    for a in x.index.unique(0):
        y=x.loc[a]
        assert len(y)==20
        for b in [None,base]:
            v=(y if b is None else y-x.loc[b]).dropna(axis=1,how='all')
            assert np.isfinite(v.values).all()
            lo,hi=np.percentile(w@v.values,[2.5,97.5],axis=0)
            out.append(pd.DataFrame(dict(job=job,ms=ms,a=a,b=b,metric=v.columns,estimate=v.mean().values,lo=lo,hi=hi)))
    return pd.concat(out)
with Pool(10) as pool:
    ci=pd.concat(pool.map(calc,[(j,m,x.droplevel([0,1])) for (j,m),x in g.groupby(level=[0,1])]))
ci.to_csv('paired.csv',index=False)
print(ci.query("((ms==1000 and metric in ['R','middle','cost','initial']) or metric=='mae') and a!=b").round(5).to_string(index=False))
