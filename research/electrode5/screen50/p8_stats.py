import os
os.environ["OPENBLAS_NUM_THREADS"]=os.environ["MKL_NUM_THREADS"]="1"
import numpy as np,pandas as pd
from multiprocessing import Pool
os.chdir("P8")
d=pd.read_csv("scores.csv")
assert len(d)==40400
d["user"]=pd.read_csv("test.csv").user.values[d.id]
keys=["job","arm","f","ms"]
assert not d.duplicated(keys+["model","id"]).any()
f=d[d.job=="F"]
assert f.groupby(["id","f"]).norm.agg(np.ptp).max()<1e-5
print(f.immediate.max(),pd.read_csv("gpu.csv").max())
f.groupby(["model","arm","ms","f"])[["r"+str(i) for i in range(5)]].mean().to_csv("matrix.csv")
a=f[f.arm=="direct"].copy()
a.signed-=f[f.arm=="random"].signed.values
a.arm="contrast"
a.loc[:,d.columns[6:-1].difference(["signed"])]=np.nan
d=pd.concat([d,a])
d=pd.concat([d,d[d.job.isin(["E","F"])].assign(f=-1)])
g=d.drop(columns="id").groupby(keys+["model","user"]).mean()
rng=np.random.default_rng(42)
weights=rng.multinomial(20,[.05]*20,size=10000)/20
def calc(pair):
    key,x=pair
    x=x.droplevel(keys).dropna(axis=1,how="all")
    assert x.shape[0]==40 and np.isfinite(x.values).all()
    b=x.loc["B1"]
    l=x.loc["GLMD"]
    delta=l-b
    lo,hi=np.percentile(weights@delta.values,[2.5,97.5],axis=0)
    return pd.DataFrame(dict(**dict(zip(keys,key)),metric=x.columns,B1=b.mean().values,GLMD=l.mean().values,
                             delta=delta.mean().values,low=lo,high=hi))
with Pool(10) as pool:
    out=pd.concat(pool.map(calc,g.groupby(level=keys)))
out.to_csv("ci.csv",index=False)
print(out.query("job=='C' and metric in ['hit','other'] or job=='D' and arm=='same' and ms in [200,1000] or f==-1 and (arm=='direct' and metric in ['other','share','target'] or arm=='contrast' or job=='E' and ms==200)").round(4).to_string(index=False))
