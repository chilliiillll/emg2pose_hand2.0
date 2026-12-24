import os
os.environ["OPENBLAS_NUM_THREADS"]="1"
import numpy as np,pandas as pd
from multiprocessing import Pool
os.chdir("P8/extra")
users=pd.read_csv("../test.csv").user.values
j=pd.read_csv("J.csv")
assert len(j)==112000
j['fail']=(j.initial-j.amp).abs()>.01
assert not j.fail.any()
j=j[j.valid].copy()
j['user']=users[j.id]
j['arm']=j.model
d=pd.read_csv("KL.csv")
d["user"]=users[d.id]
w=np.random.default_rng(42).multinomial(20,[.05]*20,size=10000)/20
def analyze(arg):
    job,key,x,metrics,pairs=arg
    g=x.groupby(['arm','user'])[metrics].mean()
    out=[]
    for a,b in pairs:
        v=g.loc[a]
        u=g.loc[b]
        assert len(v)==20 and np.isfinite((v-u).values).all()
        lo,hi=np.percentile(w@(v-u).values,[2.5,97.5],axis=0)
        out.append(pd.DataFrame(dict(job=job,setting=key[0],amp=key[1],ms=key[2],windows=x.id.nunique(),metric=metrics,
                                     a=a,b=b,A=v.mean().values,B=u.mean().values,delta=(v-u).mean().values,low=lo,high=hi)))
    return pd.concat(out)
tasks=[]
for key,x in pd.concat([j,j.assign(amp=0)]).groupby(['n','amp','ms']):
    tasks.append(('J',key,x,['initial','cost','angle','R','other','reverse','fail'],[('GLMD','B1')]))
for (job,m,ms),x in d.groupby(['job','model','ms']):
    if job=='K':
        tasks.append((job,(m,0,ms),x,['index','other','global_norm','other_local'],[(a,'open') for a in x.arm.unique() if a!='open']))
    else:
        tasks.append((job,(m,0,ms),x,['R','residual','rest'],[(a,b) for a,b in ['AB','BC','BD','BE','CE','DE']]))
with Pool(10) as pool:
    r=pd.concat(pool.map(analyze,tasks))
r.to_csv('paired.csv',index=False)
print(r.query("job=='J' and ((amp==0 and (setting==1 or ms==5000) and metric=='R') or (ms==5000 and setting==1 and amp>0 and metric in ['R','other','reverse','cost'])) or job=='L' and ms==1000 and metric=='R' and setting=='GLMD'").round(4).to_string(index=False))
print(d.query("job=='K'").groupby('arm').other.max())
for file in ['j','kl']:
    print(file,pd.read_csv(file+'_gpu.csv').max())
