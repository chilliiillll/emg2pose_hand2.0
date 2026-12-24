import time
import torch as t
import pandas as pd
import numpy as np
from pathlib import Path
p=Path('P6')
models=['official','GRU256','B1','GLMD','V2']
t.set_num_threads(2)
def read(rank,i):
    f=p/f'r{rank}_{i:05}.pt'
    while not f.exists():
        assert (p/f'{rank}.status').read_text().strip()=='running',f
        time.sleep(3)
    return t.load(f,map_location='cpu',weights_only=True)

def paired(users):
    rng=np.random.default_rng(42)
    draws={}
    boots={}
    for group,x in users.groupby(level=0):
        key=tuple(x.index.get_level_values(1))
        if key not in draws:
            draws[key]=rng.integers(len(x),size=(5000,len(x)))
        boots[group]=x.values[draws[key]].mean(1)
    boots['mean']=np.mean(list(boots.values()),axis=0)
    result=users.groupby(level=0).mean()
    result.loc['mean']=result.mean()
    result.to_csv(p/'tracking.csv')
    print(result)
    rows=[]
    for g,a in boots.items():
        for i,j in [(1,0),(2,0),(3,0),(3,2),(3,1),(4,3)]:
            lo,hi=np.percentile(a[:,i]-a[:,j],[2.5,97.5])
            rows.append([g,models[i],models[j],result.loc[g].iloc[i]-result.loc[g].iloc[j],lo,hi])
    pd.DataFrame(rows,columns='group model baseline delta low high'.split()).to_csv(p/'paired.csv',index=False)

if __name__=='__main__':
    tables=[]
    maxdiff=0
    for i in range(1,1245):
        a,b=read(0,i),read(1,i)
        assert a['meta']==b['meta'] and t.equal(a['truth'],b['truth'])
        maxdiff=max(maxdiff,float((b['V2'][0]-b['GLMD'][0]).abs().max()))
        df=pd.DataFrame(a['meta'])
        for k in models:
            v,e=(a if k=='official' else b)[k]
            df[k]=e.mean(1).numpy()
            # Same 100 Hz grid excluding initial time for sensitivity.
            grid=t.nn.functional.interpolate(v.transpose(1,2),10000,mode='linear',align_corners=False)
            df[k+'_grid']=(grid[:,:,20::20].transpose(1,2)-a['truth'][:,1:]).abs().mean((1,2)).rad2deg().numpy()
            df=pd.concat([df,pd.DataFrame(e.numpy(),columns=[k+str(j) for j in range(20)])],axis=1)
        tables.append(df)
        if i%100==0:print('paired',i)
    df=pd.concat(tables)
    assert len(df)==39806 and not df.duplicated(['filename','target_start']).any()
    df[['filename','target_start','user','generalization']+models].to_csv(p/'windows.csv',index=False)
    users=df.groupby(['generalization','user']).mean(numeric_only=True)
    users.to_csv(p/'users.csv')
    paired(users[models])
    print('max difference radians',maxdiff)
