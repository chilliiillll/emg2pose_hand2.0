from p8_m import Path
from tracking import items
import pandas as pd
P=Path('Plus/pilot/QR')
d=pd.DataFrame([(r.filename,r.generalization,u) for r,u in items('test')],columns=['filename','split','user'])
for name,path in [('P6','P6/windows.csv'),('P7','P7/test.csv')]:
    old=pd.read_csv(path)
    d[name]=d.filename.isin(old.filename)
d['train_user']=d.user.isin({u for r,u in items('train')})
d.to_csv(P/'recordings.csv',index=False)
print(d.groupby('split').agg({'filename':'size','user':'nunique','P6':'sum','P7':'sum','train_user':'sum'}))
from concurrent.futures import ThreadPoolExecutor
from emg2pose_hand.data import validate_timeseries
import h5py,numpy as np
paths={r.filename:r.path for r,u in items('test')}
def check(name):
    with h5py.File(paths[name]) as fp:
        data=validate_timeseries(fp)[:]
    y=data['joint_angles']
    valid=np.isfinite(y).all(1)&np.isfinite(data['emg']).all(1)&(~np.isclose(y,0).all(1))
    edges=np.flatnonzero(np.diff(np.r_[False,valid,False])).reshape(-1,2)
    candidates=[]
    for a,b in edges:
        for i in range(a,b-7990,200):
            q=y[i+3000:i+7991:20]
            candidates.append((float(np.rad2deg(np.ptp(q,axis=0)).mean()),i+1790))
    return max(candidates,default=(0,-1))
subset=d[~d.P6 & ~d.P7].copy()
with ThreadPoolExecutor(10) as pool:
    subset['motion'],subset['target_start']=zip(*pool.map(check,subset.filename))
subset=subset[subset.target_start>=0].sort_values('motion',ascending=False)
subset.to_csv(P/'candidates.csv',index=False)
print(subset.groupby('split').agg({'filename':'size','user':'nunique','motion':'median'}))
