import os
os.environ.update(CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1')
import pandas as pd
import torch as t
import h5py,sys
from pathlib import Path
out=Path(__file__).resolve().parent
sys.path.insert(0,str(out.parent/'main-review/research/disp200'))
from evaluate_tracking import sample_grid
os.chdir(out.parent/'experiments/cpu5s/electrode5/screen50')
root=Path('/root/nas-public/mzy/emg2pose_data')
frames=[]
prev=None
for i in range(1,1245):
    b=t.load(f'P6/r1_{i:05}.pt',map_location='cpu',weights_only=True)
    frame=pd.DataFrame(b['meta'])
    windows=[]
    for m in b['meta']:
        name=m['filename']
        if name!=prev:
            with h5py.File(root/(name+'.hdf5'),'r') as f:
                y=t.from_numpy(f['emg2pose/timeseries'].fields('joint_angles')[:].astype('f'))
            prev=name
        s=m['target_start']
        windows.append(y[s:s+10000])
    truth=t.stack(windows)
    assert t.equal(truth[:,::20],b['truth'])
    for k in ('GRU256','B1','GLMD','V2'):
        pred=sample_grid(b[k][0],truth[:,0],True)
        frame[k]=(pred-truth).abs().mean((1,2)).rad2deg().numpy()
    frames.append(frame)
    if i%200==0:print(i,flush=True)
df=pd.concat(frames)
assert len(df)==39806
df.to_csv(out/'grid_windows.csv',index=False)
res=df.groupby(['generalization','user']).mean(numeric_only=True).drop(columns='target_start').groupby(level=0).mean()
res.loc['mean']=res.mean()
print(res)
res.to_csv(out/'grid.csv')
