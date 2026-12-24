from p8_m import Path,load,t
from tracking import items
from emg2pose_hand.data import validate_timeseries
from concurrent.futures import ThreadPoolExecutor
import h5py,numpy as np
P=Path('P10')
P.mkdir(exist_ok=True)
t.set_num_threads(10)
paths={r.filename:r.path for r,u in items('test')}
def truth(a):
    with h5py.File(paths[a['filename']]) as f:
        i=a['target_start']
        return validate_timeseries(f)[i:i+3240:20]['joint_angles'].astype('float32')
info,_,q=load('P7/test.pt')
with ThreadPoolExecutor(10) as pool:
    y=t.tensor(np.stack(list(pool.map(truth,info))))
print(y.shape)
assert t.equal(y[:,0],q) and t.isfinite(y).all()
t.save(y,P/'truth.pt')
