import os,sys
os.environ["CUDA_VISIBLE_DEVICES"]="GPU-2b5f8934-4ebd-a472-646a-39d6d0bf4ae4"
sys.path[:0]=['../e2e896','..','P6/upstream']
from tracking import items,model896,load,torch as t,Path
import numpy as np,h5py
from emg2pose_hand.data import validate_timeseries
from concurrent.futures import ThreadPoolExecutor
P=Path("P8/extra")
P.mkdir(exist_ok=True)
t.set_num_threads(10)
info,raw,q=load("P7/test.pt")
paths={r.filename:r.path for r,u in items("test")}
def read(a):
    with h5py.File(paths[a["filename"]]) as fp:
        i=a["target_start"]-1790
        return validate_timeseries(fp)[i:i+13071]["emg"].astype("float32")
with ThreadPoolExecutor(10) as pool:
    rows=list(pool.map(read,info))
length=t.tensor([(len(r)-1791)//20+1 for r in rows])
print(length.min(),length.max(),(length>=565).sum())
x=t.tensor(np.stack([np.pad(r,((0,13071-len(r)),(0,0))) for r in rows]))
assert t.equal(x[:,:5991],raw)
m,stats=model896()
if len(sys.argv)>1:
    from gltrain import GLMD
    m.decoder=GLMD().cuda()
    m.load_state_dict(load(sys.argv[1])['model'])
    m.eval()
with t.no_grad():
    x=(x-t.tensor(stats['mean']).float())/t.tensor(stats['std']).float()
    drives=t.cat([m.encode_drives(t.cat([b[:,:1],b],1).transpose(1,2).cuda()).cpu() for b in x.split(8)])
old,_=load("P8/test.pt")
print(drives.shape,(old-drives[:,:211]).abs().max())
t.save((drives,q,length),sys.argv[2] if len(sys.argv)>1 else P/'long.pt')
