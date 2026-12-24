import sys
import p10 as p
from p10 import t,load,Path,pd,np
from tracking import model896,items
from gltrain import GLMD
from emg2pose_hand.data import validate_timeseries
from concurrent.futures import ThreadPoolExecutor
import h5py
t.set_grad_enabled(False)
net,stats=model896()
formal=len(sys.argv)>1
if formal:
    folder=Path(sys.argv[1])
    net.decoder=GLMD().cuda()
    net.load_state_dict(load(sys.argv[2])['model'])
    p.m.load_state_dict(net.decoder.state_dict())
    p.C=load(folder/'C.pt').cuda()
    p.W=t.cat([p.C.new_zeros(256,20),t.block_diag(*p.m.out_w.unbind())])
    d=pd.read_csv('Plus/pilot/QR/candidates.csv')
    assert len(d)==143 and not (d.P6|d.P7).any()
else:
    d=pd.read_csv('P7/test.csv').rename(columns={'generalization':'split'}).iloc[:10]
net.eval()
paths={r.filename:r.path for r,u in items('test')}
def read(a):
    i=a.target_start-1790
    with h5py.File(paths[a.filename]) as fp:
        z=validate_timeseries(fp)[i:i+7991]
    return z['emg'].astype('float32'),z['joint_angles'][1790].astype('float32')
with ThreadPoolExecutor(10) as pool:
    x,q=zip(*pool.map(read,d.itertuples()))
x=(t.tensor(np.stack(x))-t.tensor(stats['mean']).float())/t.tensor(stats['std']).float()
U=t.cat([net.encode_drives(t.cat([b[:,:1],b],1).transpose(1,2).cuda()) for b in x.split(8)])
s=t.tensor(np.stack(q)).cuda(),U.new_zeros(len(d),786)
p.base=[]
for i,v in enumerate(U[:,:211].unbind(1)):
    s=p.m.tick(v,*s)
    if i>=60:
        p.base.append(s)
ids=t.arange(len(d),device='cuda').repeat(5)
k=t.tensor(p.J,device='cuda').repeat_interleave(len(d))
mask=p.eye[k]
finger=(t.arange(20,device='cuda')[None,:]//4==k[:,None]//4).float()
out=[]
for amp in [-15,15]:
    goal=U.new_full((len(ids),1),amp).deg2rad()
    initial=p.start(ids,k,goal)
    for gate in [0,1]:
        s=initial
        cost=goal[:,0]*0
        for i in range(1,151):
            feedback=s[0]-(1-gate)*finger*(s[0]-p.base[i-1][0][ids])
            s=p.tick(s,U[ids,60+i],feedback)
            base=p.base[i][0][ids]
            if i<=50:
                v=(mask*goal-(s[0]-base))*finger
                scale=((1-cost).clamp_min(0)/(v@p.C).norm(dim=1).clamp_min(1e-8)).clamp_max(1)
                s,c=p.change(s,v*scale[:,None])
                cost+=c
            if i in [50,100,150]:
                y=(s[0]-base).rad2deg()
                frame=d.iloc[ids.cpu().numpy()].copy()
                out.append(frame.assign(gate=gate,amp=amp,ms=(i-50)*10,finger=(k//4).cpu().numpy(),
                    R=((y*mask).sum(1)/amp).cpu().numpy(),other=((y*(1-finger)).abs().sum(1)/16).cpu().numpy()))
data=pd.concat(out)
assert len(data)==60*len(d) and np.isfinite(data.R).all()
print('K checked',len(data))
if formal:
    data.to_csv(folder/'K_extra.csv',index=False)
    data.groupby(['split','gate','ms','user'])[['R','other']].mean().groupby(level=[0,1,2]).mean().to_csv(folder/'K_summary.csv')
