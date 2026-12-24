from p6 import official,model896,items,tr,t,np,GLMD,GRU512,load,dest,time
import pandas as pd
from concurrent.futures import ThreadPoolExecutor
from collections import defaultdict
from glmd_v2 import Controller
from gleval import Decoder
t.set_num_threads(2)
t.set_grad_enabled(False)
o=official()
m,stats=model896()
mean,std=[t.tensor(stats[k],dtype=t.float32,device='cuda') for k in ('mean','std')]
b=GRU512().eval().cuda()
g=GLMD().eval().cuda()
b.load_state_dict(load('glmd/B1/best.pt')['model'])
g.load_state_dict(load('glmd/evaluation/locked.pt')['model'])
v=Decoder().cuda().eval()
v.load_state_dict(g.state_dict())
control=Controller(g,load('glmd/control46/scale.pt').cuda(),4,False).cuda()
control.load_state_dict(load('glmd/control46/Local4/last.pt')['net'])
def predict(name,x,q):
    if name=='official':
        return o._predict_pose(x.transpose(1,2),q).transpose(1,2)
    z=((x[:,:-19]-mean)/std).transpose(1,2)
    u=m.encode_drives(t.cat([z[:,:,:1],z],2))
    if name=='V2':
        return v(u,q)['angles']
    if name=='GRU256':
        return m.decoder(u,q)['angles']
    net=g if name=='GLMD' else b
    return t.cat([q[:,None],net(t.cat([u,q[:,None].expand(-1,u.shape[1],-1)],2))],1)

groups=defaultdict(list)
for r,user in items('test'):
    groups[r.generalization,user].append((r,user))
tr.SAMPLES=50000
tr.REFERENCE_WINDOW=51790
tr.STRIDE=1
tr.LEFT=1790
def first(records):
    for r in records:
        windows=tr.read_windows(r,0,1,True,True)
        if windows:return windows[0]
def params(net):
    return sum(p.numel() for p in net.parameters())
base=params(m)-params(m.decoder)
counts=dict(official=params(o),GRU256=params(m),B1=base+params(b),GLMD=base+params(g),
            V2=base+params(g)+params(control))
rows=[]
with ThreadPoolExecutor(6) as pool:
    records=[x for x in pool.map(first,groups.values()) if x is not None]
print('long windows',len(records))
for i in range(0,len(records),4):
    info,x,y=zip(*records[i:i+4])
    x=t.from_numpy(np.stack(x)).cuda()
    y=t.from_numpy(np.stack(y)).cuda()
    for k in counts:
        pred=predict(k,x,y[:,0])
        aligned=t.nn.functional.interpolate(pred.transpose(1,2),50000,mode='linear',align_corners=False)
        error=(aligned.transpose(1,2)-y).abs().rad2deg()
        vals=t.stack([error[:,a*2000:b1*2000].mean((1,2)) for a,b1 in [(5,10),(10,20),(20,25)]],1)
        for meta,r in zip(info,vals.cpu().tolist()):
            rows.append(dict(**meta,model=k,s5=r[0],s10=r[1],s20=r[2]))
    if i%40==0:print(i)
df=pd.DataFrame(rows)
df.to_csv(dest/'long.csv',index=False)
print(df.groupby(['generalization','model'])[['s5','s10','s20']].mean().groupby('model').mean())
rows=[]
x=x[:1,:11790].contiguous()
q=y[:1,0].contiguous()
for k in counts:
    for _ in range(4):predict(k,x,q)
    t.cuda.synchronize()
    initial=t.cuda.memory_allocated()
    t.cuda.reset_peak_memory_stats()
    times=[]
    for _ in range(30):
        start=time.perf_counter()
        predict(k,x,q)
        t.cuda.synchronize()
        times.append(1000*(time.perf_counter()-start))
    rows.append(dict(model=k,params=counts[k],median=np.median(times),p95=np.percentile(times,95),
        extra_MiB=(t.cuda.max_memory_allocated()-initial)/2**20))
print(rows)
pd.DataFrame(rows).to_csv(dest/'efficiency.csv',index=False)
