from pathlib import Path
import time
import numpy as np
import pandas as pd
import torch as t
import torch.nn.functional as F
from gltrain import GRU512,load

t.set_grad_enabled(False)
base=Path("glmd/B1")
out=base/"eval4"
out.mkdir(exist_ok=True)
m=GRU512().cuda().eval()
b=load(base/"best.pt")
assert b["epoch"]==47
m.load_state_dict(b["model"])
c=load(base/"Local4/last.pt")
assert (c["epoch"],c["rank"],c["backbone"])==(20,4,"B1")
w={k:v.cuda() for k,v in c["net"].items()}
axes=F.normalize(w["axes"],dim=-1)
eye=t.eye(5,device="cuda")
meta=load("glmd/evaluation/ids.pt")
assert len(meta)==200 and all(r["case"]=="heldout" for r in meta[100:])
assert len({r["rec"] for r in meta})==200
pairs=[load(f"glmd/evaluation/896{i}.pt") for i in range(100,200)]
length=np.repeat([len(v)-60 for v,q in pairs],8)
x=t.nn.utils.rnn.pad_sequence([v[:570] for v,q in pairs],batch_first=True).cuda()
q=t.stack([q for v,q in pairs]).cuda()
def tick(s,v):
    h=m.cell(t.cat([v,s[0]],1),s[1])
    return m.head(h),h

def control(s,last,v,ref,goal,f,k):
    pred,h=tick(s,v)
    e=ref[:,k]+goal-pred[:,k]
    z=t.cat([s[0],s[0]-last,s[1],eye[f].expand(len(e),5),goal[:,None],e[:,None]],1)
    z=F.silu(F.linear(z,w["net.0.weight"],w["net.0.bias"]))
    z=F.linear(z,w["net.2.weight"],w["net.2.bias"])
    edit=(z+F.pad((e/w["gain"][f])[:,None],(0,3)))@axes[f]
    edit=edit/(edit.norm(dim=1,keepdim=True)/3).clamp_min(1)
    h=(h+edit*w["scale"][f]).clamp(-1,1)
    return (m.head(h),h),edit.square().sum(1)

def curve(x):
    return x**3*(10-15*x+6*x*x)

s=q,q.new_zeros(len(q),512)
for v in x[:,:60].unbind(1):
    s=tick(s,v)
initial=tuple(a.repeat_interleave(8,0) for a in s)
drives=x[:,60:].repeat_interleave(8,0)
assert drives.size(1)==510
refs=[]
s=initial
for v in drives.unbind(1):
    s=tick(s,v)
    refs.append(s)
amp=t.tensor([-30,-20,-10,-5,5,10,20,30],device="cuda").repeat(100)
target=amp.deg2rad()
ids=np.repeat(np.arange(100,200),8)
rows=[]
for f,k in enumerate([2,5,9,13,17]):
    s=initial
    last=s[0]
    path=[]
    costs=[]
    for j in range(510):
        prev=s[0]
        s,cost=control(s,last,drives[:,j],refs[j][0],target*curve(min(1,(j+1)/10)),f,k)
        last=prev
        costs.append(cost)
        path.append((s[0]-refs[j][0]).rad2deg())
        if j==19:
            r=s
            jumps=[]
            for i in range(10):
                a=1-curve((9-i)/10)/curve((10-i)/10)
                prevq=r[0]
                r=tick((prevq,t.lerp(r[1],refs[19+i][1],a)),drives[:,20+i])
                jumps.append((r[0][:,k]-prevq[:,k]).abs().rad2deg())
            residual=(r[0][:,k]-refs[29][0][:,k]).abs().rad2deg()
    d=t.stack(path,1)
    err=(d[:,:,k]-amp[:,None]).abs()
    for n in [10,50,100,200,500]:
        end=10+n
        h=err[:,10:end]
        other=d[:,10:end,[i for i in range(20) if i!=k]]
        cross=d[:,10:end,[i for i in range(20) if i//4!=f]]
        vals=dict(mae=err[:,9],hit=(err[:,9]<=.5),hold=h.mean(1),stable=h.amax(1)<=.5,
                  spill=other.square().mean((1,2)).sqrt(),cross=cross.square().mean((1,2)).sqrt(),
                  effort=t.stack(costs[:end]).mean(0))
        if n==10:
            vals.update(release=residual,jump=t.stack(jumps).amax(0))
        df=pd.DataFrame({key:z.cpu().numpy() for key,z in vals.items()})
        df=df.assign(id=ids,user=[meta[i]["user"] for i in ids],joint=k,amp=amp.cpu().numpy(),frames=n)
        rows.append(df[length>=max(end,30)])
    print("joint",k)

df=pd.concat(rows,ignore_index=True)
df.to_csv(out/"cases.csv",index=False)
rng=np.random.default_rng(42)
summary=[]
for n,g in df.groupby("frames"):
    cols=list(vals) + (["release","jump"] if n==10 else [])
    assert np.isfinite(g[cols].to_numpy(float)).all()
    groups=g.groupby("user")
    counts=groups.size().to_numpy()
    draws=rng.multinomial(len(counts),np.ones(len(counts))/len(counts),10000)
    boot=(draws@groups[cols].sum().to_numpy(float))/(draws@counts)[:,None]
    for key,mean,(lo,hi) in zip(cols,g[cols].mean(),np.quantile(boot,[.025,.975],axis=0).T):
        summary.append([n,len(g),len(counts),key,mean,lo,hi])
res=pd.DataFrame(summary,columns="frames cases users metric mean low high".split())
res.to_csv(out/"summary.csv",index=False)
print(res.to_string(index=False))
short=df[df.frames==10]
assert len(short)==4000
print(short.groupby(short.amp.abs())[["mae","hit","cross"]].mean())
lat=[]
s=tuple(a[:1] for a in initial)
v=drives[:1,0]
t.cuda.synchronize()
for i in range(1100):
    start=time.perf_counter()
    control(s,s[0],v,tick(s,v)[0],target[:1],1,5)
    t.cuda.synchronize()
    lat.append((time.perf_counter()-start)*1000)
pd.DataFrame({"ms":lat[100:]}).to_csv(out/"latency.csv",index=False)
print("latency ms median p95",np.percentile(lat[100:],[50,95]))
