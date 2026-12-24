import os,sys
sys.path[:0]=['../e2e896','..','P6/upstream']
os.environ["CUDA_VISIBLE_DEVICES"]="GPU-2b5f8934-4ebd-a472-646a-39d6d0bf4ae4"
from gleval import Decoder,load,t,Path
from gltrain import GRU512
import pandas as pd
assert t.cuda.device_count()==1
print(os.environ["CUDA_VISIBLE_DEVICES"],t.cuda.get_device_name())
P=Path("P8")
J=[2,5,9,13,17]
times=[10,20,50,100]
rows=[]
def record(job,arm,f,j,**kw):
    rows.append(pd.DataFrame(dict(model=name,job=job,arm=arm,f=f,ms=j*10,id=range(200),
        **{k:x.detach().cpu().numpy() for k,x in kw.items()})))

def step(s,x):
    q,h=s
    if local:
        return m.tick(x,q,h)
    h=m.cell(t.cat([x,q],1),h)
    return m.head(h),h

def data(split):
    x,q=[a.cuda() for a in load(P/(split+".pt"))]
    s=q,q.new_zeros(len(q),len(W))
    for a in x[:,:60].unbind(1):
        s=step(s,a)
    return s,x[:,60:]

def fit():
    init,u=data("train")
    s=init
    states=[]
    for x in u.unbind(1):
        s=step(s,x)
        states.append(s[1])
    var=t.cat(states).double().var(0).clamp_min(1e-10)
    A=var[:,None]*W.double()
    control=(A@t.linalg.pinv(W.double().T@A)).float().T
    h=init[1].clone().requires_grad_()
    s=init[0],h
    for x in u[:,:10].unbind(1):
        s=step(s,x)
    G=t.stack([t.autograd.grad(s[0][:,k].sum(),h,retain_graph=True)[0].mean(0) for k in J])
    t.save((control,G,var),P/(name+".pt"))
    return control,G

def bound(d):
    return d/d.norm(dim=-1,keepdim=True).clamp_min(1)

def controls():
    for arm,fs in [('same',[1,2]),('opposite',[1,2]),('three',[1,2,3])]:
        ks=[J[f] for f in fs]
        goal=u.new_tensor([15,-15,15][:len(fs)] if arm!='same' else [15,15])
        s=init
        cost=0
        for j in range(50):
            q,h=step(s,u[:,j])
            err=goal*min(1,(j+1)/10)-(q-ref[j])[:,ks].rad2deg()
            d=bound(err.deg2rad()@control[ks])
            z=(h+d).clamp(-1,1)
            cost=cost+(z-h).norm(dim=1)
            s=q+(z-h)@W,z
        y=(s[0]-ref[49]).rad2deg()
        err=(y[:,ks]-goal).abs()
        record("C",arm,1,50,hit=(err.amax(1)<=2).float(),error=err.mean(1),cost=cost,
            other=y[:,[i for i in range(20) if i//4 not in fs]].abs().mean(1))
        if len(fs)>2:
            continue
        free=s
        trace=[]
        for j in range(100):
            x=u[:,50+j]
            free=step(free,x)
            q,h=step(s,x)
            base=ref[50+j]
            if j<10:
                d=bound((base-q)[:,4:8]@control[4:8])
                z=(h+d).clamp(-1,1)
                q,h=q+(z-h)@W,z
            s=q,h
            a=(q-base).rad2deg()
            b=(free[0]-base).rad2deg()
            trace.append(a[:,5].abs())
            if j+1 in times:
                record("D",arm,1,j+1,index=trace[-1],free_index=b[:,5].abs(),
                    middle_pct=a[:,9]/goal[1]*100,free_pct=b[:,9]/goal[1]*100,
                    disturbance=(a-b)[:,9].abs(),other=a[:,[0,1,2,3,*range(12,20)]].abs().mean(1),
                    rebound=t.stack(trace[9:]).amax(0)-trace[9])

limits={}
def memory(dry):
    for f,k in enumerate(J):
        sl=slice(256+106*f,362+106*f) if local else slice(None)
        w=W[sl].double()
        proj=t.eye(len(w),device='cuda',dtype=t.double)-w@t.linalg.pinv(w)
        q,h=init
        edits=h.new_zeros(4,*h.shape)
        edits[0,:,sl]=G[f,sl]
        for i in range(1,4):
            t.manual_seed(42+i+10*f)
            edits[i,:,sl]=t.randn_like(h[:,sl])
        edits[:,:,sl]=t.nn.functional.normalize((edits[:,:,sl].double()@proj).float(),dim=-1)
        cap=.999*((1-h*edits.sign())/edits.abs().clamp_min(1e-9)).amin((0,2)).clamp(0,1)
        if dry:
            limits[f]=t.minimum(limits.get(f,cap),cap)
            continue
        edits*=limits[f][None,:,None]
        assert (h+edits).abs().max()<=1.000001
        immediate=(edits@W).rad2deg().abs().amax((0,2))
        assert immediate.max()<1e-4
        s=q.repeat(4,1),(h+edits).flatten(0,1)
        for j in range(100):
            s=step(s,u[:,j].repeat(4,1))
            if j+1 in times:
                y=(s[0].view(4,200,20)-ref[j]).rad2deg()
                for arm,a in [('direct',y[:1]),('random',y[1:])]:
                    r=a.view(-1,200,5,4).square().mean(3).sqrt().mean(0)
                    record("F",arm,f,j+1,immediate=immediate,norm=edits[0].norm(dim=1),
                        signed=a[:,:,k].mean(0),target=r[:,f],other=(r.sum(1)-r[:,f])/4,
                        share=r[:,f]/r.sum(1).clamp_min(1e-10),
                        **{f'r{i}':r[:,i] for i in range(5)})
        for n in [1,5]:
            s=init
            cost=0
            d=t.nn.functional.normalize(control[k],dim=0)/n
            for j in range(n+100):
                q,h=step(s,u[:,j])
                if j<n:
                    z=(h+d).clamp(-1,1)
                    cost=cost+(z-h).norm(dim=1)
                    q,h=q+(z-h)@W,z
                s=q,h
                if j+1-n in [0]+times:
                    y=(q-ref[j]).rad2deg()
                    record("E",str(n),f,j+1-n,signed=y[:,k],cost=cost,
                        other=y[:,[i for i in range(20) if i//4!=f]].abs().mean(1))

models=[]
for name,path in [('B1','glmd/B1/best.pt'),('GLMD','glmd/evaluation/locked.pt')]:
    local=name=='GLMD'
    m=(Decoder() if local else GRU512()).cuda().eval().requires_grad_(False)
    m.load_state_dict(load(path)['model'])
    W=t.cat([t.zeros(256,20,device='cuda'),t.block_diag(*m.out_w.unbind())]) if local else m.head.weight.T
    control,G=fit()
    models.append((name,local,m,W,control,G))
for name,local,m,W,control,G in models:
    init,u=data("test")
    memory(True)
for name,local,m,W,control,G in models:
    init,u=data("test")
    s=init
    ref=[]
    for x in u.unbind(1):
        s=step(s,x)
        ref.append(s[0])
    controls()
    memory(False)
    print(name,len(rows))
pd.concat(rows).to_csv(P/'scores.csv',index=False)
