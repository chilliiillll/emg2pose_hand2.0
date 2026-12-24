from control46 import m,meta,out,load,save,tick,initial,refs,u,pairs,export,t,np,device
from concurrent.futures import ThreadPoolExecutor
import pandas as pd

dest=out/'G7'
dest.mkdir(exist_ok=True)
std=load(out/'scale.pt').to(device)[316:].reshape(5,106)
# Minimum standardized norm edit of each MCP, bounded by the G5 budget.
readout=m.out_w[1:3,:,1]*std[1:3]
basis=readout/readout.square().sum(1,keepdim=True)
def local(s,v,goal,mask):
    q,h=tick(s,v)
    z=(goal-q[:,[5,9]])*mask
    d=z[:,:,None]*basis
    d=d/(d.norm(dim=2,keepdim=True)/3).clamp_min(1)
    return t.nn.functional.pad((d*std[1:3]).flatten(1),(106,212))

def mpc(st,nat,v,mask,scale,plan):
    targets=[]
    for j in range(10):
        nat=tick(nat,v)
        targets.append(nat[0][:,[5,9]].rad2deg()+scale[j]*mask)
    goals=t.stack(targets,1)
    best=t.full_like(mask[:,0],t.inf)
    for r in range(6):
        plan=plan.detach().requires_grad_()
        a=st
        ys=[]
        for z in plan.unbind(1):
            a=tick(a,(v+z).clamp(0,1))
            ys.append(a[0][:,[5,9]].rad2deg())
        err=(t.stack(ys,1)-goals)*mask[:,None]
        loss=err.square().sum(2).mean(1)+err[:,-1].square().sum(1)+.05*plan.square().mean((1,2))
        grad=t.autograd.grad(loss.sum(),plan)[0]
        chosen=plan.detach() if not r else t.where((loss<best)[:,None,None],plan.detach(),chosen)
        best=t.minimum(best,loss.detach())
        plan=(plan.detach()-.08*grad.sign()).clamp(-.5,.5)
    return chosen[:,0],t.cat([chosen[:,1:],chosen[:,-1:]],1)

def prepare(i):
    v=pairs[i][0][60:]
    valid=min(len(v)-101,500)
    assert valid>=50
    return t.cat([v[:601],v[-1:].expand(max(0,601-len(v)),40)]),valid

with ThreadPoolExecutor(12) as pool:
    drives,lengths=zip(*pool.map(prepare,range(200)))
v_all=t.stack(drives).to(device)
print('CPU prepared',len(lengths),min(lengths),max(lengths),flush=True)
assert t.equal(v_all[:,:151],u)

def four(amp,method):
    # Order N, I, M, IM. All four start at the same time and receive identical EMG.
    mask=t.tensor([[0.,0.],[1.,0.],[0.,1.],[1.,1.]],device=device).repeat_interleave(200,0)
    st=tuple(z.repeat(4,1) for z in initial)
    plan=u.new_zeros(800,10,40)
    global_trace=[]
    trajectory=[]
    for j in range(100):
        v=u[:,j].repeat(4,1)
        nat=tuple(z[:200].repeat(4,1) for z in st)
        f=((t.arange(10,device=device)+j+1)/100).clamp_max(1)
        scale=-amp*f.square()*(3-2*f)
        if method=='local':
            goal=refs[:,j,[5,9]].repeat(4,1)+scale[0].deg2rad()*mask
            st=tick(st,v,dl=local(st,v,goal,mask))
        else:
            edit,plan=mpc(st,nat,v,mask,scale,plan)
            st=tick(st,(v+edit).clamp(0,1))
        trajectory.append(st[0].reshape(4,200,20))
        global_trace.append(st[1][:,:256].reshape(4,200,256))
    q,h=[z.reshape(4,200,-1) for z in st]
    t.testing.assert_close(q[0],refs[:,99,:20],atol=1e-4,rtol=1e-4)
    return q,h,t.stack(global_trace,2).cpu(),t.stack(trajectory,2).cpu(),plan[400:600]

def space(trace):
    # First remove middle-finger variation, then fit the index-specific projection.
    def top(d):
        z=d[:100,::5].flatten(0,1).double()
        _,v=t.linalg.eigh(z.T@z)
        return v[:,-8:]
    I=top(trace[1]-trace[0])
    M=top(trace[2]-trace[0])
    overlap=t.linalg.svdvals(I.T@M)
    U=top((trace[3]-trace[2]).double()@(t.eye(256)-M@M.T))
    P=U@U.T
    stats=[]
    for label,d in [('index',trace[1]-trace[0]),('middle',trace[2]-trace[0]),('conditional',trace[3]-trace[2])]:
        z=d.double()
        power=(z@U).square().sum((1,2))/z.square().sum((1,2)).clamp_min(1e-15)
        for i,a in enumerate(power.tolist()):
            stats.append(dict(**meta[i],direction=label,projection=a,overlap=float(overlap.square().mean())))
    return P.float().to(device),stats

def experiment(amp,method):
    name=f'{method}_{amp}'
    q,h,trace,trajectory,plan=four(amp,method)
    print('four branches ready',name,flush=True)
    P,stats=space(trace)
    export(dest/f'G_{name}.csv',stats)
    labels=['E','A','B','C','H','D','N','M','I','IM']
    states=[]
    for label in labels:
        r={'N':0,'I':1,'M':2}.get(label,3)
        z=h[r].clone()
        if label in ['A','C']:z[:,362:468]=h[0,:,362:468]
        if label in ['B','C']:z[:,:256]=h[0,:,:256]
        if label=='H':z[:,:256]-=(z[:,:256]-h[0,:,:256])@P
        states.append((q[r],z))
    st=tuple(t.cat(z) for z in zip(*states))
    ys=[st[0].reshape(-1,200,20)]
    mask=u.new_tensor([0.,1.]).expand(200,2)
    for j in range(500):
        v=v_all[:,100+j]
        nat=substate(st,6)
        mid=substate(st,7)
        if j<100:
            if method=='local':
                goal=tick(nat,v)[0][:,[5,9]]-np.deg2rad(amp)*mask
                ctrl=local(mid,v,goal,mask)
                dl=t.cat([ctrl]*6+[ctrl*0,ctrl,ctrl*0,ctrl*0])
                st=tick(st,v.repeat(10,1),dl=dl)
            else:
                edit,plan=mpc(mid,nat,v,mask,[-amp]*10,plan)
                w=(v+edit).clamp(0,1)
                st=tick(st,t.cat([w]*6+[v,w,v,v]))
        else:st=tick(st,v.repeat(10,1))
        ys.append(st[0].reshape(-1,200,20))
    y=t.stack(ys,2).rad2deg().cpu()
    assert t.isfinite(y).all()
    # D blends from the natural-Drive continuation of IM onto M, then switches.
    f=t.linspace(0,1,21)
    y[5]=y[7].clone()
    y[5,:,:21]=t.lerp(y[9,:,:21],y[7,:,:21],(f*f*(3-2*f))[None,:,None])
    valid=t.arange(501)[None,:]<=t.tensor(lengths)[:,None]
    y.masked_fill_(~valid[None,:,:,None],float('nan'))
    save(dict(q=trajectory,h=trace,curves=y,labels=labels,P=P.cpu(),lengths=list(lengths)),dest/f'F_{name}.pt')
    start=(q[3]-q[0]).rad2deg().cpu()[:,[5,9]]
    joint_ok=(start+amp).abs().amax(1)<=.5
    mid_ok=(((q[2]-q[0]).rad2deg().cpu()[:,9])+amp).abs()<=.5
    print('eligible',name,int(joint_ok.sum()),int((joint_ok&mid_ok).sum()),flush=True)
    result=[]
    for i,label in enumerate(labels[:6]):
        d=y[i]-y[7]
        e=d[:,:,5].abs()
        keep=valid & (e<=1)
        hit=keep.any(1)
        first=keep.float().argmax(1)
        for j in range(200):
            limit=lengths[j]
            r=e[j,:limit+1]
            result.append(dict(**meta[j],method=method,amp=amp,action=label,dual=int(joint_ok[j]),eligible=int(joint_ok[j]&mid_ok[j]),
                index0=float(start[j,0]),middle0=float(start[j,1]),err200=float(r[20]),err500=float(r[50]),
                middle_error=float(d[j,50,9].abs()),retained=float(-(y[i,j,50,9]-y[6,j,50,9])/amp*100),
                spill=float(d[j,1:51,[a for a in range(20) if a//4 not in [1,2]]].square().mean().sqrt()),
                recovered=int(hit[j]),time_ms=int(first[j])*10 if hit[j] else np.nan,
                jump=float(y[i,j,:limit+1,5].diff().abs().max()),rebound=float((r-r.cummin(0).values).max())))
    export(dest/f'cases_{name}.csv',result)

def substate(st,j):return tuple(z[j*200:(j+1)*200] for z in st)

def summarize(name):
    d=pd.read_csv(dest/f'cases_{name}.csv',dtype={'user':str})
    rows=[]
    for (case,label),p in d.groupby(['case','action']):
        q=p[p.eligible==1]
        row=dict(source=name,case=case,action=label,n=len(p),dual=int(p.dual.sum()),eligible=len(q))
        for key in ['err200','err500','middle_error','retained','spill','recovered','time_ms','jump','rebound']:
            row[key]=q[key].mean()
        rows.append(row)
    export(dest/f'summary_{name}.csv',rows)
    def boot(case):
        a=d[(d['case']==case)&(d.eligible==1)]
        rows=[]
        for group in ['user','rec']:
            for metric in ['err500','retained','spill','recovered','jump','rebound']:
                w=a.pivot_table(index=group,columns='action',values=metric).dropna()
                if len(w)<2:continue
                vals=w.to_numpy()
                rng=np.random.default_rng(42)
                samples=rng.integers(len(w),size=(5000,len(w)))
                b=vals[samples].mean(1)
                for idx,label in enumerate(w.columns):
                    delta=b[:,idx]-b[:,w.columns.get_loc('E')]
                    lo,hi=np.percentile(delta,[2.5,97.5])
                    rows.append(dict(source=name,case=case,unit=group,n=len(w),action=label,metric=metric,vs_E=w[label].mean()-w.E.mean(),low=lo,high=hi))
        return rows
    with ThreadPoolExecutor(2) as pool:
        ci=sum(pool.map(boot,['original','heldout']),[])
    if ci:export(dest/f'bootstrap_{name}.csv',ci)
    print('CPU summarized',name,len(ci),flush=True)

with ThreadPoolExecutor(3) as pool:
    jobs=[]
    for method in ['local','drive']:
        for amp in [10,5,20]:
            name=f'{method}_{amp}'
            if not (dest/f'cases_{name}.csv').exists():experiment(amp,method)
            jobs.append(pool.submit(summarize,name))
    for job in jobs:job.result()
print('G7 complete',flush=True)
