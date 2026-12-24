import p10 as p
from p10 import t,Path,load,np,pd
from tracking import model896
import sys,time
from gltrain import GLMD
tag=sys.argv[1] if len(sys.argv)>1 else 'pilot'
out=Path('Plus')/tag
out.mkdir(parents=True,exist_ok=True)
net,stats=model896()
net.decoder=GLMD().cuda()
if tag.startswith('FT'):
    net.load_state_dict(load(sys.argv[2])['model'])
    p.m.load_state_dict(net.decoder.state_dict())
net.eval().requires_grad_(False)
t.set_grad_enabled(False)
def data(split):
    info,x,q=load('P7/'+split+'.pt')
    x=(x-t.tensor(stats['mean']).float())/t.tensor(stats['std']).float()
    return pd.DataFrame(info),t.cat([x[:,:1],x],1).transpose(1,2).contiguous().cuda(),q.cuda()
def encode(x):
    return t.cat([net.encode_drives(b) for b in x.split(10)])
df,x,q=data('test')
tr,a,b=data('train')
assert len(set(tr.user))==158 and not set(tr.user)&set(df.user) and df.groupby('user').size().eq(10).all()
truth=load('P10/truth.pt').cuda()
assert t.equal(q,truth[:,0])
rows=[]
def add(job,arm,ms,**kw):
    n=len(next(iter(kw.values())))
    rows.append(pd.DataFrame(dict(job=job,arm=arm,ms=ms,id=np.arange(n)%200,f=np.arange(n)//200,
        **{k:v.cpu().numpy() for k,v in kw.items()})))
def natural(u,q):
    s=q,q.new_zeros(len(q),786)
    states=[]
    for v in u.unbind(1):
        s=p.m.tick(v,*s)
        states.append(s)
    return states
U=encode(x)
states=natural(U,q)
ref=t.stack([s[0] for s in states[:161]],1)
def emg(label,u):
    y=t.stack([s[0] for s in natural(u[:,:161],q)],1)
    add('B9',label,1610,mae=(y-truth[:,1:]).abs().mean((1,2)).rad2deg(),shift=(y-ref).abs().mean((1,2)).rad2deg())
def electrodes():
    emg('clean',U)
    emg('mean',encode(x*0))
    emg('roll',encode(x.roll(1000,2)))
    if tag!='pilot':
        for i in range(x.size(1)):
            xx=x.clone()
            xx[:,i]=0
            emg('drop'+str(i),encode(xx))
if tag.startswith('FT'):
    T=encode(a)
    hs=natural(T,b)
    A=t.cat([s[1] for s in hs[60:]]).double().var(0)[:,None]
    p.W=t.cat([x.new_zeros(256,20),t.block_diag(*p.m.out_w.unbind())])
    A=A*p.W.double()
    p.C=(A@t.linalg.pinv(p.W.double().T@A)).float().T
    t.save((T.cpu(),b.cpu()),out/'train.pt')
    original=p.load
    p.load=lambda path:original(out/'train.pt' if str(path)=='P8/train.pt' else path)
    p.P=out
    with t.enable_grad():
        p.train(int(sys.argv[3]))
else:
    t.testing.assert_close(U,load('P8/test.pt')[0].cuda(),atol=1e-5,rtol=1e-5)
z=load(p.P/'fitted.pt')['FG'].cuda()
s=q,q.new_zeros(200,786)
errs=[]
for j,v in enumerate(U.unbind(1)):
    s=p.tick(s,v,s[0]-(s[0]-s[0])*.95)
    s,_=p.change(s,t.zeros_like(q))
    errs.append((s[0]-states[j][0]).abs().amax(1))
err=t.stack(errs).amax(0).rad2deg()
assert err.max()<1e-4
add('I','off',2110,peak=err)
print('I',err.max().item())
p.base=states[60:]
ids=t.arange(200,device='cuda').repeat(5)
f=t.arange(5,device='cuda').repeat_interleave(200)
k=t.tensor(p.J,device='cuda')[f]
mask=p.eye[k]
finger=(t.arange(20,device='cuda')[None,:]//4==f[:,None]).float()
goal=x.new_full((1000,1),np.pi/12)
start=p.start(ids,k,goal)
def hold(learn,budget):
    g,h,r=p.params(z,'FG',f) if learn else (0.,1.,1.)
    s=start
    cost=goal[:,0]*0
    mem=goal*mask
    for j in range(1,51):
        d=s[0]-states[59+j][0][ids]
        s=p.tick(s,U[ids,60+j],s[0]-(1-g)*finger*d)
        d=s[0]-states[60+j][0][ids]
        mem=r*mem+(1-r)*d*finger
        v=(mem-d)*finger*h
        step=(s[1]+v@p.C).clamp(-1,1)-s[1]
        scale=((budget-cost).clamp_min(0)/step.norm(dim=1).clamp_min(1e-9)).clamp_max(1)
        new=s[1]+step*scale[:,None]
        step=new-s[1]
        s,c=(s[0]+step@p.W,new),step.norm(dim=1)
        cost=cost+c
    return s,cost
def free(job,name,s,cost):
    path=[]
    for j in range(101):
        if j:
            s=p.m.tick(U[ids,110+j],*s)
        path.append(s[0])
        if j in [0,10,20,50,100]:
            d=(s[0]-states[110+j][0][ids]).rad2deg()
            y=(d*mask).sum(1)
            if not j:
                initial=y
            add(job,name,j*10,angle=y,initial=initial,R=y/initial,other=(d*(1-finger)).abs().sum(1)/16,cost=cost)
    if job=='M' and tag!='pilot':
        for label,y in [(name,t.stack(path,1)),('natural',ref)]:
            if label=='natural':
                if name!='fixed':
                    continue
                y=t.stack([v[0][ids] for v in states[110:211]],1)
            y=y.rad2deg()
            add('N',label,1000,jump=y.diff(dim=1).abs().amax((1,2)),jerk=y.diff(n=3,dim=1).square().mean((1,2)).sqrt()*1e6)
a1,a2=hold(False,1.),hold(True,1.)
budget=t.minimum(a1[1],a2[1])
free('J','fixed',*a1)
free('J','learn',*a2)
if tag.startswith('FT'):
    import subprocess
    t.save(p.C.cpu(),out/'C.pt')
    long_path=out/'long.pt'
    for args in [['p8_long.py',sys.argv[2],str(long_path)],
                 ['p10j.py',str(out),sys.argv[2],str(long_path)],
                 ['p10j_stats.py',str(out/'Jrev')]]:
        subprocess.run([sys.executable,'-u',*args],check=True)
    if int(sys.argv[3])==42:
        subprocess.run([sys.executable,'-u','p10j6.py',str(out),sys.argv[2],str(long_path)],check=True)
        subprocess.run([sys.executable,'-u','p10j6_stats.py',str(out)],check=True)
        for script in ['p10q.py','p10r.py']:
            subprocess.run([sys.executable,'-u',script,str(out),sys.argv[2],str(long_path)],check=True)
        subprocess.run([sys.executable,'qr_stats.py',str(out)],check=True)
        subprocess.run([sys.executable,'p10k_extra.py',str(out),sys.argv[2]],check=True)
if tag=='pilot' or int(sys.argv[3])==42:
    electrodes()
for i,(name,res) in enumerate(zip(['fixed','learn'],[a1,a2])):
    s,c=hold(i,budget)
    print('M',name,(c-budget).abs().max().item())
    assert (c-budget).abs().max()<1e-4
    free('M',name,s,c)
for name in ['stop','undo','closed']:
    s=states[60]
    for j in range(1,151):
        s=p.m.tick(U[:,60+j],*s)
        base=states[60+j][0]
        if j<=50:
            s,_=p.change(s,(np.pi/12*min(1,j/10)+base-s[0])*(p.eye[5]+p.eye[9]))
        elif name!='stop':
            if j<=60:
                s,_=p.change(s,(base-s[0])*p.eye[4:8].sum(0))
            if name=='closed':
                s,_=p.change(s,(np.pi/12+base-s[0])*p.eye[9])
        if j in [50,60,70,100,150]:
            d=(s[0]-base).rad2deg()
            if j==50:
                initial=d[:,9]
            add('L',name,(j-50)*10,index_abs=d[:,5].abs(),middle=d[:,9]/initial,rest=d[:,[0,1,2,3,*range(12,20)]].abs().mean(1))
scores=pd.concat(rows)
scores['user']=df.user.values[scores.id]
scores['state']=df.state.values[scores.id]
if tag!='pilot':
    dyn=scores[(scores.job=='M')&(scores.state=='dynamic')].copy()
    dyn.job='K'
    scores=pd.concat([scores,dyn])
    latency=[]
    raw=load('P7/test.pt')[1][0]
    mean=t.tensor(stats['mean']).float()
    std=t.tensor(stats['std']).float()
    nat=tuple(v[:1] for v in states[60])
    ctrl=tuple(v[200:201] for v in start)
    g,h,r=p.params(z,'FG',f[200:201])
    finger1=finger[200:201]
    memory=goal[:1]*mask[200:201]
    for j in range(150):
        t.cuda.synchronize()
        begin=time.perf_counter()
        inp=((raw[1219+20*j:3011+20*j]-mean)/std).T[None].contiguous().cuda()
        v=net.encode_drives(inp)[:,0]
        fb=ctrl[0]-(1-g)*finger1*(ctrl[0]-nat[0])
        nat=p.m.tick(v,*nat)
        ctrl=p.tick(ctrl,v,fb)
        d=(ctrl[0]-nat[0])*finger1
        memory=r*memory+(1-r)*d
        ctrl,_=p.change(ctrl,h*(memory-d))
        ctrl[0].cpu()
        latency.append((time.perf_counter()-begin)*1000)
    pd.DataFrame(dict(ms=latency[20:])).to_csv(out/'O.csv',index=False)
scores.to_csv(out/'scores.csv',index=False)
print(out,len(scores))
