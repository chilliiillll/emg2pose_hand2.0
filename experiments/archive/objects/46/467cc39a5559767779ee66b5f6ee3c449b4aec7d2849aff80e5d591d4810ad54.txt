import sys,time
from pathlib import Path
import torch as t
import torch.nn.functional as F
import pandas as pd
import numpy as np
from p6b_eval import network,load,save,items,segments,drives
from gleval import Decoder
from gltrain import dataset
from glmd_v2 import JOINTS

def step(m,s,u):
    q,h=s
    if isinstance(m,Decoder):
        return m.tick(u,q,h)
    h=m.cell(t.cat([u,q],1),h)
    return m.head(h),h

def output(m,h):
    if isinstance(m,Decoder):
        l=h[:,256:].reshape(-1,5,106).transpose(0,1)
        return t.baddbmm(m.out_b,l,m.out_w).transpose(0,1).flatten(1)
    return m.head(h)

def warm(m,x):
    s=x[:,0,40:],x.new_zeros(len(x),786 if isinstance(m,Decoder) else 512)
    for j in range(60):
        s=step(m,s,x[:,j,:40])
    return s

class Policy(t.nn.Module):
    def __init__(self,local):
        super().__init__()
        self.local=local
        ck=load('glmd/control46/Local4/last.pt' if local else 'glmd/B1/Local4/last.pt')
        assert ck['epoch']==20
        w=ck['net']
        for key in ('axes','scale','gain'):
            self.register_buffer(key,w[key])
        self.net=t.nn.Sequential(t.nn.Linear(409 if local else 559,128),t.nn.SiLU(),t.nn.Linear(128,4))
        self.net.load_state_dict({k[4:]:v[:4] if k.startswith('net.2') else v
                                   for k,v in w.items() if k.startswith('net.')})
        self.requires_grad_(False)

    def forward(self,q,last,h,f,goal,error):
        one=F.one_hot(f,5).float()
        if self.local:
            l=h[:,256:].reshape(-1,5,106)
            h=t.cat([h[:,:256],l[t.arange(len(q),device=q.device),f]],1)
        z=self.net(t.cat([q,q-last,h,one,goal[:,None],error[:,None]],1))
        z=z+F.pad((error/self.gain[f])[:,None],(0,3))
        d=t.bmm(z[:,None],F.normalize(self.axes,dim=-1)[f]).squeeze(1)
        if self.local:
            d=F.pad((one[:,:,None]*d[:,None]).flatten(1),(256,0))
        return d

def edit(m,net,s,last,u,n,commands):
    q,h=step(m,s,u)
    d=0
    for f,k,goal in commands:
        e=(n[0]-q).gather(1,k[:,None]).flatten()+goal
        d=d+net(s[0],last,s[1],f,goal,e)
    d=d/(d.norm(dim=1,keepdim=True)/3).clamp_min(1)
    scale=F.pad(net.scale.flatten(),(256,0)) if net.local else net.scale[0]
    h=(h+d*scale).clamp(-1,1)
    return (output(m,h),h),d.square().sum(1)

def smooth(x):
    x=min(1.,x)
    return x**3*(10-15*x+6*x*x)


@t.no_grad()
def score(m,net,x,users):
    initial=warm(m,x)
    amp=x.new_tensor([-30,-20,-10,-5,5,10,20,30]).repeat(len(x))
    ids=t.arange(len(x),device=x.device).repeat_interleave(8)
    tables=[]
    for a,k in enumerate(JOINTS):
        for b in [-1]+[i for i in range(5) if i!=a]:
            s=n=tuple(z[ids] for z in initial)
            last=s[0]
            d=[]
            path=[last[:,k]]
            for j in range(510 if b<0 else 60):
                u=x[ids,60+j,:40]
                n=step(m,n,u)
                v=amp.deg2rad()*smooth((j+1)/10)
                cmd=[]
                if b>=0:
                    cmd.append((ids*0+b,ids*0+JOINTS[b],v))
                if b<0 or j<40:
                    factor=1 if b<0 or j<10 else 1-smooth((j-9)/30)
                    cmd.append((ids*0+a,ids*0+k,v*factor))
                prev=s[0]
                s,_=edit(m,net,s,last,u,n,cmd)
                last=prev
                path.append(s[0][:,k])
                d.append((s[0]-n[0]).rad2deg())
            d=t.stack(d,1)
            err=(d[:,9,k]-amp).abs()
            cols=[i for i in range(20) if i//4 not in (a,b)]
            r=dict(endpoint=err,hit=(err<=.5).float(),
                   spill=d[:,:,cols].square().mean((1,2)).sqrt())
            if b<0:
                r['strict']=((d[:,10:,k]-amp[:,None]).abs().amax(1)<=.5).float()
            else:
                dual=(err<=.5)&((d[:,9,JOINTS[b]]-amp).abs()<=.5)
                r.update(dual=dual.float(),residual=d[:,-1,k].abs(),
                         retained=100*d[:,-1,JOINTS[b]]/amp,
                         jump=t.stack(path,1)[:,10:].diff(dim=1).abs().amax(1).rad2deg(),
                         success=(dual&(d[:,-1,k].abs()<=1)&((d[:,-1,JOINTS[b]]-amp).abs()<=.5)).float())
            vals=t.stack(list(r.values()),1)
            assert t.isfinite(vals).all()
            df=pd.DataFrame(vals.cpu().numpy(),columns=r.keys())
            df['user']=np.repeat(users,8)
            df['finger'],df['other'],df['amp']=a,b,amp.cpu().numpy()
            tables.append(df)
    return pd.concat(tables)

@t.no_grad()
def latency(m,net,x):
    s=n=warm(m,x[:1])
    last=s[0]
    times=[]
    cmd=[(t.tensor([1],device=x.device),t.tensor([5],device=x.device),x.new_tensor([.17453]))]
    for i in range(120):
        t.cuda.synchronize()
        start=time.perf_counter()
        u=x[:1,60+i,:40]
        n=step(m,n,u)
        prev=s[0]
        s,_=edit(m,net,s,last,u,n,cmd)
        last=prev
        t.cuda.synchronize()
        times.append((time.perf_counter()-start)*1000)
    return times[20:]

def samples(m,stats,split):
    xs=[]
    users=[]
    seen=set()
    for rec,user in items(split):
        if user in seen:continue
        for _,x,y in segments(rec):
            if len(y)<571:continue
            u=drives(m,t.from_numpy(x[:13210]).cuda()[None],stats,571)
            xs.append(t.cat([u[0],t.from_numpy(y[:571]).cuda()],1))
            users.append(user)
            seen.add(user)
            break
        if len(xs)==100:break
    assert len(xs)==100
    return t.stack(xs),users

def mechanisms(m,ref,test,users):
    q,h=warm(m,test)
    rows=[]
    for f,k in enumerate(JOINTS):
        t.manual_seed(42+f)
        sl=slice(256+106*f,362+106*f)
        init=warm(m,ref)
        z=init[1].detach().requires_grad_()
        s=init[0],z
        for j in range(10):
            s=step(m,s,ref[:,60+j,:40])
        grad=t.autograd.grad(s[0][:,k].sum(),z)[0].mean(0)
        w=m.out_w[f].double()
        proj=(t.eye(106,device=w.device,dtype=w.dtype)-w@t.linalg.pinv(w)).float()
        d=t.zeros(3,*h.shape,device=h.device)
        d[0,:,sl]=F.normalize(grad[sl]@proj,dim=0)
        d[1,:,:256]=F.normalize(grad[:256],dim=0)
        d[2,:,sl]=F.normalize(t.randn_like(h[:,sl])@proj,dim=1)
        room=(1-h*d.sign())/d.abs().clamp_min(1e-9)
        d*=room.amin((0,2)).clamp(0,1)[None,:,None]*.999
        perturb=h.clone()
        perturb[:,sl]+=.1*F.normalize(t.randn_like(h[:,sl]),dim=1)
        reset=h.clone()
        reset[:,sl]=0
        for arm,hidden in zip(['base','perturb','zero','freeze','null','global','random'],
                              [h,perturb,reset,h,*d.add(h).unbind()]):
            m.mode=f if arm=='freeze' else 'normal'
            immediate=(output(m,hidden)-q).rad2deg().abs().amax(1)
            if arm in ('null','global','random'):
                assert immediate.max()<.001
            s=q,hidden
            ys=[]
            for j in range(50):
                s=step(m,s,test[:,60+j,:40])
                ys.append(s[0])
            m.mode='normal'
            y=t.stack(ys,1)
            if arm=='base':baseline=y
            delta=(y-baseline).rad2deg()
            frame=pd.DataFrame(delta.reshape(len(q),50,5,4).square().mean((1,3)).sqrt().cpu().numpy(),
                               columns=[f'rms{i}' for i in range(5)])
            frame['user'],frame['finger'],frame['arm']=users,f,arm
            frame['immediate']=immediate.cpu().numpy()
            frame['norm']=(hidden-h).norm(dim=1).cpu().numpy()
            for j in [10,20,50]:
                frame[f'deg{10*j}']=delta[:,j-1,k].cpu().numpy()
            rows.append(frame)
    return pd.concat(rows)

def run(name,run_dir):
    folder=run_dir/'evaluation'
    model,stats=network(name,run_dir)
    model.requires_grad_(False)
    m=model.decoder
    if name!='B1':
        m=Decoder().cuda().eval().requires_grad_(False)
        m.load_state_dict(model.decoder.state_dict())
    x,users=samples(model,stats,'test')
    if name!='B1':
        ref,_=samples(model,stats,'train')
        mechanisms(m,ref,x,users).to_csv(folder/f'{name}_mechanisms.csv',index=False)
    if name in ('GLMD','B1'):
        net=Policy(name=='GLMD').cuda().eval()
        df=score(m,net,x,users)
        df.to_csv(folder/f'{name}_control.csv',index=False)
        pd.Series(latency(m,net,x)).to_csv(folder/f'{name}_ms.csv',index=False)

def compare(folder):
    rng=np.random.default_rng(42)
    a,b=[pd.read_csv(folder/f'{name}_control.csv') for name in ['GLMD','B1']]
    keys=['user','finger','other','amp']
    pd.testing.assert_frame_equal(a[keys],b[keys])
    assert len(a)==20000
    rows=[]
    for paired,cols in [(False,['hit','endpoint','strict','spill']),
                        (True,['dual','success','residual','retained','spill'])]:
        u,v=[df[(df.other>=0)==paired].groupby('user')[cols].mean() for df in (a,b)]
        ids=rng.integers(len(u),size=(5000,len(u)))
        diff=(u-v).values[ids].mean(1)
        for j,key in enumerate(cols):
            rows.append([paired,key,u[key].mean(),v[key].mean(),*np.percentile(diff[:,j],[2.5,97.5])])
    pd.DataFrame(rows,columns=['dual','metric','GLMD','B1','low','high']).to_csv(folder/'control_ci.csv',index=False)
    for name,df in zip(['GLMD','B1'],[a,b]):
        print(name,'jump p95',df.jump.quantile(.95),'ms',pd.read_csv(folder/f'{name}_ms.csv').quantile([.5,.95]))

if __name__=='__main__':
    run_dir=Path(sys.argv[1])
    if sys.argv[2]=='summary':
        compare(run_dir/'evaluation')
    else:
        rank=int(sys.argv[2])
        t.cuda.set_device(rank)
        for name in [f'FT{rank+1}',('GLMD','B1')[rank]]:
            run(name,run_dir)
