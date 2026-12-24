from p8_m import t,load,Path
from gleval import Decoder
import pandas as pd
import numpy as np
P=Path("P10")
t.set_num_threads(10)
m=Decoder().cuda().eval().requires_grad_(False)
m.load_state_dict(load("glmd/evaluation/locked.pt")["model"])
C=load("P8/GLMD.pt")[0].cuda()
W=t.cat([C.new_zeros(256,20),t.block_diag(*m.out_w.unbind())])
J=[2,5,9,13,17]
eye=t.eye(20,device="cuda")

def tick(s,x,feedback):
    q,h=s
    g=m.global_cell(t.cat([x,feedback],1),h[:,:256])
    m.mode='global_fixed'
    out=m.tick(x,q,t.cat([g,h[:,256:]],1))
    m.mode='normal'
    return out

def prepare(split):
    global U,base
    x,q=[a.cuda() for a in load('P8/'+split+'.pt')]
    s=q,q.new_zeros(len(q),786)
    base=[]
    for i,u in enumerate(x[:,:161].unbind(1)):
        s=m.tick(u,*s)
        if i>=60:
            base.append(s)
    U=x[:,61:161]
    t.testing.assert_close(tick(base[0],U[:,0],base[0][0]),base[1])

def change(s,d):
    q,h=s
    z=(h+d@C).clamp(-1,1)
    return (q+(z-h)@W,z),(z-h).norm(dim=1)

def start(ids,k,goal):
    mask=eye[k]
    s=tuple(a[ids] for a in base[0])
    for _ in range(20):
        s,_=change(s,mask*(goal-(s[0]-base[0][0][ids])))
    return s

def rollout(ids,k,goal,gate,gain,scope='finger',steps=100,track=False,retain=1.):
    mask=eye[k]
    finger=(t.arange(20,device='cuda')[None,:]//4==k[:,None]//4).float()
    target=mask*goal
    s=start(ids,k,goal)
    delta=s[0]-base[0][0][ids]
    assert ((delta-target)*mask).abs().max().rad2deg()<.01
    mem=target
    cost=goal[:,0]*0
    loss=0
    history=[]
    nat=base[0][0][ids],base[0][1][ids]
    mae=0
    for j in range(1,steps+1):
        x=U[ids,j-1]
        if track:
            nat=tick(nat,x,nat[0]*gate)
            s=tick(s,x,s[0]*gate)
            ref=nat[0]
            mae=mae+(ref-truth[ids,61+j]).abs().mean(1)
        else:
            fb=s[0]-(1-gate)*delta*(mask if scope=='joint' else finger)
            s=tick(s,x,fb)
            ref=base[j][0][ids]
        if j<=50:
            mem=retain*mem+(1-retain)*(s[0]-ref)*finger
            update=(mem-(s[0]-ref))*finger*gain
            norm=(update@C).norm(dim=1).clamp_min(1e-8)
            scale=((1-cost).clamp_min(0)/norm).clamp_max(1)
            s,c=change(s,update*scale[:,None])
            cost=cost+c
        delta=s[0]-ref
        error=((delta-target)*finger).square().sum(1)
        other=(delta*(1-finger)).abs().sum(1)/16
        if t.is_grad_enabled():
            loss=loss+(error+10*(delta*(1-finger)).square().sum(1)).mean()
        elif j in (10,20,50,100):
            a=(delta*mask).sum(1)
            history.append(t.stack([a/goal[:,0],other.rad2deg(),cost,error.sqrt().rad2deg(),
                                    ((a-goal[:,0]).abs().rad2deg()<=2).float(),
                                    mae.rad2deg()/j if track else a*0],1))
    if t.is_grad_enabled():
        return loss/steps+.001*cost.mean()
    return t.stack(history,1)

def params(z,mode,f):
    gate=z[f,:1].sigmoid() if mode in ('F','FG') else 1.
    gain=z[f,1:5].sigmoid().repeat(1,5) if mode in ('G','FG') else 0.
    retain=(z[f,5:]+3).sigmoid().repeat(1,5) if mode in ('G','FG') else 1.
    return gate,gain,retain

def train(seed=42):
    prepare('train')
    fitted={}
    for mode in ['F','G','FG']:
        t.manual_seed(seed)
        z=t.nn.Parameter(t.zeros(5,9,device='cuda'))
        opt=t.optim.Adam([z],lr=.15)
        for i in range(48):
            ids=t.randint(len(U),(128,),device='cuda')
            f=t.randint(5,(128,),device='cuda')
            goal=t.randint(1,7,(128,1),device='cuda').float()*5
            goal*=2*t.randint(2,(128,1),device='cuda')-1
            opt.zero_grad(set_to_none=True)
            g,h,r=params(z,mode,f)
            loss=rollout(ids,t.tensor(J,device='cuda')[f],goal.deg2rad(),g,h,steps=20,retain=r)
            loss.backward()
            opt.step()
        print(mode,loss.item(),z.sigmoid().mean(0))
        fitted[mode]=z.detach().cpu()
    t.save(fitted,P/'fitted.pt')

@t.no_grad()
def evaluate():
    global truth
    prepare('test')
    truth=load(P/'truth.pt').cuda()
    ids=t.arange(200,device='cuda').repeat(5)
    f=t.arange(5,device='cuda').repeat_interleave(200)
    k=t.tensor(J,device='cuda')[f]
    goal=U.new_full((1000,1),15.).deg2rad()
    runs=[]
    for g in [0,.25,.5,.75,1]:
        runs.extend([(f'gate{g}',g,0.,'finger',False),(f'raw{g}',g,0.,'finger',True),
                     (f'hold{g}',g,.25,'finger',False)])
    runs.append(('joint',0.,0.,'joint',False))
    decay={}
    for name,z in load(P/'fitted.pt').items():
        g,h,decay[name]=params(z.cuda(),name,f)
        runs.append((name,g,h,'finger',False))
    runs.append(('strong',0.,1.,'finger',False))
    rows=[]
    for name,g,h,scope,track in runs:
        y=rollout(ids,k,goal,g,h,scope,track=track,retain=decay.get(name,1.))
        assert y[:,:,2].max()<1.00001
        assert t.isfinite(y).all()
        if name=='gate0':
            assert y[:,:,1].max()<.0001
        if name=='gate1':
            check=y
        if name=='raw1':
            t.testing.assert_close(y[:,:,:5],check[:,:,:5],atol=1e-4,rtol=1e-4)
        df=pd.DataFrame(y.cpu().reshape(-1,6).numpy(),columns='R other cost error hit mae'.split())
        if not track:
            df.mae=np.nan
        rows.append(df.assign(arm=name,id=ids.cpu().numpy().repeat(4),finger=f.cpu().numpy().repeat(4),
                              ms=np.tile([100,200,500,1000],1000)))
        print(name,y.mean(0)[-1].tolist())
    pd.concat(rows).to_csv(P/'scores.csv',index=False)
if __name__=='__main__':
    train()
    evaluate()
