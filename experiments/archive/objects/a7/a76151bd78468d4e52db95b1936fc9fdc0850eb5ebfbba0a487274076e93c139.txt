import sys,time,csv,json
sys.path[:0]=['../e2e896','../']
from base import *
import numpy as np
import torch as t
t.set_num_threads(1)
out=Path('glmd')
states=load('formal_reach/states.pt')
q=t.stack([s[4] for s in states])
x=t.stack([s[3] for s in states])
def init(name):
    if name=='896':
        ck=t.load(next(Path('../e2e896/checkpoints').glob('best*.ckpt')),map_location='cpu',weights_only=False)
        model=CNNHand(**ck['hyper_parameters']['config']['model'])
        model.load_state_dict({k.removeprefix('model.'):v for k,v in ck['state_dict'].items()})
        model.share_patches=True
        stats=ck['normalization']
    else:
        model=net()
        model.decoder.load_state_dict(load('C1-best.pt'))
        stats=json.loads(Path('../gru/normalization.json').read_text())
    model.eval().requires_grad_(False)
    z=(x-t.tensor(stats['mean']).float())/t.tensor(stats['std']).float()
    z=z[:,-4200-model.history_samples:].transpose(1,2).contiguous()
    u=t.cat([model._encode_windows(b) for b in z.split(2)])
    warm=model.decoder(u[:,:61],q)
    cache=t.stack([load(f'formal_reach/{name}-{r}-base.pt')['u'] for r in range(2)],1).flatten(0,1)
    print(name,'drive check',float((u[:,60:]-cache).abs().max()),flush=True)
    assert (u[:,60:]-cache).abs().max()<.005
    return model.decoder,cache,warm['angles'][:,-1],warm['final_hidden']
def rep(s,n):return tuple(v.repeat_interleave(n,0) for v in s)
def step(s,v):
    o=dec(v[:,None].expand(-1,2,-1),s[0],hidden=s[1])
    return o['angles'][:,-1],o['final_hidden']
def predict(s,v,n):
    for _ in range(n):s=step(s,v)
    return s[0].rad2deg()
def jac(s,v,n):
    y=predict(s,v,n)
    eps=t.where(v>.5,-.005,.005)
    probes=v[:,None]+t.eye(40)*eps[:,None]
    J=(predict(rep(s,40),probes.flatten(0,1),n).reshape(-1,40,20)-y[:,None])/eps[:,:,None]
    return y,J
with (out/'D2b.csv').open('w') as f:
    w=csv.writer(f)
    w.writerow(['model','ms','sign','norm','target','spill'])
    for name in ['896','C1']:
        dec,u,a,b=init(name)
        state=(a,b)
        for n in [10,20,50]:
            v=u[:,:n+1]
            d=t.zeros_like(v[:,0],requires_grad=True)
            def run(delta):
                return dec((v+delta[:,None]).clamp(0,1),a,hidden=b)['angles'][:,-1].rad2deg()
            y=run(d)
            g=t.autograd.grad(y[:,5].sum(),d)[0]
            for sign in [-1,1]:
                vec=sign*t.nn.functional.normalize(g)
                lo=t.zeros(100,1)
                hi=t.ones_like(lo)
                for _ in range(20):
                    scale=(lo+hi)/2
                    norm=((v[:,:n]+(scale*vec)[:,None]).clamp(0,1)-v[:,:n]).norm(dim=2).square().mean(1,keepdim=True).sqrt()
                    lo,hi=t.where(norm<.05,scale,lo),t.where(norm>=.05,scale,hi)
                assert (norm-.05).abs().max()<.00001
                z=run(scale*vec)-y.detach()
                w.writerow([name,10*n,sign,float(norm.mean()),float(sign*z[:,5].mean()),float(t.cat([z[:,:5],z[:,6:]],1).square().mean(1).sqrt().mean())])
def roll(n,penalty,size):
    nat=st=rep((a[:size],b[:size]),2)
    sign=t.tensor([-30.,30.]).repeat(size)
    times=[]
    errors=[]
    for j in range(100):
        tick=time.perf_counter()
        v=u[:size,j].repeat_interleave(2,0)
        goal=predict(nat,v,n)
        f=min(1,(j+n)/100)
        goal[:,5]+=sign*f*f*(3-2*f)
        y,J=jac(st,v,n)
        reg=t.full((20,),penalty)
        reg[5]=.005
        d=J@t.linalg.solve(J.transpose(1,2)@J+t.diag(reg),(goal-y).unsqueeze(2))
        st=step(st,(v+d.squeeze(2).clamp(-.25,.25)).clamp(0,1))
        nat=step(nat,v)
        times.append(1000*(time.perf_counter()-tick))
        errors.append((st[0]-nat[0]).rad2deg())
    z=t.stack(errors,1)
    return (z[:,-1,5]-sign).abs().numpy(),t.cat([z[:,:,:5],z[:,:,6:]],2).square().mean((1,2)).sqrt().numpy(),times
with (out/'D11_12.csv').open('w') as f:
    w=csv.writer(f)
    w.writerow(['ms','reg','mae','hit','spill','pairs','base_spill','paired_spill','p95_ms'])
    for n in (1,3,5,10):
        for penalty in (50.,10.,2.):
            e,s,_=roll(n,penalty,100)
            if penalty==50:base=(e,s)
            ok=(e<=.5)&(base[0]<=.5)
            ts=roll(n,penalty,1)[2]
            row=[10*n,penalty,e.mean(),(e<=.5).mean(),s.mean(),ok.sum(),base[1][ok].mean() if ok.any() else None,s[ok].mean() if ok.any() else None,np.percentile(ts,95)]
            w.writerow(row)
            f.flush()
            print(row,flush=True)
