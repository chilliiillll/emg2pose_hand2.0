import math
import sys
import torch as t
import pandas as pd
from phase_c import inverse


def progress(method,x):
    if method in 'BE':
        return x
    if method=='C':
        return (1-math.cos(math.pi*x))/2
    if method=='D':
        return x**3*(10-15*x+6*x*x)
    raise ValueError(method)


def restore(state,natural,alpha,finger=1):
    start = 256+106*finger
    h = state[1].clone()
    s = slice(start,start+106)
    h[:,s] = t.lerp(h[:,s],natural[1][:,s],alpha)
    return state[0],h


@t.no_grad()
def run(amp):
    data = load(out/'G7'/f'F_local_{amp}.pt')
    nat = im = initial
    trace = []
    for j in range(100):
        v = u[:,j]
        nat = tick(nat,v)
        pred = tick(im,v)
        x = (j+1)/100
        goal = nat[0]-math.radians(amp)*x*x*(3-2*x)
        dl = sum(inverse(m,std,f,goal[:,k]-pred[0][:,k],0)
                 for f,k in [(1,5),(2,9)])
        im = tick(im,v,dl=dl)
        trace.append(im[0])
    t.testing.assert_close(t.stack(trace,1).cpu(),data['q'][3],atol=1e-4,rtol=1e-4)
    q,h = [{0:a,3:b} for a,b in zip(nat,im)]
    assert ((q[3]-q[0]).rad2deg()[:,[5,9]]+amp).abs().max()<=.5
    settings = [('A',1)]+[(k,n) for k in 'BCDE' for n in (5,10,20,30,50)]
    count = len(settings)
    def batch(x):
        return x.repeat(count,1)
    state = batch(q[3]),batch(h[3])
    natural = q[0],h[0]
    hist = [state[0]]
    remaining = state[0].new_ones(count*200,1)
    for j in range(50):
        v = u[:,100+j]
        nxt = tick(natural,v)
        def step(a):
            z = restore(state,(None,batch(natural[1])),a)
            pred = tick(z,batch(v))
            err = nxt[0][:,9].repeat(count)-math.radians(amp)-pred[0][:,9]
            return tick(z,batch(v),dl=inverse(m,std,2,err,0))
        desired = [0 if j>=n else 1-progress(k,(j+1)/n) if k!='A' else 0
                   for k,n in settings]
        alpha = (1-remaining.new_tensor(desired).repeat_interleave(200)[:,None] /
                 remaining.clamp_min(1e-8)).clamp(0,1)*(remaining>0)
        # Search actual next-frame angle, including natural motion.
        # At the deadline the scheduled alpha must consume the residual.
        adaptive = t.tensor([k == 'E' and j+1 < n for k,n in settings],
                            device=device).repeat_interleave(200)[:,None]
        best = t.zeros_like(alpha)
        distance = t.full_like(alpha,t.inf)
        for r in range(9):
            a = alpha*(1-r/8)
            jump = (step(a)[0][:,5:6]-state[0][:,5:6]).abs().rad2deg()
            use = (distance>1) & (jump<distance)
            best = t.where(use,a,best)
            distance = t.minimum(distance,jump)
        alpha = t.where(adaptive,best,alpha)
        if j:
            alpha[:200] = 0
        remaining *= 1-alpha
        state = step(alpha)
        natural = nxt
        hist.append(state[0])
    y = t.stack(hist,1).view(count,200,51,20).rad2deg().cpu()
    # Only score against the offline M branch after rollout.
    d = y-data['curves'][7,:,:51].cpu()
    jump = y[:,:,:,5].diff(dim=2).abs().amax(2)
    metrics = dict(err200=d[:,:,20,5].abs(),err500=d[:,:,50,5].abs(),
                   retained=(data['curves'][6,:,50,9].cpu()-y[:,:,50,9])*100/amp,
                   spill=d[:,:,1:,[0,1,2,3,*range(12,20)]].square().mean((2,3)).sqrt(),
                   jump=jump,over1=(jump>1).float(),hit=(d[:,:,50,5].abs()<=1).float(),
                   remaining=remaining.cpu().reshape(count,200))
    for i,(k,n) in enumerate(settings):
        a = pd.DataFrame({key:value[i].numpy() for key,value in metrics.items()})
        a['id'] = range(200)
        a['case'] = ['original']*100+['heldout']*100
        a['method'],a['ms'],a['amp'] = k,n*10,amp
        yield a


if __name__=='__main__':
    t.cuda.set_device(int(sys.argv[2]))
    from control46 import out,load,device,tick,m,u,initial
    std = load(out/'scale.pt').to(device)[316:].reshape(5,106)
    dest = out/'G8'
    dest.mkdir(exist_ok=True)
    df = pd.concat([a for amp in (5,10,20) for a in run(amp)])
    assert len(df)==12600 and not df.isna().any().any()
    df.to_csv(dest/'cases.csv',index=False)
    df.groupby(['amp','case','method','ms']).mean(numeric_only=True).to_csv(dest/'summary.csv')
