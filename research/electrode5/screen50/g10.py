import torch as t
import pandas as pd
import glmd_v2 as v
from phase_c import inverse

t.cuda.set_device(1)
import control46 as c
for key in ('initial','refs','tick','u','device','m','load','out'):
    setattr(v,key,getattr(c,key))
dest=c.out/'G10'
dest.mkdir(exist_ok=True)
scale=c.load(c.out/'scale.pt').cuda()
amps=t.tensor([-30,-20,-10,-5,5,10,20,30],device='cuda').deg2rad()
print('user overlap',len(set(x['user'] for x in c.meta[:100]) &
                         set(x['user'] for x in c.meta[100:])))


def analytic(state,velocity,f,target,error):
    return None,inverse(c.m,scale[316:].view(5,106),f,error),error*0


def fit(label,k):
    t.manual_seed(42)
    net=v.Controller(c.m,scale,k,False).cuda()
    if label=='B':
        return net
    if label=='C' and k in (4,8):
        net.load_state_dict(c.load(c.out/'V2'/f'k{k}_global0.pt')['controller'])
        return net
    if label=='D':
        net.axes.requires_grad_(False)
    if label=='E':
        net.analytic=False
    if label=='F':
        with t.no_grad():
            net.axes.copy_(t.nn.functional.normalize(t.randn(net.axes.shape,device='cuda',
                generator=t.Generator(device='cuda').manual_seed(101)),dim=-1))
    opt=t.optim.AdamW(net.parameters(),lr=.0005)
    for i in range(250):
        ids=t.randint(100,(256,),device='cuda')
        y=amps[t.randint(8,(256,),device='cuda')]
        opt.zero_grad(set_to_none=True)
        loss,_=v.rollout(net,i%5,ids,y)
        loss.backward()
        t.nn.utils.clip_grad_norm_(net.parameters(),1,error_if_nonfinite=True)
        opt.step()
        if i%50==0:
            print(label,k,i,loss.item())
    t.save(net.state_dict(),dest/f'{label}{k}.pt')
    return net


ids=t.arange(100,200,device='cuda').repeat_interleave(8)
for label,k in [('A',0),('B',4),('C',4),('C',8),('D',4),('E',4),('F',4),
                ('C',1),('C',2),('C',106)]:
    ctrl=analytic if label=='A' else fit(label,k)
    with t.no_grad():
        scores=t.cat([v.rollout(ctrl,f,ids,amps.repeat(100))[1] for f in range(5)])
        assert t.isfinite(scores).all()
        df=pd.DataFrame(scores.cpu().numpy(),columns=['hit','hold','spill','release','jump'])
        print(label,k,df.mean().to_dict())
        df['joint']=[j for j in v.JOINTS for _ in range(800)]
        df['id']=ids.repeat(5).cpu().numpy()
        df['amp']=amps.rad2deg().round().repeat(500).cpu().numpy()
        df.to_csv(dest/f'{label}{k}.csv',index=False)
