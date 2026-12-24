from p8_m import *
from gleval import Decoder
import pandas as pd
import numpy as np
t.set_num_threads(10)
t.set_grad_enabled(False)
X,Q,length=load(P/'long.pt')
X,Q=X.cuda(),Q.cuda()
J=[2,5,9,13,17]
times=[10,20,50,100,200,500]
rows=[]
def step(s,x):
    q,h=s
    if b1:
        h=m.cell(t.cat([x,q],1),h)
        return m.head(h),h
    return m.tick(x,q,h)

def graph_step(s,x):
    q,h=[v.contiguous().clone() for v in s]
    u=x.contiguous().clone()
    expected=step((q,h),u)
    stream=t.cuda.Stream()
    stream.wait_stream(t.cuda.current_stream())
    with t.cuda.stream(stream):
        for _ in range(3):
            step((q,h),u)
    t.cuda.current_stream().wait_stream(stream)
    graph=t.cuda.CUDAGraph()
    with t.cuda.graph(graph):
        out=step((q,h),u)
    def replay(a,v):
        q.copy_(a[0])
        h.copy_(a[1])
        u.copy_(v)
        graph.replay()
        return out
    t.testing.assert_close(replay(s,x),expected,atol=0,rtol=0)
    return replay

def setup():
    global W,C,init,ref
    if b1:
        W=m.head.weight.T
    else:
        W=t.cat([X.new_zeros(256,20),t.block_diag(*m.out_w.unbind())])
        if hasattr(m,'inv'):
            W=W[:,m.inv]
    if seed:
        x,q=[a.cuda() for a in load('P8/train.pt')]
        s=q,q.new_zeros(len(q),len(W))
        hs=[]
        for j,u in enumerate(x.unbind(1)):
            s=step(s,u)
            if j>=60:
                hs.append(s[1])
        A=t.cat(hs).double().var(0).clamp_min(1e-10)[:,None]*W.double()
        C=(A@t.linalg.pinv(W.double().T@A)).float().T
    else:
        C=load(f'P8/{name}.pt')[0].cuda()
    s=Q,Q.new_zeros(len(Q),len(W))
    for x in X[:,:60].unbind(1):
        s=step(s,x)
    init=s
    ref=[]
    for x in X[:,60:60+(101 if seed else 505)].unbind(1):
        s=step(s,x)
        ref.append(s)

def trial(n):
    amps=[10] if seed else [5,10,20,30]
    specs=[(f,a) for f in range(5) for a in amps]
    N=len(specs)
    idx=t.tensor([J[f] for f,a in specs],device='cuda').repeat_interleave(200)
    goal=X.new_tensor([a for f,a in specs]).repeat_interleave(200)
    ids=t.arange(len(idx),device='cuda')
    direction=C[idx]
    s=tuple(a.repeat(N,1) for a in init)
    cost=0
    for j in range(n):
        q,h=step(s,X[:,60+j].repeat(N,1))
        err=goal.deg2rad()*((j+1)/n)-(q-ref[j][0].repeat(N,1))[ids,idx]
        # Monotone along the target readout because the inverse can have mixed signs only after weighting.
        lo,hi=t.zeros_like(err),err.abs()*32+1
        d=direction*err.sign()[:,None]
        w=W.T[idx]
        for _ in range(22):
            mid=(lo+hi)/2
            change=(((h+mid[:,None]*d).clamp(-1,1)-h)*w).sum(1)
            small=change*err.sign()<err.abs()
            lo,hi=t.where(small,mid,lo),t.where(small,hi,mid)
        z=(h+hi[:,None]*d).clamp(-1,1)
        cost=cost+(z-h).norm(dim=1)
        s=q+(z-h)@W,z
    replay=graph_step(s,X[:,60+n].repeat(N,1))
    mask=t.arange(20,device='cuda')[None,:]//4!=idx[:,None]//4
    for j in range(101 if seed else 501):
        if j:
            s=replay(s,X[:,59+n+j].repeat(N,1))
        if j in [0]+times:
            y=(s[0]-ref[n+j-1][0].repeat(N,1)).rad2deg()
            a=y[ids,idx]
            if not j:
                initial=a.clone()
            vals=t.stack([initial,cost,a,a/initial,(y.abs()*mask).sum(1)/16,(a<0).float()],1)
            df=pd.DataFrame(vals.cpu().numpy(),columns='initial cost angle R other reverse'.split())
            df['id']=np.tile(np.arange(200),N)
            df['valid']=np.tile((length>=60+n+j).numpy(),N)
            df['f'],df['amp']=np.repeat(specs,200,axis=0).T
            rows.append(df.assign(model=name,seed=seed,n=n,ms=j*10,val=val))
    print(name,seed,n,'max error',float((initial-goal).abs().max()))

if __name__=='__main__':
    mode=sys.argv[-1]
    for seed in ([42,43,44] if mode=='M' else [0]):
        for name in (kinds if seed else ['B1','GLMD']):
            b1=name=='B1'
            val=0
            if seed:
                m=make(name)
                weights,val=load(P/f'{name}{seed}.pt')
            else:
                m=(GRU512() if b1 else Decoder()).cuda()
                weights=load('glmd/B1/best.pt' if b1 else 'glmd/evaluation/locked.pt')['model']
            m.load_state_dict(weights)
            m.eval()
            setup()
            trial(1)
            if not seed:
                trial(5)
    pd.concat(rows).to_csv(P/('M.csv' if mode=='M' else 'J.csv'),index=False)
