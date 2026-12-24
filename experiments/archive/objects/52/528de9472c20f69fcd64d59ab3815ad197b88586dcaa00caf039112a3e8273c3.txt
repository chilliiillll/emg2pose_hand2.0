"""B1 rank-four hidden-state editing."""
import sys, os, subprocess, threading
from pathlib import Path
sys.path[:0]=['../e2e896','..']
import torch as t
from torch import nn
from torch.nn import functional as F
from gltrain import GRU512, dataset, load
JOINTS=(2,5,9,13,17)
rank=4
dest=Path('glmd/B1/Local4')
dest.mkdir(exist_ok=True)
t.manual_seed(42)
ck=load('glmd/B1/best.pt')
m=GRU512().cuda().eval().requires_grad_(False)
m.load_state_dict(ck['model'])
print('frozen B1',ck['epoch'],os.getpid())
stop=threading.Event()
def keep():
    a=t.ones(2048,2048,device='cuda')
    stream=t.cuda.Stream()
    t.cuda.synchronize()
    with t.cuda.stream(stream):
        while not stop.is_set():
            for _ in range(64):
                t.mm(a,a)
            stream.synchronize()
            stop.wait(.02)
worker=threading.Thread(target=keep)
worker.start()
try:
    data=dataset('train',False)
    t.cuda.synchronize()
finally:
    stop.set()
    worker.join()
print('indexed',len(data),'keepalive stopped')

def tick(s,v,dl=None):
    q,h=s
    h=m.cell(t.cat([v,q],1),h)
    if dl is not None:
        h=(h+dl).clamp(-1,1)
    return m.head(h),h

pairs=[load(f'glmd/evaluation/896{i}.pt') for i in range(100)]
q=t.stack([q for v,q in pairs]).cuda()
s=q,q.new_zeros(len(q),512)
hs=[]
for j,v in enumerate(t.stack([v[:211] for v,q in pairs]).cuda().unbind(1)):
    s=tick(s,v)
    if j>=60:
        hs.append(s[1])
scale=t.cat(hs).std(0).clamp_min(1e-5)
net=nn.Module()
net.register_buffer('scale',scale.expand(5,-1).clone())
jac=m.head.weight[list(JOINTS)]*scale
net.register_buffer('gain',jac.norm(dim=1).clamp_min(1e-6))
axes=t.randn(5,4,512,device='cuda')
axes[:,0]=jac
net.axes=nn.Parameter(F.normalize(axes,dim=-1))
net.net=nn.Sequential(nn.Linear(559,128),nn.SiLU(),nn.Linear(128,4)).cuda()
nn.init.zeros_(net.net[-1].weight)
nn.init.zeros_(net.net[-1].bias)
opt=t.optim.AdamW(net.parameters(),lr=.0005,fused=True)
first=0
if (dest/'last.pt').exists():
    ck=load(dest/'last.pt')
    net.load_state_dict(ck['net'])
    opt.load_state_dict(ck['opt'])
    first=ck['epoch']
B=1024
idx=t.arange(B,device='cuda')
finger=idx%5
joint=t.tensor(JOINTS,device='cuda')[finger]
mask=F.one_hot(finger,5).float()
keys=F.one_hot(joint,20).float()
drive=t.empty(B,10,40,device='cuda')
goals=t.empty(B,10,device='cuda')
state=t.zeros(B,20+512,device='cuda')
natural=t.zeros_like(state)
last=t.zeros_like(state[:,:20])


def block():
    q,h=state.split([20,512],1)
    n=natural.split([20,512],1)
    prev=last
    loss=0
    for j in range(10):
        u=drive[:,j]
        n=tick(n,u)
        err=n[0][idx,joint]+goals[:,j]-tick((q,h),u)[0][idx,joint]
        features=t.cat([q,q-prev,h,mask,
                        goals[:,j:j+1],err[:,None]],1)
        z=net.net(features)[:,:rank]+F.pad((err/net.gain[finger])[:,None],(0,rank-1))
        edit=t.bmm(z[:,None],F.normalize(net.axes,dim=-1)[finger]).squeeze(1)
        edit=edit/(edit.norm(dim=1,keepdim=True)/3).clamp_min(1)
        dl=edit*net.scale[finger]
        prev=q
        q,h=tick((q,h),u,dl=dl)
        d=(q-n[0]-keys*goals[:,j:j+1]).rad2deg()
        loss=loss+d[idx,joint].square().mean()+((1-keys)*d.square()).sum(1).mean()/19
        loss=loss+.01*edit.square().sum(1).mean()
    loss=loss/10
    loss.backward()
    return loss.detach(),t.cat([q,h],1).detach(),t.cat(n,1),prev.detach()


drive.copy_(data[:B,:10,:40])
goals.fill_(.1)
state[:,:20]=data[:B,0,40:]
natural.copy_(state)
for _ in range(3):
    opt.zero_grad(set_to_none=True)
    expected=block()
grads=[p.grad.clone() for p in net.parameters()]
opt.zero_grad(set_to_none=True)
graph=t.cuda.CUDAGraph()
with t.cuda.graph(graph):
    result=block()
graph.replay()
graph.replay()
t.testing.assert_close(result,expected)
for p,g in zip(net.parameters(),grads):
    t.testing.assert_close(p.grad,g)
print('graph verified',rank)
for epoch in range(first,20):
    t.manual_seed(42+epoch)
    order=t.randperm(len(data),device='cuda')
    order=t.cat([order,order[:(-len(order))%B]])
    reach=[10,20,50,100][epoch%4]
    hold=[50,100,200][epoch%3]
    x=(t.arange(1,reach+hold+1,device='cuda')/reach).clamp_max(1)
    curve=x**3*(10-15*x+6*x*x)
    total=0
    for i,ids in enumerate(order.split(B)):
        sample=data[ids]
        state.zero_()
        state[:,:20]=sample[:,0,40:]
        for j in range(60):
            state.copy_(t.cat(tick(state.split([20,512],1),sample[:,j,:40]),1))
        natural.copy_(state)
        last.copy_(state[:,:20])
        amp=(5+25*t.rand(B,device='cuda'))*t.randn(B,device='cuda').sign()
        target=amp.deg2rad()[:,None]*curve
        for j in range(0,reach+hold,10):
            drive.copy_(sample[:,60+j:70+j,:40])
            goals.copy_(target[:,j:j+10])
            graph.replay()
            t.nn.utils.clip_grad_norm_(net.parameters(),1,error_if_nonfinite=True)
            opt.step()
            state.copy_(result[1])
            natural.copy_(result[2])
            last.copy_(result[3])
            total=total+result[0]
        if i%10==0:
            print(epoch+1,i,float(total)*10/(reach+hold)/(i+1))
    assert all(p.grad is None for p in m.parameters())
    t.save(dict(epoch=epoch+1,net=net.state_dict(),opt=opt.state_dict(),
                rank=rank,backbone='B1'),dest/'next.pt')
    (dest/'next.pt').replace(dest/'last.pt')
