import sys
import os
from pathlib import Path
import torch as t
from torch.nn import functional as F
from glmd_v2 import Controller,JOINTS
from gltrain import dataset

rank=int(sys.argv[1])
t.cuda.set_device(int(sys.argv[2]))
from control46 import tick,m,load,out
t.manual_seed(42)
dest=out/f'Local{rank}'
dest.mkdir(exist_ok=True)
data=dataset('train',False)
Path(os.environ['GL_READY']).touch()
print('indexed',len(data))
net=Controller(m,load(out/'scale.pt').cuda(),rank,False).cuda()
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
state=t.zeros(B,20+786,device='cuda')
natural=t.zeros_like(state)
last=t.zeros_like(state[:,:20])


def block():
    q,h=state.split([20,786],1)
    n=natural.split([20,786],1)
    prev=last
    loss=0
    for j in range(10):
        u=drive[:,j]
        n=tick(n,u)
        err=n[0][idx,joint]+goals[:,j]-tick((q,h),u)[0][idx,joint]
        local=h[:,256:].reshape(B,5,106)
        features=t.cat([q,q-prev,h[:,:256],local[idx,finger],mask,
                        goals[:,j:j+1],err[:,None]],1)
        z=net.net(features)[:,:rank]+F.pad((err/net.gain[finger])[:,None],(0,rank-1))
        edit=t.bmm(z[:,None],F.normalize(net.axes,dim=-1)[finger]).squeeze(1)
        edit=edit/(edit.norm(dim=1,keepdim=True)/3).clamp_min(1)
        dl=(mask[:,:,None]*(edit*net.scale[finger])[:,None]).flatten(1)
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
            state.copy_(t.cat(tick(state.split([20,786],1),sample[:,j,:40]),1))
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
                rank=rank,backbone=46),dest/'next.pt')
    (dest/'next.pt').replace(dest/'last.pt')
