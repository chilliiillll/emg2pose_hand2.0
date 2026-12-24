"""Frozen GLMD with a trainable low-rank controller. Angles in radians."""
import sys
import torch as t
from torch import nn
from torch.nn import functional as F
from g8 import restore, progress

JOINTS = (2,5,9,13,17)


class Controller(nn.Module):
    def __init__(self, model, scale, rank, coordinated):
        super().__init__()
        self.coordinated = coordinated
        self.analytic = True
        self.register_buffer('scale',scale[316:].reshape(5,106))
        self.register_buffer('global_scale',scale[60:316])
        jac = t.stack([model.out_w[i,:,j%4] for i,j in enumerate(JOINTS)])*self.scale
        self.register_buffer('gain',jac.norm(dim=1).clamp_min(1e-6))
        axes = t.randn(5,rank,106,device=scale.device)
        axes[:,0] = jac
        self.axes = nn.Parameter(F.normalize(axes,dim=-1))
        self.net = nn.Sequential(nn.Linear(40+256+106+5+2,128),nn.SiLU(),
                                 nn.Linear(128,rank+256))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self,state,velocity,f,target,error):
        q,h = state
        finger = q.new_zeros(len(q),5)
        finger[:,f] = 1
        features = t.cat([q,velocity,h[:,:256],h[:,256+106*f:362+106*f],
                          finger,target[:,None],error[:,None]],1)
        out = self.net(features)
        z = out[:,:-256]
        if self.analytic:
            z = z + F.pad((error/self.gain[f])[:,None],(0,self.axes.size(1)-1))
        edit = z @ F.normalize(self.axes[f],dim=1)
        edit = edit/(edit.norm(dim=1,keepdim=True)/3).clamp_min(1)
        g = .02*out[:,-256:].tanh() if self.coordinated else q.new_zeros(len(q),256)
        return g*self.global_scale,F.pad(edit*self.scale[f],(106*f,106*(4-f))),(
            edit.square().sum(1)+g.square().sum(1))


def rollout(net,f,ids,target):
    k = JOINTS[f]
    state = tuple(v[ids] for v in initial)
    last = state[0]
    errors, costs, other, jumps = [],[],[],[]
    for j in range(30):
        v = u[ids,j]
        natural = refs[ids,j,:20]
        prev = state[0]
        if j<20:
            goal = target*progress('D',min(1,(j+1)/10))
            error = natural[:,k]+goal-tick(state,v)[0][:,k]
            dg,dl,cost = net(state,prev-last,f,goal,error)
            state = tick(state,v,dh=dg,dl=dl)
            costs.append(cost)
        else:
            goal = target*progress('D',(29-j)/10)
            alpha = 1-progress('D',(29-j)/10)/progress('D',(30-j)/10)
            state = tick(restore(state,(None,refs[ids,j-1,20:]),alpha,f),v)
            jumps.append((state[0][:,k]-prev[:,k]).abs().rad2deg())
        last = prev
        d = (state[0]-natural).rad2deg()
        errors.append(d[:,k]-goal.rad2deg())
        other.append(t.cat([d[:,:k],d[:,k+1:]],1))
    e = t.stack(errors,1)
    spill = t.stack(other,1).square().mean((1,2))
    loss = (e[:,:10].square().mean()+e[:,10:20].square().mean()+spill.mean()
            +.2*(e[:,:20]*target.sign()[:,None]).relu().square().mean()
            +.01*t.stack(costs).mean()+.1*e[:,20:].square().mean())
    return loss,t.stack([(e[:,9].abs()<=.5).float(),e[:,10:20].abs().mean(1),
                         spill.sqrt(),e[:,-1].abs(),t.stack(jumps).amax(0)],1)


def train(rank, coordinated, steps):
    t.manual_seed(42)
    net = Controller(m,load(out/'scale.pt').to(device),rank,coordinated).to(device)
    opt = t.optim.AdamW(net.parameters(),lr=.0005)
    name = f'k{rank}_global{int(coordinated)}'
    for i in range(steps):
        ids = t.randint(100,(256,),device=device)
        target = amps[t.randint(8,(256,),device=device)]
        opt.zero_grad(set_to_none=True)
        loss,_ = rollout(net,i%5,ids,target)
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(),1,error_if_nonfinite=True)
        opt.step()
        if i%50==0:
            print(name,i,loss.item(),flush=True)
    assert all(p.grad is None for p in m.parameters())
    t.save(dict(epoch=46,rank=rank,coordinated=coordinated,steps=steps,
                controller=net.state_dict()),dest/f'{name}.pt')
    with t.no_grad():
        ids = t.arange(100,200,device=device).repeat_interleave(8)
        metrics = t.stack([rollout(net,f,ids,amps.repeat(100))[1] for f in range(5)])
        assert t.isfinite(metrics).all()
        df = pd.DataFrame(metrics.mean(1).cpu().numpy(),index=JOINTS,
                          columns=['hit','hold_mae','spill','release_mae','peak_jump'])
        df.to_csv(dest/f'{name}.csv',index_label='joint')
        print(name,df.mean(),flush=True)


if __name__=='__main__':
    t.cuda.set_device(int(sys.argv[2]))
    import pandas as pd
    from control46 import m,initial,u,refs,device,tick,load,out
    dest = out/'V2'
    dest.mkdir(exist_ok=True)
    amps = t.tensor([-30,-20,-10,-5,5,10,20,30],device=device).deg2rad()
    for coordinated in (False,True):
        train(int(sys.argv[1]),coordinated,250)
