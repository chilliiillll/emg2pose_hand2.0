from p11_cd import *
from p6 import official
from p6b_eval import predict
from torch import nn
def reference(name):
    if name=='official':
        m=official()
        _,x,q=load('P7/test.pt')
        angles=t.cat([predict(m,None,a.cuda(),b.cuda()) for a,b in zip(x.split(8),q.split(8))])
        return nn.functional.interpolate(angles.transpose(1,2),4201,mode='linear',align_corners=False).transpose(1,2)[:,1220:4020:20].rad2deg()
    root=P/'H'/seed/name
    x,q=[a.cuda() for a in load(root/'test.pt')]
    m=(Decoder() if name=='FT1' else GRU512()).cuda().eval()
    m.load_state_dict(load(root/'decoder.pt'))
    h=q.new_zeros(len(q),786 if name=='FT1' else 512)
    path=[]
    for v in x[:,:200].unbind(1):
        if name=='FT1':
            q,h=m.tick(v,q,h)
        else:
            h=m.cell(t.cat([v,q],1),h)
            q=m.head(h)
        path.append(q)
    return t.stack(path[60:],1).rad2deg()

def fit():
    t.manual_seed(42)
    _,_,q=load('P7/train.pt')
    q=q.cuda().rad2deg()
    net=nn.Sequential(nn.Linear(4,32),nn.SiLU(),nn.Linear(32,1),nn.Sigmoid()).cuda()
    opt=t.optim.AdamW(net.parameters(),lr=.008)
    with t.enable_grad():
        for _ in range(400):
            n=1024
            a=q[t.randint(len(q),(n,),device='cuda'),t.randint(2,(n,),device='cuda')*4+5]
            goal=t.empty_like(a).uniform_(-30,30)
            prior=t.empty_like(a).uniform_(-30,30)
            e=goal-prior
            gain=net(t.stack([a,goal,prior,e],1)/30).flatten()
            loss=((e*(1-gain))/30).square().mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
    t.save(net.state_dict(),dest/'I3b.pt')
    return net.eval()
def overlay(nat,net,active,latch=False):
    y=[]
    prior=amp[:,None].expand(-1,2)*0
    for j in range(140):
        target=amp*smooth((j+1)/10)
        goal=t.stack([target*(1 if j<10 else 1-smooth((j-9)/30)),target],1)
        a=nat[ids,j]
        if net is not None:
            gain=net(t.stack([a[:,[5,9]],goal,prior,goal-prior],2)/30).squeeze(2)
            edit=prior+gain*(goal-prior)
        else:
            edit=goal
        if j>=40:edit[:,0]=0
        if not active and j>=10:edit[:,1]=prior[:,1] if latch else 0
        prior=edit
        out=a.clone()
        out[:,[5,9]]+=edit
        y.append(out-a)
    return t.stack(y,1)
net=fit()
records=[]
for name,key in [('official','I1'),('B1','I2'),('FT1','I3')]:
    nat=reference(name)
    assert nat.shape==(200,140,20) and t.isfinite(nat).all()
    for active in [True,False]:
        for arm in ([key,'I3b'] if name=='FT1' else [key]):
            y=overlay(nat,net if arm=='I3b' else None,active)
            records.append(score(y,name,arm,active,amp*0))
        if name=='FT1' and not active:
            y=overlay(nat,net,False,True)
            records.append(score(y,name,'I3b_latch',False,amp*0))
for active in [True,False]:
    for name,label in [('B1','I4'),('FT1','I5')]:
        frame=evaluate(name,'isolate',active,project=name=='B1')
        records.append(frame.assign(mode=label))
    frame=evaluate('FT1','isolate',active,reset=True)
    records.append(frame.assign(mode='I5_reset'))
d=pd.concat(records)
assert len(d)==24000 and np.isfinite(d.m1100).all()
d.to_csv(dest/'I.csv',index=False)
print(d.groupby(['mode','active'])[['dual','success','m1100','r600','spill600']].mean().round(6))
