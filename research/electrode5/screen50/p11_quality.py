import os,sys
os.environ.setdefault('CUDA_VISIBLE_DEVICES','1')
sys.path[:0]=['../e2e896','..','P6/upstream']
from p6b_control import t,load,Path,Decoder,smooth,output,pd,np
from emg2pose.kinematics import load_default_hand_model
from torch import nn
t.set_grad_enabled(False)
P=Path('P11')
seed=os.getenv('FINAL_SEED')
root=P/'H'/(seed or '42')/'FT1'
m=Decoder().cuda().eval()
m.load_state_dict(load(root/'decoder.pt'))
C=load(root/'C.pt').cuda()
x,q=[v.cuda() for v in load(root/'test.pt')]
net=nn.Sequential(nn.Linear(4,32),nn.SiLU(),nn.Linear(32,1),nn.Sigmoid()).cuda()
net.load_state_dict(load(P/'final'/seed/'I3b.pt' if seed and (P/'final'/seed/'I3b.pt').exists() else P/'I3b.pt'))
limits=load_default_hand_model().joint_limits[:20].cuda().rad2deg()
info=pd.read_csv('P7/test.csv')
ids=t.arange(200,device='cuda').repeat_interleave(8)
amp=x.new_tensor([-30,-20,-10,-5,5,10,20,30]).repeat(200)
s=q,x.new_zeros(200,786)
ref=[]
for v in x[:,:200].unbind(1):
    s=m.tick(v,*s)
    ref.append(s)
baseline=t.stack([v[0][ids] for v in ref[59:]],1).rad2deg()
rows=[]
def log(name,y,n,**kwargs):
    frame=pd.DataFrame({k:v.cpu().numpy() for k,v in kwargs.items()})
    rows.append(frame.assign(arm=name,pulse=n,id=ids.cpu().numpy(),amp=amp.cpu().numpy(),
        user=info.user.values[ids.cpu().numpy()],state=info.state.values[ids.cpu().numpy()]))
def outside(y):
    return (y<limits[:,0])|(y>limits[:,1])
def quality(name,y):
    delta=y-baseline
    target=y[:,:,[5,9]]
    spill=delta[:,1:61,[0,1,2,3,*range(12,20)]]
    bad=outside(y[:,1:])[:,:,[5,9]]
    fresh=bad&~outside(baseline[:,1:])[:,:,[5,9]]
    orig=outside(baseline[:,1:])[:,:,[5,9]]
    fixed=orig&~bad
    assert t.equal((bad.int()-orig.int()).sum((1,2)),(fresh.int()-fixed.int()).sum((1,2)))
    hits=(delta[:,10,[5,9]]-amp[:,None]).abs().amax(1)<=.5
    ok=hits&(delta[:,60,5].abs()<=1)&((delta[:,60,9]-amp).abs()<=.5)
    log(name,y,0,fixed=fixed.float().mean((1,2)),any_added=fresh.any(2).any(1).float(),
        success=ok.float(),jump=target.diff(dim=1).abs().amax((1,2)),
        jerk=target.diff(n=3,dim=1).square().mean((1,2)).sqrt()*1e6,
        edit_jerk=delta[:,:,[5,9]].diff(n=3,dim=1).square().mean((1,2)).sqrt()*1e6,
        out=bad.float().mean((1,2)),added=fresh.float().mean((1,2)),
        spill=spill.square().mean((1,2)).sqrt(),rebound=delta[:,40:61,5].abs().amax(1),
        middle=(delta[:,60,9]-amp).abs())
audit_dir=P/'final'/seed if seed else P/'transition'
audit_dir.mkdir(exist_ok=True)
if seed:
    # Learn monotone recovery increments by minimizing discrete jerk with stationary endpoints.
    with t.enable_grad():
        logits=t.zeros(30,device='cuda',requires_grad=True)
        opt=t.optim.Adam([logits],lr=.03)
        for _ in range(1500):
            curve=1-logits.softmax(0).cumsum(0)
            loss=t.cat([curve.new_ones(3),curve,curve.new_zeros(3)]).diff(n=3).square().sum()*1e6
            opt.zero_grad()
            loss.backward()
            opt.step()
    decay=1-logits.double().softmax(0).cumsum(0).float()
    assert decay[-1]==0 and (decay.diff()<=0).all()
    np.savetxt(audit_dir/'decay.csv',decay.cpu().numpy())
traces={'natural':baseline[:,:,[5,9]].cpu().numpy()}
quality('natural',baseline)
for n in [0,1,5]:
    for name in ['I3b','I3b_smooth','I5','I3b_latch' if n else 'I5_reset']+(['I3b_learned'] if seed else []):
        s=tuple(v[ids] for v in ref[59])
        prior=x.new_zeros(len(ids),2)
        path=[baseline[:,0]]
        for i in range(1,141):
            nat=baseline[:,i]
            a=amp*(1 if n else smooth(i/10))
            goal=t.stack([a*(1 if n or i<=10 else 1-smooth((i-10)/30)),a if not n else a*0],1)
            if name.startswith('I3b'):
                gain=net(t.stack([nat[:,[5,9]],goal,prior,goal-prior],2)/30).squeeze(2)
                edit=prior+gain*(goal-prior)
                if n and i>n:edit=prior if name=='I3b_latch' else prior*0
                if name in ('I3b_smooth','I3b_learned'):
                    end=n or 10
                    if i==end:
                        release=edit[:,0].clone()
                    elif i>end:
                        edit[:,0]=release*(1-smooth((i-end)/30))
                        if name=='I3b_learned':
                            edit[:,0]=release*decay[min(i-end,30)-1]
                if not n and i>40:edit[:,0]=0
                prior=edit
                y=nat.clone()
                y[:,[5,9]]+=edit
            else:
                if n and i>n:
                    m.mode='normal'
                    s=m.tick(x[ids,59+i],*s)
                else:
                    m.mode='global_fixed'
                    h=s[1].clone()
                    h[:,:256]=ref[59+i][1][ids,:256]
                    q,h=m.tick(x[ids,59+i],s[0],h)
                    e=t.zeros_like(q)
                    if n or i<=40:e[:,4:8]=(ref[59+i][0][ids]-q)[:,4:8]
                    if not n:e[:,8:12]=(ref[59+i][0][ids]-q)[:,8:12]
                    e[:,[5,9]]+=goal.deg2rad()
                    z=e@C
                    h=(h+z/(z.norm(dim=1,keepdim=True)/3).clamp_min(1)).clamp(-1,1)
                    if i==40 and name=='I5_reset':h[:,362:468]=ref[99][1][ids,362:468]
                    s=output(m,h),h
                y=s[0].rad2deg()
            path.append(y)
        y=t.stack(path,1)
        assert t.isfinite(y).all()
        if seed and not n:
            np.save(audit_dir/(name+'.npy'),y[7].cpu().numpy())
            np.save(audit_dir/'natural.npy',baseline[7].cpu().numpy())
        traces[f'{name}_{n}']=y[:,:,[5,9]].cpu().numpy()
        if not n:quality(name,y)
        else:
            delta=y-baseline
            init=delta[:,n,5]
            assert init.abs().min()>.01
            log(name,y,n,initial=init/amp,release_jump=(y[:,n+1,5]-y[:,n,5]).abs(),
                **{f'R{10*j}':delta[:,n+j,5]/init for j in [10,20,50,100]})
d=pd.concat(rows)
old=pd.read_csv(audit_dir/'I.csv' if seed and seed!='42' else P/'I.csv')
for name in ['I3b','I5','I5_reset']:
    v=old[(old['mode']==name)&old.active]
    r=d[(d.arm==name)&(d.pulse==0)]
    print(name,'mismatches',sum(v.success.values!=r.success.values))
    assert np.allclose(v.success.values,r.success.values)
d.to_csv(audit_dir/'quality.csv',index=False)
np.savez_compressed(audit_dir/'angles.npz',**traces)
if not seed and not (P/'quality.csv').exists():
    d[d.arm!='I3b_smooth'].to_csv(P/'quality.csv',index=False)
print(d[d.pulse==0].groupby('arm')[['success','jump','jerk','edit_jerk','out','added']].mean().to_string())
print(d[d.pulse>0].groupby(['arm','pulse'])[['initial','R100','R500','R1000','release_jump']].mean())
