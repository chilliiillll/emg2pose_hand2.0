import sys
import p10 as p
from p10 import t,load,Path,pd,np
t.set_grad_enabled(False)
formal=len(sys.argv)>1
folder=Path(sys.argv[1]) if formal else Path('Plus/pilot')
P=folder/'Jrev'
P.mkdir(exist_ok=True)
if formal:
    weights=load(sys.argv[2])['model']
    p.m.load_state_dict({k[8:]:v for k,v in weights.items() if k.startswith('decoder.')})
    p.W=t.cat([p.C.new_zeros(256,20),t.block_diag(*p.m.out_w.unbind())])
    p.C=load(folder/'C.pt').cuda()
z=load((folder if formal else p.P)/'fitted.pt')['FG'].cuda()
X,Q,length=load(Path(sys.argv[3]) if formal else 'P8/extra/long.pt')
assert length.min()>=311
X=X.cuda()
Q=Q.cuda()
df=pd.read_csv('P8/test.csv')
assert df.groupby('user').size().eq(10).all()
s=Q,Q.new_zeros(200,786)
base=[]
for i,x in enumerate(X[:,:311].unbind(1)):
    s=p.m.tick(x,*s)
    if i>=60:
        base.append(s)
ids=t.arange(200,device='cuda').repeat(5)
f=t.arange(5,device='cuda').repeat_interleave(200)
k=t.tensor(p.J,device='cuda')[f]
mask=p.eye[k]
finger=(t.arange(20,device='cuda')[None,:]//4==f[:,None]).float()
def ref(i):
    return base[i][0][ids]
def delta(s,i):
    return ((s[0]-ref(i))*mask).sum(1).rad2deg()
def match(s,i,y):
    before=s[1]
    for _ in range(30):
        s,_=p.change(s,mask*(y-delta(s,i)).deg2rad()[:,None])
    assert (delta(s,i)-y).abs().max()<.001
    return s,(s[1]-before).norm(dim=1)

def intervention(mode,start,goal,limit=1.):
    s=start
    g,h,r=p.params(z,'FG',f) if mode==5 else (float(mode in [0,2]),1.,1.)
    mem=mask*goal.deg2rad()[:,None]
    path=[delta(s,0)]
    costs=[goal*0]
    for i in range(1,51):
        d=s[0]-ref(i-1)
        s=p.tick(s,X[ids,60+i],s[0]-(1-g)*finger*d)
        c=costs[-1]
        if mode:
            d=s[0]-ref(i)
            mem=r*mem+(1-r)*d*finger
            v=(mem-d)*finger*h
            norm=(v@p.C).norm(dim=1).clamp_min(1e-8)
            s,dc=p.change(s,v*((limit-c).clamp_min(0)/norm).clamp_max(1)[:,None])
            c=c+dc
        path.append(delta(s,i))
        costs.append(c)
    return s,t.stack(path,1),t.stack(costs,1)

rows=[]
def record(label,result,initial_cost,tail_cost,goal):
    s,path,cost=result
    ys=[path]
    other=[]
    for i in range(50,251):
        if i>50:
            u=X[ids,60+i]
            if label=='J3':
                fb=s[0]-finger*(s[0]-ref(i-1))
                s=p.tick(s,u,fb)
            else:
                s=p.m.tick(u,*s)
            ys.append(delta(s,i)[:,None])
        other.append(((s[0]-ref(i))*(1-finger)).abs().sum(1).rad2deg()/16)
    y=t.cat(ys,1)
    leak=t.stack(other,1)
    assert t.isfinite(y).all()
    last=((cost.diff(dim=1)>1e-6)*t.arange(1,51,device='cuda')).amax(1)
    if label in ('J1','J2m'):
        last=t.where(tail_cost>1e-6,50,last)
    end=t.where(cost>=1-1e-6,t.arange(51,device='cuda'),51).amin(1)
    index=t.arange(len(y),device='cuda')
    data=dict(last_ms=last*10,exhaust_ms=t.where(end==51,-1,end*10),last_angle=y[index,last],
              cost=cost[:,-1],injection=initial_cost,calibration=tail_cost,release=y[:,50])
    for j in (10,20,50,100,200):
        data[f'y{10*j}']=y[:,50+j]
        data[f'other{10*j}']=leak[:,j]
        data[f'last_y{10*j}']=y[index,last+j]
    frame=pd.DataFrame({k:v.cpu().numpy() for k,v in data.items()})
    frame['arm']=label
    frame['amp']=goal.cpu().numpy()
    frame['id']=ids.cpu().numpy()
    frame['finger']=f.cpu().numpy()
    frame['user']=df.user.values[frame.id]
    frame['state']=df.state.values[frame.id]
    frame['generalization']=df.generalization.values[frame.id]
    rows.append(frame)
    np.savez(P/f'{label}_{int(goal[0])}.npz',angle=y.cpu().numpy(),cost=cost.cpu().numpy(),other=leak.cpu().numpy())

if __name__=='__main__':
    amplitudes=[-30,-20,-10,-5,5,10,20,30]
else:
    amplitudes=[]
for amp in amplitudes:
    goal=X.new_full((1000,),amp)
    start,c=match(tuple(v[ids] for v in base[0]),0,goal)
    zero=goal*0
    fixed=intervention(4,start,goal)
    target=fixed[1][:,-1]
    for label in ('J4','J3'):
        record(label,fixed,c,zero,goal)
    s,fee=match(tuple(v[ids] for v in base[50]),50,target)
    y=X.new_zeros(1000,51)
    y[:,50]=delta(s,50)
    record('J1',(s,y,t.zeros_like(y)),zero,fee,goal)
    ordinary=intervention(2,start,goal)
    record('J2',ordinary,c,zero,goal)
    s,fee=match(ordinary[0],50,target)
    y=ordinary[1].clone()
    y[:,50]=delta(s,50)
    record('J2m',(s,y,ordinary[2]),c,fee,goal)
    for arm in (0,5):
        record(f'J{arm}',intervention(arm,start,goal),c,zero,goal)
    print(amp,len(rows))
if rows:
    pd.concat(rows).to_csv(P/'samples.csv',index=False)
