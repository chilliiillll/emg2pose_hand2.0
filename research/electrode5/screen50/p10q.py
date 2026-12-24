import p10j as j
from p10j import t,p,np,pd,load,X,Q,ids,mask,finger
from gltrain import GRU512
import hashlib
P=j.folder/'QR'
P.mkdir(exist_ok=True)
assert hashlib.sha256(j.Path('glmd/B1/best.pt').read_bytes()).hexdigest()=='13671ad6757f74f83d14cb5107edccba034475b22f8ca76beb2fc1d4d93187e5'
b=GRU512().cuda().eval().requires_grad_(False)
b.load_state_dict(load('glmd/B1/best.pt')['model'])
W=b.head.weight.T
def tick(x,fb,h):
    h=b.cell(t.cat([x,fb],1),h)
    return b.head(h),h
def natural(x,q):
    h=q.new_zeros(len(q),512)
    states=[]
    for i,v in enumerate(x.unbind(1)):
        q,h=tick(v,q,h)
        if i>=60:
            states.append((q,h))
    return states
base=natural(X,Q)
if j.formal:
    train=natural(*[v.cuda() for v in load(j.folder/'train.pt')])
    A=t.cat([s[1] for s in train]).double().var(0)[:,None]*W.double()
    C=(A@t.linalg.pinv(W.double().T@A)).float().T
else:
    C=load('P8/B1.pt')[0].cuda()
rows=[]
basis=t.stack([t.linalg.qr(W[:,j.finger[200*i]==0].double(),mode='reduced').Q.float() for i in range(5)])
for model in ['B1','GLMD','once','every','bounded']:
    local=model=='GLMD'
    refs=j.base if local else base
    for sign in [-1,1]:
        goal=X.new_full((1000,),15.*sign)
        s=tuple(a[ids] for a in refs[0])
        start=s[1]
        if local:
            s,_=j.match(s,0,goal)
        else:
            for _ in range(30):
                diff=goal.deg2rad()[:,None]-(s[0]-refs[0][0][ids])
                h=(s[1]+(mask*diff)@C).clamp(-1,1)
                s=b.head(h),h
        initial=(s[1]-start).norm(dim=1)
        init=s
        for g in ([0,.25,.5,.75,1] if model in ['B1','GLMD'] else [0]):
            s=init
            cost=goal*0
            for i in range(201):
                if i:
                    fb=s[0]-(1-g)*finger*d
                    x=X[ids,60+i]
                    s=p.tick(s,x,fb) if local else tick(x,fb,s[1])
                pre=((s[0]-refs[i][0][ids])*(1-finger)).abs().sum(1).rad2deg()/16
                if model in ['every','bounded'] or (model=='once' and i==0):
                    h0=refs[i][1][ids]
                    residual=(s[1]-h0).view(5,200,512)
                    z=s[1]-((residual@basis)@basis.transpose(1,2)).flatten(0,1)
                    if model=='bounded':
                        if i==0:
                            for _ in range(15):
                                z=z.clamp(-1,1)
                                z=z+(goal.deg2rad()[:,None]*mask-(b.head(z)-refs[i][0][ids]))@C
                        else:
                            for _ in range(5):
                                z=z.clamp(-1,1)
                                u=(z-h0).view(5,200,512)
                                z=z-((u@basis)@basis.transpose(1,2)).flatten(0,1)
                        z=z.clamp(-1,1)
                    cost=cost+(z-s[1]).norm(dim=1)
                    s=b.head(z),z
                d=s[0]-refs[i][0][ids]
                if i in [0,1,10,20,50,100,200]:
                    y=d.rad2deg()
                    target=(y*mask).sum(1)
                    if not i:
                        release=target
                        if model in ['GLMD','B1','bounded']:
                            assert (target-goal).abs().max()<.001
                    values=t.stack([target/release,(y*(1-finger)).abs().sum(1)/16,initial,cost,pre,release,s[1].abs().amax(1)],1)
                    frame=pd.DataFrame(values.cpu().numpy(),columns=['R','other','initial','cost','pre','release','maxh'])
                    rows.append(frame.assign(model=model,gate=g,amp=15*sign,ms=i*10,id=ids.cpu().numpy(),finger=j.f.cpu().numpy()))
    print(model)
d=pd.concat(rows)
d['user']=j.df.user.values[d.id]
assert np.isfinite(d.R).all()
d.to_csv(P/'Q.csv',index=False)
print(d.query('ms==1000').groupby(['model','gate'])[['R','other','cost']].mean())
