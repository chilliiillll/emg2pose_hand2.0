from p10j import p,t,X,ids,base,ref,match,finger,mask,delta,df,f,folder,np,pd
P=folder/'QR'
P.mkdir(exist_ok=True)
rows=[]
def align(natural,reference):
    s=natural
    for _ in range(40):
        s,_=p.change(s,(reference[0]-s[0])*finger)
    return s
def peak(x):
    return x.abs().amax(1).rad2deg()
def natural(i):
    return tuple(v[ids] for v in base[i])
for amp in [-30,-20,-10,-5,5,10,20,30]:
    goal=X.new_full((1000,),amp)
    s,_=match(natural(0),0,goal)
    cost=goal*0
    for i in range(1,51):
        prev=s
        fb=s[0]-(s[0]-ref(i-1))*finger
        s=p.tick(s,X[ids,60+i],fb)
        v=(goal.deg2rad()[:,None]*mask-(s[0]-ref(i)))*finger
        scale=((1-cost).clamp_min(0)/(v@p.C).norm(dim=1).clamp_min(1e-8)).clamp_max(1)
        s,c=p.change(s,v*scale[:,None])
        cost+=c
    initial=delta(s,50)
    assert initial.abs().min()>1e-4
    for arm in ['R3','R5','R2']:
        a=prev if arm=='R5' else natural(49)
        if arm=='R3':
            a=align(a,prev)
        fb=a[0]-(a[0]-ref(49))*finger
        z=tuple(v.clone() for v in s) if arm=='R5' else align(p.tick(a,X[ids,110],fb),s)
        qerr=peak((s[0]-z[0])*finger)
        other=peak((s[0]-z[0])*(1-finger))
        speed=peak((s[0]-prev[0])-(z[0]-a[0]))*100
        hidden=(s[1]-z[1]).norm(dim=1)
        assert max(qerr.max(),other.max())<.001,(arm,qerr.max(),other.max())
        if arm!='R2':
            assert speed.max()<.1
        control=s
        for i in range(1,201):
            drive=X[ids,110+i]
            control=p.m.tick(drive,*control)
            z=p.m.tick(drive,*z)
            if arm=='R5':
                assert t.equal(control[0],z[0]) and t.equal(control[1],z[1])
            if i in [1,10,20,50,100,200]:
                y=delta(control,50+i)
                b=delta(z,50+i)
                vals=t.stack([qerr,other,speed,hidden,initial,y/initial,b/initial,(y-b)/initial,(y-b).abs()],1)
                frame=pd.DataFrame(vals.cpu().numpy(),columns='qerr other speed hidden initial J4 R gap abs_deg'.split())
                rows.append(frame.assign(arm=arm,ms=i*10,amp=amp,id=ids.cpu().numpy(),finger=f.cpu().numpy()))
    print(amp)
d=pd.concat(rows)
d['user']=df.user.values[d.id]
d.to_csv(P/'R.csv',index=False)
print(d.groupby('arm')[['qerr','other','speed']].max())
print(d.query('ms==1000').groupby('arm')[['hidden','J4','R','gap','abs_deg']].mean())
