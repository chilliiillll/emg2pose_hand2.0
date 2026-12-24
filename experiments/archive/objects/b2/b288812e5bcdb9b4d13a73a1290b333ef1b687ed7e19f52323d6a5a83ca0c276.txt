"""Match realized corrective cost including terminal alignment."""
import p10j as j
from p10j import t,pd,np,X,base,ids,delta,match,intervention
P=j.folder/'J6'
P.mkdir(exist_ok=True)
j.P=P
audit=[]
for amp in [-30,-20,-10,-5,5,10,20,30]:
    goal=X.new_full((1000,),amp)
    start,c=match(tuple(v[ids] for v in base[0]),0,goal)
    gated=intervention(4,start,goal)
    target=gated[1][:,-1]
    def run(mode,cap):
        s,y,cost=intervention(mode,start,goal,cap)
        if mode==4 and isinstance(cap,float) and cap==1.:
            t.testing.assert_close(y,gated[1],rtol=0,atol=0)
        s,fee=match(s,50,target)
        y[:,50]=delta(s,50)
        return cost[:,-1]+fee,(s,y,cost),fee
    modes=[2,4]
    high=[run(m,1.) for m in modes]
    budget=t.minimum(high[0][0],high[1][0])
    detail=dict(amp=amp,id=ids.cpu().numpy(),finger=j.f.cpu().numpy(),budget=budget.cpu().numpy())
    for i,m in enumerate(modes):
        lo=t.zeros_like(goal)
        hi=t.ones_like(goal)
        full=high[i][0]==budget
        for _ in range(18):
            mid=(lo+hi)/2
            actual=run(m,mid)[0]
            lo,hi=t.where(actual<budget,mid,lo),t.where(actual<budget,hi,mid)
        actual,res,fee=run(m,t.where(full,1.,(lo+hi)/2))
        detail[f'actual{m}']=actual.cpu().numpy()
        detail[f'original{m}']=high[i][0].cpu().numpy()
        for label in (['J2m'] if m==2 else ['J3','J4']):
            j.record(label,res,c,fee,goal)
    audit.append(pd.DataFrame(detail))
    print(amp,(abs(detail['actual2']-detail['actual4'])<1e-5).sum())
pd.concat(audit).to_csv(P/'audit.csv',index=False)
pd.concat(j.rows).to_csv(P/'samples.csv',index=False)
