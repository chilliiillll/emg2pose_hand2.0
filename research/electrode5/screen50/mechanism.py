import sys
import pandas as pd
from control46 import m,t,initial,tick,u,refs,meta,out,load

dest=out.parent/'D'
seen={a['user'] for a in meta[:100]}


def g11():
    rows=[]
    for f,k in enumerate([2,5,9,13,17]):
        sl=slice(256+106*f,362+106*f)
        w=m.out_w[f].double()
        def project(x):
            return (x.double()@(t.eye(106,dtype=t.double)-w@t.linalg.pinv(w))).float()
        h=initial[1][:100].clone().requires_grad_()
        s=initial[0][:100],h
        for j in range(10):
            s=tick(s,u[:100,j])
        grad=t.autograd.grad(s[0][:,k].sum(),h)[0].mean(0)
        def unit(x):
            return t.nn.functional.normalize(x,dim=-1)
        q,h=[x[100:] for x in initial]
        edits=t.zeros(4,*h.shape)
        edits[1,:,sl]=unit(project(grad[sl]))
        edits[2,:,:256]=unit(grad[:256])
        edits[3,:,sl]=unit(project(t.randn(100,106)))
        # Common norm avoids any clipping that could break the null constraint.
        room=(1-h*edits.sign())/edits.abs().clamp_min(1e-9)
        norm=room.amin((0,2)).clamp(0,1)*.999
        edits*=norm[None,:,None]
        dq=(edits[:,:,sl]@m.out_w[f]).rad2deg()
        assert dq.abs().max()<1e-4 and (h+edits).abs().max()<=1.000001
        s=q.repeat(4,1),(h+edits).flatten(0,1)
        for j in range(50):
            s=tick(s,u[100:,j].repeat(4,1))
            if j+1 in [10,20,50]:
                y=s[0].view(4,100,20)
                d=(y-y[:1]).rad2deg()
                for a,label in enumerate('ABCD'):
                    for i in range(100):
                        rows.append([k,label,i+100,meta[i+100]['user'] not in seen,
                            10*(j+1),float(edits[a,i].norm()),float(dq[a,i].abs().max()),
                            float(d[a,i,k]),float(d[a,i,k]>0),float(d[a,i].norm())])
        print('joint',k,'max instantaneous deg',dq.abs().max().item())
    df=pd.DataFrame(rows,columns='joint arm id unseen ms norm immediate signed positive total'.split())
    df.to_csv(dest/'G11.csv',index=False)
    print(df.groupby(['arm','ms'])[['norm','signed','positive','total']].mean())


if sys.argv[2]=='G11':
    g11()

if sys.argv[2]=='budget':
    unseen=[i for i,x in enumerate(meta) if x['user'] not in seen]
    print('unseen records',len(unseen),'users',len({meta[i]['user'] for i in unseen}))
    for job in ['G10','G11','G8b']:
        if job=='G10':
            df=pd.concat([pd.read_csv(p).assign(arm=p.stem) for p in (out/job).glob('*.csv')])
            assert len(df)==40000
        else:
            df=pd.read_csv(dest/f'{job}.csv')
        df=df[df.id.isin(unseen)]
        df.groupby(['arm']+{'G10':[],'G11':['ms'],'G8b':['amp']}[job]).mean(numeric_only=True).to_csv(dest/f'{job}_unseen.csv')
    rows=[]
    for p in sorted(out.glob('G5_*.pt')):
        _,j,mode,single,n,start=p.stem.split('_')
        if int(start)<100:continue
        a=load(p)
        vals=a['metrics'].reshape(-1,4,10)
        b=vals[t.arange(len(vals)),vals[:,:,0].argmin(1)]
        rows.append(pd.DataFrame(dict(mode=mode,single=single,n=int(n),
            amp=a['target'][::4].abs(),hit=(b[:,1]<=.5).float(),usage=b[:,3]/3,
            near_cap=(b[:,3]>=2.97).float(),spill=b[:,2])))
    df=pd.concat(rows)
    assert len(df)==192000
    print(df.groupby(['mode','single'])[['hit','usage','near_cap']].mean())
    df.groupby(['mode','single','n','amp']).mean().to_csv(dest/'budget.csv')
    for job in ('G4','G6_paths'):
        df=pd.read_csv(out/'CPU'/f'{job}.csv')
        print(df[df['case']=='heldout'].round(3).to_string(index=False))

def recovery(amp):
    from g8 import restore,progress
    from phase_c import inverse
    import math
    std=load(out/'scale.pt')[316:].reshape(5,106)
    nat=im=initial
    a=math.radians(amp)
    def edit(f,e):
        return inverse(m,std,f,e,0)
    for j in range(100):
        v=u[:,j]
        nat=tick(nat,v)
        x=(j+1)/100
        err=nat[0]-tick(im,v)[0]-a*x*x*(3-2*x)
        im=tick(im,v,dl=edit(1,err[:,5])+edit(2,err[:,9]))
    cache=load(out/'G7'/f'F_local_{amp}.pt')
    t.testing.assert_close(im[0],cache['q'][3,:,-1],atol=.0001,rtol=.0001)
    for arm in 'ABCDE':
        n,s=nat,im
        remain=t.ones(200,1)
        history=[s[0]]
        for j in range(50):
            v=u[:,100+j]
            nxt=tick(n,v)
            x=min(1,(j+1)/30)
            def step(alpha):
                z=restore(s,n,alpha)
                error=nxt[0]-tick(z,v)[0]
                delta=edit(2,error[:,9]-a)
                if arm=='C':
                    delta.zero_()
                if arm=='D' and j<30:
                    delta+=edit(1,error[:,5]-a*(1-progress('D',x)))
                return tick(z,v,dl=delta)
            if arm in 'ACE':
                alpha=(1-(1-x)/remain.clamp_min(1e-8)).clamp(0,1)*(remain>0)
                if arm=='E':
                    alpha=(remain>0).float()
                best=t.zeros_like(alpha)
                distance=t.full_like(alpha,t.inf)
                for r in range(9):
                    frac=alpha*(1-r/8) if arm!='E' else alpha*([1,.5,.25,.125,.0625,.03125,.015625,.0078125,0][r])
                    jump=(step(frac)[0][:,5:6]-s[0][:,5:6]).abs().rad2deg()
                    best=t.where((distance>1)&(jump<distance),frac,best)
                    distance=t.minimum(distance,jump)
                remain*=1-best
                s=step(best)
            else:
                s=step(float(arm=='B' and j==29))
            y=s[0].clone()
            if arm=='B' and j<29:
                y[:,4:8]=t.lerp(y[:,4:8],nxt[0][:,4:8],progress('D',x))
            history.append(y)
            n=nxt
        y=t.stack(history,1).rad2deg()
        d=y-cache['curves'][7,:,:51]
        e=d[:,:,5].abs()
        tail=e[:,30:]
        z=y[:,:,5]
        jump=z.diff(dim=1).abs().amax(1)
        df=pd.DataFrame(dict(err500=e[:,-1],retained=(cache['curves'][6,:,50,9]-y[:,-1,9])*100/amp,
            spill=d[:,1:,[0,1,2,3,*range(12,20)]].square().mean((1,2)).sqrt(),
            speed=jump*100,acc=z.diff(n=2,dim=1).abs().amax(1)*1e4,
            jerk=z.diff(n=3,dim=1).abs().amax(1)*1e6,jump=jump,
            rebound=(tail-tail.cummin(1).values).amax(1)))
        df['amp'],df['arm'],df['id']=amp,arm,range(200)
        df['case']=[r['case'] for r in meta]
        df['unseen']=[r['user'] not in seen for r in meta]
        yield df


if sys.argv[2]=='G8b':
    df=pd.concat([x for a in (5,10,20) for x in recovery(a)])
    assert len(df)==3000 and not df.isna().any().any()
    df.to_csv(dest/'G8b.csv',index=False)
    groups=df.groupby(['case','amp','arm'])
    summary=groups.mean(numeric_only=True)
    summary['p95']=groups.jump.quantile(.95)
    summary.to_csv(dest/'G8b_summary.csv')
    print(summary.loc['heldout',10,:].to_string())
