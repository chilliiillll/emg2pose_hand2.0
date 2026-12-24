from four import *
from emg2pose_hand.constants import JOINT_NAMES
from collections import defaultdict
from scipy.stats import rankdata
from itertools import combinations
tables=defaultdict(list)
def emit(table,**kwargs):
    tables[table].append(kwargs)

def paired(key,x,unit="recording"):
    x=np.asarray(x,dtype=float)
    assert x.ndim==2 and x.shape[1]==5 and np.isfinite(x).all(),key
    n=len(x)
    rng=np.random.default_rng(42)
    b=np.concatenate([x[rng.integers(n,size=(50,n))].mean(1) for _ in range(40)])
    for i,j in combinations(range(5),2):
        lo,hi=np.quantile(b[:,j]-b[:,i],[.025,.975])
        emit("paired",metric=key,unit=unit,n=n,reference=names[i],model=names[j],mean=x[:,j].mean(),
             reference_mean=x[:,i].mean(),difference=(x[:,j]-x[:,i]).mean(),low=lo,high=hi)

def tracking():
    scores=[json.loads(Path("tracking896.json").read_text())]+[
        json.loads((Path("eval")/m/"tracking.json").read_text())["summary"] for m in names[1:]]
    for group in ("stage","user","user_stage"):
        users=[r[group]["per_user"] for r in scores]
        assert all(u.keys()==users[0].keys() for u in users)
        paired(group,[[u[k]["mae_deg"] for u in users] for k in users[0]],"user")

def corr(a,b):
    a=a-a.mean(-1,keepdims=True)
    b=b-b.mean(-1,keepdims=True)
    return (a*b).sum(-1)/np.maximum(np.linalg.norm(a,axis=-1)*np.linalg.norm(b,axis=-1),1e-12)

def clipping(cache,mix):
    manifest=json.loads((cache/"manifest.json").read_text())
    drives=[]
    for e in manifest["entries"]:
        if e["fold"]!="score":continue
        with np.load(cache/("%04d.npz"%e["id"])) as z:
            if len(z["lengths"]):
                drives.extend(a for a in np.split(z["drive"],np.cumsum(z["lengths"])[:-1]) if len(a)>20)
    a,b=[np.stack([drives[i][t:t+51] for i,t in mix[k]]) for k in ("anchors","source")]
    rates={}
    for v in set(np.linspace(0,1,11))|set(np.linspace(0,1,5)):
        x=a*(1-v)+b*v
        rates[v]=((x<0)|(x>1)).mean()
    return rates

def archive():
    metrics=defaultdict(list)
    for m in names:
        root=Path("eval")/m
        scan=np.load(root/"control2/gru_scan.npz")
        for t,J in zip([100,200,500],scan["J"].transpose(1,0,2,3)):
            s=np.linalg.svd(J.astype(float),compute_uv=False)
            p=s/s.sum(1,keepdims=True)
            a=J.reshape(len(J),-1)
            a=a/np.maximum(np.linalg.norm(a,axis=1,keepdims=True),1e-12)
            sim=a@a.T
            emit("jacobian",model=m,ms=t,rank_entropy=np.exp(-(p*np.log(p+1e-30)).sum(1)).mean(),
                 condition=np.median(s[:,0]/np.maximum(s[:,-1],1e-12)),cosine=sim[np.triu_indices(len(J),1)].mean())
            store(out/f"J_{m}_{t}.npz",singular=s,strength=np.linalg.norm(J,axis=1),
                  correlation=np.stack([np.corrcoef(j) for j in J]),similarity=sim,ids=scan["ids"])
        mix=np.load(root/"drive_ablation/gru_mix.npz")
        if m=="896":
            refs={k:mix[k] for k in ("anchors","source","joint","rec")}
            rates=clipping(root/"p0/drives",mix)
        else:
            for key,values in refs.items():np.testing.assert_array_equal(mix[key],values)
            if m=="C0":rates=clipping(next(Path("../gru/eval").glob("*/b_electrode/p0/drives")),mix)
        for n in [5,11]:
            z=np.load(root/f"curve{n}.npz")
            rec=z["rec"]
            np.testing.assert_array_equal(rec,refs["rec"])
            pred=z["pred"]
            for h,t in enumerate([100,200,500]):
                y=z["response"][:,:,h]
                dy=np.diff(y,axis=1)
                x=np.linspace(0,1,n)
                strict=(dy>0).all(1)
                plateau=(abs(dy[:,-1])<.01)&(abs(y[:,-1])>=.1)
                emit("strength",model=m,ms=t,levels=n,strict=strict.mean(),reverse=(dy<0).mean(),
                     spearman=corr(rankdata(y,axis=1),x).mean(),r2=(corr(y,x)**2).mean(),
                     plateau=plateau.mean(),full=y[:,-1].mean(),constant=(np.ptp(y,axis=1)==0).mean())
                diff=abs(pred[:,:,h]-pred[:,:1,h])
                other=(diff.sum(-1)-abs(y))/19
                for k,v in enumerate(x):
                    emit("curve",model=m,ms=t,alpha=v,levels=n,unseen=m.startswith(("C2","C3")) and v not in [0,.25,.5,.75,1],
                         target=y[:,k].mean(),other=other[:,k].mean(),outside_drive_range=rates[v])
                for key,val in dict(strict=strict,full=y[:,-1],hit=y[:,-1]>0,plateau=plateau).items():
                    metrics[f"U7_{n}_{t}_{key}"].append([val[rec==r].mean() for r in np.unique(rec)])
        rows=json.loads((root/"swap.json").read_text())["rows"]
        ids=[tuple(r[k] for k in ("file","run","frame","donor_run","donor_frame","joint","task","condition")) for r in rows]
        if m==names[0]:ref=ids
        assert ids==ref
        for task in sorted(set(r["task"] for r in rows)):
            for cond in ("donor","self","shuffled"):
                part=[r for r in rows if r["task"]==task and r["condition"]==cond]
                emit("swap",model=m,task=task,condition=cond,count=len(part),planned=1373 if task=="extension" else "")
                groups=defaultdict(list)
                for r in part:groups[r["file"]].append([r["target_deg"],r["hit"],r["other_deg"]])
                for k,val in zip(["target","hit","other"],np.array([np.mean(v,0) for v in groups.values()]).T):
                    metrics[f"swap_{task}_{cond}_{k}"].append(val)
    for k,v in metrics.items():paired(k,np.array(v).T)

def events(q,p,collect):
    err=abs(p-q)
    for a,b in [(1,None),(50,100),(300,500),(500,1000),(1000,2000),(2000,None)]:
        if len(q)>a:collect("mae_"+str(a),err[:,a:b].mean(2))
    if len(q)<21:return
    fe=[i for i,j in enumerate(JOINT_NAMES) if j.endswith("_FE")]
    d=q[20:]-q[:-20]
    j=np.array(fe)[abs(d[:,fe]).argmax(1)]
    val=d[np.arange(len(j)),j]
    hold=abs(val)<=2
    collect("hold",err[:,20:][:,hold].mean(2))
    collect("drift",abs(p[:,20:]-p[:,:-20])[:,hold].mean(2)*5)
    for sign,mode in [(-1,"ext"),(1,"flex")]:
        ii=np.flatnonzero(sign*val>=10)
        for ids in np.array_split(ii,1+len(ii)//4096):
            if not len(ids):continue
            target=j[ids]
            tt=ids[:,None]+np.arange(21)
            y=p[:,tt,target[:,None]]
            ref=q[tt,target[:,None]]
            peak=(sign*np.diff(y,axis=2)).max(2)/(sign*np.diff(ref,axis=1)).max(1)
            reached=sign*(y-y[:,:,:1])>=2
            detected=reached.any(2)
            metrics=dict(endpoint=abs(y[:,:,-1]-ref[:,-1]),peak=peak,miss=1-detected,
                         other=(err[:,ids+20].sum(2)-err[:,ids+20,target])/19,
                         delay=np.where(detected,10*(reached.argmax(2)-(sign*(ref-ref[:,:1])>=2).argmax(1)),np.nan))
            for h in (0,10,20):
                ok=ids+20+h<len(q)
                result=np.full_like(peak,np.nan)
                result[:,ok]=(p[:,ids[ok]+20+h,target[ok]]-y[:,ok,0])/val[ids[ok]]
                metrics["recovery_"+str(h*10)]=result
            for k in [-1,*np.unique(target)]:
                label="all" if k==-1 else JOINT_NAMES[k]
                for metric,v in metrics.items():
                    collect(f"{mode}_{label}_{metric}",v if k==-1 else v[:,target==k])

def control(Q,V,A,rec):
    for f,j in enumerate(joints):
        edges=np.percentile(Q[:,f],[5,33,67,95])
        emit("thresholds",finger=f,p05=edges[0],p33=edges[1],p67=edges[2],p95=edges[3])
        pose=np.digitize(Q[:,f],edges)
        speed=np.digitize(V[:,f],[-2,2])
        for h,t in enumerate([100,200,500,200,500]):
            duration=100 if h<3 else t
            for k,mapping in enumerate(["fixed","refit"]):
                for r,sign in enumerate([-1,1]):
                    a=A[:,:,k,r,f,h]
                    target=a[:,:,j]*sign
                    leak=abs(np.delete(a,np.s_[4*f:4*f+4],axis=-1))
                    dominant=target>leak.max(-1)
                    other=leak.mean(-1)
                    amp=np.linalg.norm(a,axis=-1)
                    unit=a/np.maximum(amp[:,:,None],1e-9)
                    for i,m in enumerate(names):
                        meta=dict(model=m,mapping=mapping,ms=t,duration_ms=duration,finger=f,sign=sign)
                        emit("matrix",**meta,**{f"finger{l}":abs(a[i,:,jj]).mean() for l,jj in enumerate(joints)})
                        for g,b in [(-1,-1)]+[(g,b) for g in range(5) for b in range(3)]:
                            w=np.ones(len(Q),bool) if g==-1 else (pose==g)&(speed==b)
                            n=int(w.sum())
                            if not n:continue
                            u=unit[i,w].astype(float)
                            cosine=((u.sum(0)**2).sum()-(u**2).sum())/(n*(n-1)) if n>1 else None
                            emit("U14",**meta,pose=g,motion=b,n=n,hit=(target[i,w]>0).mean(),
                                 target=target[i,w].mean(),sd=target[i,w].std(),cosine=cosine,
                                 dominant=dominant[i,w].mean(),other=other[i,w].mean(),
                                 energy=(a[i,w,4*f:4*f+4]**2).sum()/max((a[i,w]**2).sum(),1e-12))
                    for metric,v in dict(target=target,dominant=dominant,hit=target>0,other=other).items():
                        vals=np.array([np.bincount(rec,weights=row)/np.maximum(np.bincount(rec),1) for row in v])
                        paired(f"{mapping}_{f}_{sign}_{duration}_{t}_{metric}",vals[:,np.unique(rec)].T)

def summarize():
    metrics=defaultdict(list)
    poses=[];vel=[];ctrl=[];recs=[]
    for i,(r,_) in enumerate(items("test")[:4 if small else None]):
        sums=defaultdict(lambda:np.zeros(5))
        counts=defaultdict(lambda:np.zeros(5))
        def collect(key,v):
            if v.size:
                sums[key]+=np.nansum(v,axis=1,dtype=float)
                counts[key]+=np.isfinite(v).sum(1)
        with np.load(out/f"test{i}.npz") as z:
            assert str(z["session"])==r.filename
            for jj in range(int(z["count"])):
                j=str(jj)
                q=z["q"+j]
                events(q,z["pred"+j],collect)
                if "t"+j in z:
                    t=z["t"+j]
                    poses.append(q[t][:,joints]);vel.append((q[t]-q[t-20])[:,joints])
                    recs.extend([i]*len(t))
                    a=z["control"+j]
                    ctrl.append((a[:,:,1:]-a[:,:,:1]).reshape(5,len(t),2,2,5,5,20))
        for key,v in sums.items():
            if counts[key].min()>0:metrics[key].append(v/counts[key])
            for m,x,n in zip(names,v,counts[key]):
                emit("motion",session=r.filename,model=m,metric=key,n=n,value=x/n if n else None)
    for key,v in metrics.items():paired(key,v)
    control(np.concatenate(poses),np.concatenate(vel),np.concatenate(ctrl,axis=1),np.array(recs))

if __name__=="__main__":
    for rank in range(1,4):
        np.testing.assert_allclose(np.load(out/"maps0.npz")["maps"],np.load(out/f"maps{rank}.npz")["maps"],atol=1e-5)
    tracking()
    archive()
    print("archive complete")
    summarize()
    for table,rows in tables.items():
        with (out/(table+".csv")).open("w",newline="") as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        print(table,len(rows))
