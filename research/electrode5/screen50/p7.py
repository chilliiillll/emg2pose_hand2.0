"""CPU-only P7 replication."""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
from p6 import items, tr, model896, Path, np, t, json, load
import pandas as pd
import hashlib, pickle
from collections import defaultdict
import glmd_v2 as v
from gleval import Decoder
from phase_c import inverse
from g8 import progress, restore

P = Path("P7")
P.mkdir(exist_ok=True)
t.set_num_threads(3)
t.manual_seed(42)
tr.LEFT, tr.STRIDE = 1790, 1
train, test = items("train"), items("test")
groups = defaultdict(list)
for r,user in test:
    groups[r.generalization,user].append((r,user))
by_user = defaultdict(list)
for r,user in train:
    by_user[user].append((r,user))
sets = {g:{u for k,u in groups if k==g} for g in ("user","user_stage","stage")}
sets["train"] = set(by_user)
sets["old_scale_direction"] = {i["user"] for i in load("glmd/evaluation/ids.pt")[:100]}
with open("../e2e896/data.pkl","rb") as file:
    dm = pickle.load(file)
lookup = {r.path:u for r,u in train+items("val")+test}
for split in ("train","val"):
    sets["cache_"+split] = {lookup[r.path] for r in dm.records[split]}
assert sets["cache_train"] == sets["train"]
assert sets["user"] == sets["user_stage"] and len(sets["user"])==20
assert not sets["user"] & (sets["train"] | sets["cache_val"])
(P/"users.json").write_text(json.dumps({g:sorted(s) for g,s in sets.items()},indent=2))
print("users",[(g,len(s),len(s&sets["user"])) for g,s in sets.items()])
encoder,stats = model896(device="cpu")
encoder.requires_grad_(False)
m = Decoder().eval().requires_grad_(False)
locked = Path("glmd/evaluation/locked.pt")
def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
manifest = json.loads(Path("glmd/evaluation/manifest.json").read_text())
ck = next(Path("../e2e896/checkpoints").glob("best*.ckpt"))
assert digest(ck)==manifest["encoder"] and digest(locked)==manifest["sha256"]
m.load_state_dict(load(locked)["model"])
# Reuse the exact recurrent implementation without loading legacy windows.
def tick(s,x,dh=None,dl=None):
    q,h=m.tick(x,*s)
    if dl is None:
        return q,h
    assert dh is None or not dh.any()
    l=(h[:,256:]+dl).clamp(-1,1)
    q=t.baddbmm(m.out_b,l.reshape(-1,5,106).transpose(0,1),m.out_w)
    return q.transpose(0,1).reshape(-1,20),t.cat([h[:,:256],l],1)

def select(records,training):
    pool=[]
    for record in records:
        for info,x,y in tr.read_windows(record,0,1,reference=True):
            d=np.rad2deg(y[1400]-y[1000])
            flex=float(d[[5,9,13,17]].mean())
            motion=float(np.linalg.norm(d))
            pool.append((dict(**info,flex=flex,motion=motion),x[:5991].copy(),y[0].copy()))
        if len(pool)>=(1 if training else 30):
            break
    if training:
        return pool[:1]
    chosen=[]
    for label,key in [("static",lambda a:-a["motion"]),("flex",lambda a:a["flex"]),
                      ("extend",lambda a:-a["flex"]),("dynamic",lambda a:a["motion"]),
                      ("mixed",lambda a:a["motion"]-abs(a["flex"]))]:
        i=max(range(len(pool)),key=lambda i:key(pool[i][0]))
        row=pool.pop(i)
        row[0]["state"]=label
        chosen.append(row)
    return chosen

def windows(training):
    path=P/("train.pt" if training else "test.pt")
    if not path.exists():
        rows=[]
        if training:
            for u in sorted(by_user):
                rows.extend(select(by_user[u],True))
        else:
            for u in sorted(sets["user"]):
                for g in ("user","user_stage"):
                    rows.extend(select(groups[g,u],False))
        info,x,q=zip(*rows)
        assert len(set((a["filename"],a["target_start"]) for a in info))==len(rows)
        t.save((info,t.tensor(np.stack(x)),t.tensor(np.stack(q))),path)
    info,x,q=load(path)
    pd.DataFrame(info).to_csv(path.with_suffix(".csv"),index_label="id")
    print(path,x.shape)
    return info,x,q

def encode(raw):
    x=(raw-t.tensor(stats["mean"],dtype=t.float32))/t.tensor(stats["std"],dtype=t.float32)
    return encoder.encode_drives(t.cat([x[:,:1],x],1).transpose(1,2))

def prepare(training):
    info,x,q=windows(training)
    drives=t.cat([encode(b) for b in x.split(16)])
    assert drives.shape==(len(q),211,40)
    warm=m(drives[:,:61],q)
    init=warm["angles"][:,-1],warm["final_hidden"]
    s=init
    ref=[]
    for a in drives[:,60:].unbind(1):
        s=tick(s,a)
        ref.append(t.cat(s,1))
    return info,x,q,init,drives[:,60:],t.stack(ref,1)

amps=t.tensor([-30,-20,-10,-5,5,10,20,30]).deg2rad()
def fit():
    info,x,q,init,u,ref=prepare(True)
    assert {a["user"] for a in info}==sets["train"]
    scale=t.cat([u,ref],2).flatten(0,1).std(0).clamp_min(1e-5)
    gradients=[]
    for k in v.JOINTS:
        h=init[1].clone().requires_grad_()
        s=init[0],h
        for j in range(10):
            s=tick(s,u[:,j])
        gradients.append(t.autograd.grad(s[0][:,k].sum(),h)[0].mean(0))
    t.manual_seed(42)
    net=v.Controller(m,scale,4,False)
    v.initial,v.u,v.refs,v.tick=init,u,ref,tick
    opt=t.optim.AdamW(net.parameters(),lr=.0005)
    for i in range(250):
        ids=t.randint(len(info),(256,))
        target=amps[t.randint(8,(256,))]
        opt.zero_grad(set_to_none=True)
        loss,_=v.rollout(net,i%5,ids,target)
        loss.backward()
        t.nn.utils.clip_grad_norm_(net.parameters(),1,error_if_nonfinite=True)
        opt.step()
        if i%25==0:
            print(i,loss.item())
    t.save(dict(scale=scale,net=net.state_dict(),grad=t.stack(gradients)),P/"frozen.pt")

if __name__=="__main__" and not (P/"frozen.pt").exists():
    fit()

def causal(x,q):
    rows=[]
    for i in range(0,len(x),16):
        raw=x[i:i+16]
        a=encode(raw)
        y=m(a,q[i:i+16])["angles"]
        for n in (1,61,110,180):
            z=raw.clone()
            z[:,1791+20*(n-1):]*=-1
            b=encode(z)
            w=m(b,q[i:i+16])["angles"]
            for j in range(len(raw)):
                rows.append([i+j,n,float((a[j,:n]-b[j,:n]).abs().max()),
                             float((y[j,:n+1]-w[j,:n+1]).abs().max()),
                             float((y[j,n+1:]-w[j,n+1:]).abs().max())])
    df=pd.DataFrame(rows,columns=["id","n","drive","angle","after"])
    df.to_csv(P/"causal.csv",index=False)
    print(df.describe())
    assert df.drive.max()==df.angle.max()==0 and df.after.min()>0

def memory(grad):
    q,h=init
    for f,k in enumerate(v.JOINTS):
        sl=slice(256+106*f,362+106*f)
        w=m.out_w[f].double()
        proj=t.eye(106,dtype=t.double)-w@t.linalg.pinv(w)
        edits=t.zeros(4,*h.shape)
        norm=t.nn.functional.normalize
        edits[1,:,sl]=norm((grad[f,sl].double()@proj).float(),dim=-1)
        edits[2,:,:256]=norm(grad[f,:256],dim=-1)
        edits[3,:,sl]=norm((t.randn(len(q),106).double()@proj).float(),dim=-1)
        edits*=.999*((1-h*edits.sign())/edits.abs().clamp_min(1e-9)).amin((0,2)).clamp(0,1)[None,:,None]
        immediate=(edits[:,:,sl]@m.out_w[f]).rad2deg().abs().amax(2)
        assert immediate.max()<1e-4 and (h+edits).abs().max()<=1.000001
        s=q.repeat(4,1),(h+edits).flatten(0,1)
        for j in range(50):
            s=tick(s,u[:,j].repeat(4,1))
            if j+1 in (10,20,50):
                y=s[0].reshape(4,len(q),20)
                d=(y-y[:1]).rad2deg()
                for i,arm in enumerate("ABCD"):
                    log("G11",arm,k,(j+1)*10,signed=d[i,:,k],immediate=immediate[i],
                        positive=(d[i,:,k]>0).float(),total=d[i].norm(dim=1))

def log(job,arm,k,setting,**metrics):
    for metric,z in metrics.items():
        assert t.isfinite(z).all()
        frames.append(pd.DataFrame(dict(job=job,arm=arm,joint=k,setting=setting,
            metric=metric,id=np.arange(len(info)),value=z.reshape(len(info),-1).mean(1).numpy())))

def controls(net,scale):
    v.initial,v.u,v.refs,v.tick=init,u,ref,tick
    ids=t.arange(len(info)).repeat_interleave(8)
    def analytic(s,velocity,f,target,error):
        return None,inverse(m,std,f,error),error*0
    for label,ctrl in [("A",analytic),("B",v.Controller(m,scale,4,False)),("C",net)]:
        for f,k in enumerate(v.JOINTS):
            scores=t.cat([v.rollout(ctrl,f,b,amps.repeat(len(b)//8))[1] for b in ids.split(400)])
            log("G10",label,k,10,**dict(zip(["hit","hold","spill","release","jump"],scores.T)))
        print("G10",label)
    for amp in (5,10,20):
        a=np.deg2rad(amp)
        s=init
        for j in range(100):
            x=(j+1)/100
            e=ref[:,j,:20]-tick(s,u[:,j])[0]-a*x*x*(3-2*x)
            s=tick(s,u[:,j],dl=inverse(m,std,1,e[:,5],0)+inverse(m,std,2,e[:,9],0))
        d=(s[0]-ref[:,99,:20]).rad2deg()
        log("G7","dual",5,amp,hit=((d[:,[5,9]]+amp).abs().amax(1)<=.5).float(),
            spill=d[:,[0,1,2,3,*range(12,20)]].square().mean(1).sqrt())
        for arm in ("instant","smooth","free","G9"):
            z=s
            hist=[s[0]]
            if arm=="G9":
                z=init
                for j in range(10):
                    x=(j+1)/10
                    e=ref[:,j,5]-tick(z,u[:,j])[0][:,5]-a*x*x*(3-2*x)
                    z=tick(z,u[:,j],dl=inverse(m,std,1,e))
                hist=[z[0]]
            start=10 if arm=="G9" else 100
            for j in range(50):
                i=start+j
                if arm in ("instant","smooth"):
                    alpha=float(j==0)
                    if arm=="smooth":
                        alpha=1-progress("D",(29-j)/30)/progress("D",(30-j)/30) if j<30 else 0
                    z=restore(z,(None,ref[:,i-1,20:]),alpha)
                    e=ref[:,i,9]-tick(z,u[:,i])[0][:,9]-a
                    z=tick(z,u[:,i],dl=inverse(m,std,2,e,0))
                else:
                    z=tick(z,u[:,i])
                hist.append(z[0])
            y=t.stack(hist,1).rad2deg()
            d=y-ref[:,start-1:start+50,:20].rad2deg()
            if arm=="G9":
                log("G9","analytic",5,amp,hit=((d[:,0,5]+amp).abs()<=.5).float(),
                    retained=-100*d[:,-1,5]/amp)
            else:
                log("G8b",arm,5,amp,err500=d[:,-1,5].abs(),retained=-100*d[:,-1,9]/amp,
                    jump=y[:,:,5].diff(dim=1).abs().amax(1),
                    spill=d[:,1:,[0,1,2,3,*range(12,20)]].square().mean((1,2)).sqrt())
        print("dual",amp)

def g5(scale):
    # Matched single-pulse offline optimization, local vs drive vs output.
    for arm,sl in [("C",slice(422,528)),("A",slice(0,40)),("F",slice(45,46))]:
        idx=t.arange(len(info)).repeat_interleave(2)
        target=t.tensor([-10.,10.]).repeat(len(info))
        z=t.nn.Parameter(.03*t.randn(len(idx),len(scale[sl])))
        opt=t.optim.Adam([z],lr=.05)
        best=t.full_like(target,t.inf)
        scores=t.zeros(len(idx),2)
        start=tuple(a[idx] for a in init)
        drives=u[idx,:10]
        base=ref[idx,:10,:20]
        for step in range(501):
            d=z*scale[sl]
            x=drives[:,0]
            s=tick(start,(x+d.clamp(-.25,.25)).clamp(0,1) if arm=="A" else x,
                   dl=t.nn.functional.pad(d,(106,318)) if arm=="C" else None)
            if arm=="F":
                s=s[0]+t.nn.functional.pad(d,(5,14)),s[1]
            ys=[s[0]]
            for j in range(1,10):
                s=tick(s,drives[:,j])
                ys.append(s[0])
            diff=(t.stack(ys,1)-base).rad2deg()
            err=diff[:,-1,5]-target
            spill=diff[:,:,np.arange(20)!=5].square().mean((1,2))
            loss=err.square()+.5*spill+.01*z.square().sum(1)
            with t.no_grad():
                use=loss<best
                scores[use]=t.stack([err.abs(),spill.sqrt()],1)[use]
                best=t.minimum(best,loss)
            opt.zero_grad()
            loss.sum().backward()
            opt.step()
            with t.no_grad():
                z.div_((z.norm(dim=1,keepdim=True)/3).clamp_min(1))
        log("G5",arm,5,10,error=scores[:,0],spill=scores[:,1],hit=(scores[:,0]<=.5).float())
        print("G5",arm)

if __name__=="__main__":
    t.manual_seed(42)
    windows(False)
    hashes={str(f):digest(f) for f in [Path(__file__),ck,locked,P/"train.pt",P/"test.pt",P/"frozen.pt",
            Path("glmd_v2.py"),Path("phase_c.py"),Path("g8.py"),Path("gleval.py")]}
    lock=P/"manifest.json"
    if lock.exists():
        assert json.loads(lock.read_text())==hashes
    else:
        lock.write_text(json.dumps(hashes,indent=2))
    frozen=load(P/"frozen.pt")
    scale=frozen["scale"]
    std=scale[316:].view(5,106)
    net=v.Controller(m,scale,4,False)
    net.load_state_dict(frozen["net"])
    net.eval().requires_grad_(False)
    info,x,q,init,u,ref=prepare(False)
    meta=pd.DataFrame(info)
    assert set(meta.user)==sets["user"] and meta.groupby(["generalization","user"]).size().tolist()==[5]*40
    frames=[]
    with t.no_grad():
        memory(frozen["grad"])
        pd.concat(frames).to_csv(P/"memory.csv",index=False)
        controls(net,scale)
        pd.concat(frames).to_csv(P/"control.csv",index=False)
    g5(scale)
    pd.concat(frames).to_csv(P/"scores.csv",index=False)
    causal(x,q)
