from tracking import *
from history_grid import first_frame, signal_slice
from emg2pose_hand.data import valid_runs,validate_timeseries
import h5py
from torch.nn.utils.rnn import pad_sequence

out=Path("four")/os.environ["RUN"]
small=out.name=="smoke"
names=["896","C0","C1-best","C2-best","C3-best"]
joints=[2,5,9,13,17]

def store(path,**kw):
    tmp=path.with_suffix(".tmp")
    with tmp.open("wb") as f:
        np.savez(f,**kw)
    tmp.replace(path)

def setup():
    big,stats=model896()
    base=net().cuda()
    models=[big,base]
    for name in names[2:]:
        m=net()
        m.decoder.load_state_dict(load(name+".pt"))
        models.append(m.cuda())
    return models,[stats,json.loads(Path("../gru/normalization.json").read_text())]

@torch.no_grad()
def runs(rec,models,stats,limit=None):
    with h5py.File(rec.path,"r") as f:
        rows=validate_timeseries(f)[:]
    for a,b in valid_runs(rows):
        skip=first_frame(max(m.history_samples for m in models))
        q=rows["joint_angles"][a+399:b:20][skip:][:limit].astype("f")
        if len(q)<2:continue
        u=[]
        for m,s in zip(models,stats):
            hist=m.history_samples
            x=rows["emg"][signal_slice(a,skip,hist,len(q))]
            x=(x.astype("f")-np.asarray(s["mean"],"f"))/np.asarray(s["std"],"f")
            x=torch.tensor(x.T.copy(),device="cuda")[None]
            parts=[m._encode_windows(x[:,:,i*20:(i+4095)*20+hist])[0] for i in range(0,len(q),4096)]
            u.append(torch.cat(parts))
            assert len(u[-1])==len(q)
        yield torch.tensor(q,device="cuda"),u

def calibrate(models,stats):
    samples=[]
    for r,_ in items("train"):
        for q,u in runs(r,models,stats,81):
            if len(q)==81:
                samples.append((q,u))
                break
        if len(samples)==(4 if small else 128):break
    maps=[]
    for i,m in enumerate(models):
        x=torch.stack([u[min(i,1)] for _,u in samples])
        q=torch.stack([q[0] for q,_ in samples])
        with torch.no_grad():
            s=m.decoder(x[:,:61],q)
        d=torch.zeros_like(x[:,0],requires_grad=True)
        y=m.decoder(x[:,60:71]+d[:,None],s["angles"][:,-1],hidden=s["final_hidden"])["angles"][:,-1].rad2deg()
        K=torch.stack([torch.autograd.grad(v.sum(),d,retain_graph=True)[0] for v in y.T],1).mean(0).double()
        B=K.T@torch.linalg.inv(K@K.T+.01*K.square().sum()/20*torch.eye(20,device="cuda"))
        maps.append(.25*torch.nn.functional.normalize(B[:,joints].T.float(),dim=1))
    return maps

@torch.no_grad()
def evaluate(batch,models,maps):
    q=pad_sequence([r[2] for r in batch],batch_first=True)
    starts=[(b,t) for b,(_,_,y,_) in enumerate(batch) for t in range(60,len(y)-50,100)]
    index=torch.tensor(starts,device="cuda",dtype=torch.long).reshape(-1,2)
    preds=[]
    edits=[]
    for i,m in enumerate(models):
        u=pad_sequence([r[3][min(i,1)] for r in batch],batch_first=True)
        preds.append(m.decoder(u,q[:,0])["angles"].rad2deg().cpu().numpy())
        if not starts:continue
        dirs=torch.stack([maps[min(i,1)],maps[i]])
        dirs=torch.stack([-dirs,dirs],1).reshape(20,40)
        parts=[]
        for chunk in index.split(128):
            b,t=chunk.T
            x=u[b[:,None],t[:,None]+torch.arange(-60,51,device="cuda")]
            s=m.decoder(x[:,:61],q[b,t-60])
            results=[]
            for duration in (10,20,50):
                end=51 if duration==10 else duration+1
                v=x[:,None,60:60+end].repeat(1,21,1,1)
                v[:,1:,:duration]+=dirs[None,:,None]
                y=m.decoder(v.flatten(0,1).clamp(0,1),s["angles"][:,-1].repeat_interleave(21,0),
                            hidden=s["final_hidden"].repeat_interleave(21,0))["angles"]
                results.append(y[:,[10,20,50] if duration==10 else [duration]])
            parts.append(torch.cat(results,1).rad2deg().reshape(-1,21,5,20).cpu().numpy())
        edits.append(np.concatenate(parts))
    for k,(idx,r,y,_) in enumerate(batch):
        r.update(q=y.rad2deg().cpu().numpy(),pred=np.stack([p[k,:len(y)] for p in preds]))
        ii=[j for j,(b,t) in enumerate(starts) if b==k]
        if ii:
            r.update(t=np.array([starts[j][1] for j in ii]),control=np.stack([v[ii] for v in edits]))
        assert all(np.isfinite(v).all() for v in r.values())

@torch.no_grad()
def latency(models):
    results={}
    for n,m in zip(names,models):
        x=torch.randn(1,16,m.history_samples+20,device="cuda")
        q=torch.zeros(1,20,device="cuda")
        times=[]
        for _ in range(15 if small else 110):
            torch.cuda.synchronize()
            t=time.perf_counter()
            m(x,q)
            torch.cuda.synchronize()
            times.append(1000*(time.perf_counter()-t))
        results[n]=dict(parameters=sum(p.numel() for p in m.parameters()),p50_ms=np.median(times[10:]),p95_ms=np.percentile(times[10:],95))
    (out/"latency.json").write_text(json.dumps(results,indent=2))

def main(rank):
    torch.manual_seed(42)
    models,stats=setup()
    print(rank,torch.cuda.get_device_name(),time.ctime())
    if rank==0:latency(models)
    maps=calibrate(models,stats)
    store(out/f"maps{rank}.npz",maps=torch.stack(maps).cpu().numpy())
    records=items("test")[:4 if small else None]
    print("calibrated",len(records),time.ctime())
    todo=[i for i in range(rank,len(records),4) if small or not (out/f"test{i}.npz").exists()]
    for pos in range(0,len(todo),8):
        data={}
        batch=[]
        for i in todo[pos:pos+8]:
            rec=records[i][0]
            data[i]=[]
            for q,u in runs(rec,models,stats,300 if small else None):
                row={}
                data[i].append(row)
                batch.append((i,row,q,u))
                if small:break
        batch.sort(key=lambda r:len(r[2]))
        for j in range(0,len(batch),16):evaluate(batch[j:j+16],models,maps)
        for i,rows in data.items():
            store(out/f"test{i}.npz",session=records[i][0].filename,count=len(rows),
                  **{k+str(j):v for j,r in enumerate(rows) for k,v in r.items()})
        print(pos,len(todo),len(batch),time.ctime())
    print("done",rank)

if __name__=="__main__":main(int(sys.argv[1]))
