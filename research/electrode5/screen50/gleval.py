import os,sys,csv,json,time,hashlib,copy
from pathlib import Path
os.environ['RUN']='glmd_eval'
from four import items,model896,net,load,save,tr,runs,evaluate,calibrate,joints
from four_stats import events
from gltrain import GLMD
import torch as t,numpy as np
from collections import defaultdict
from scipy.stats import rankdata
p=Path('glmd')
root=p/'evaluation'
models=['896','C1','GLMD']
dev='cuda'
t.manual_seed(42)
def lock():
    last=load(p/'last.pt')
    best=load(p/'best.pt')
    history=[json.loads(x) for x in (p/'metrics.jsonl').read_text().splitlines()]
    assert last['epoch']==50 and set(range(1,51))=={x['epoch'] for x in history}
    assert best['val/mae_deg']==last['best']==min(x['val/mae_deg'] for x in history)
    GLMD().load_state_dict(best['model'])
    dest=root/'locked.pt'
    if not dest.exists():save(best,dest)
    digest=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
    frozen=load(dest)
    assert frozen['epoch']==best['epoch'] and all(t.equal(w,frozen['model'][k]) for k,w in best['model'].items())
    meta=dict(epoch=best['epoch'],mae=last['best'],sha256=digest(dest),train_peak=last.get('rank0_peak_allocated_bytes'),
              encoder=digest(next(Path('../e2e896/checkpoints').glob('best*.ckpt'))),c1=digest(Path('C1-best.pt')))
    if (root/'manifest.json').exists():assert json.loads((root/'manifest.json').read_text())==meta
    (root/'manifest.json').write_text(json.dumps(meta,indent=2))
    print(meta)
class Decoder(GLMD):
    mode='normal'
    def tick(self,u,q,memory):
        h=memory[:,:256]
        l=memory[:,256:].reshape(-1,5,106).transpose(0,1)
        if self.mode!='global_fixed':h=self.global_cell(t.cat([u,q],1),h)
        source=t.zeros_like(h) if self.mode=='disconnect' else h
        z=t.cat([t.cat([source,u],1).expand(5,-1,-1),q.view(-1,5,4).transpose(0,1)],2)
        r,a,n=t.baddbmm(self.input_b,z,self.input_w).chunk(3,2)
        s,b,m=t.baddbmm(self.hidden_b,l,self.hidden_w).chunk(3,2)
        new=t.lerp((n+(r+s).sigmoid()*m).tanh(),l,(a+b).sigmoid())
        if isinstance(self.mode,int):new[self.mode]=l[self.mode]
        if self.mode!='local_fixed':l=new
        q=t.baddbmm(self.out_b,l,self.out_w).transpose(0,1).reshape(-1,20)
        return q,t.cat([h,l.transpose(0,1).flatten(1)],1)
    def forward(self,u,q,*args,hidden=None,**kwargs):
        if hidden is None:hidden=q.new_zeros(len(q),786)
        ys=[q]
        for v in u[:,:-1].unbind(1):
            q,hidden=self.tick(v,q,hidden)
            ys.append(q)
        return dict(angles=t.stack(ys,1),final_hidden=hidden)
def setup():
    big,stats=model896()
    c=net()
    c.decoder.load_state_dict(load('C1-best.pt'))
    g=copy.deepcopy(big)
    g.decoder=Decoder()
    g.decoder.load_state_dict(load(root/'locked.pt')['model'])
    return [m.eval().cuda().requires_grad_(False) for m in [big,c,g]],[stats,json.loads(Path('../gru/normalization.json').read_text()),stats]
def export(path,rows):
    assert rows,path
    tmp=path.with_suffix('.tmp')
    with tmp.open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        w.writeheader()
        w.writerows(rows)
    tmp.replace(path)
def info(i):
    r,user=records[i]
    return dict(rec=r.filename,user=user)
@t.no_grad()
def tracking():
    for k,(m,s) in enumerate(zip(nets,stats)):
        tr.LEFT=1790 if k!=1 else 399
        batch=[]
        rows=[]
        def flush():
            rows.extend(tr.score_batch(m,batch,'cuda',True))
            batch.clear()
        for meta,x,y in tr.windows(records[rank::2],s,4,True):
            if k!=1:x=np.pad(x,((1,0),(0,0)),mode='edge')
            batch.append((meta,x,y))
            if len(batch)==24:flush()
        if batch:flush()
        save(rows,root/f'track{k}.{rank}.pt')
def merge_tracking():
    rows=[]
    ids=None
    for k,name in enumerate(models):
        data=sum([t.load(root/f'track{k}.{r}.pt',weights_only=False,map_location='cpu') for r in range(2)],[])
        keys={(x['filename'],x['target_start']) for x in data}
        assert len(keys)==len(data)==39806 and (ids is None or ids==keys)
        ids=keys
        (root/f'tracking_{name}.json').write_text(json.dumps(tr.summarize(data,True),indent=2))
        rows.extend(dict(model=name,rec=x['filename'],user=x['user'],case=x['generalization'],mae=x['mae_deg']) for x in data)
    export(root/'tracking.csv',rows)

def full():
    assert len(records)==6167
    maps=[calibrate([m],[s])[0] for m,s in zip(nets,stats)]
    for start in range(rank*8,len(records),16):
        jobs=[]
        for i in range(start,min(start+8,len(records))):
            path=root/f'session{i}.pt'
            if path.exists():continue
            for q,u in runs(records[i][0],nets[:2],stats[:2]):
                jobs.append((i,q,u))
        groups=defaultdict(list)
        jobs.sort(key=lambda z:len(z[1]))
        for i,q,u in jobs:groups[i].append(dict(q=q.rad2deg().cpu().numpy(),pred=[],ctrl=[]))
        for k,m in enumerate(nets):
            count=defaultdict(int)
            for off in range(0,len(jobs),8):
                batch=[(i,{},q,[u[k%2]]) for i,q,u in jobs[off:off+8]]
                evaluate(batch,[m],[maps[k]])
                for i,row,q,u in batch:
                    g=groups[i][count[i]]
                    count[i]+=1
                    g['pred'].append(row['pred'][0])
                    if 't' in row:
                        g['t']=row['t']
                        g['ctrl'].append(row['control'][0])
        for i in range(start,min(start+8,len(records))):
            path=root/f'session{i}.pt'
            if not path.exists():save(groups[i],path)
        if start%160<16:print('full',start,flush=True)
def motion():
    rows=[]
    for i in range(len(records)):
        sums=defaultdict(lambda:np.zeros(3))
        counts=defaultdict(lambda:np.zeros(3))
        def collect(key,v):
            if v.size:
                sums[key]+=np.nansum(v,axis=1,dtype=float)
                counts[key]+=np.isfinite(v).sum(1)
        for g in t.load(root/f'session{i}.pt',weights_only=False):
            q=g['q']
            y=np.array(g['pred'])
            events(q,y,collect)
            err=abs(y[:,1:]-q[1:])
            for j in range(20):collect(f'joint{j}',err[:,:,j])
            for j in range(5):collect(f'finger{j}',err[:,:,4*j:4*j+4].mean(2))
            collect('peak_deg_s',abs(np.diff(y,axis=1)).max(1)*100)
        for k,name in enumerate(models):
            rows.append(dict(**info(i),model=name,**{j:v[k]/counts[j][k] for j,v in sums.items() if counts[j][k]}))
    export(root/'motion.csv',rows)
def u14():
    rows=[]
    for i in range(len(records)):
        for g in t.load(root/f'session{i}.pt',weights_only=False):
            if not g['ctrl']:continue
            # evaluate returns [anchor,21,5,20] per model.
            z=np.array(g['ctrl'])
            for f,j in enumerate(joints):
                speed=g['q'][g['t'],j]-g['q'][g['t']-20,j]
                for side in range(2):
                    for h,label in enumerate(['100','100to200','100to500','200','500']):
                        d=z[:,:,11+side*5+f,h]-z[:,:,0,h]
                        for group,ok in [('all',abs(speed)>=0),('hold',abs(speed)<=2),('ext',speed< -2),('flex',speed>2)]:
                            if not ok.any():continue
                            for name,v in zip(models,d[:,ok]):
                                a=v[:,j]*(side*2-1)
                                leak=abs(np.delete(v,np.s_[4*f:4*f+4],axis=1))
                                unit=v/np.maximum(np.linalg.norm(v,axis=1,keepdims=True),1e-9)
                                rows.append(dict(**info(i),model=name,case=f'{label}_{group}',finger=f,sign=side*2-1,n=len(a),target=a.mean(),hit=(a>0).mean(),dominant=(a>leak.max(1)).mean(),other=leak.mean(),cosine=((unit.sum(0)**2).sum()-(unit**2).sum())/(len(a)*(len(a)-1)) if len(a)>1 else '',energy=(v[:,4*f:4*f+4]**2).sum()/max(1e-12,(v**2).sum())))
        if i%100==99 or i==len(records)-1:
            if rows:export(root/f'U14_{i}.csv',rows)
            rows=[]

def prepare():
    import h5py
    from emg2pose_hand.data import valid_runs,validate_timeseries
    from concurrent.futures import ThreadPoolExecutor
    from paper_eval import assert_strict_train_only_calibration
    excluded={u for _,u in items('test')}
    train={str(r.path):(r,u) for r,u in items('train') if u and u not in excluded}
    test={str(r.path):(r,u) for r,u in items('test')}
    lookup={**train,**test}
    dest=root/'strict'
    dest.mkdir(exist_ok=False)
    def read(path):
        with h5py.File(path) as f:return validate_timeseries(f)[:]
    def candidate(path):
        r=read(path)
        options=[]
        for a,b in valid_runs(r):
            q=r['joint_angles'][a+399:b:20]
            for j in range(130,len(q)-1100,50):
                options.append((float(np.ptp(q[j-20:j+151],axis=0).max()),path,int(a+399+20*j)))
        return min(options) if options else (float('inf'),path,0)
    def sample(source):
        paths=sorted(source)
        np.random.default_rng(42).shuffle(paths)
        with ThreadPoolExecutor(8) as pool:
            selected=sorted(pool.map(candidate,paths[:800]))[:100]
        if len(selected)!=100 or not np.isfinite(selected[-1][0]):
            raise ValueError("Insufficient eligible recordings")
        return selected
    orig,extra=sample(train),sample(test)
    ids=[]
    for k,(_,path,a,*rest) in enumerate(orig+extra):
        r=read(path)
        b=next(b for l,b in valid_runs(r) if l<=a<b)
        n=min(1100,(b-a-1)//20)
        assert n>=150
        x=r['emg'][a-2991:a+n*20+1].astype('f')
        if rest:np.testing.assert_array_equal(x[:len(rest[0])],rest[0].numpy())
        record,user=lookup[path]
        ids.append(dict(rec=record.filename,user=user,case='original' if k<100 else 'heldout',valid=n))
        for m,s,name in zip(nets[:2],stats,models):
            signal=(x-np.array(s['mean'],'f'))/np.array(s['std'],'f')
            v=t.tensor(signal[1792-m.history_samples:].T.copy(),device=dev)
            with t.no_grad():u=m._encode_windows(v[None])[0].cpu()
            assert len(u)==n+61
            save((u,t.tensor(r['joint_angles'][a-1200].astype('f'))),dest/f'{name}{k}.pt')
    assert_strict_train_only_calibration(ids,items)
    save(ids,dest/'ids.pt')
def batch(k,ids,length=151):
    name=models[k%2]
    pairs=[load(root/f'{name}{i}.pt') for i in ids]
    x=t.stack([t.cat([u,u[-1:].expand(max(0,length+60-len(u)),40)])[:length+60] for u,q in pairs]).cuda()
    q=t.stack([q for u,q in pairs]).cuda()
    return x[:,60:],roll((q,None),x[:,:61])[0]
def roll(state,v):
    y=dec(v,state[0],hidden=state[1])
    return (y['angles'][:,-1],y['final_hidden']),y['angles'].rad2deg()
def rep(s,n):return tuple(a.repeat_interleave(n,0) for a in s)
def step(s,v):return roll(s,v[:,None].expand(-1,2,-1))[0]
def deg(s):return s[0].rad2deg()
def rms(x):return x.square().flatten(1).mean(1).sqrt()
def tab(rows,ids,case,**vals):
    data={key:(v.detach().cpu().tolist() if t.is_tensor(v) else [v]*len(ids)) for key,v in vals.items()}
    for j,i in enumerate(ids):
        rows.append(dict(**metadata[i],model=models[k],task=case,**{key:v[j] for key,v in data.items()}))
def directions(extra=False):
    rows=[]
    ids=list(range(200))
    u,s=batch(k,ids)
    for n in [10,20,50]:
        v=u[:,:n+1]
        d=t.zeros_like(v[:,0],requires_grad=True)
        y=roll(s,v+d[:,None])[1][:,-1]
        J=t.stack([t.autograd.grad(z.sum(),d,retain_graph=True)[0] for z in y.T],1)
        ref=y.detach()
        def response(edit):return roll(s,(v+edit[:,None]).clamp(0,1))[1][:,-1]-ref
        if not extra:
            w=t.linalg.svdvals(J)
            p=w/w.sum(1,keepdim=True).clamp_min(1e-12)
            tab(rows,ids,f'D2_{n}',effective_rank=(-p*p.clamp_min(1e-12).log()).sum(1).exp(),gradient=J[:,5].norm(dim=1),saturation=((v<.01)|(v>.99)).float().mean((1,2)))
            for sign in [-1,1]:
                vec=sign*t.nn.functional.normalize(J[:,5])
                lo=t.zeros(len(v),1,device=dev)
                hi=t.ones_like(lo)
                for _ in range(21):
                    a=(lo+hi)/2
                    size=((v[:,:n]+(a*vec)[:,None]).clamp(0,1)-v[:,:n]).norm(dim=2).square().mean(1,keepdim=True).sqrt()
                    lo,hi=t.where(size<.05,a,lo),t.where(size>=.05,a,hi)
                z=response(a*vec)
                tab(rows,ids,f'D2b_{n}_{sign}',norm=size[:,0],target=sign*z[:,5],spill=rms(z[:,[j for j in range(20) if j!=5]]))
            continue
        local=t.linalg.pinv(J,rtol=.01)
        cross=t.linalg.pinv((J.sum(0)-J)/(len(J)-1),rtol=.01)
        for f,j in enumerate(joints):
            for label,mat in [('local',local),('cross',cross)]:
                for sign in (-1,1):
                    vec=.25*sign*t.nn.functional.normalize(mat[:,:,j])
                    z=response(vec)
                    leak=z[:,[l for l in range(20) if l//4!=f]]
                    tab(rows,ids,f'U12_{label}_{n}_{f}_{sign}',dominant=(sign*z[:,j]>leak.abs().amax(1)).float(),energy=z[:,4*f:4*f+4].square().sum(1)/z.square().sum(1).clamp_min(1e-12),target=sign*z[:,j])
                    if label=='cross':
                        curve=t.stack([sign*response(vec*r/10)[:,j] for r in range(11)],1).cpu().numpy()
                        def corr(x):
                            a=x-x.mean(1,keepdims=True)
                            return t.tensor((a@np.arange(-5,6))/(np.linalg.norm(a,axis=1)*np.sqrt(110)+1e-12))
                        tab(rows,ids,f'U7_U15_{n}_{f}_{sign}',strict=t.tensor((np.diff(curve,axis=1)>0).all(1)),spearman=corr(rankdata(curve,axis=1)),r2=corr(curve)**2)
    export(root/('strength' if extra else 'sensitivity').__add__(str(k)+'.csv'),rows)

def control(state,v,goal,weight):
    y=deg(step(state,v))
    eps=t.where(v>.5,-.005,.005)
    probes=v[:,None]+t.eye(40,device=dev)*eps[:,None]
    J=(deg(step(rep(state,40),probes.flatten(0,1))).reshape(-1,40,20)-y[:,None])/eps[:,:,None]
    w=t.where(weight>1,1.,.0001)
    G=J.transpose(1,2)@J+t.eye(20,device=dev)*(.005/w[:,None])
    d=J@t.linalg.solve_ex(G,(goal-y).unsqueeze(2))[0]
    drive=(v+d.squeeze(2).clamp(-.25,.25)).clamp(0,1)
    return step(state,drive),drive
def move(s,u,js,amp):
    nat=st=s
    w=t.ones_like(s[0])
    w[:,js]=10
    trajectory=[]
    for j in range(100):
        nat=step(nat,u[:,j])
        goal=deg(nat)
        f=(j+1)/100
        goal[:,js]+=amp*f*f*(3-2*f)
        st,_=control(st,u[:,j],goal,w)
        trajectory.append(deg(st)-goal)
    return nat,st,t.stack(trajectory,1)
def closed():
    ids=list(range(200))
    u,s=batch(k,ids)
    rows=[]
    for js in [[5],[5,9],[9,13],[13,17],[5,9,13,17],joints]:
        for a in ([5,10,20,30] if len(js)==1 else [10,20]):
            for sign in [-1,1]:
                _,_,err=move(s,u,js,a*sign)
                last=err[:,-1,js].abs()
                tab(rows,ids,('D9' if len(js)==1 else 'D10')+'_'+'-'.join(map(str,js))+'_'+str(a),sign=sign,mae=last.mean(1),hit=(last.amax(1)<=.5).float(),spill=rms(err[:,:,[i for i in range(20) if i not in js]]))
    export(root/f'closed{k}.csv',rows)
def mechanisms(late=False):
    ids=list(range(200))
    u,s=batch(k,ids,601)
    rows=[]
    nat,start,_=move(s,u,[5,9],-10)
    _,mid,_=move(s,u,[9],-10)
    weights=t.ones_like(mid[0])
    weights[:,9]=10
    v=[]
    refs=[deg(nat)]
    for j in range(100,600):
        nat=step(nat,u[:,j])
        goal=deg(nat)
        refs.append(goal.clone())
        goal[:,9]-=10
        mid,drive=control(mid,u[:,j],goal,weights)
        v.append(drive)
    refs=t.stack(refs,1)
    v=t.stack(v+[v[-1]],1)
    natural=roll(s,u[:,:101])[0]
    lengths=t.tensor([x['valid']-100 for x in metadata],device=dev).clamp(max=500)
    def reset(parts):
        h=start[1].clone()
        for part in parts:
            sl=slice(0,256) if part==-1 else slice(256+106*part,362+106*part)
            h[:,sl]=natural[1][:,sl]
        return h
    if not late:
        for label,parts in zip('ABCDE',[[],[1],[-1],[1,-1],[-1,*range(5)]]):
            _,y=roll((start[0],reset(parts)),v)
            d=y-refs
            r=d[:,:,5].abs()
            valid=t.arange(501,device=dev)[None]<=lengths[:,None]
            ok=(r<=1)&valid
            first=ok.float().argmax(1)
            # Right-censored time to first entry, with explicit success.
            j=t.where(ok.any(1),first,lengths)
            bounce=(r-r.cummin(1).values).masked_fill(~valid,0).amax(1)
            tab(rows,ids,'G1_'+label,error500=r[:,50],middle_deg=-d[:,50,9],initial_middle=-d[:,0,9],
                retained_pct=100*d[:,50,9]/d[:,0,9].masked_fill(d[:,0,9].abs()<1,float('nan')),
                spill=rms(d[:,1:51,[i for i in range(20) if i//4 not in (1,2)]]),
                recovered=ok.any(1).float(),time_ms=j*10,followup=lengths*10,
                jump=y[:,:,5].diff().abs().masked_fill(~valid[:,1:],0).amax(1),rebound=bounce)
        export(root/'G1.csv',rows)
        return
    v=v[:,:51]
    baseline=roll(start,v)[1]
    def measure(label,h,mode='normal'):
        dec.mode=mode
        z=roll((start[0],h),v)[1]
        dec.mode='normal'
        tab(rows,ids,label,**{f'finger{f}':rms((z-baseline)[:,1:,4*f:4*f+4]) for f in range(5)},
            target_error=(z[:,-1,[5,9]]-refs[:,50,[5,9]]).abs().mean(1))
    for f in range(5):
        sl=slice(256+106*f,362+106*f)
        h=start[1].clone()
        h[:,sl]+=.1*t.nn.functional.normalize(t.randn_like(h[:,sl]))
        measure(f'G2_perturb_{f}',h)
        measure(f'G2_reset_{f}',reset([f]))
        measure(f'G2_freeze_{f}',start[1],f)
        h=start[1].clone()
        h[:,sl]=h[:,sl].roll(1,0)
        measure(f'G3_swap_{f}',h)
    for mode in ['normal','global_fixed','local_fixed','disconnect']:
        measure('G3_'+mode,start[1],mode)
    export(root/'G23.csv',rows)
def latency():
    rows=[]
    m=nets[k]
    u,s=batch(k,[0])
    x=t.zeros(1,16,m.history_samples+20,device=dev)
    w=t.ones_like(s[0])
    w[:,5]=10
    for label in ['inference','closed']:
        times=[]
        t.cuda.reset_peak_memory_stats()
        for i in range(1050):
            t.cuda.synchronize()
            start=time.perf_counter()
            if label=='inference':step(s,m._encode_windows(x)[:,0])
            else:
                v=u[:,i%100]
                goal=deg(step(s,v))
                goal[:,5]+=10
                control(s,v,goal,w)
            t.cuda.synchronize()
            if i>=50:times.append((time.perf_counter()-start)*1000)
        count=lambda module:sum(a.numel() for a in module.parameters())
        rows.append(dict(model=models[k],task=label,p50=np.percentile(times,50),p95=np.percentile(times,95),p99=np.percentile(times,99),over10=np.mean(np.array(times)>10),encoder=count(m.encoder),decoder=count(dec),total=count(m),peak_increment=t.cuda.max_memory_allocated()-t.cuda.memory_allocated(),peak_allocated=t.cuda.max_memory_allocated()))
    export(root/f'latency{k}.csv',rows)

def reach():
    targets=t.tensor([-5,-10,-20,-30,5,10,20,30],device=dev)
    for start in range(rank*25,200,50):
        ids=list(range(start,start+25))
        u,s=batch(k,ids,601)
        ref=roll(s,u)[1]
        for joint in joints:
            for n in [10,20,50,100]:
                path=root/f'opt_{k}_{start}_{joint}_{n}.pt'
                if path.exists():continue
                ii=t.arange(len(ids)*32,device=dev)//32
                target=targets.repeat_interleave(4).repeat(len(ids))
                base=u[ii,:n]
                tail=u[ii,n:n+1]
                st=rep(s,32)
                other=[j for j in range(20) if j!=joint]
                ix=t.tensor(other,device=dev)
                lo=t.tensor([-90]*4+[-45,-45,-20,-30]*4,device=dev)
                hi=t.tensor([100]*4+[45,110,120,90]*4,device=dev)
                goal=ref[ii,n,joint]+target
                feasible=(goal>=lo[joint])&(goal<=hi[joint])
                t.manual_seed(42+start+n*200)
                v=(base+.03*t.randn_like(base)).clamp(0,1).requires_grad_()
                opt=t.optim.Adam([v],lr=.015,capturable=True)
                best=t.full_like(goal,float('inf'))
                chosen=base.clone()
                def update(last=False):
                    y=roll(st,t.cat([v,tail],1))[1]
                    delta=y-ref[ii,:n+1]
                    e=v-base
                    loss=((y[:,-1,joint]-goal).square()+.5*delta[:,1:,ix].square().mean((1,2))
                        +10*e.square().mean((1,2))+5*e.diff(dim=1).square().mean((1,2))
                        +((lo-y).relu()+(y-hi).relu()).square().mean((1,2)))
                    with t.no_grad():
                        chosen.copy_(t.where((loss<best)[:,None,None],v,chosen))
                        best.copy_(t.minimum(best,loss))
                    if not last:
                        opt.zero_grad()
                        loss.sum().backward()
                        opt.step()
                        with t.no_grad():v.copy_(base+(v.clamp(0,1)-base).clamp(-.25,.25))
                stream=t.cuda.Stream()
                stream.wait_stream(t.cuda.current_stream())
                with t.cuda.stream(stream):
                    for _ in range(3):update()
                    g=t.cuda.CUDAGraph()
                    with t.cuda.graph(g,stream=stream):update()
                    for _ in range(497):g.replay()
                    update(True)
                    stream.synchronize()
                    del g
                assert int(opt.state[v]['step'])==500 and t.isfinite(best).all()
                idx=best.view(-1,4).argmin(1)+4*t.arange(len(ids)*8,device=dev)
                src=ii[idx]
                selected=chosen[idx]
                delta=roll(rep(s,8),t.cat([selected,u[src,n:n+501]],1))[1]-ref[src,:n+501]
                assert t.isfinite(delta).all()
                def test(scale):
                    z=(base+(scale[:,None,None]*(chosen-base)).clamp(-.25,.25)).clamp(0,1)
                    a=roll(st,t.cat([z,tail],1))[1]-ref[ii,:n+1]
                    return a,rms(z-base)
                l=t.zeros_like(goal)
                h=t.ones_like(l)
                err=t.full_like(l,float('inf'))
                scale=h.clone()
                for step_id in range(18):
                    mid=h if step_id<5 else (l+h)/2
                    r=(test(mid)[0][:,-1,joint]-target)*target.sign()
                    scale=t.where(r.abs()<err,mid,scale)
                    err=t.minimum(err,r.abs())
                    l=t.where(r<0,mid,l)
                    h=t.where(r>=0,mid,h*1.2 if step_id<4 else h)
                y,amount=test(scale)
                equal=rms(y[:,1:,ix]).masked_fill(err>.05,float('inf')).view(-1,4)
                val,j=equal.min(1)
                result=dict(feasible=feasible[idx],mae=(delta[:,n,joint]-target[idx]).abs(),
                    spill=rms(delta[:,1:n+1,ix]),matched=val,edit=rms(selected-base[idx]),
                    equal_edit=amount.view(-1,4).gather(1,j[:,None])[:,0],angle=delta[:,n,joint])
                for f in range(5):result[f'finger{f}']=rms(delta[:,1:n+1,4*f:4*f+4])
                for t0 in [10,20,50,100,200,500]:result[f'residual{10*t0}']=delta[:,n+t0,joint].abs()
                save(({key:x.cpu() for key,x in result.items()},selected.cpu() if joint==5 and n==100 else None),path)
                print(path,flush=True)
def reach_summary():
    rows=[]
    for start in range(0,200,25):
        for j in joints:
            for n in [10,20,50,100]:
                data=[load(root/f'opt_{i}_{start}_{j}_{n}.pt')[0] for i in range(3)]
                for b in range(200):
                    i=start+b//8
                    target=[-5,-10,-20,-30,5,10,20,30][b%8]
                    feasible=all(bool(d['feasible'][b]) for d in data)
                    common=feasible and all(np.isfinite(float(d['matched'][b])) for d in data)
                    for name,d in zip(models,data):
                        row={key:float(val[b]) for key,val in d.items()}
                        if not common:row.update(matched='',equal_edit='')
                        for a in [10,20,50,100,200,500]:
                            if n+a>metadata[i]['valid']:row[f'residual{10*a}']=''
                        row.update(**metadata[i],model=name,task=f'D6_{j}_{10*n}_{target}',hit=int(row['mae']<=.5),common=int(common),rom=int(feasible),efficiency=abs(row['angle'])/max(row['edit'],1e-9))
                        rows.append(row)
    export(root/'reach.csv',rows)
def hold():
    rows=[]
    for start in range(0,200,25):
        ids=list(range(start,start+25))
        u,s=batch(k,ids,1101)
        v=load(root/f'opt_{k}_{start}_5_100.pt')[1].cuda().reshape(25,8,100,40)
        for col in [3,7]:
            st=roll(s,t.cat([v[:,col],u[:,100:101]],1))[0]
            target=deg(st)
            edited=roll(st,u[:,100:121])[1]
            ref=roll(s,u[:,:121])[1][:,100:]
            r=t.linspace(0,1,21,device=dev)
            y=t.lerp(edited,ref,(r*r*(3-2*r))[None,:,None])
            tab(rows,ids,'D7',jump=y[:,:,5].diff().abs().amax(1),residual=(y[:,-1,5]-ref[:,-1,5]).abs(),sign=-1 if col==3 else 1)
            w=t.ones_like(target)
            w[:,5]=10
            err=[]
            for j in range(1,1001):
                st,_=control(st,u[:,99+j],target,w)
                err.append((deg(st)-target).abs()[:,5])
                if j in [50,100,200,500,1000]:
                    keep=[l for l,i in enumerate(ids) if metadata[i]['valid']>=100+j]
                    if keep:tab(rows,[ids[l] for l in keep],'D8' if j==50 else f'D13_{j*10}',mae=t.stack(err).mean(0)[keep],drift=err[-1][keep],sign=-1 if col==3 else 1)
    export(root/f'hold{k}.csv',rows)

def swap():
    rows=[]
    for i in range(rank,len(records),2):
        pairs=[]
        for q,u in runs(records[i][0],[nets[k]],[stats[k]]):
            if len(q)<81:continue
            q=q.rad2deg()
            diff=q[80:,joints]-q[60:-20,joints]
            if not len(diff):continue
            quiet=int(diff.abs().amax(1).argmin())
            if diff[quiet].abs().max()>2:continue
            for sign in [-1,1]:
                flat=int((diff*sign).argmax())
                r,f=divmod(flat,5)
                if diff[r,f]*sign<10:continue
                pairs.append((q[quiet].deg2rad(),u[0][quiet:quiet+81],u[0][r+60:r+80],f,sign))
        if not pairs:continue
        q,x,d,f,sign=zip(*pairs)
        x=t.stack(x)
        st=roll((t.stack(q),None),x[:,:61])[0]
        base=roll(st,x[:,60:])[1][:,-1]
        for label,v in [('donor',t.stack(d)),('shuffled',t.stack(d).flip(1)),('self',x[:,60:80])]:
            y=roll(st,t.cat([v,x[:,80:]],1))[1][:,-1]-base
            for delta,j,a in zip(y.cpu().numpy(),f,sign):
                target=float(delta[joints[j]])
                rows.append(dict(**info(i),model=models[k],task=f'Swap_{label}_{a}',target=target,hit=int(target*a>0),other=abs(np.delete(delta,joints[j])).mean()))
    export(root/f'swap{k}_{rank}.csv',rows)
if __name__=='__main__':
    task=sys.argv[1]
    root.mkdir(exist_ok=True)
    if task=='lock':
        lock()
        sys.exit()
    assert (root/'manifest.json').exists()
    rank=int(os.getenv('SHARD','0'))
    records=items('test')
    if task in ['motion','u14','merge_tracking']:
        globals()[task]()
        sys.exit()
    if task!='reach_summary':nets,stats=setup()
    if task in ['tracking','full','prepare']:
        globals()[task]()
        sys.exit()
    from paper_eval import assert_strict_train_only_calibration
    root=root/'strict'
    metadata=load(root/'ids.pt')
    assert_strict_train_only_calibration(metadata,items)
    if task=='reach_summary':
        reach_summary()
        sys.exit()
    for k in ([2] if task in ['G1','G23'] else range(3)):
        dec=nets[k].decoder
        if task in ['G1','G23']:mechanisms(task=='G23')
        elif task in ['strength','sensitivity']:directions(task=='strength')
        else:globals()[task]()



