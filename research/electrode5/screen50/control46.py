import sys,os,time,json,hashlib
sys.path[:0]=['../e2e896','..']
import torch as t,numpy as np
import torch.nn.functional as F
from gleval import Decoder,root,load,save,export
from paper_eval import assert_strict_train_only_calibration
from tracking import items
out=root.parent/'control46_strict'
out.mkdir(exist_ok=True)
device='cpu' if sys.argv[1]=='G6' else 'cuda'
t.set_num_threads(2)
t.manual_seed(42)
ck=root/'locked.pt'
assert hashlib.sha256(ck.read_bytes()).hexdigest()=='53c2d2e7e573016607cd7d23bac7afce7d948dc6274005da0e215e8848f7f9fa'
state=load(ck)
assert state['epoch']==46
m=Decoder().to(device).eval().requires_grad_(False)
m.load_state_dict(state['model'])
root=root/'strict'
meta=load(root/'ids.pt')
assert_strict_train_only_calibration(meta,items)
assert [s['case'] for s in meta]==['original']*100+['heldout']*100
assert len(set(s['rec'] for s in meta))==200
pairs=[load(root/f'896{i}.pt') for i in range(200)]
x=t.stack([v[:211] for v,q in pairs]).to(device)
q=t.stack([q for v,q in pairs]).to(device)
warm=m(x[:,:61],q)
initial=(warm['angles'][:,-1],warm['final_hidden'])
u=x[:,60:]
def tick(s,v,dh=None,dl=None,da=None,localdrive=None,block=False):
    q,mem=s
    h=m.global_cell(t.cat([v,q],1),mem[:,:256])
    if dh is not None:h=(h+dh).clamp(-1,1)
    l=mem[:,256:].view(-1,5,106).transpose(0,1)
    z=t.cat([t.cat([h.detach() if block else h,v if localdrive is None else localdrive],1).expand(5,-1,-1),q.reshape(-1,5,4).transpose(0,1)],2)
    r,a,n=t.baddbmm(m.input_b,z,m.input_w).chunk(3,2)
    b,c,d=t.baddbmm(m.hidden_b,l,m.hidden_w).chunk(3,2)
    l=t.lerp((n+(r+b).sigmoid()*d).tanh(),l,(a+c).sigmoid())
    if dl is not None:l=(l+dl.view(-1,5,106).transpose(0,1)).clamp(-1,1)
    q=t.baddbmm(m.out_b,l,m.out_w).transpose(0,1).reshape(-1,20)
    return q if da is None else q+da,t.cat([h,l.transpose(0,1).flatten(1)],1)
s=initial
refs=[]
for v in u.unbind(1):
    s=tick(s,v)
    refs.append(t.cat([s[0],s[1]],1))
refs=t.stack(refs,1)
t.testing.assert_close(refs[:,:150,:20],m(u,*initial[:1],hidden=initial[1])['angles'][:,1:])
ref=refs[:,:,:20].rad2deg()
def sub(s,i):return tuple(a[i] for a in s)
def rows(ids,**cols):
    data={k:v.detach().cpu().tolist() for k,v in cols.items()}
    return [dict(**meta[int(i)],**{k:v[j] for k,v in data.items()}) for j,i in enumerate(ids.tolist())]
def rms(z):return z.flatten(1).square().mean(1).sqrt()
print('epoch46 verified',device,flush=True)
def g5():
    replay = '--motion' in sys.argv
    motion = out/'motion'
    if replay:
        motion.mkdir(exist_ok=True)
    shard=int(os.environ.get('G5_SHARD','-1'))
    if shard>=0:
        manifest=json.loads((out/'G5_pause.json').read_text())
        for name,digest in manifest['completed'].items():
            assert hashlib.sha256((out/name).read_bytes()).hexdigest()==digest
        print('verified',len(manifest['completed']),'shard',shard,flush=True)
    helper='--helper' in sys.argv
    def order(items):
        return reversed(items) if helper else items
    std=t.cat([u,refs],2)[:100].flatten(0,1).std(0).clamp_min(1e-5)
    if helper or shard>=0 or replay:
        t.testing.assert_close(std.cpu(),load(out/'scale.pt'))
    else:
        save(std.cpu(),out/'scale.pt')
    for joint in order([5,2,9,13,17]):
        offset=316+106*(joint//4)
        for mode in order(['C','F','A','B','D','E']):
            cols={'A':list(range(40)),'B':list(range(60,316)),'C':list(range(offset,offset+106)),'D':list(range(316,846)),'F':[40+joint]}
            cols['E']=cols['A']+cols['C']
            scale=std[cols[mode]]
            for single in order([True,False]):
                for n in order([10,20,50,100]):
                    for start in order(range(0,200,50)):
                        if shard>=0 and (start//50)%2!=shard:continue
                        path=out/f'G5_{joint}_{mode}_{int(single)}_{n}_{start}.pt'
                        if replay:
                            if joint!=5 or n!=10 or start not in (100,150):continue
                            path=motion/path.name
                        if path.exists():continue
                        if helper and len(list(out.glob('G5_*.pt'))) >= 944:
                            print('Last 16 batches reserved for GPU 0',flush=True)
                            return
                        i=t.arange(start,start+50,device=device).repeat_interleave(32)
                        y=t.tensor([-5,-10,-20,-30,5,10,20,30],device=device).repeat_interleave(4).repeat(50)
                        q0=sub(initial,i)
                        natural=u[i,:n]
                        base=ref[i,:n]
                        exclude=t.tensor([a for a in range(20) if a!=joint],device=device)
                        t.manual_seed(42+start+n)
                        z=(.03*t.randn(len(i),1 if single else n,len(scale),device=device)).requires_grad_()
                        opt=t.optim.Adam([z],lr=.05,capturable=True)
                        best=t.full((len(i),),t.inf,device=device)
                        chosen=t.empty_like(z)
                        def forward(ctrl):
                            state=q0
                            ys=[]
                            for j,v in enumerate(natural.unbind(1)):
                                dh=dl=da=None
                                if j==0 or not single:
                                    d=ctrl[:,j]*scale
                                    if mode in 'AE':v=(v+d[:,:40].clamp(-.25,.25)).clamp(0,1)
                                    if mode=='B':dh=d
                                    if mode in 'CE':dl=F.pad(d[:,-106:],(offset-316,846-offset-106))
                                    if mode=='D':dl=d
                                    if mode=='F':da=F.pad(d,(joint,19-joint))
                                state=tick(state,v,dh,dl,da)
                                ys.append(state[0].rad2deg())
                            return t.stack(ys,1)-base,state
                        def step(last=False):
                            d,_=forward(z)
                            loss=(d[:,-1,joint]-y).square()+.5*d[:,:,exclude].square().mean((1,2))+.01*z.square().sum(2).mean(1)
                            if not single:loss=loss+.005*z.diff(dim=1).square().sum(2).mean(1)
                            with t.no_grad():
                                chosen.copy_(t.where((loss<best)[:,None,None],z,chosen))
                                best.copy_(t.minimum(loss,best))
                            if not last:
                                opt.zero_grad(set_to_none=True)
                                loss.sum().backward()
                                opt.step()
                                with t.no_grad():z.div_((z.norm(dim=2,keepdim=True)/3).clamp_min(1))
                        stream=t.cuda.Stream()
                        stream.wait_stream(t.cuda.current_stream())
                        with t.cuda.stream(stream):
                            for _ in range(3):step()
                            graph=t.cuda.CUDAGraph()
                            with t.cuda.graph(graph,stream=stream):step()
                            for _ in range(497):graph.replay()
                            step(True)
                            stream.synchronize()
                            del graph
                        assert int(opt.state[z]['step'])==500 and t.isfinite(best).all()
                        d,s=forward(chosen)
                        release=m(u[i,n:n+51],s[0],hidden=s[1])['angles'][:,1:].rad2deg()-ref[i,n:n+50]
                        val=t.stack([best,(d[:,-1,joint]-y).abs(),rms(d[:,:,exclude]),chosen.norm(dim=2).mean(1),d[:,0,joint],d[:,-1,joint],release[:,9,joint],release[:,49,joint],(release[:,:,joint]-d[:,-1:,joint]).abs().mean(1),rms(release[:,:,exclude])],1)
                        assert t.isfinite(val).all()
                        if replay:
                            natural_path=t.cat([q0[0].rad2deg()[:,None],ref[i,:n+50]],1)
                            delta=t.cat([t.zeros_like(d[:,:1]),d,release],1)
                            save(dict(metrics=val.cpu(),natural=natural_path.cpu(),
                                      edited=(natural_path+delta).cpu(),
                                      bounds=t.stack([ref[:100].amin((0,1)),ref[:100].amax((0,1))]).cpu()),path)
                        else:
                            save(dict(metrics=val.cpu(),state=i.cpu(),target=y.cpu()),path)
                        print(time.ctime(),path,float(val[:,1].mean()),flush=True)

if sys.argv[1]=='G5':g5()
def g4():
    def run(mode,n,budget,idx):
        st=sub(initial,idx)
        nat=st
        amp=t.tensor([-5,5,-10,10,-20,20,-30,30],device=device)[t.arange(len(idx),device=device)%8]
        drives=u[idx]
        plan=t.zeros(len(idx),n,40,device=device)
        errs=[]
        costs=[]
        edits=[]
        mask=t.arange(20,device=device)!=5
        eye=t.eye(40,device=device)
        def goal(s,j):
            y=s[0].rad2deg()
            f=min(j/100,1)
            y[:,5]+=amp*f*f*(3-2*f)
            return y
        for j,v in enumerate(drives[:,:100].unbind(1)):
            if len(idx)==1:t.cuda.synchronize()
            tic=time.perf_counter()
            nat=tick(nat,v)
            target=goal(nat,j+1)
            if mode in 'ABC':
                eps=t.where(v>.5,-.005,.005)
                y=tick(st,v)[0].rad2deg()
                probes=v[:,None]+eye*eps[:,None]
                yp=tick(tuple(z.repeat_interleave(40,0) for z in st),probes.flatten(0,1))[0].rad2deg()
                J=(yp.view(-1,40,20)-y[:,None])/eps[:,:,None]
                e=(target-y).unsqueeze(2)
                if mode=='C':
                    L,S,R=t.linalg.svd(J,full_matrices=False)
                    gain=(S>.03*S[:,:1]).float()/S.clamp_min(.001)
                    d=(L@((R@e)*gain[:,:,None])).squeeze(2)*1.2
                else:
                    lam=.005 if mode=='A' else (.01*J[:,:,5].square().sum(1)).clamp(1e-6,.005)[:,None,None]
                    reg=t.where(mask,10000.,1.)*lam
                    d=(J@t.linalg.solve_ex(J.transpose(1,2)@J+t.eye(20,device=device)*reg,e)[0]).squeeze(2)
            else:
                future=nat
                goals=[target]
                for z in range(1,n):
                    future=tick(future,v)
                    goals.append(goal(future,j+1+z))
                goals=t.stack(goals,1)
                best=t.full_like(amp,t.inf,dtype=t.float)
                for _ in range(6):
                    plan=plan.detach().requires_grad_()
                    a=st
                    ys=[]
                    for z in plan.unbind(1):
                        a=tick(a,(v+z).clamp(0,1))
                        ys.append(a[0].rad2deg())
                    err=t.stack(ys,1)-goals
                    loss=err[:,:,5].square().mean(1)+err[:,-1,5].square()+.05*plan.square().mean((1,2))
                    if mode=='E':loss=loss+err[:,:,mask].square().mean((1,2))
                    grad=t.autograd.grad(loss.sum(),plan)[0]
                    chosen=t.where((loss<best)[:,None,None],plan.detach(),plan.detach() if _==0 else chosen)
                    best=t.minimum(best,loss.detach())
                    plan=(plan.detach()-.08*grad.sign()).clamp(-budget,budget)
                d=chosen[:,0]
                plan=t.cat([chosen[:,1:],chosen[:,-1:]],1)
            w=(v+d.clamp(-budget,budget)).clamp(0,1)
            st=tick(st,w)
            if len(idx)==1:t.cuda.synchronize()
            costs.append(1000*(time.perf_counter()-tic))
            errs.append(st[0].rad2deg()-target)
            edits.append(w-v)
        z=t.stack(errs,1)
        assert t.isfinite(z).all()
        return rows(idx,target=amp,error=z[:,-1,5].abs(),spill=rms(z[:,:,mask]),edit=rms(t.stack(edits,1))),costs
    for mode in 'ABCDE':
        for n in ([3,5,10] if mode in 'DE' else [1]):
            for budget in ([.25] if mode=='A' else [.25,.5]):
                path=out/f'G4_{mode}_{n}_{budget}.csv'
                if path.exists():continue
                data=[]
                for start in range(0,200,25):
                    data.extend(run(mode,n,budget,t.arange(start,start+25,device=device).repeat_interleave(8))[0])
                _,times=run(mode,n,budget,t.tensor([0],device=device))
                for row in data:row['p95_ms']=float(np.percentile(times,95))
                export(path,data)
                print(path,len(data),flush=True)
if sys.argv[1]=='G4':g4()
def g6():
    from pathlib import Path
    donors={1:[],-1:[]}
    for path in sorted(Path('eval/896/p0/drives').glob('*.npz')):
        with np.load(path) as z:
            q=z['truth']
            pos=0
            for size in z['lengths']:
                size=int(size)
                if size>=101:
                    diff=q[pos+100:pos+size,5]-q[pos:pos+size-100,5]
                    for sign in donors:
                        j=int((diff*sign).argmax())
                        if diff[j]*sign>np.deg2rad(10) and len(donors[sign])<200:
                            donors[sign].append(t.tensor(z['drive'][pos+j:pos+j+100]).float())
                pos+=size
        if min(map(len,donors.values()))>=200:break
    assert min(map(len,donors.values()))>=200
    ids=t.arange(200)
    q,mem=initial
    h=mem[:,:256]
    l=mem[:,256:].view(-1,5,106).transpose(0,1)
    v=u[:,0]
    cell=m.global_cell
    a=F.linear(t.cat([v,q],1),cell.weight_ih,cell.bias_ih)
    b=F.linear(h,cell.weight_hh,cell.bias_hh)
    def gates(a,b):
        r,z,n=a.chunk(3,-1)
        R,Z,N=b.chunk(3,-1)
        reset=(r+R).sigmoid()
        return reset,(z+Z).sigmoid(),(n+reset*N).tanh()
    h1=m.global_cell(t.cat([v,q],1),h)
    z=t.cat([t.cat([h1,v],1).expand(5,-1,-1),q.reshape(-1,5,4).transpose(0,1)],2)
    local=gates(t.baddbmm(m.input_b,z,m.input_w),t.baddbmm(m.hidden_b,l,m.hidden_w))
    stats={}
    for key,g in [('global',gates(a,b))]+[(f'finger{j}',[a[j] for a in local]) for j in range(5)]:
        for label,val in zip(['reset','update','candidate'],g):
            stats[key+label]=val.mean(1)
            stats[key+label+'_sat']=((val.abs()>.99) if label=='candidate' else ((val<.01)|(val>.99))).float().mean(1)
    # Exact Frobenius norms of the instantaneous Jacobian blocks via forward AD.
    def derivative(v,h):
        state=tick(initial,v,dh=h)
        return state[1][:,:256],state[1][:,256:]
    totals=[t.zeros(200) for _ in range(3)]
    for j in range(296):
        dv=t.zeros_like(v)
        dh=t.zeros_like(h)
        if j<40:dv[:,j]=1
        else:dh[:,j-40]=1
        _,(gh,gl)=t.func.jvp(derivative,(v,t.zeros_like(h)),(dv,dh))
        if j<40:
            totals[0]+=gh.square().sum(1)
            totals[1]+=gl.square().sum(1)
        else:totals[2]+=gl.square().sum(1)
    for key,z in zip(['drive_global','drive_local','global_local'],totals):stats[key]=z.sqrt()
    for f in range(5):stats[f'local_angle{f}']=m.out_w[f].rad2deg().norm().expand(200)
    export(out/'G6_blocks.csv',rows(ids,**stats))
    data=[]
    for n in [1,3,5,10,20,50,100]:
        base=u[:,:n]
        direct=t.zeros_like(base,requires_grad=True)
        indirect=t.zeros_like(base,requires_grad=True)
        s=initial
        for j in range(n):s=tick(s,base[:,j]+indirect[:,j],localdrive=base[:,j]+direct[:,j])
        a,b=t.autograd.grad(s[0][:,5].rad2deg().sum(),(direct,indirect))
        grad=a+b
        def simulate(d):
            s=initial
            for drive in (base+d).unbind(1):s=tick(s,drive)
            return s[0].rad2deg()-ref[:,n-1]
        probe=t.zeros_like(base,requires_grad=True)
        t.testing.assert_close(t.autograd.grad(simulate(probe)[:,5].sum(),probe)[0],grad,rtol=1e-4,atol=1e-5)
        norm=lambda x:x.flatten(1).norm(dim=1)
        for sign in (-1,1):
            for label,d in [('natural',t.stack(donors[sign])[:,:n]-base),('jacobian',sign*grad),('random',t.randn_like(grad))]:
                d=F.normalize(d.flatten(1)).reshape_as(d)
                low=t.zeros(200,1,1)
                high=t.ones_like(low)*10
                for _ in range(24):
                    mid=(low+high)/2
                    edit=(base+mid*d).clamp(0,1)-base
                    actual=norm(edit)/n**.5
                    ok=actual[:,None,None]<.05
                    low,high=t.where(ok,mid,low),t.where(ok,high,mid)
                assert (actual-.05).abs().max()<1e-5
                z=simulate(edit)
                batch=rows(ids,norm=actual,target=z[:,5]*sign,spill=rms(t.cat([z[:,:5],z[:,6:]],1)),
                    direct=norm(a),indirect=norm(b),total=norm(grad),cos=F.cosine_similarity(a.flatten(1),b.flatten(1)),
                    cancellation=1-norm(grad)/(norm(a)+norm(b)).clamp_min(1e-9),first_pulse=grad[:,0].norm(dim=1))
                data.extend(dict(**row,ms=n*10,sign=sign,direction=label) for row in batch)
        print('verified paths',n,flush=True)
    export(out/'G6_paths.csv',data)
if __name__=='__main__' and sys.argv[1]=='G6':g6()
