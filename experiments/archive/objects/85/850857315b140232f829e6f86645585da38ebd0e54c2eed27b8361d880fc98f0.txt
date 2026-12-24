from audit_drive import *
from emg2pose_hand.data import valid_runs,validate_timeseries
import numpy as np,json,h5py,csv
from concurrent.futures import ThreadPoolExecutor
out=Path('D456')
out.mkdir(exist_ok=True)
t.set_num_threads(2)
states=load(root/'states.pt')
def extend(s):
    _,path,a,x,_=s
    with h5py.File(path) as f:
        r=validate_timeseries(f)[:]
    end=next(b for start,b in valid_runs(r) if start<=a<b)
    n=min(500,(end-1-a)//20-100)
    assert n>=50
    z=r['emg'][a-2991:a+1+(100+n)*20].astype('f')
    assert np.array_equal(z[:len(x)],x.numpy())
    return np.pad(z,((0,(500-n)*20),(0,0)),mode='edge'),n
with ThreadPoolExecutor(10) as pool:
    samples=list(pool.map(extend,states))
length=np.repeat([s[1] for s in samples],2)
print('valid',[(k,int(sum(length>=k))) for k in (50,100,200,500)],flush=True)
stats=json.loads(Path('../gru/normalization.json').read_text())
x=t.tensor(np.stack([s[0] for s in samples]),device='cuda')
x=(x-t.tensor(stats['mean'],device='cuda').float())/t.tensor(stats['std'],device='cuda').float()
m=net()
m.decoder.load_state_dict(load('C1-best.pt'))
dec=m.cuda().eval().requires_grad_(False).decoder
z=x[:,-13200-m.history_samples:].transpose(1,2).contiguous()
u=t.cat([m._encode_windows(v) for v in z.split(2)])
q=t.stack([s[4] for s in states]).cuda()
warm=dec(u[:,:61],q)
u=u[:,60:]
edits=t.zeros(100,2,100,40)
old=t.zeros(100,2,51,20)
for r in range(2):
    b=load(Path('drive_500')/f'C1-{r}-100.pt')
    ids=(b['target'].abs()==30).nonzero().flatten().view(-1,4)
    i=ids.gather(1,b['loss'][ids].argmin(1,keepdim=True)).flatten()
    assert b['target'][i].tolist()==[-30,30]*50
    edits[r::2]=b['edit'][i].reshape(50,2,100,40)
    old[r::2]=b['delta'][i,100:].reshape(50,2,51,20)
    cache=load(root/f'C1-{r}-base.pt')
    t.testing.assert_close(u[r::2,:151],cache['u'].cuda(),atol=1e-5,rtol=1e-5)
    u[r::2,:151]=cache['u'].cuda()
u=u.repeat_interleave(2,0)
e=edits.flatten(0,1).cuda()
def end(v):
    y=dec(v,warm['angles'][:,-1].repeat_interleave(2,0),hidden=warm['final_hidden'].repeat_interleave(2,0))
    return y['angles'][:,-1],y['final_hidden']
p,h=end(u[:,:101])
a,g=end(t.cat([u[:,:100]+e,u[:,100:101]],1))
v=u[:,100:]
def run(q,h,v):
    return dec(v,q,hidden=h)['angles'].rad2deg()
ref=run(p,h,v)
results={'A':run(a,g,v)-ref,'C':run(a,h,v)-ref,'D':run(p,g,v)-ref,'E':run(p,h,v)-ref}
print('replay',float((results['A'][:,:51]-old.flatten(0,1).cuda()).abs().max()),flush=True)
assert results['E'].abs().max()==0
b=v.clone()
b[:,:10]=(b[:,:10]+e[:,-1:]*t.linspace(.9,0,10,device='cuda')[None,:,None]).clamp(0,1)
results['B']=run(a,g,b)-ref
w=v[:,:50].clone().requires_grad_()
opt=t.optim.Adam([w],lr=.015)
best=t.full((200,),float('inf'),device='cuda')
choice=w.detach().clone()
for k in range(150):
    y=run(a,g,t.cat([w,v[:,50:51]],1))-ref[:,:51]
    loss=y[:,1:,5].square().mean(1)+y[:,-1,5].square()+y[:,1:].square().mean((1,2))+10*(w-v[:,:50]).square().mean((1,2))
    with t.no_grad():
        choice.copy_(t.where((loss<best)[:,None,None],w,choice))
        best.copy_(t.minimum(best,loss))
    opt.zero_grad()
    loss.sum().backward()
    opt.step()
    with t.no_grad():
        w.clamp_(0,1)
        w.copy_(v[:,:50]+(w-v[:,:50]).clamp(-.25,.25))
results['F']=run(a,g,t.cat([choice,v[:,50:]],1))-ref
curves={}
with (out/'D5.csv').open('w') as f:
    writer=csv.writer(f)
    writer.writerow(['method','target','ms','count','abs_residual','signed','other_rms','within1deg','absolute_hold_error'])
    for key in sorted(results):
        d=results[key].cpu().numpy()
        assert np.isfinite(d).all()
        d[np.arange(501)[None,:]>length[:,None]]=np.nan
        curves[key]=d
        for j in range(501):
            for side in (0,1):
                ok=(length>=j)&(np.arange(200)%2==side)
                if not ok.any():continue
                r=d[ok,j,5]
                hold=r+ref[ok,j,5].cpu().numpy()-a[ok,5].rad2deg().cpu().numpy()
                writer.writerow([key,60*side-30,10*j,len(r),abs(r).mean(),r.mean(),np.sqrt((np.delete(d[ok,j],5,axis=1)**2).mean(1)).mean(),(abs(r)<=1).mean(),abs(hold).mean()])
np.savez_compressed(out/'curves.npz',**curves,length=length,reverse=(choice-v[:,:50]).cpu().numpy())
