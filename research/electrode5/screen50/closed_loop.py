from audit_drive import *
import csv,time,json,numpy as np
t.set_num_threads(1)
priority='--priority' in sys.argv
out=Path('D710_priority' if priority else 'D710')
out.mkdir(exist_ok=True)
m=net()
m.decoder.load_state_dict(load('C1-best.pt'))
m.eval().requires_grad_(False).cuda()
dec=m.decoder
states=load(root/'states.pt')
q=t.stack([s[4] for s in states]).cuda()
x=t.stack([s[3] for s in states]).cuda()
s=json.loads(Path('../gru/normalization.json').read_text())
x=(x-t.tensor(s['mean'],device='cuda').float())/t.tensor(s['std'],device='cuda').float()
x=x[:,-4200-m.history_samples:].transpose(1,2).contiguous()
u=t.cat([m._encode_windows(v) for v in x.split(5)])
warm=dec(u[:,:61],q)
u=u[:,60:]
init=(warm['angles'][:,-1],warm['final_hidden'])
def step(state,v):
    q,h=state
    o=dec(v[:,None].expand(-1,2,-1),q,hidden=h)
    return o['angles'][:,-1],o['final_hidden']
def rep(state,k):
    return tuple(z.repeat_interleave(k,0) for z in state)
def deg(s):return s[0].rad2deg()
I=t.eye(40,device='cuda')
R=t.eye(20,device='cuda')
def control(state,v,goal,weight,independent=False):
    # One-frame local sensitivity with inward differences at the box edges.
    eps=t.where(v>.5,-.005,.005)
    probes=v[:,None]+I*eps[:,None]
    y=deg(step(state,v))
    yp=deg(step(rep(state,40),probes.flatten(0,1))).reshape(-1,40,20)
    J=(yp-y[:,None])/eps[:,:,None]
    err=(goal-y).unsqueeze(2)
    G=J.transpose(1,2)@J
    if independent:
        d=J@((weight>1)[:,:,None]*err/(G.diagonal(dim1=1,dim2=2)[:,:,None]+.02))
    else:
        if priority:
            weight=t.where(weight>1,1.,.0001)
        d=J@t.linalg.solve_ex(G+R*(.005/weight[:,None]),err)[0]
    drive=(v+d.squeeze(2).clamp(-.25,.25)).clamp(0,1)
    return step(state,drive),drive
refs=[init]
for v in u[:,:150].unbind(1):refs.append(step(refs[-1],v))
ed=t.empty(100,2,100,40)
for r in range(2):
    b=load(Path('drive_500')/f'C1-{r}-100.pt')
    ids=(b['target'].abs()==30).nonzero().flatten().view(-1,4)
    i=ids.gather(1,b['loss'][ids].argmin(1,keepdim=True)).flatten()
    ed[r::2]=b['edit'][i].reshape(50,2,100,40)
    t.testing.assert_close(deg(refs[100])[r::2],load(root/f'C1-{r}-base.pt')['ref'][:,100].cuda(),atol=.001,rtol=.0001)
o=dec(t.cat([u[:,:101].repeat_interleave(2,0)[:,:100]+ed.flatten(0,1).cuda(),u[:,100:101].repeat_interleave(2,0)],1),*rep(init,2)[:1],hidden=rep(init,2)[1])
start=(o['angles'][:,-1],o['final_hidden'])
target=deg(start)
base=rep(refs[100],2)
traces={}
def write(name,rows):
    with (out/(name+'.csv')).open('w') as f:
        w=csv.writer(f)
        w.writerows(rows)
    for row in rows[1:]:print(name,*[round(x,5) if isinstance(x,float) else x for x in row],flush=True)
rows=[['mode','peak_step','res100','res200','res500','hold_mae','hold_final']]
for mode in ['passive','hidden','blend100','blend200','hold']:
    state=start
    if mode=='hidden':state=(start[0],base[1])
    ys=[target]
    natural=[deg(base)]
    for j in range(1,51):
        v=u[:,99+j].repeat_interleave(2,0)
        nat=rep(refs[100+j],2)
        if mode=='hold':
            weights=t.ones_like(target)
            if priority:weights[:,5]=10
            state,_=control(state,v,target,weights)
        else:
            state=step(state,v)
        if mode.startswith('blend'):
            # Output crossfade; switch the recurrent state to the natural branch at completion.
            f=min(1,j*10/int(mode[5:]))
            a=f*f*(3-2*f)
            if f==1:state=nat
            ys.append(t.lerp(deg(state),deg(nat),a))
        else:ys.append(deg(state))
        natural.append(deg(nat))
    y=t.stack(ys,1)
    traces[mode]=y.cpu().numpy()
    res=(y-t.stack(natural,1)).abs()[:,:,5]
    drift=(y-target[:,None]).abs()[:,:,5]
    rows.append([mode,float(y[:,:,5].diff().abs().amax(1).mean()),*[float(res[:,j].mean()) for j in [10,20,50]],float(drift[:,1:].mean()),float(drift[:,-1].mean())])
write('D78',rows)
rows=[['joints','degrees','mode','mae','hit_all','spill_rms','edit_rms']]
for js in [[5],[5,9],[9,13],[13,17],[5,9,13,17],[2,5,9,13,17]]:
    for amp in ([5,10,20,30] if len(js)==1 else [10,20]):
        offsets=t.zeros(200,20,device='cuda')
        offsets[::2,js]=-amp
        offsets[1::2,js]=amp
        weight=t.ones_like(offsets)
        weight[:,js]=10
        for mode in (['joint'] if len(js)==1 else ['separate','joint']):
            state=rep(init,2)
            errors=[]
            edits=[]
            for j in range(100):
                v=u[:,j].repeat_interleave(2,0)
                f=(j+1)/100
                goal=deg(rep(refs[j+1],2))+offsets*f*f*(3-2*f)
                state,w=control(state,v,goal,weight,mode=='separate')
                errors.append(deg(state)-goal)
                edits.append(w-v)
            err=t.stack(errors,1)
            edit=t.stack(edits,1)
            assert t.isfinite(err).all() and edit.abs().max()<.25001
            end=err[:,-1,js].abs()
            spill=err[:,:,[i for i in range(20) if i not in js]]
            traces[str(js)+str(amp)+mode]=err.cpu().numpy()
            rows.append([str(js),amp,mode,float(end.mean()),float((end.amax(1)<=.5).float().mean()),float(spill.square().mean((1,2)).sqrt().mean()),float(edit.square().mean((1,2)).sqrt().mean())])
write('D910',rows)
np.savez_compressed(out/'traces.npz',**traces)
times=[]
for k in range(12):
    nat=st=tuple(z[k:k+1] for z in init)
    w=t.ones(1,20,device='cuda')
    w[:,5]=10
    for j in range(100):
        v=u[k:k+1,j]
        t.cuda.synchronize()
        tick=time.perf_counter()
        nat=step(nat,v)
        goal=deg(nat)
        f=(j+1)/100
        goal[:,5]+=30*f*f*(3-2*f)
        st,_=control(st,v,goal,w)
        t.cuda.synchronize()
        if k>=2:times.append((time.perf_counter()-tick)*1000)
write('latency',[['count','median_ms','p95','p99','max','over10'],[len(times),*np.percentile(times,[50,95,99,100]),sum(v>10 for v in times)]])
