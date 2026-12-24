import torch,numpy as np,hashlib
import u_control as uc
import fusion as f
from torch.nn.utils.rnn import pad_sequence
from pathlib import Path
def step(x,q,v,state,aux,t):
    out=m(x.expand(-1,2,-1),q,v,**state)
    state={'hidden':out['final_hidden']}
    if 'final_drive_history' in out: state['drive_history']=out['final_drive_history']
    y=out['angles'][:,-1]
    if aux is not None:
        w=scale*gate(f.inputs(y,aux,q,t.float()/100))
        y=y.lerp(aux,w*(t[:,None]>C))
    return y,(y-q)*100,state

@torch.no_grad()
def replay():
    end={}
    for i,t in z['anchors']: end[i]=max(end.get(i,0),t)
    order=sorted(end,key=end.get)
    saved={}
    for a in range(0,len(order),64):
        ids=order[a:a+64]
        x=pad_sequence([torch.tensor(runs[i][1][:end[i]+1]) for i in ids],batch_first=True)
        q=torch.tensor(np.stack([runs[i][2][0] for i in ids]))
        v=torch.zeros_like(q);state={}
        aux=tcn(x) if x.size(1)>C else None
        for t in range(1,x.size(1)):
            q,v,state=step(x[:,t-1:t],q,v,state,aux[:,t-C-1] if t>C else None,torch.full((len(ids),),t))
            if t%50==10:
                for b,i in enumerate(ids):
                    if (i,t) in wanted:
                        past=torch.nn.functional.pad(x[b,max(0,t-C):t],(0,0,max(0,C-t),0))
                        saved[i,t]=[q[b],v[b],past,torch.tensor(t),*map(lambda item:item[b],state.values())]
    return [torch.stack(r) for r in zip(*(saved[tuple(a)] for a in z['anchors']))]

def decode(_,x,s):
    q,v,past,t,h,*hist=s
    state={'hidden':h}
    if hist:state['drive_history']=hist[0]
    aux=tcn(torch.cat([past,x[:,:-1]],1))
    poses=[q]
    for j in range(x.size(1)-1):
        q,v,state=step(x[:,j:j+1],q,v,state,aux[:,j],t+j+1)
        poses.append(q)
    return torch.stack(poses,1).rad2deg()

uc.decode=decode
z,runs,u,don=uc.inputs()
wanted=set(map(tuple,z['anchors']))
assert len(wanted)==883
for k in ['gru','gpm']:
    g=torch.load(k+'_gate.pt',map_location='cpu',weights_only=True)
    for key,path in dict(gru='../run5/checkpoints/best.ckpt',gpm='../run_gpm5/checkpoints/best.ckpt',source='../checkpoints/bestb.ckpt',tcn='best.ckpt').items():
        assert hashlib.sha256(Path(path).read_bytes()).hexdigest()==g['sha256'][key]
    blob=torch.load('best.ckpt',map_location='cpu',weights_only=False)
    cfg=blob['hyper_parameters']['config']['model']
    tcn=f.IndependentTCN(20,40,**cfg['decoder_kwargs'])
    tcn.load_state_dict({n[14:]:w for n,w in blob['state_dict'].items() if n.startswith('model.decoder.')})
    tcn.eval().requires_grad_(False)
    C=tcn.context_steps
    gate=f.make_gate()
    gate.load_state_dict(g['gate'])
    gate.eval().requires_grad_(False)
    scale=g['scale']
    m=uc.model(k).requires_grad_(False)
    print(k,C,scale,'warmup anchors',sum(z['anchors'][:,1]<C))
    s=replay()
    print('replayed')
    with torch.no_grad():
        for b in [0,1,2]:
            i,t=z['anchors'][b]
            x=torch.tensor(runs[i][1][None,:t+51])
            ref=f.rollout(m,x,torch.tensor(runs[i][2][None,0]),{'tcn':(C+1,tcn(x[:,:-1]))},{'D':('tcn','adaptive')},{'tcn':(gate,scale)})[0]
            err=(ref[0,0,t-1:].rad2deg()-decode(m,u[b:b+1],[v[b:b+1] for v in s])[0]).abs().max()
            print('replay error deg',err.item())
            assert err<.02
    cond=torch.stack([u]+[u+(don-u)*a for a in [.25,.5,.75]]+[don],1)
    pred=uc.many(m,cond,s)[:,:,[0,10,20,50]].numpy()
    assert np.isfinite(pred).all()
    np.savez_compressed(k+'_mix.npz',**dict(z,pred=pred))
    rng=np.random.default_rng(42)
    ids=np.array([rng.choice(np.where(z['rec']==r)[0]) for r in np.unique(z['rec'])])
    assert np.array_equal(ids,np.load('../control2/'+k+'_scan.npz')['ids'])
    x=u[ids]; ss=[v[ids] for v in s]
    d=torch.zeros(len(ids),40,requires_grad=True)
    y=decode(m,torch.cat([x[:,:10]+d[:,None],x[:,10:11]],1),ss)[:,10]
    K=torch.stack([torch.autograd.grad(y[:,j].sum(),d,retain_graph=True)[0] for j in range(20)],1).double()
    orig=torch.tensor(np.load('../control2/'+k+'_scan.npz')['K']).double()
    for name,B in [('scan',K),('transfer',(K.sum(0)-K)/47),('fixed',(orig.sum(0)-orig)/47)]:
        I=torch.eye(20,dtype=torch.double)
        mat=B.transpose(1,2)
        pinv=mat@torch.linalg.solve(B@mat+.01*(B.square().sum((1,2))/20)[:,None,None]*I,I.expand(len(B),20,20))
        acts=[]
        for matrix in [mat,pinv]:
            D=matrix[:,:,[2,5,9,13,17]].transpose(1,2).float()
            D=.25*D/D.norm(dim=-1,keepdim=True).clamp_min(1e-8)
            acts.extend([-D,D])
        xx=x[:,None].repeat(1,21,1,1)
        xx[:,1:,:10]+=torch.cat(acts,1)[:,:,None]
        yy=uc.many(m,xx.clamp(0,1),ss)
        steer=(yy[:,1:,[10,20,50]]-yy[:,:1,[10,20,50]]).reshape(len(ids),2,2,5,3,20)
        assert steer.isfinite().all()
        np.savez_compressed(k+'_'+name+'.npz',steering=steer,ids=ids,K=B)
    print(k,'done')
