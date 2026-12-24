from base import *
import numpy as np
from scipy.spatial import cKDTree
torch.set_num_threads(3)
root=next(Path('../gru/eval').glob('*/b_electrode'))
ref=root.parent/'b_match'
def mix(p):
    return dict(np.load(p/'drive_ablation/gru_mix.npz'))
a,b=mix(root),mix(ref)
for key in ('rec','don','anchors','source','joint','truth','donor'):
    np.testing.assert_array_equal(a[key],b[key])
def bootstrap():
    rng=np.random.default_rng(42)
    results={}
    def compare(name,x,y,w):
        diff=x-y
        boot=(w@diff)/w.sum(1)
        results[name]=dict(electrode=float(x.mean()),match=float(y.mean()),diff=float(diff.mean()),
                           ci95=np.quantile(boot,[.025,.975]).tolist())
    w=1.
    for key in ['rec','don']:
        files,idx=np.unique(a[key],return_inverse=True)
        n=len(files)
        w=w*rng.multinomial(n,np.full(n,1/n),5000)[:,idx]
    w=w[w.sum(1)>0]
    for h,ms in enumerate([100,200,500],1):
        x,y=[-z['pred'][np.arange(len(z['joint'])),:,h,z['joint']] for z in (a,b)]
        compare(f'U7_{ms}_deg',x[:,-1]-x[:,0],y[:,-1]-y[:,0],w)
        compare(f'U7_{ms}_strict',(np.diff(x)>0).all(1)*1.,(np.diff(y)>0).all(1)*1.,w)
    scans=[np.load(p/'control2/gru_scan.npz') for p in (root,ref)]
    ids=scans[0]['ids']
    np.testing.assert_array_equal(ids,scans[1]['ids'])
    n=len(ids)
    assert len(np.unique(a['rec'][ids]))==n
    w=rng.multinomial(n,np.full(n,1/n),5000)
    for src,sets in [('local',scans),('transfer',[np.load(p/'control2/gru_transfer.npz') for p in (root,ref)])]:
        for j,method in enumerate(['gradient','ridge']):
            for h,ms in enumerate([100,200,500]):
                def score(s):
                    e=s['steering'][:,j,:,:,h]
                    v=np.stack([e[:,:,i,k] for i,k in enumerate([2,5,9,13,17])],-1)*np.array([-1,1])[None,:,None]
                    other=np.stack([np.abs(np.delete(e[:,:,i],np.s_[4*i:4*i+4],axis=-1)).max(-1) for i in range(5)],-1)
                    return [q.mean((1,2)) for q in (v,v>0,v>other,other)]
                for name,x,y in zip(['deg','hit','dominant','max_other'],score(sets[0]),score(sets[1])):
                    compare(f'U12_{src}_{method}_{ms}_{name}',x,y,w)
    Path('bootstrap.json').write_text(json.dumps(results,indent=2))
    print('paired bootstrap',len(results))
    K=scans[0]['K']
    def consistency(M):
        dominant=np.abs(M).argmax(1)
        return [dict(drive=i+1,joint=int(j),agreement=float((dominant[:,i]==j).mean()),
                     positive=float((M[:,j,i]>0).mean()),mean_deg=float(M[:,j,i].mean()))
                for i,j in enumerate([np.bincount(row).argmax() for row in dominant.T])]
    Path('consistency.json').write_text(json.dumps({str(h):consistency(M) for h,M in
        zip(['pulse100','pulse200','pulse500','sustained100'],[*scans[0]['J'].transpose(1,0,2,3),K])},indent=2))
    return ids

def observed():
    runs=[]
    cache=root/'p0/drives'
    for e in json.loads((cache/'manifest.json').read_text())['entries']:
        if e['fold']!='score':
            continue
        with np.load(cache/("%04d.npz"%e['id'])) as z:
            if len(z['lengths']):
                for u,q in zip(*(np.split(z[k],np.cumsum(z['lengths'])[:-1]) for k in ('drive','truth'))):
                    if len(q)>20:
                        runs.append((e['filename'],u,q))
    return runs

def cross(runs):
    fe=np.array([0,2,3,5,6,7,9,10,11,13,14,15,17,18,19])
    keys=[(i,t) for i,(_,u,q) in enumerate(runs) for t in range(10,len(q)-50,50)]
    pose=np.rad2deg(np.stack([runs[i][2][t:t+11] for i,t in keys]))
    files=np.array([runs[i][0] for i,t in keys])
    v=pose[:,10]-pose[:,0]
    joint=fe[np.abs(v[:,fe]).argmax(1)]
    d=v[np.arange(len(v)),joint]
    matches=[]
    for j in fe:
        for sign in [-1,1]:
            ids=np.where((joint==j)&(sign*d>=10))[0]
            if len(ids)<2:
                continue
            tree=cKDTree(v[ids])
            for k,i in enumerate(ids):
                dist,order=tree.query(v[i],k=min(len(ids),128))
                for score,l in zip(dist,order):
                    r=ids[l]
                    gap=np.sqrt(np.mean((pose[i,0]-pose[r,0])**2))
                    if files[i]!=files[r] and gap>=10 and score<=5*np.sqrt(20):
                        matches.append([i,r,j,sign,gap,score/np.sqrt(20)])
                        break
    np.savez('cross_state.npz',anchors=keys,files=files,matches=matches)
    print('cross-state matches',len(matches))

def control(ids,runs):
    m=net().decoder.requires_grad_(False)
    keys,s=load(root/'drive_ablation/gru_states.pt')
    lookup={tuple(k):i for i,k in enumerate(keys)}
    anchors=a['anchors'][ids]
    ix=[lookup[tuple(k)] for k in anchors]
    x=torch.tensor(np.stack([runs[i][1][t:t+51] for i,t in anchors])).float().repeat_interleave(10,0)
    q,v,h=[z[ix].repeat_interleave(10,0) for z in s]
    base=m(x,q,hidden=h)['angles']
    direction=torch.eye(20)[[2,5,9,13,17]].repeat(2,1)*torch.tensor([-1,1]).repeat_interleave(5)[:,None]
    results=[]
    for amp in (10,20,30):
        for mode in ['open','closed']:
            y,state=q,h
            trace=[]
            for k in range(5):
                u=x[:,k*10:k*10+11]
                def step(d):
                    return m((u+d[:,None]).clamp(0,1),y,hidden=state)
                target=direction.repeat(len(ids),1)*np.deg2rad(amp)
                if mode=='closed' or k==0:
                    d=torch.zeros(len(x),40,requires_grad=True)
                    end=step(d)['angles'][:,-1]
                    J=torch.stack([torch.autograd.grad(e.sum(),d,retain_graph=True)[0] for e in end.T],1)
                    err=base[:,10*k+10]+target-end.detach()
                    solve=torch.linalg.solve(J@J.transpose(1,2)+.001*torch.eye(20),err[:,:,None])
                    edit=(J.transpose(1,2)@solve).squeeze(-1)
                    edit=edit/(edit.norm(dim=1,keepdim=True)/.5).clamp_min(1)
                z=step(edit)
                y,state=z['angles'][:,-1],z['final_hidden']
                trace.append((y-base[:,10*k+10]).rad2deg())
            path=torch.stack(trace,1)
            score=(path*direction.repeat(len(ids),1)[:,None]).sum(2)
            results.append(dict(mode=mode,deg=amp,target=score.mean(0).tolist(),
              mae=float((score[:,-1]-amp).abs().mean()),hit=float((score[:,-1]>0).float().mean()),
              off_target=float((path[:,-1]*(target==0)).abs().sum(1).mean()/19)))
            save(path,f'{mode}{amp}.pt')
    Path('control.json').write_text(json.dumps(results,indent=2))
    print('control done')

if __name__=='__main__':
    ids=bootstrap()
    runs=observed()
    cross(runs)
    control(ids,runs)
