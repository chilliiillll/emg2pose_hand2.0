from drive_states import root,out,model,probes
import numpy as np,torch,sys
from emg2pose_hand.constants import JOINT_NAMES
dest=root/'control2'
def inputs():
 z=dict(np.load(out/'gru_mix.npz'))
 runs=list(probes.observed(root/'p0'))
 def get(key):return torch.tensor(np.stack([runs[i][1][t:t+51] for i,t in z[key]]))
 return z,runs,get('anchors'),get('source')
def states(k,anchors):
 ids,s=torch.load(out/(k+'_states.pt'),map_location='cpu',weights_only=True)
 lookup={a:i for i,a in enumerate(ids)}
 return [v[[lookup[tuple(a)] for a in anchors]] for v in s]
def decode(m,u,s):
 q,v,h,*hist=s
 return m(u,q,v,hidden=h,**({'drive_history':hist[0]} if hist else {}))['angles'].rad2deg()
@torch.no_grad()
def many(m,cond,s,b=192):
 n,c,t,d=cond.shape
 idx=torch.arange(n).repeat_interleave(c)
 u=cond.flatten(0,1)
 ans=[]
 for a in range(0,len(idx),b):
  ans.append(decode(m,u[a:a+b],[v[idx[a:a+b]] for v in s]))
 return torch.cat(ans).view(n,c,t,20)
def jac(m,x,s,pulse):
 d=torch.zeros(len(x),40,requires_grad=True)
 mask=(torch.arange(51)<pulse).float()
 y=decode(m,x+mask[None,:,None]*d[:,None,:],s)
 return torch.stack([torch.stack([torch.autograd.grad(y[:,t,j].sum(),d,retain_graph=True)[0] for j in range(20)],1) for t in ([10,20,50] if pulse==1 else [10])],1)
def scan(k,z,runs,u,don):
 m=model(k).requires_grad_(False)
 # one anchor per recording, random then fixed
 rng=np.random.default_rng(42)
 ids=np.array([rng.choice(np.where(z['rec']==r)[0]) for r in np.unique(z['rec'])])
 s=states(k,z['anchors'][ids]);x=u[ids]
 J=jac(m,x,s,1);K=jac(m,x,s,10)[:,0]
 print(k,'J',J.shape,flush=True)
 # central finite difference check at the true first-frame input
 du=torch.randn(x[:,0].shape,generator=torch.Generator().manual_seed(4))
 du=du/du.norm(dim=1,keepdim=True)
 xx=x[:,None].repeat(1,2,1,1)
 xx[:,0,0]+=.002*du;xx[:,1,0]-=.002*du
 yy=many(m,xx,s)
 fd=(yy[:,0,[10,20,50]]-yy[:,1,[10,20,50]])/.004
 ad=(J@du[:,None,:,None]).squeeze(-1)
 print(k,'Jac check RMS',fd.square().mean().sqrt().item(),(fd-ad).square().mean().sqrt().item(),flush=True)
 # symmetric offset limited to available headroom in both directions for 100 ms
 margin=torch.minimum(x[:,:10],1-x[:,:10]).amin(1).clamp(0,.05)
 delta=torch.diag_embed(margin)
 edits=torch.cat([delta*0,delta,-delta],1)[:,39:]
 xx=x[:,None].repeat(1,81,1,1)
 xx[:,:,:10]+=edits[:,:,None]
 yy=many(m,xx,s)
 effect=(yy[:,1:,[10,20,50]]-yy[:,:1,[10,20,50]]).reshape(len(ids),2,40,3,20)
 # make five independent MCP FE edits, compare matched input norm
 joints=[2,5,9,13,17]
 B=K.double()
 I=torch.eye(20,dtype=torch.double)
 columns=B.transpose(1,2)
 ridge=columns@torch.linalg.solve(B@columns+.01*(B.square().sum((1,2))/20)[:,None,None]*I,I.expand(len(B),20,20))
 acts=[]
 for matrix in [columns,ridge]:
  D=matrix[:,:,joints].transpose(1,2).float()
  D=.25*D/D.norm(dim=-1,keepdim=True).clamp_min(1e-8)
  acts.extend([-D,D])
 xx=x[:,None].repeat(1,21,1,1)
 xx[:,1:,:10]+=torch.cat(acts,1)[:,:,None]
 actual=(xx[:,1:,:10].clamp(0,1)-x[:,None,:10]).norm(dim=-1).mean(-1)
 yy=many(m,xx.clamp(0,1),s)
 steering=(yy[:,1:,[10,20,50]]-yy[:,:1,[10,20,50]]).reshape(len(ids),2,2,5,3,20)
 np.savez_compressed(dest/(k+'_scan.npz'),ids=ids,J=J,K=K,margin=margin,effect=effect,steering=steering,norm=actual,fd=fd,ad=ad)
 print(k,'scanned',flush=True)
def gain(k,z,runs,u,don):
 m=model(k);s=states(k,z['anchors'])
 idx=torch.arange(len(u));j=torch.tensor(z['joint'])
 groups=[]
 for a in range(0,len(u),96):
  i=idx[a:a+96]
  mix=u[i,None]+torch.tensor([0,.25,.5,.75,1,1.25,1.5,2,3])[None,:,None,None]*(don[i,None]-u[i,None])
  y=many(m,mix.clamp(0,1),[v[i] for v in s])
  groups.append((y[:,:,[10,20,50]],((mix[:,:,:50]<0)|(mix[:,:,:50]>1)).float().mean((2,3))))
 y,clip=[torch.cat(v) for v in zip(*groups)]
 assert np.max(abs(y[:,:5].numpy()-np.load(out/(k+'_mix.npz'))['pred'][:,:,1:]))<.002
 np.savez_compressed(dest/(k+'_gain.npz'),y=y,clip=clip)
 ids=np.array([a for a,(i,t) in enumerate(z['anchors']) if len(runs[i][1])>t+100])
 base=torch.tensor(np.stack([runs[i][1][t:t+101] for i,t in z['anchors'][ids]]))
 # constant drive difference vs hold, release to actual original trajectory
 offset=(don[ids,:10]-u[ids,:10]).mean(1)
 seq=base[:,None].repeat(1,3,1,1)
 seq[:,1,:50]+=offset[:,None];seq[:,2,:100]+=offset[:,None]
 r=many(m,seq.clamp(0,1),[v[ids] for v in s])
 np.savez_compressed(dest/(k+'_release.npz'),ids=ids,effect=r[:,1:]-r[:,:1])
 print(k,'gain release',len(ids),flush=True)
if __name__=='__main__':
 data=inputs()
 for fn in (scan,gain):
  for k in ('gru','gpm'):fn(k,*data)
