from pathlib import Path
import numpy as np,csv
from collections import defaultdict
from emg2pose_hand.constants import JOINT_NAMES
D=Path(__file__).resolve().parents[2]/'control2'
R=defaultdict(list)
def emit(name,**kw):R[name].append(kw)
times=[100,200,500]
def scores(e,j):
 r=-e[np.arange(len(j)),:,:,j]
 other=(abs(e).sum(-1)-abs(r))/19
 return r,other
def boot(y):
 rng=np.random.default_rng(42)
 w=1.
 for name in ('rec','don'):
  _,codes=np.unique(z[name],return_inverse=True);n=max(codes)+1
  w=w*rng.multinomial(n,np.full(n,1/n),1500)[:,codes]
 w=w[w.sum(1)>0]
 return np.quantile(w@y/w.sum(1),[.025,.975])
z=np.load(D.parent/'drive_ablation/gru_mix.npz');j=z['joint']
for k in ('gru','gpm'):
 def load(part):return np.load(D/(k+'_'+part+'.npz'))
 s=load('scan');tr=load('transfer')
 for h,t in enumerate(times):
  J=s['J'][:,h].astype(float)
  sv=np.linalg.svd(J,compute_uv=False)
  w=sv**2/(sv**2).sum(1,keepdims=True)
  r=np.sqrt((J**2).mean(0))
  emit('U9',model=k,ms=t,rank=np.median(np.linalg.matrix_rank(J)),effective_rank=np.median(np.exp(-(w*np.log(w)).sum(1))),rank10pct=np.median((sv>sv[:,0:1]*.1).sum(1)),top_sv=np.median(sv[:,0]),condition=np.median(sv[:,0]/sv[:,-1]),top_energy_pct=100*np.median(w[:,0]),first3_pct=100*np.median(w[:,:3].sum(1)),max_joint_pct=100*np.mean((J**2).max(1)/(J**2).sum(1)),fd_relative_RMS=np.linalg.norm(s['fd'][:,h]-s['ad'][:,h])/np.linalg.norm(s['fd'][:,h]))
  for a,name in enumerate(JOINT_NAMES):
   emit('U9_RMS',model=k,ms=t,joint=name,**{'U%02d'%(i+1):v for i,v in enumerate(r[a])})
  e=s['effect'][:,:,:,h];margin=s['margin']
  H=(e[:,0]-e[:,1])/(2*margin[:,:,None])
  size=np.sqrt(np.mean(H**2,axis=0));order=np.argsort(-size,axis=1)
  for i in range(40):
   f=order[i,0]
   emit('U8',model=k,ms=t,dim=i+1,top=JOINT_NAMES[f],second=JOINT_NAMES[order[i,1]],third=JOINT_NAMES[order[i,2]],rms_deg_per_unit=size[i,f],signed_mean=H[:,i,f].mean(),positive_pct=100*(H[:,i,f]>0).mean(),top_consistency_pct=100*(np.argmax(abs(H[:,i]),axis=1)==f).mean(),top_energy_pct=100*size[i,f]**2/(size[i]**2).sum(),mean_abs_deg=abs(e[:,:,i,f]).mean())
  a,b=e[:,0],e[:,1]
  v=tr['y'];pos,neg=scores(v-v[:,0:1],j)[0][:,1:,h].T
  emit('U10',model=k,ms=t,dim_asymmetry_pct=100*np.linalg.norm(a+b)/(np.linalg.norm(a)+np.linalg.norm(b)),positive_ext=pos.mean(),negative_flex=-neg.mean(),extension_hit_pct=100*(pos>0).mean(),flexion_hit_pct=100*(neg<0).mean(),both_hit_pct=100*((pos>0)&(neg<0)).mean(),paired_abs_asymmetry_pct=100*np.abs(pos+neg).sum()/(abs(pos)+abs(neg)).sum())
  for src,arr in [('local',s),('transfer',tr)]:
   for im,meth in enumerate(['gradient','ridge']):
    A=arr['steering'][:,im,:,:,h]
    rows=[]
    for f,target in enumerate([2,5,9,13,17]):
     a=A[:,:,f];y=a[:,:,target]*np.array([-1,1])[None,:]
     other=abs(np.delete(a,np.s_[f*4:f*4+4],axis=-1))
     rows.append(np.stack([y,other.mean(-1),other.max(-1),a[:,:,target]**2,(a**2).sum(-1),(np.delete(a,np.s_[f*4:f*4+4],axis=-1)**2).sum(-1)]))
    for finger,data in zip(['thumb','index','middle','ring','pinky','all'],rows+[np.concatenate(rows,axis=1)]):
     y,ot,mx,energy,total,leak=data
     emit('U12',model=k,ms=t,source=src,method=meth,finger=finger,target_deg=y.mean(),ext_deg=y[:,0].mean(),flex_deg=y[:,1].mean(),hit_pct=100*(y>0).mean(),other_finger_joint_deg=ot.mean(),max_other_deg=mx.mean(),dominant_pct=100*(y>mx).mean(),finger_energy_pct=100*(1-leak.sum()/total.sum()))
 gain=load('gain');Y=gain['y'];r,o=scores(Y-Y[:,:1],j)
 for h,t in enumerate(times):
  for i,g in enumerate([0,.25,.5,.75,1,1.25,1.5,2,3]):
   emit('U11',model=k,ms=t,gain=g,target_deg=r[:,i,h].mean(),hit_pct=100*(r[:,i,h]>0).mean(),other_deg=o[:,i,h].mean(),clip_pct=100*gain['clip'][:,i].mean(),target_abs=abs(r[:,i,h]).mean())
 rel=load('release');a,b=scores(rel['effect'],j[rel['ids']])
 assert np.allclose(a[:,0,:51],a[:,1,:51],atol=1e-3)
 for i in [10,20,30,40,50,55,60,70,80,90,100]:
  emit('U13',model=k,ms=i*10,target_deg=a[:,0,i].mean(),hit_pct=100*(a[:,0,i]>0).mean(),abs_target=abs(a[:,0,i]).mean(),other_deg=b[:,0,i].mean(),continuing_deg=a[:,1,i].mean(),abs_continuing=abs(a[:,1,i]).mean(),residual_pct=100*abs(a[:,0,i]).mean()/abs(a[:,0,50]).mean())
 for tag in ['original','plain','mono']:
  v=load(tag+'_eval');y=v['y'][:,:,1:]
  acc=v['acc'].sum(0)
  r,o=scores(y-y[:,0:1],j)
  for h,t in enumerate(times):
   x=r[:,:,h];up=(np.diff(x,axis=1)>0).all(1)
   if tag=='plain':
    if h==0:prev=[]
    prev.append(up)
   lo,hi=boot(100*(up.astype(float)-prev[h])) if tag=='mono' else ('','')
   emit('P2',model=k,tag=tag,ms=t,N=int(acc[2]),MAE=acc[1]/acc[2],strict_pct=100*up.mean(),hit_pct=100*(x[:,-1]>0).mean(),target_deg=x[:,-1].mean(),slope=(x@np.array([-.8,-.4,0,.4,.8])).mean(),other_deg=o[:,-1,h].mean(),delta_strict_lo=lo,delta_strict_hi=hi)
for name,rows in R.items():
 with (D/(name+'.csv')).open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
