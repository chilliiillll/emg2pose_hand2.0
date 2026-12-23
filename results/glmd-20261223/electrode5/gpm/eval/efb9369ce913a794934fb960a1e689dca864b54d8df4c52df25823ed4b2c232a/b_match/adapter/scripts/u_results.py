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
z=np.load(D.parent/'drive_ablation/gpm_mix.npz');j=z['joint']
for k in ('gpm',):
 def load(part):return np.load(D/(k+'_'+part+'.npz'))
 s=load('scan');tr=load('transfer')
 for h,t in enumerate(times):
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
for name,rows in R.items():
 with (D/(name+'.csv')).open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
