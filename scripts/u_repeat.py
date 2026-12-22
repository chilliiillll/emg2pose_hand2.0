from pathlib import Path
import numpy as np,csv
D=Path(__file__).resolve().parents[2]/'control2'
z=np.load(D.parent/'drive_ablation/gru_mix.npz')
j=z['joint']
w=1.
rng=np.random.default_rng(42)
for a in ['rec','don']:
 _,c=np.unique(z[a],return_inverse=True);n=c.max()+1
 w=w*rng.multinomial(n,np.full(n,1/n),2000)[:,c]
w=w[w.sum(1)>0];w=w/w.sum(1,keepdims=True)
out=[];deltas=[]
for k in ('gru','gpm'):
 by={}
 for seed in (42,43,44):
  folder=D if seed==42 else D/str(seed)
  for tag in ('plain','mono'):
   f=np.load(folder/(k+'_'+tag+'_eval.npz'))
   p=f['y'];acc=f['acc'].sum(0);assert acc[2]==676344
   x=p[np.arange(len(p)),:,:,j];r=x[:,0:1]-x
   for h,t in enumerate([100,200,500],1):
    up=(np.diff(r[:,:,h],axis=1)>0).all(1)
    by[seed,t,tag]=up.astype(float)*100
    out.append([k,seed,t,tag,acc[1]/acc[2],100*up.mean(),100*(r[:,-1,h]>0).mean(),r[:,-1,h].mean(),((abs(p[:,-1,h]-p[:,0,h]).sum(1)-abs(r[:,-1,h]))/19).mean()])
 for t in (100,200,500):
  d=np.array([by[s,t,'mono']-by[s,t,'plain'] for s in (42,43,44)])
  deltas.append([k,t,*d.mean(1),d.mean(),*np.quantile(w@d.mean(0),[.025,.975])])
for name,header,rows in [('P2_seeds','model seed ms tag MAE strict_pct hit_pct target_deg other_deg',out),('P2_gain','model ms seed42_pp seed43_pp seed44_pp mean_pp ci_low ci_high',deltas)]:
 with (D/(name+'.csv')).open('w',newline='') as f:
  wr=csv.writer(f);wr.writerow(header.split());wr.writerows(rows)
 print(name)
 for row in rows:
  if name=='P2_gain' or row[2]==100:print(*[round(v,3) if not isinstance(v,str) else v for v in row])
