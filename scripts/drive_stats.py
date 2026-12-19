import numpy as np,csv
from pathlib import Path
out=Path(__file__).resolve().parents[2]/'drive_ablation'
def write(name,rows):
 with (out/(name+'.csv')).open('w',newline='') as f:
  w=csv.writer(f);w.writerows(rows)
def check(task):
 for k in ('gru','gpm'):
  a=np.load(out/('gru_'+task+'.npz'));b=np.load(out/(k+'_'+task+'.npz'))
  for key in a.files:
   if key!='pred':assert np.array_equal(a[key],b[key])
def boot(z,ix):
 # Pigeonhole bootstrap by recipient recording and donor recording
 rng=np.random.default_rng(42)
 weights=1.
 for name in ['rec','don']:
  _,codes=np.unique(z[name][ix],return_inverse=True)
  n=max(codes)+1
  weights=weights*rng.multinomial(n,np.full(n,1/n),2000)[:,codes]
 weights=weights[weights.sum(1)>0].astype(float)
 return weights/weights.sum(axis=1,keepdims=True)
def values(z):
 p=z['pred'];n=len(p);i=np.arange(n);j=z['joint']
 x=p[i,:,:,j];e=x[:,0:1]-x
 other=(abs(p-p[:,0:1]).sum(-1)-abs(e))/19
 return i,j,p,x,e,other
mix=[['model','subset','ms','N','unique_donors','recordings','slope_deg','slope_low','slope_high','strict_up_pct','strict_down_pct','positive_slope_pct','hit_pct','target_deg','target_low','target_high','other_abs_deg','absolute_target_deg','donor_true_extension_deg','raw_extension_deg']]
curve=[['model','subset','ms','alpha','target_deg','other_abs_deg','direction_pct','raw_extension_deg']]
individual=[['model','pair','ms','joint','donor_segment','slope','strict_up','relative_0','relative_25','relative_50','relative_75','relative_100','other_abs_100']]
import sys
mode=sys.argv[1] if len(sys.argv)>1 else 'mix'
check(mode)
slopes={}
for k in ('gru','gpm'):
 z=np.load(out/(k+'_'+mode+'.npz'));i,j,p,x,e,other=values(z)
 actual=z['donor'][i,0,j][:,None]-z['donor'][i,:,j]
 _,ids,count=np.unique(z['source'],axis=0,return_counts=True,return_inverse=True)
 for h in [1,2,3]:
  t=[0,100,200,500][h]
  r=e[:,:,h].astype(float)
  slope=r@np.array([-.8,-.4,0,.4,.8])
  slopes[k,t]=slope
  up=(np.diff(r,axis=1)>0).all(1);down=(np.diff(r,axis=1)<0).all(1)
  for b in i:individual.append([k,b,t,j[b],ids[b],slope[b],int(up[b]),*r[b],other[b,-1,h]])
  for tag,idx in [('all',i),('donor_equal',i),('sustained',i[(actual[:,1:]>=10).all(1)]),('return',i[actual[:,3]<0])]:
   w=1/count[ids[idx]] if tag=='donor_equal' else np.ones(len(idx))
   def avg(a):return np.average(a[idx],axis=0,weights=w)
   B=boot(z,idx)*w
   B/=B.sum(1,keepdims=True)
   def ci(a):return np.quantile(B@a[idx],[.025,.975])
   raw=x[:,:,0]-x[:,:,h]
   mix.append([k,tag,t,len(idx),len(set(ids[idx])),len(set(z['rec'][idx])),avg(slope),*ci(slope),100*avg(up),100*avg(down),100*avg(slope>0),100*avg(r[:,-1]>0),avg(r[:,-1]),*ci(r[:,-1]),avg(other[:,-1,h]),avg(abs(r[:,-1])),avg(actual[:,h]),avg(raw[:,-1])])
   for a in range(5):curve.append([k,tag,t,a/4,avg(r[:,a]),avg(other[:,a,h]),100*avg(r[:,a]>0) if a else '',avg(raw[:,a])])
if mode=='common':
 assert np.array_equal(np.load(out/'gru_common.npz')['pred'][:,:,0],np.load(out/'gpm_common.npz')['pred'][:,:,0])
 write('U7_common',mix);write('U7_common_curve',curve);sys.exit()
write('U7_summary',mix);write('U7_curve',curve);write('U7_pairs',individual)
for t in [100,200,500]:
 diff=slopes['gru',t]-slopes['gpm',t]
 print(t,'slope GRU-GPM',diff.mean(),np.quantile(boot(z,i)@diff,[.025,.975]))
ctrl=[['model','task','ms','condition','N','target_mae','other_mae','all_mae','direction_hit_pct','opposite_effect_pct','target_signed_effect','other_abs_effect','target_motion_along_original','all_mae_increase']]
for task in ['active','hold']:
 check(task)
 for k in ('gru','gpm'):
  z=np.load(out/(k+'_'+task+'.npz'));i,j,p,x,e,other=values(z)
  if task=='hold':
   origin=np.load(out/(k+'_mix.npz'))
   sel={tuple(v):l for l,v in enumerate(origin['anchors'])}
   assert np.allclose(p[:,0],origin['pred'][[sel[tuple(v)] for v in z['anchors']],0],atol=.001)
  for tag,idx in ([('active',i),('extension',i[z['sign']<0]),('flexion',i[z['sign']>0])] if task=='active' else [('hold',i)]):
   for h,t in enumerate([100,200,500],1):
    err=abs(p[:,:,h]-z['truth'][:,None,h]);te=err[i,:,j];oe=(err.sum(-1)-te)/19
    s=z['sign'][:,None] if task=='active' else -np.ones((len(i),1))
    motion=(x[:,:,h]-x[:,:,0])*s
    effect=e[:,:,h]*s
    for a in range(7):
     def av(y):return float(y[idx,a].mean())
     ctrl.append([k,tag,t,'U'+str(a),len(idx),av(te),av(oe),av(err.mean(-1)),100*av(motion>0) if tag!='hold' else '',100*av(effect>0) if a else '',av(effect),av(other[:,:,h]),av(motion),av(err.mean(-1)-err[:,0:1].mean(-1))])
write('U0_U6',ctrl)
