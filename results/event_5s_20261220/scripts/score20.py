import numpy as np,json,hashlib,csv
from pathlib import Path as P
from collections import defaultdict
from scripts.paired_metrics import motion,horizons,FLEX,JOINT_NAMES
out=P('supp20/evaluation')
out.mkdir(exist_ok=True)
data=defaultdict(dict)
def add(key,r,k,x,w=None):
 x=np.asarray(x,float)
 if x.size:data[key].setdefault(r,np.zeros((4,2)))[k]+=[x.sum(),x.size if w is None else w]
paths=[P('event_eval')/m for m in ['gru','gpm']]
for b,path in enumerate(paths):
 done=json.loads((path/'completed.json').read_text())
 for role,d in zip(['long','short'],[['run5','run_gpm5'][b],path.name+'_5s_event']):
  assert done['sha256'][role]==hashlib.sha256((P(d)/'checkpoints/best.ckpt').read_bytes()).hexdigest()
 for f in ['full','validation']:
  z=json.loads((path/(f+'.json')).read_text())
  if f=='validation':
   if not b:files=z['files']
   assert files==z['files']
   print(len(files),z['events']['long'])
   continue
  assert len(z['rows'])==6135
  for row in z['rows']:
   for k,t in enumerate(['long','short'],2*b):
    for group in ['all',row['segment']]:
     add('rollout/test/'+group,row['file'],k,row[t])
     add('rollout/test_frames/'+group,row['file'],k,row[t]*row['frames'],row['frames'])
for i,p in enumerate(sorted((paths[0]/'predictions').glob('*.npz'))):
 a,c=[dict(np.load(d/'predictions'/p.name)) for d in paths]
 for j in ['truth','lengths']:assert np.array_equal(a[j],c[j])
 q=a['truth'];l=a['lengths']
 if not len(l):continue
 for k,x in enumerate([a['long'],a['short'],c['long'],c['short']]):
  assert x.dtype==np.float32
  for name,v in horizons(q,x,l).items():add('rollout/'+name,i,k,v)
  err=abs(np.rad2deg(x-q))
  for f,n in enumerate(['thumb','index','middle','ring','pinky']):add('rollout/'+n,i,k,err[:,4*f:4*f+4])
  for u,v in zip(np.split(q,l.cumsum()[:-1]),np.split(x,l.cumsum()[:-1])):
   if len(u)<21:continue
   for s,name in [(1,'ext'),(-1,'flex')]:
    m=motion(s*u,s*v)
    if s==1:
     for t in ['hold_mae_deg','hold_drift_deg_s']:add('rollout/'+t,i,k,m[t])
     add('rollout/hold_net_deg',i,k,m['hold_drift_deg_s']*.2)
    base='amplitude/'+name+'/'
    for t in ['endpoint_deg','miss_fraction','onset_delay_ms']:add(base+t,i,k,m['extension_'+t])
    idx=np.arange(0,len(u)-20,20)[:,None]+np.arange(21)
    y,z=[np.rad2deg(s*h)[idx][:,:,FLEX] for h in [u,v]]
    delta=y[:,0]-y[:,-1];mask=delta>=20
    if not mask.any():continue
    step=(z[:,0]-z[:,-1])[mask]
    ratio=step/delta[mask]
    add(base+'recovery',i,k,ratio)
    add(base+'travel_deg',i,k,step)
    speed=lambda h:abs(np.diff(h,axis=1)).max(1)[mask]
    add(base+'peak',i,k,speed(z)/speed(y))
    for j,joint in enumerate(FLEX):add(base+JOINT_NAMES[joint],i,k,ratio[np.where(mask)[1]==j])
for key,d in data.items():
 a=sum(d.values())
 assert (a[:,1]>0).all(),key
 if key.endswith('recovery'):
  print(key,a[:,1],a[:,0]/a[:,1])
  assert np.all(a[:,1]==(41271 if '/ext/' in key else 41626))
np.savez_compressed(out/'records.npz',**{key:np.stack(list(d.values())) for key,d in data.items()})
