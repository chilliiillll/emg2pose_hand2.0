from drive_states import model,probes,root,out
import numpy as np,torch,sys,json
from scipy.spatial import cKDTree
from emg2pose_hand.constants import JOINT_NAMES
runs=list(probes.observed(root/'p0'))
fe=probes.FLEXION
anchors=[(i,t) for i,(_,u,q,_) in enumerate(runs) for t in range(10,len(q)-50,50)]
q=np.rad2deg(np.stack([runs[i][2][t:t+51] for i,t in anchors]))
files=np.array([runs[i][0] for i,t in anchors])
delta=q[:,10,fe]-q[:,0,fe]
target=fe[np.abs(delta).argmax(1)]
signed=delta[np.arange(len(q)),np.abs(delta).argmax(1)]
hold=np.where((np.ptp(q[:,:,fe],axis=1).max(1)<=5)&(abs(delta).max(1)<=2))[0]
ext=np.where(signed<=-10)[0]; flex=np.where(signed>=10)[0]
def match(rec,don,same):
 tree=cKDTree(q[don,0])
 ans=[]
 for i in rec:
  ds,ids=tree.query(q[i,0],k=128,distance_upper_bound=15*np.sqrt(20))
  for d,idx in zip(ds,ids):
   if idx==len(don):break
   j=don[idx]; joint=target[j]
   if files[i]==files[j] or (same and target[i]!=joint) or abs(q[i,0,joint]-q[j,0,joint])>10:continue
   ans.append((i,j,joint));break
 return ans
pairs={'mix':match(hold,ext,False),'active':match(ext,flex,True)+match(flex,ext,True)}
# For U6 on hold anchors, the opposite of the U7 extension is flexion of the same joint.
joint_hold={i:j for i,_,j in pairs['mix']}
target_orig=target.copy()
for i,j in joint_hold.items():target[i]=j
pairs['hold']=match(list(joint_hold),flex,True)
target[:]=target_orig
pairs['common']=pairs['mix']
print('hold ext flex' ,len(hold),len(ext),len(flex),'matches',list(map(len,pairs.values())))
def drive(index,delay=0):
 i,t=anchors[index]
 return runs[i][1][t-delay:t-delay+51]
@torch.inference_mode()
def evaluate(k,task):
 m=model(k)
 ids,states=torch.load(out/(k+'_states.pt'),map_location='cpu',weights_only=True)
 lookup={tuple(x):i for i,x in enumerate(ids)}
 a,b,j=np.array(pairs[task]).T
 rng=np.random.default_rng(42)
 results=[]
 mean=None if task in ('mix','common') else np.load(out/'mean_replicates.npy').mean(0).astype('f')
 for l in range(0,len(a),96):
  r=a[l:l+96];d=b[l:l+96]
  u=np.stack([drive(i) for i in r]);other=np.stack([drive(i) for i in d])
  if task in ('mix','common'):
   cond=[u]+[u+(other-u)*v for v in (.25,.5,.75)]+[other]
  else:
   shuffled=u.copy()
   for row in shuffled:rng.shuffle(row[:50])
   cond=[u,np.broadcast_to(u[:,:1],u.shape),np.broadcast_to(mean,u.shape),shuffled]+[np.stack([drive(i,delay) for i in r]) for delay in (5,10)]+[other]
  ix=[lookup[anchors[i]] for i in r]*len(cond)
  pose,v,h,*hist=[x[ix] for x in states]
  if task=='common':
   truth=np.stack([runs[i][2][t-1:t+1] for i,t in (anchors[j] for j in r)])
   pose=torch.tensor(truth[:,1]).repeat(len(cond),1)
   v=torch.tensor((truth[:,1]-truth[:,0])/.01).repeat(len(cond),1)
  kw=dict(hidden=h)
  if hist:kw['drive_history']=hist[0]
  pred=m(torch.from_numpy(np.concatenate(cond)),pose,v,**kw)['angles']
  pred=pred.reshape(len(cond),len(r),51,20).transpose(0,1)
  if l==0 and task!='common':
   for n,index in enumerate(r[:3]):
    ii,t=anchors[index]
    _,uu,truth,_=runs[ii]
    ref=m(torch.tensor(uu[None,:t+51]),torch.tensor(truth[None,0]))['angles'][0,t:]
    err=float((pred[n,0]-ref).abs().max().rad2deg())
    print('U0 replay max deg',err)
    assert err<.02
  results.append(pred[:,:,[0,10,20,50]].rad2deg().numpy())
  if l%960==0:print(k,task,l,len(a),flush=True)
 p=np.concatenate(results)
 assert np.isfinite(p).all() and (p[:,:,0]==p[:,0:1,0]).all()
 np.savez_compressed(out/(k+'_'+task+'.npz'),pred=p,truth=q[a][:,[0,10,20,50]],donor=q[b][:,[0,10,20,50]],joint=j,rec=files[a],don=files[b],anchors=np.array(anchors)[a],source=np.array(anchors)[b],sign=np.sign(signed[a]))
 print('done',k,task,p.shape,flush=True)
for task in sys.argv[1:]:
 for k in ('gru','gpm'): evaluate(k,task)
