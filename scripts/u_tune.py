from u_control import *
from scipy.spatial import cKDTree
import torch.nn.functional as F
seed=int(sys.argv[1]) if len(sys.argv)>1 else 42
base=dest
if seed!=42:
 dest=base/str(seed);dest.mkdir(exist_ok=True)
torch.manual_seed(seed)
rng=np.random.default_rng(seed)
data=np.load(base/'train.npz')
q=torch.tensor(data['q']);u=torch.tensor(data['u'])
fe=probes.FLEXION
a=np.rad2deg(q.numpy()); ix=np.arange(20,51,10)
delta=a[:,ix+10][:,:,fe]-a[:,ix][:,:,fe]
r,t=np.where((np.abs(delta).max(-1)<=2)&(np.stack([np.ptp(a[:,l:l+51,fe],axis=1).max(-1) for l in ix],1)<=5))
i,h=np.where((delta.min(-1)<=-10)&(-delta.min(-1)>=delta.max(-1)))
tree=cKDTree(a[i,ix[h]])
pairs=[]
for b,l in zip(r,t):
 ds,ind=tree.query(a[b,ix[l]],k=128)
 for d,y in zip(ds,ind):
  f=i[y];j=fe[delta[f,h[y]].argmin()]
  if data['session'][f]!=data['session'][b] and d<=15*np.sqrt(20) and abs(a[b,ix[l],j]-a[f,ix[h[y]],j])<=10:
   pairs.append((b,ix[l],f,ix[h[y]],j));break
print('fit pairs',len(pairs),len(set(x[0] for x in pairs)),len(set(x[2] for x in pairs)))
np.save(dest/'train_pairs.npy',pairs)
schedule=rng.permutation(len(q)).reshape(-1,32)
batch=rng.integers(len(pairs),size=(len(schedule),16))
starts=rng.integers(0,61,size=schedule.shape)
def tune(k,mono):
 m=model(k).train()
 opt=torch.optim.AdamW(m.parameters(),lr=3e-5,weight_decay=.0001)
 losslog=[]
 for step,ids in enumerate(schedule):
  times=starts[step,:,None]+np.arange(41)
  x=u[ids[:,None],times];y=q[ids[:,None],times]
  pred=m(x,y[:,0])['angles']
  loss=.6*F.mse_loss(pred[:,1:],y[:,1:])+.2*F.mse_loss(pred.diff(dim=1)*100,y.diff(dim=1)*100)
  penalty=torch.tensor(0.)
  if mono:
   b,l,f,g,j=np.asarray(pairs)[batch[step]].T
   idx=l[:,None]+np.arange(-20,1)
   with torch.no_grad():
    pre=m(u[b[:,None],idx],q[b,l-20])
    s=[pre['angles'][:,-1],pre['velocities'][:,-1],pre['final_hidden']]
    if 'final_drive_history' in pre:s.append(pre['final_drive_history'])
   hold=u[b[:,None],l[:,None]+np.arange(21)]
   ext=u[f[:,None],g[:,None]+np.arange(21)]
   mix=hold[:,None]+torch.linspace(0,1,5)[None,:,None,None]*(ext-hold)[:,None]
   p=decode(m,mix.flatten(0,1),[v.repeat_interleave(5,dim=0) for v in s])
   target=p[torch.arange(len(p)),:,np.repeat(j,5)].reshape(len(j),5,-1)
   penalty=F.relu(.1+target[:,:,[10,20]].diff(dim=1)).mean()
  total=loss+.12*penalty
  assert torch.isfinite(total)
  opt.zero_grad();total.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.);opt.step()
  losslog.append([loss.item(),penalty.item()])
  if step%16==15:print(k,mono,step+1,np.mean(losslog[-16:],axis=0))
 name=k+('_mono' if mono else '_plain')
 torch.save(m.state_dict(),dest/(name+'.pt'))
 np.savetxt(dest/(name+'_train.csv'),losslog,delimiter=',',header='natural,hinge')
for k in ['gru','gpm']:
 for mono in [False,True]:tune(k,mono)
