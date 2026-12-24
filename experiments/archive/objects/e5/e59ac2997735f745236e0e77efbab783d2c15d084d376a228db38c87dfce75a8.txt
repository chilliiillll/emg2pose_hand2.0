from u_control import *
from torch.nn.utils.rnn import pad_sequence
seed=int(sys.argv[1]) if len(sys.argv)>1 else 42
if seed!=42:dest=dest/str(seed)
z,runs,u,don=inputs()
@torch.inference_mode()
def assess(k,tag):
 m=model(k)
 if tag!='original':m.load_state_dict(torch.load(dest/(k+'_'+tag+'.pt'),weights_only=True))
 st={};acc=[]
 order=sorted(range(len(runs)),key=lambda r:len(runs[r][1]))
 for start in range(0,len(order),64):
  ids=order[start:start+64]
  x=pad_sequence([torch.tensor(runs[i][1]) for i in ids],batch_first=True)
  truth=pad_sequence([torch.tensor(runs[i][2]) for i in ids],batch_first=True)
  pose=truth[:,0];v=torch.zeros_like(pose);kw={};left=0
  for t in list(range(10,x.size(1)-1,50))+[x.size(1)-1]:
   r=m(x[:,left:t+1],pose,v,**kw)
   err=(r['angles'][:,1:]-truth[:,left+1:t+1]).abs().rad2deg().mean(-1)
   pose=r['angles'][:,-1];v=r['velocities'][:,-1]
   kw={'hidden':r['final_hidden']}
   if 'final_drive_history' in r:kw['drive_history']=r['final_drive_history']
   for a,i in enumerate(ids):
    n=len(runs[i][1])
    if n>left+1:
     e=err[a,:n-left-1]
     acc.append((i,e.sum().item(),e.numel()))
    if t+50<n:
     st[i,t]=tuple(w[a].clone() for w in [pose,v,*kw.values()])
   left=t
 s=[torch.stack(w) for w in zip(*(st[tuple(r)] for r in z['anchors']))]
 xx=u[:,None]+torch.linspace(0,1,5)[None,:,None,None]*(don-u)[:,None]
 y=many(m,xx,s)[:,:,[0,10,20,50]]
 if tag=='original':
  print('original max diff',float((y-torch.tensor(np.load(out/(k+'_mix.npz'))['pred'])).abs().max()))
 np.savez_compressed(dest/(k+'_'+tag+'_eval.npz'),acc=acc,y=y.numpy())
 print(k,tag,np.sum(acc,axis=0))
for k in ['gru','gpm']:
 for tag in (['original','plain','mono'] if seed==42 else ['plain','mono']): assess(k,tag)
