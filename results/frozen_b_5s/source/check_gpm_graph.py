import torch,copy,time
from emg2pose_hand.models import GatedPersistentMotionDecoder
from emg2pose_hand.gru_graph import capture
torch.manual_seed(42)
torch.use_deterministic_algorithms(True)
m=GatedPersistentMotionDecoder(20,40).cuda()
n=copy.deepcopy(m)
a,b=[torch.optim.AdamW(x.parameters(),lr=.0003,weight_decay=.0001) for x in (m,n)]
for i in range(4):
 x=torch.randn(340,500,40,device='cuda',dtype=torch.bfloat16)
 q=torch.randn(340,20,device='cuda')
 truth=torch.randn(340,500,20,device='cuda')*.01
 if not i: f=capture(m,x,q,frozen=True)
 results=[]
 for opt,fn in [(a,f),(b,lambda x,q:n(x,q)['angles'])]:
  torch.cuda.synchronize(); start=time.monotonic()
  opt.zero_grad(set_to_none=True)
  with torch.autocast('cuda',dtype=torch.bfloat16):
   y=fn(x,q)
   mse=torch.nn.functional.mse_loss
   loss=.6*mse(y[:,1:],truth[:,1:])+.2*mse(y.diff(dim=1)/.01,truth.diff(dim=1)/.01)
  loss.backward()
  params=opt.param_groups[0]['params']
  results.append([y.detach().clone(),loss.detach()]+[p.grad.clone() for p in params])
  torch.nn.utils.clip_grad_norm_(params,1.)
  opt.step()
  torch.cuda.synchronize(); print(i,time.monotonic()-start)
 assert all(torch.equal(p,r) for p,r in zip(*results))
 assert all(torch.equal(p,r) for p,r in zip(m.parameters(),n.parameters()))
 print('equal')
