import json, sys, time, statistics
from pathlib import Path
import numpy as np
import torch as t
sys.path.insert(0,'../e2e896')
from emg2pose_hand.training import HandModule

root=Path('P11/H')/sys.argv[1]
n=int(sys.argv[2])
t.set_num_threads(1)
t.cuda.set_per_process_memory_fraction(.38)
cfg=json.loads((root/'config.json').read_text())
ck=t.load(root/'rolling.ckpt',map_location='cpu',weights_only=False)
print('step',ck['global_step'],'batch',n)
m=HandModule(cfg,ck.get('stats'))
m.load_state_dict(ck['state_dict'])
m.cuda().train()
m.model.share_patches=True
m.log=lambda *a,**kw:None
arr=t.tensor(np.stack([np.fromfile(root/'local_windows/train'/f'{i}.bin',np.float32)
                       for i in range(n)]),device='cuda')
q=arr[:,188352:198352].reshape(n,500,20).contiguous()
batch=dict(emg=arr[:,:188352].reshape(n,16,11772).contiguous(),
           joint_angles=q,q0=q[:,0].contiguous(),v0=t.zeros_like(q[:,0]),dt=arr[:,198352:])
class Encoder(t.nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder=m.model.encoder
    def forward(self,x):
        with t.autocast('cuda',dtype=t.bfloat16,cache_enabled=False):
            return m.model._encode_windows(x)

eager=Encoder()
opt=m.configure_optimizers()
opt.load_state_dict(ck['optimizer_states'][0])
def step(fn):
    opt.zero_grad(set_to_none=True)
    with t.autocast('cuda',dtype=t.bfloat16,cache_enabled=False):
        drives=fn(batch['emg'])
        loss=m.training_step(dict(batch,drives=drives),0)
    loss.backward()
    return loss.detach()

def check(fn):
    m.load_state_dict(ck['state_dict'])
    import copy
    opt.load_state_dict(copy.deepcopy(ck['optimizer_states'][0]))
    t.cuda.manual_seed(123)
    records=[]
    for _ in range(2):
        loss=step(fn)
        grads=t.cat([p.grad.flatten() for p in m.parameters() if p.grad is not None])
        opt.step()
        records.append([loss.cpu(),grads.cpu(),t.nn.utils.parameters_to_vector(m.parameters()).detach().cpu(),t.cuda.get_rng_state()])
    return records

ref=check(eager)
opt.zero_grad(set_to_none=True)
t.cuda.empty_cache()
graph=t.cuda.make_graphed_callables(Encoder(),(batch['emg'].clone(),),num_warmup_iters=2)
actual=check(graph)
for a,b in zip(ref,actual):
    print('loss, grad, params, rng',[(t.equal(x,y),float((x.float()-y.float()).abs().max())) for x,y in zip(a,b)])
print('peak GB',t.cuda.max_memory_allocated()/1e9)
assert all(t.equal(x,y) and t.isfinite(x).all() for a,b in zip(ref,actual) for x,y in zip(a,b))
times={'eager':[],'graph':[]}
for i in range(12):
    for key in (list(times) if i%2 else reversed(times)):
        t.cuda.synchronize()
        start=time.perf_counter()
        step(eager if key=='eager' else graph)
        opt.step()
        t.cuda.synchronize()
        times[key].append(round(1000*(time.perf_counter()-start),2))
for k,v in times.items():
    print(k,statistics.median(v),v)
