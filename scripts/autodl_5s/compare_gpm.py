from pathlib import Path
import torch
def same(a,b,path):
 if isinstance(a,torch.Tensor):
  assert a.dtype==b.dtype and torch.equal(a,b),path
 elif isinstance(a,dict):
  assert a.keys()==b.keys(),path
  for k in a: same(a[k],b[k],f'{path}/{k}')
 elif isinstance(a,(list,tuple)):
  assert len(a)==len(b),path
  for i,(x,y) in enumerate(zip(a,b)): same(x,y,f'{path}/{i}')
 else: assert a==b,path
dirs=[Path(x) for x in ('run_gpm5_eager','run_gpm5')]
a,b=[torch.load(d/'checkpoints/epoch1.ckpt',map_location='cpu',weights_only=False) for d in dirs]
assert a['global_step']==b['global_step']==272
for k in ('state_dict','optimizer_states','lr_schedulers','global_step'):
 same(a[k],b[k],k)
 print(k,'equal')
x,y=[next(d.glob('metrics/*/metrics.csv')).read_text().splitlines()[:3] for d in dirs]
assert x==y and len(x)==3,(x,y)
print('metrics equal',x)
