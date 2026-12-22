import sys,json,numpy as np,torch
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from emg2pose_hand.models import CNNHand
from emg2pose_hand.window_cache import window_dtype, normalization_id
root=Path(__file__).resolve().parents[2]
out=root/'drive_ablation'
cache=root/'cache5/train'
idx=json.loads((cache/'index.json').read_text())
ck=torch.load(root/'run5/checkpoints/best.ckpt',map_location='cpu',weights_only=False)
assert normalization_id(ck['normalization'])==idx['normalization']
m=CNNHand(**ck['hyper_parameters']['config']['model']).eval()
m.load_state_dict({k[6:]:v for k,v in ck['state_dict'].items() if k.startswith('model.')})
rng=np.random.default_rng(42)
out=root/'control2'
rng=np.random.default_rng(42)
dt=window_dtype(idx['options'])
ids=np.sort(rng.choice(sum(n for _,n in idx['shards']),2048,replace=False))
base=0;u=[];q=[];sess=[]
with torch.inference_mode():
 for name,n in idx['shards']:
  ix=ids[(ids>=base)&(ids<base+n)]-base
  base+=n
  if not len(ix):continue
  rows=np.memmap(cache/name,dtype=dt,mode='r')
  for i in ix:
   t=rng.integers(0,400)
   r=rows[i]
   q.append(r['angles'][t:t+101].copy());sess.append(r['session'])
   x=torch.from_numpy(r['emg'][:,20*t:20*t+2400].copy()).unfold(1,400,20).transpose(0,1).contiguous()
   u.append(m.encoder(x).numpy())
  if len(q)%200<20:print(len(q),flush=True)
np.savez(out/'train.npz',q=np.array(q),u=np.array(u),session=sess,ids=ids)
print(len(q),np.min(u),np.max(u))
