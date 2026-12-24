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
dt=window_dtype(idx['options'])
s=np.zeros((2,40)); count=0
with torch.inference_mode():
 for j,(name,n) in enumerate(idx['shards']):
  if not n:continue
  rows=np.memmap(cache/name,dtype=dt,mode='r')
  assert len(rows)==n
  anchors=rng.integers(0,499,size=(n,2))*20
  for a in range(0,n,256):
   batch=np.stack([r[:,t:t+400] for r,pair in zip(rows['emg'][a:a+256],anchors[a:a+256]) for t in pair])
   v=m.encoder(torch.from_numpy(batch)).numpy().reshape(-1,2,40)
   s+=v.sum(axis=0,dtype=np.float64);count+=len(v)
  if j%10==0: print(j,count,flush=True)
assert count==92417
np.save(out/'mean_replicates.npy',s/count)
print(count, np.abs(s[0]-s[1]).max()/count)
