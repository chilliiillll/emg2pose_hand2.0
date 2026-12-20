from paired_eval import probes,load_pair,FIVE,digest
from pathlib import Path
import torch,numpy as np,json,sys
root=Path(__file__).resolve().parents[2]
out=root/'drive_ablation'
def model(k):
 d='run5' if k=='gru' else 'run_gpm5'
 p=root/d/'checkpoints/best.ckpt'
 assert digest(p)==json.loads((FIVE/k/'tracking.json').read_text())['best_sha256']
 m=load_pair(None,p,k,'cpu',2048)[0]['long']
 b=torch.load(root/'checkpoints/bestb.ckpt',weights_only=False,map_location='cpu')
 assert digest(root/'checkpoints/bestb.ckpt')==json.loads((root/'p0/drives/manifest.json').read_text())['checkpoint_sha256']
 assert all(torch.equal(v,b['state_dict']['model.encoder.'+name]) for name,v in m.encoder.state_dict().items())
 return m.decoder.eval()
if __name__=='__main__':
 runs=list(probes.observed(root/'p0'))
 for k in ('gru','gpm'):
  m=model(k)
  print('start',k,len(runs),flush=True)
  states=probes.snapshots(m,runs,'cpu')
  ids=list(states)
  torch.save((ids,[torch.stack(z) for z in zip(*states.values())]),out/(k+'_states.pt'))
  print(k,len(ids),flush=True)
  del states
