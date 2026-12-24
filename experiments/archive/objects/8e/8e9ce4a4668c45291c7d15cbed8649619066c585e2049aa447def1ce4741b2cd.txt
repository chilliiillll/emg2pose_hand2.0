import probes
from evaluate import load_model
from pathlib import Path
import torch,numpy as np,json,sys
root=Path(__file__).resolve().parents[2]
out=root/'drive_ablation'
def model(k): return load_model('/root/autodl-tmp/experiments/cpu5s/electrode5/gpm/checkpoints/best.ckpt','cpu')[0].decoder.eval()
if __name__=='__main__':
 runs=list(probes.observed(root/'p0'))
 for k in ('gpm',):
  m=model(k)
  print('start',k,len(runs),flush=True)
  states=probes.snapshots(m,runs,'cpu')
  ids=list(states)
  torch.save((ids,[torch.stack(z) for z in zip(*states.values())]),out/(k+'_states.pt'))
  print(k,len(ids),flush=True)
  del states
