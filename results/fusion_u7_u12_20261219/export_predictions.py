import numpy as np
from pathlib import Path
p=Path('predictions')
p.mkdir(exist_ok=True)
ref=np.load('gru_mix.npz')
labels,rec=np.unique(ref['rec'],return_inverse=True)
assert len(labels)==48
for k in ['gru','gpm']:
 ids=np.load('../control2/'+k+'_scan.npz')['ids']
 assert np.array_equal(rec[ids],np.arange(48))
 for stage,base,control in [('original','../drive_ablation/','../control2/'),('adaptive','','')]:
  z=np.load(base+k+'_mix.npz')
  for key in ['anchors','source','rec','joint','don']:
   assert np.array_equal(z[key],ref[key])
  np.savez_compressed(p/f'{k}_{stage}_U7.npz',pred=z['pred'],joint=z['joint'],rec=rec,anchors=z['anchors'],source=z['source'])
  arrays={}
  for name in (['scan','transfer','fixed'] if stage=='adaptive' else ['scan','transfer']):
   a=np.load(control+k+'_'+name+'.npz')
   if 'ids' in a: assert np.array_equal(ids,a['ids'])
   arrays[name]=a['steering']
  np.savez_compressed(p/f'{k}_{stage}_U12.npz',ids=ids,rec=rec[ids],**arrays)
