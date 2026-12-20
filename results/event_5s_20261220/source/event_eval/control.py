"""Run from frontend branch root with original-u7-u12 at 657d8901."""
import sys,os,json,hashlib,subprocess
from pathlib import Path as P
arm,source,cache,work=sys.argv[1:]
src=P(source).resolve()/'scripts'
root=P(work).resolve()/arm
out=root/'drive_ablation'
dest=root/'control2'
scripts=root/'adapter/scripts'
for path in (out,dest,scripts):path.mkdir(parents=True,exist_ok=True)
base=P('results/b_input_20261218').resolve()/arm
info=json.loads((base/'summary.json').read_text())
ck=base/'best.ckpt'
assert hashlib.sha256(ck.read_bytes()).hexdigest()==info['export_sha256']
manifest=json.loads((P(cache)/'drives/manifest.json').read_text())
ref=json.loads(P('results/r1_b_matched/p0_2026-12-15/recordings.json').read_text())
assert manifest['checkpoint_sha256'] in (info['sha256'],info['export_sha256'])
assert all(manifest[k]==ref[k] for k in ('entries','metadata_sha256'))
if not (root/'p0').exists(): (root/'p0').symlink_to(P(cache).resolve())
assert (root/'p0').resolve()==P(cache).resolve()
def read(n):return (src/(n+'.py')).read_text()
def put(n,s): (scripts/(n+'.py')).write_text(s.replace("('gru','gpm')","('gru',)").replace("['gru','gpm']","['gru']"))
p=read('paired_probes')
put('probes','import numpy as np, torch\nfrom torch.nn.utils.rnn import pad_sequence\nfrom scripts.p0_common import FLEXION\n'+p[p.index('def observed'):p.index('def selections')])
s=read('drive_states')
put('drive_states',"""import input_metrics, probes
from scripts._rollout import load_model
"""+s[s.index('from pathlib'):s.index('def model')]+f"def model(k): return load_model({str(ck)!r},'cpu')[0].decoder.eval()\n"+s[s.index("if __name__"):])
put('drive_ablate',read('drive_ablate'))
put('drive_stats',read('drive_stats').split('for t in [100,200,500]:')[0])
put('u_control',read('u_control').split('def gain(')[0]+"\nif __name__=='__main__':scan('gru',*inputs())\n")
put('u_transfer',read('u_transfer').split('# Symmetric positive')[0]+"np.savez_compressed(dest/(k+'_transfer.npz'),steering=steer)\n")
s=read('u_results')
put('u_results',s[:s.index('  J=s[')]+s[s.index('  for src,arr'):s.index(' gain=load')]+s[s.index('for name,rows in R.items()'):])
os.environ.update(PYTHONPATH=str(P.cwd())+':'+str(P.cwd()/'scripts'),OMP_NUM_THREADS='3',MKL_NUM_THREADS='3',OPENBLAS_NUM_THREADS='1',CUDA_VISIBLE_DEVICES='')
for n in ['drive_states','drive_ablate','drive_stats','u_control','u_transfer','u_results']:
 print(arm,n,flush=True)
 subprocess.run([sys.executable,'-u',scripts/(n+'.py')]+(['mix'] if n=='drive_ablate' else []),check=True)
import numpy as np
z=np.load(out/'gru_mix.npz')
ids=np.load(dest/'gru_scan.npz')['ids']
assert len(z['rec'])==883 and len(ids)==48
for key in ('anchors','source','joint','rec','don','truth','donor'):
 assert np.array_equal(z[key],np.load(root.parent/'b_match/drive_ablation/gru_mix.npz')[key])
assert np.array_equal(ids,np.load(root.parent/'b_match/control2/gru_scan.npz')['ids'])
(root/'complete').write_text(manifest['checkpoint_sha256'])
