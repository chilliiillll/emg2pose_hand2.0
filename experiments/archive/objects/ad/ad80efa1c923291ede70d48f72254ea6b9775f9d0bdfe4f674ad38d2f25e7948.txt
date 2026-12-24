from pathlib import Path as P
import sys,os,json,hashlib,subprocess
os.environ.update(CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='2',PYTHONPATH=str(P.cwd())+':'+str(P.cwd()/'scripts'))
src=P('event_eval/original/scripts')
cache=P('../../p04_rerun').resolve()
assert hashlib.sha256(P('../checkpoints/bestb.ckpt').read_bytes()).hexdigest()==json.loads((cache/'drives/manifest.json').read_text())['checkpoint_sha256']
for arm,d in zip('ACBD',['run5','run_gpm5','gru_5s_event','gpm_5s_event']):
 root=P('supp20')/arm
 out=root/'drive_ablation'
 dest=root/'control2'
 scripts=root/'adapter/scripts'
 for path in (out,dest,scripts):path.mkdir(parents=True,exist_ok=True)
 if not (root/'p0').exists():(root/'p0').symlink_to(cache)
 ck=P(d)/'checkpoints/best.ckpt'
 s=P('event_eval/control.py').read_text()
 exec(s[s.index('def read'):s.index('os.environ.update')].replace('from scripts._rollout import load_model','from scripts._rollout import HandModule').replace("load_model({str(ck)!r},'cpu')[0].decoder.eval()","HandModule.load_from_checkpoint({str(ck)!r},map_location='cpu').model.decoder.float().eval()"))
 for n,f in zip(['drive_states','drive_ablate','u_control','u_transfer'],[out/'gru_states.pt',out/'gru_mix.npz',dest/'gru_scan.npz',dest/'gru_transfer.npz']):
  if f.exists():continue
  print(arm,n,flush=True)
  subprocess.run([sys.executable,'-u',scripts/(n+'.py')]+(['mix'] if n=='drive_ablate' else []),check=True)
