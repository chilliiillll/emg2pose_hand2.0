from pathlib import Path
import torch,numpy as np,hashlib,json,sys,shutil,csv
sys.path.insert(0,'emg2pose_hand')
from scripts._rollout import load_model
root=Path('experiments/b_input_queue')
out=root/'export/results/b_input_20261218'
out.mkdir(parents=True,exist_ok=True)
def save(f,obj): f.write_text(json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
def sha(f): return hashlib.sha256(f.read_bytes()).hexdigest()
data={}
for name,sub in [('b_match',None),('b_mav','2_b_mav'),('b_electrode','3_b_electrode')]:
 d=out/name;d.mkdir(exist_ok=True)
 v=root/sub/'validation' if sub else root/'b_match_validation'
 src=v.parent/'checkpoints/best.ckpt' if sub else Path('checkpoints/bestb.ckpt')
 s=json.loads((v/'summary.json').read_text());assert sha(src)==s['sha256']
 ck=torch.load(src,map_location='cpu',weights_only=False)
 c=ck['hyper_parameters']['config']
 for k in ['output_dir','checkpoint','normalization_file','source_checkpoint']:
  if k in c:c[k]=None
 for k in ['root','metadata_file','window_cache']:c['data'][k]=None
 ck['normalization'].pop('source_files',None)
 save(d/'normalization.json',ck['normalization']);save(d/'config.json',c)
 slim={k:ck[k] for k in ('state_dict','epoch','global_step','hyper_parameters','normalization','pytorch-lightning_version','hparams_name') if k in ck}
 f=d/'best.ckpt';torch.save(slim,f)
 model,_=load_model(f)
 for k,w in model.state_dict().items():assert torch.equal(w,ck['state_dict']['model.'+k])
 s['export_sha256']=sha(f);s['best_epoch_1based']=ck['epoch']+1;s['best_step']=ck['global_step']
 if sub:
  fit=json.loads((v.parent/'fit_result.json').read_text());s['epochs']=fit['epochs'];s['steps']=fit['steps']
  with (d/'metrics.csv').open('w') as stream:
   for i,path in enumerate(sorted(v.parent.glob('metrics/*/metrics.csv'))):
    lines=path.read_text().splitlines()
    stream.write('\n'.join(lines[bool(i):])+'\n')
  print(name,min((float(r['val/loss']),r['val/mae_deg'],r['epoch']) for r in csv.DictReader((d/'metrics.csv').open()) if r['val/loss']))
 print(name,ck['epoch']+1,f.stat().st_size)
 save(d/'summary.json',s)
 rows=[json.loads(p.read_text()) for p in sorted((v/'matched200').glob('*.json'))]
 assert len(rows)==200
 if sub:assert names==[r['session'] for r in rows]
 else:names=[r['session'] for r in rows]
 data[name]=[r['totals'] for r in rows]
 save(d/'p03_by_recording.json',data[name])
 save(d/'p03.json',json.loads((v/'p03.json').read_text()))
 p=json.loads((v/'p01.json').read_text());print(p['scored_frames'])
 for r in p['rows']:r['file']=hashlib.sha256(r['file'].encode()).hexdigest()
 save(d/'p01.json',p)
rng=np.random.default_rng(42)
weights=rng.multinomial(200,[1/200]*200,size=10000)
denom={k:'n_'+k for k in ('0.5-1s','3-5s','5-10s','10-20s')}
denom.update(hold_mae='hold',hold_drift_deg_s='hold',fast_endpoint_mae='fast',other19_mae='fast',shortfall_deg='fast',miss_rate='fast',delay_ms='detected')
ci={}
for k,n in denom.items():
 vals={}
 for arm,rows in data.items():
  a,b=np.array([(r.get(k,0),r.get(n,0)) for r in rows],float).T
  vals[arm]=weights@a/(weights@b)
 ci[k]={arm:np.quantile(vals[arm]-vals['b_match'],[.025,.975]).tolist() for arm in ['b_mav','b_electrode']}
 print(k,np.round(list(ci[k].values()),5).tolist())
save(out/'paired_ci95.json',ci)
