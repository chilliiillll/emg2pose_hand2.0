from pathlib import Path
import os,json,subprocess as sp,sys,time,fcntl,hashlib,traceback
os.chdir(Path(__file__).resolve().parent)
P=Path('Plus')
root=Path('P6B/run.LGeDBpTX')
lock=open(P/'wait.lock','a')
fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
def status(s):
    print(time.ctime(),s,flush=True)
    (P/'status.txt').write_text(f'{time.ctime()} pid={os.getpid()} {s}\n')
def ready():
    records={}
    for name in ['FT1','FT2']:
        rows=[json.loads(a) for a in (root/name/'metrics.jsonl').read_text().splitlines()]
        records[name]={r['epoch']:r for r in rows}
    if not all(set(range(1,16))<=set(v) for v in records.values()):
        status('waiting '+str({k:max(v) for k,v in records.items()}))
        return None
    import torch
    paths={}
    for name,rows in records.items():
        best=root/name/'best.pt'
        data=torch.load(best,map_location='cpu',weights_only=False)
        assert data['init']==rows[15]['init'] and data['weight']==(0 if name=='FT1' else .01)
        assert data['val/mae_deg']==min(r['val/mae_deg'] for r in rows.values())
        paths[name]=(best,hashlib.sha256(best.read_bytes()).hexdigest())
    return paths
def run(paths):
    import pandas as pd
    allscores=[]
    for seed in [42,43,44]:
        for name,(path,digest) in paths.items():
            tag=f'{name}_{seed}'
            done=P/tag/'done'
            if not done.exists() or done.read_text()!=digest:
                status('running '+tag)
                with open(P/(tag+'.log'),'a') as log:
                    for args in [['plus.py',tag,str(path),str(seed)],['plus_stats.py',tag]]:
                        sp.run([sys.executable,'-u',*args],stdout=log,stderr=sp.STDOUT,check=True)
                done.write_text(digest)
            df=pd.read_csv(P/tag/'means.csv')
            allscores.append(df.assign(seed=seed,model=name))
    d=pd.concat(allscores)
    d.to_csv(P/'final.csv',index=False)
    d.drop(columns='seed').groupby(['model','job','ms','arm']).agg(['mean','std']).to_csv(P/'seeds.csv')
    status('complete')
while True:
    try:
        paths=ready()
        if paths:
            run(paths)
            break
    except Exception as exc:
        traceback.print_exc()
        status('retry '+str(exc))
    time.sleep(120)
