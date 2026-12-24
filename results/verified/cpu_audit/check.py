import os, json, hashlib
from pathlib import Path
os.environ.update(CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1')
import pandas as pd
import torch
out=Path(__file__).resolve().parent
os.chdir(out.parent/'experiments/cpu5s/electrode5/screen50')
def sha(p):
    with open(p,'rb') as f:
        h=hashlib.sha256()
        for block in iter(lambda:f.read(1048576),b''): h.update(block)
        return h.hexdigest()
files=['P6/'+f+'.csv' for f in ['tracking','windows','users','paired']]
files+=['P7/by_user.csv','P7/ci.csv','P8/matrix.csv','P8/ci.csv','P10/summary.csv','P10/ci.csv','P11/summary.csv','P11/pairs.csv','P11/paired.csv']
for p in (out/'Plus').glob('*/scores.csv'):
    files.extend(str(p.parent.relative_to(out)/f) for f in ('means.csv','paired.csv'))
files+= [str(p.parent.relative_to(out)/'paired.csv') for p in (out/'Plus').glob('*/QR/Q.csv')]
rows=[]
for f in files:
    original=sha(f) if Path(f).exists() else ''
    rows.append([f,original,sha(out/f),original==sha(out/f)])
pd.DataFrame(rows,columns=['path','source','rerun','equal']).to_csv(out/'tables.csv',index=False)
print('tables',len(rows),[r[0] for r in rows if not r[-1]])
d=json.load(open('P8/audit.json'))
manifest=json.load(open('P7/manifest.json'))
for key,path in [('B1','glmd/B1/best.pt'),('GLMD','glmd/evaluation/locked.pt')]:
    manifest[path]=d[key]
for split in ['train','test']:
    p='P7/'+split+'.pt'
    assert manifest[p]==d[split]['sha256']
    info,x,q=torch.load(p,map_location='cpu',weights_only=True)
    u,target=torch.load('P8/'+split+'.pt',map_location='cpu',weights_only=True)
    assert torch.equal(q,target) and u.shape==(len(info),211,40) and torch.isfinite(u).all()
    print(split,'P7 -> P8',len(info))
rows=[]
for p,h in manifest.items():
    actual=sha(p) if Path(p).is_file() else ''
    rows.append([p,h,actual,h==actual])
pd.DataFrame(rows,columns=['path','expected','actual','match']).to_csv(out/'hashes.csv',index=False)
print('hash',len(rows),[r[0] for r in rows if not r[-1]])
sets=json.load(open('P7/users.json'))
sets.update({'P8_'+s:d[s]['users'] for s in ('train','test')})
for p in ['P7/test','P7/train','P8/test','P11/FT1_new','P11/FT2_new','P11/GLMD_new','P11/B1_new']:
    df=pd.read_csv(p+'.csv')
    if 'user' in df: sets[p]=df.user.unique()
tab=pd.DataFrame([[k,len(set(v)),len(set(v)&set(sets['train'])),len(set(v)&set(sets['user']))] for k,v in sets.items()],columns=['split','n','train_overlap','user_overlap'])
print(tab)
tab.to_csv(out/'overlap.csv',index=False)
print('starting native',flush=True)
frames=[]
for i in range(1,1245):
    b=torch.load(f'P6/r1_{i:05}.pt',map_location='cpu',weights_only=True)
    frame=pd.DataFrame(b['meta'])
    for name in ['GRU256','B1','GLMD','V2']:
        v=b[name][0]
        torch.testing.assert_close(v[:,0],b['truth'][:,0])
        frame[name]=(v[:,1:]-b['truth'][:,1:]).abs().mean((1,2)).rad2deg().numpy()
    frames.append(frame)
df=pd.concat(frames)
assert len(df)==39806 and not df.duplicated(['filename','target_start']).any()
res=df.groupby(['generalization','user']).mean(numeric_only=True).drop(columns='target_start').groupby(level=0).mean()
res.loc['mean']=res.mean()
print(res)
res.to_csv(out/'native.csv')
