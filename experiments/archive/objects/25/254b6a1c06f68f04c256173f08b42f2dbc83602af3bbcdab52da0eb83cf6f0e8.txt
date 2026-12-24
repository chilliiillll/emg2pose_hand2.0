import os
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[key]='1'
from pathlib import Path
from multiprocessing import Pool
import numpy as np
import pandas as pd
import torch
import time
import resource

root=Path('glmd/control46')
dest=root/'CPU'
columns=['hit','spill','retained500','release_spill']


def read(path):
    _,joint,mode,single,n,start=path.stem.split('_')
    a=torch.load(path,map_location='cpu')
    v=a['metrics'].numpy().reshape(50,8,4,10)
    best=v[np.arange(50)[:,None],np.arange(8),v[...,0].argmin(2)]
    y=a['target'].numpy().reshape(50,8,4)[:,:,0]
    data=np.stack([best[:,:,1]<=.5,best[:,:,2],100*best[:,:,7]/y,best[:,:,9]],2)
    df=pd.DataFrame(data.mean(1),columns=columns)
    df['id']=np.arange(50)+int(start)
    df['single'],df['mode'],df['frames'],df['joint']=int(single),mode,int(n),int(joint)
    return df


def paired(job):
    case,single,unit,base,wide=job
    d=(wide['C']-wide[base]).to_numpy()
    rng=np.random.default_rng(42)
    draws=rng.integers(len(d),size=(5000,len(d)))
    low,high=np.percentile(d[draws].mean(1),[2.5,97.5],axis=0)
    return [(case,single,unit,len(d),base,k,m,l,h)
            for k,m,l,h in zip(wide['C'].columns,d.mean(0),low,high)]


def motion(path):
    a=torch.load(path,map_location='cpu')
    _,j,mode,single,n,start=path.stem.split('_')
    old=torch.load(root/path.name,map_location='cpu')['metrics']
    diff=(old-a['metrics']).abs().max().item()
    lo,hi=a['bounds']
    rows=[]
    for source in ('natural','edited'):
        q=a[source].double()
        rms=[(q.diff(n=i,dim=1)*100**i).square().mean().sqrt().item() for i in (1,2,3)]
        outside=((q<lo)|(q>hi)).float().mean().item()
        rows.append([mode,single,start,source,*rms,outside,diff])
    return rows


if __name__=='__main__':
    dest.mkdir(exist_ok=True)
    torch.set_num_threads(1)
    meta=pd.DataFrame(torch.load(root.parent/'evaluation/ids.pt',map_location='cpu'))
    paths=sorted(root.glob('G5_*.pt'))
    assert len(paths)==960
    start=time.monotonic()
    with Pool(16) as pool:
        data=pd.concat(pool.map(read,paths)).join(meta[['case','user']],on='id')
        data.groupby(['case','mode','single'])[columns].mean().to_csv(dest/'G5.csv')
        jobs=[]
        for (case,single),x in data.groupby(['case','single']):
            for unit in ('id','user'):
                wide=x.groupby([unit,'mode'])[columns].mean().unstack().swaplevel(axis=1)
                assert not wide.isna().any().any()
                jobs.extend((case,single,unit,b,wide) for b in 'ABDEF')
        rows=sum(pool.map(paired,jobs),[])
        pd.DataFrame(rows,columns='case single unit n baseline metric C_minus_base low high'.split()).to_csv(dest/'bootstrap.csv',index=False)
        files=sorted((root/'motion').glob('G5*.pt'))
        assert len(files)==24
        rows=sum(pool.map(motion,files,chunksize=1),[])
        pd.DataFrame(rows,columns='mode single start source speed acceleration jerk outside max_metric_diff'.split()).to_csv(dest/'motion.csv',index=False)
        pool.close()
        pool.join()
    r=resource.getrusage(resource.RUSAGE_CHILDREN)
    print('mean worker cores',(r.ru_utime+r.ru_stime)/(time.monotonic()-start))
    for exp in ['G4','G6_paths','G6_blocks']:
        tables=[]
        for path in sorted(root.glob(exp+'*.csv')):
            df=pd.read_csv(path).drop(columns=['rec','user','valid'])
            if exp=='G4':
                df['hit']=df.error<=.5
            tables.append(df.groupby('case').mean(numeric_only=True).assign(source=path.stem))
        pd.concat(tables).to_csv(dest/(exp+'.csv'))
