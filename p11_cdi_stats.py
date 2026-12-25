import os
os.environ['OPENBLAS_NUM_THREADS']='1'
from multiprocessing import Pool
import numpy as np,pandas as pd
from pathlib import Path
P=Path('P11/final')/os.environ['FINAL_SEED'] if 'FINAL_SEED' in os.environ else Path('P11')
metrics='dual success r400 r600 r1400 m600 m1100 m1400 spill600 spill cost'.split()
w=np.random.default_rng(42).multinomial(20,[.05]*20,size=10000)/20
tasks=[]
for job in ['CD','I']:
    d=pd.read_csv(P/(job+'.csv'))
    assert not d.duplicated(['model','mode','active','id','amp']).any()
    assert d.groupby(['model','mode','active','user']).size().eq(80).all()
    if job=='CD':
        for model in ['FT1','B1']:
            reference=Path('P11/H')/os.environ['FINAL_SEED']/model if 'FINAL_SEED' in os.environ else P
            x=pd.read_csv(reference/(model+'_new.csv')).query('finger==1 and other==2 and mode in ["open","balance","isolate"]')
            y=d.query('model==@model and active==True')
            index=['mode','id','amp']
            for k in ['success','dual','r600']:
                np.testing.assert_allclose(x.set_index(index)[k].sort_index(),y.set_index(index)[k].sort_index(),atol=.001)
    g=d.groupby(['model','mode','active','user'])[metrics].mean()
    for key,u in g.groupby(level=[0,1,2]):
        v=u.droplevel([0,1,2])
        tasks.append((job,key,'',v))
        if job=='CD' and key[2]:
            tasks.append((job,key,'passive',v-g.loc[key[0],key[1],False]))
        if job=='I' and key[1].startswith('I5'):
            tasks.append((job,key,'I3b',v-g.loc['FT1','I3b',key[2]]))
        if job=='I' and key[1]=='I5_reset':
            tasks.append((job,key,'I5',v-g.loc['FT1','I5',key[2]]))
def calc(args):
    job,key,ref,v=args
    assert len(v)==20 and np.isfinite(v.values).all()
    lo,hi=np.percentile(w@v.values,[2.5,97.5],axis=0)
    return pd.DataFrame(dict(job=job,model=key[0],mode=key[1],active=key[2],minus=ref,metric=metrics,mean=v.mean().values,lo=lo,hi=hi))
with Pool(10) as pool:
    ci=pd.concat(pool.map(calc,tasks))
ci.to_csv(P/'CDI_paired.csv',index=False)
print(ci.query('model=="FT1" and ((mode=="isolate" and metric=="m1100") or (mode=="I5_reset" and metric=="success" and active==True))'))
