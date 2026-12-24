import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np,pandas as pd
from pathlib import Path
P=Path('P11')
d=pd.read_csv(P/'quality.csv')
assert len(d)==16000 and not d.duplicated(['id','amp','arm','pulse']).any()
w=np.random.default_rng(42).multinomial(20,[.05]*20,size=10000)/20
out=[]
for group,x in [('all',d),('dynamic',d[d.state=='dynamic'])]:
    for pulse,g in x.groupby('pulse'):
        u=g.drop(columns=['id','amp','state','pulse']).groupby(['arm','user']).mean().dropna(axis=1,how='all')
        assert np.isfinite(u.values).all()
        for a in g.arm.unique():
            v=u.loc[a]
            assert len(v)==20
            for b in (['','I3b'] if a.startswith('I5') else ['']):
                z=v-u.loc[b] if b else v
                lo,hi=np.percentile(w@z.values,[2.5,97.5],axis=0)
                out.append(pd.DataFrame(dict(group=group,pulse=pulse,arm=a,minus=b,metric=z.columns,estimate=z.mean().values,lo=lo,hi=hi)))
r=pd.concat(out)
r.to_csv(P/'quality_ci.csv',index=False)
print(r.query("pulse==0 and group=='dynamic' and minus==''").pivot(index='arm',columns='metric',values='estimate').round(6).to_string())
print(r.query("pulse==0 and group=='all' and minus=='I3b' and metric in ['jump','added','jerk','edit_jerk']").round(6).to_string(index=False))
c=pd.read_csv(P/'CDI_paired.csv')
print(c.query("job=='CD' and minus.isna() and metric=='success' and active").round(5).to_string(index=False))
