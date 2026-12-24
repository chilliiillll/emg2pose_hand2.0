from pathlib import Path
import pandas as pd, numpy as np
P=Path('P11')
metrics='dual success r400 r500 r600 hold_error retained spill cap clip cost peak_error'.split()
records=[]
for name in ['FT1','FT2','GLMD','B1']:
    for kind in ['old','new','reset']:
        if kind=='reset' and name=='B1': continue
        df=pd.read_csv(P/f'{name}_{kind}.csv')
        assert (df.success==((df.dual>0)&(df.r600<=1)&(df.hold_error<=.5))).all()
        records.append(df)
d=pd.concat(records)
assert not d.duplicated(['model','mode','id','amp','finger','other']).any()
d.groupby(['model','mode','finger','other','amp'])[metrics].mean().to_csv(P/'pairs.csv')
u=d.groupby(['model','mode','user'])[metrics].mean()
u.groupby(level=[0,1]).mean().to_csv(P/'summary.csv')
rows=[]
for (model,mode),g in u.groupby(level=[0,1]):
    x=g.droplevel([0,1])
    for b in (['','isolate'] if mode not in ['legacy','isolate'] else ['']):
        v=x-u.loc[model,b] if b else x
        w=np.random.default_rng(42).multinomial(len(v),[1/len(v)]*len(v),size=10000)/len(v)
        lo,hi=np.percentile(w@v.values,[2.5,97.5],axis=0)
        rows.append(pd.DataFrame(dict(model=model,mode=mode,minus=b,metric=metrics,mean=v.mean().values,low=lo,high=hi)))
ci=pd.concat(rows)
ci.to_csv(P/'paired.csv',index=False)
print(ci.query("model=='FT1' and metric=='success' and mode in ['reset','legacy','reset_open','balance','isolate']").round(5))
print(d.query("model=='FT1' and mode=='reset'").groupby('amp').success.mean())
g=d.query("mode=='legacy'")
target=g.query("model=='GLMD'")
print('clip',target.groupby(target['clip']>0).success.agg(['count','mean']))
print('GLMD stage',target.user.isin(pd.read_csv('P7/train.csv').user).sum()/160)

