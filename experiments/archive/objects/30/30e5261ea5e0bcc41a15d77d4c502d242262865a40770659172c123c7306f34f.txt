import p11_cd as cd
import pandas as pd

root=cd.P/'final'
for name,count,keys in [('I',24000,['model','mode','active']),
                        ('CD',19200,['model','mode','active']),
                        ('quality',25600,['arm','pulse'])]:
    parts=[]
    for seed in ('42','43','44'):
        d=pd.read_csv(root/seed/(name+'.csv'))
        assert len(d)==count and not d.duplicated(keys+['id','amp']).any()
        parts.append(d.drop(columns=['id','amp']).groupby(keys+['user']).mean(numeric_only=True).reset_index().assign(seed=seed))
    data=pd.concat(parts)
    data.groupby(keys+['seed']).mean(numeric_only=True).to_csv(root/(name+'_seeds.csv'))
    data.groupby(keys).mean(numeric_only=True).to_csv(root/(name+'_mean.csv'))

rows=[]
arms=[('FT1','single'),('FT1','dual'),('FT1','reset'),
      ('B1','single'),('B1','dual'),('B1','projection')]
for seed in ('42','43','44'):
    cd.seed=seed
    for rep in range(21):
        for model,arm in (arms if rep%2 else reversed(arms)):
            samples=[]
            cd.evaluate(model,'single' if arm=='single' else 'isolate',True,
                        project=arm=='projection',reset=arm=='reset',timing=samples)
            assert len(samples)==140
            if rep:
                rows.extend((seed,rep,model,arm,i,ms) for i,ms in samples)
    d=pd.DataFrame(rows,columns='seed rep model arm frame ms'.split())
    d.to_csv(root/'latency.csv',index=False)
    d['boundary']=d.frame==40
    d.groupby(['seed','model','arm','boundary']).ms.describe(percentiles=[.5,.95,.99]).to_csv(root/'timing.csv')
