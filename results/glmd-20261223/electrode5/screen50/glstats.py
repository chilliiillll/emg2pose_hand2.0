from pathlib import Path
import numpy as np
import pandas as pd
root=Path('glmd/evaluation')
rows=[]
def summarize(frame,label):
    keys=['model','user','rec']
    fields=[c for c in frame.select_dtypes(include=['number','bool']) if c not in keys+['valid','n','sign','finger']]
    rec=frame.groupby(keys)[fields].mean().reset_index()
    for unit in ['user','rec']:
        units=rec.groupby(['model',unit])[fields].mean()
        if 'GLMD' not in units.index.get_level_values(0):continue
        g=units.loc['GLMD']
        refs=[r for r in ('896','C1') if r in units.index.get_level_values(0)] or ['']
        for ref in refs:
            b=units.loc[ref].reindex(g.index) if ref else g*0
            d=(g-b).to_numpy(float)
            mask=np.isfinite(d)
            ids=mask.sum(0)>0
            if not ids.any():continue
            den=mask[:,ids].astype(float)
            val=np.where(mask,d,0.)[:,ids]
            rng=np.random.default_rng(42)
            stats=[]
            for _ in range(50):
                w=rng.multinomial(len(g),np.full(len(g),1/len(g)),100).astype(float)
                n=w@den
                stats.append(np.divide(w@val,n,out=np.full_like(n,np.nan),where=n>0))
            low,high=np.nanpercentile(np.vstack(stats),[2.5,97.5],axis=0)
            for j,h in enumerate(np.where(ids)[0]):
                ok=mask[:,h]
                rows.append(dict(task=label,metric=fields[h],unit=unit,reference=ref or 'absolute',n=ok.sum(),
                    GLMD=g.iloc[ok,h].mean(),baseline=b.iloc[ok,h].mean() if ref else None,
                    estimate=d[ok,h].mean(),low=low[j],high=high[j]))
def main():
    for name in ['tracking','motion','U14_','sensitivity','closed','G1','strength','swap','reach','hold','G23']:
        df=pd.concat([pd.read_csv(f,dtype={'model':str,'user':str}) for f in sorted(root.glob(name+'*.csv'))],ignore_index=True)
        if name=='reach':
            df['common_hit']=df.hit.where(df.rom==1)
            df.groupby(['case','model','task'])[['hit','common_hit','matched','common','rom']].agg(['mean','sum','count']).to_csv(root/'counts.csv')
        if name=='G1':
            a=df[df.task=='G1_A'].set_index('rec')
            for field in ['error500','middle_deg','jump','spill','rebound']:
                df[field+'_minus_A']=df[field]-df.rec.map(a[field])
        by=[c for c in ['case','task'] if c in df]
        if by:
            for key,part in df.groupby(by):
                summarize(part,name+'_'+str(key))
        else:summarize(df,name)
        if name in ('G23','G1'):
            df.groupby(['user','task']).mean(numeric_only=True).to_csv(root/('byuser_'+name+'.csv'))
        print(name,len(rows),flush=True)
    result=pd.DataFrame(rows)
    result.to_csv(root/'bootstrap.csv',index=False)
    result[(result.unit=='user') & result.task.str.contains('tracking|D2b|D6_|D9_5_30|G1_') &
           result.metric.isin(['mae','target','matched','hit','error500','middle_deg','retained_pct','rebound','jump','spill'])].to_csv(root/'focus.csv',index=False)
if __name__=='__main__':main()
