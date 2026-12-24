import pandas as pd
import numpy as np
from pathlib import Path

p=Path("P7")
data=pd.read_csv(p/"scores.csv").merge(pd.read_csv(p/"test.csv"),on="id",validate="many_to_one")
assert data.groupby(["job","arm","metric","joint","setting"]).id.nunique().eq(200).all()
data.loc[data.job!="G11","setting"]=0
keys=["job","metric","setting","user","generalization","arm"]
avg=data.groupby(keys).value.mean()
avg.to_csv(p/"by_user.csv")
idx=np.random.default_rng(42).integers(20,size=(10000,20))
rows=[]
for (job,metric,setting),group in avg.groupby(level=[0,1,2]):
    z=group.droplevel([0,1,2]).unstack("arm")
    for a,b in {"G11":[("B","D"),("C","D")],"G8b":[("smooth","instant"),("smooth","free")],
                "G10":[("C","A"),("C","B")],"G5":[("C","A"),("C","F")]}.get(job,[]):
        z[a+"-"+b]=z[a]-z[b]
    left,right=[z.xs(g,level="generalization") for g in ("user","user_stage")]
    for label,tab in [("user",left),("user_stage",right),("both",(left+right)/2),("stage_delta",right-left)]:
        assert len(tab)==20 and np.isfinite(tab.values).all()
        for arm,values in tab.items():
            ci=np.quantile(values.values[idx].mean(1),[.025,.975])
            rows.append([job,metric,setting,label,arm,values.mean(),*ci])
df=pd.DataFrame(rows,columns="job metric ms split arm mean low high".split())
df.to_csv(p/"ci.csv",index=False)
print(df.query("split=='both' and (job!='G11' or metric=='signed')").round(5).to_string(index=False))
