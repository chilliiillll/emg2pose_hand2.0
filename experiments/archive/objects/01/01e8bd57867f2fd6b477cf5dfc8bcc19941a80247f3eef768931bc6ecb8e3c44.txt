from pathlib import Path
import pandas as pd
import numpy as np
P=Path('P11')
P.mkdir(exist_ok=True)
root=Path('P6B/run.LGeDBpTX/evaluation')
frames=[]
for name in ['GLMD','B1']:
    d=pd.read_csv(root/f'{name}_control.csv').query('other>=0').copy()
    d['arrival_fail']=d.dual==0
    d['undo_fail']=d.residual>1
    d['hold_error']=abs((d.retained/100-1)*d.amp)
    d['hold_fail']=d.hold_error>.5
    d['code']=d.arrival_fail*4+d.undo_fail*2+d.hold_fail*1
    assert len(d)==16000 and (d.success==(d.code==0)).all()
    d['model']=name
    frames.append(d)
d=pd.concat(frames)
d.to_csv(P/'legacy.csv',index=False)
print(pd.crosstab(d.model,d.code))
print(d.groupby('model')[['arrival_fail','undo_fail','hold_fail','residual','hold_error','success']].mean())
for key in ['amp','finger','other']:
    tab=d.groupby(['model',key])[['success','dual','undo_fail','hold_fail','residual','spill']].mean()
    tab.to_csv(P/f'legacy_{key}.csv')
    print(tab.success.unstack().round(3))
