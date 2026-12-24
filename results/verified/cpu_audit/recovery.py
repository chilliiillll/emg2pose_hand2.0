import os,sys
from pathlib import Path
os.environ.update(CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='5',OPENBLAS_NUM_THREADS='1')
base=Path(__file__).resolve().parent
os.chdir(base.parent/'experiments/cpu5s/electrode5/screen50')
sys.path.insert(0,str(Path.cwd()))
sys.argv=['control46.py','G6']
from control46 import out,load,device,tick,m,u,initial
import torch as t
t.set_num_threads(5)
std=load(out/'scale.pt')[316:].reshape(5,106)
source=(base.parent/'main-review/research/electrode5/screen50/g8.py').read_text()
source=source.split("if __name__")[0]
source=source.replace("[('A',1)]+[(k,n) for k in 'BCDE'", "[(k,n) for k in 'E'")
source=source.replace('alpha[:200] = 0','pass')
source=source.replace('remaining *= 1-alpha','remaining *= 1-alpha\n        for index,(_,n) in enumerate(settings):\n            if j+1>=n: assert not remaining.view(count,200)[index].any()')
exec(source)
df=pd.concat([a for amp in (5,10,20) for a in run(amp)])
assert len(df)==3000 and not df.isna().any().any()
df.to_csv(base/'g8e.csv',index=False)
df.groupby(['amp','case','ms']).mean(numeric_only=True).to_csv(base/'g8e_summary.csv')
print(df.groupby('ms')[['err500','jump','remaining']].mean())
