import os,ast
from pathlib import Path
os.environ.update(CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='6',OPENBLAS_NUM_THREADS='1')
import torch as t,pandas as pd
from torch import nn
out=Path(__file__).resolve().parent
os.chdir(out.parent/'experiments/cpu5s/electrode5/screen50')
root=Path('glmd/evaluation')
dev='cpu'
k=2
models=['896','C1','GLMD']
def load(path):
    return t.load(path,map_location='cpu',weights_only=True)
def export(path,rows):
    df=pd.DataFrame(rows)
    old=pd.read_csv(path)
    assert len(df)==len(old)==4800 and (df.task==old.task).all() and (df.rec==old.rec).all()
    df['historical']=old.target_error
    df.to_csv(out/'g23_rows.csv',index=False)
    df.groupby(['case','task'])[['historical','target_error','hold_error']].mean().to_csv(out/'g23_summary.csv')
    print(df.groupby('task')[['historical','target_error','hold_error']].mean())
for filename in ('gltrain.py','gleval.py'):
    source=Path(filename).read_text()
    for node in ast.parse(source).body:
        if getattr(node,'name','') not in 'GLMD Decoder batch roll rep step deg rms tab control move mechanisms'.split():continue
        code=ast.get_source_segment(source,node).replace('.cuda()', '').replace('range(100,600)','range(100,151)')
        code=code.replace('target_error=(z', 'hold_error=(z[:,-1,[5,9]]-refs[:,50,[5,9]]+z.new_tensor([0,10])).abs().mean(1),target_error=(z')
        exec(code)
metadata=load(root/'ids.pt')
dec=Decoder().eval()
dec.load_state_dict(load(root/'locked.pt')['model'])
t.manual_seed(42)
with t.inference_mode():
    mechanisms(True)
