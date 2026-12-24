import os, csv, hashlib
from pathlib import Path
os.environ.update(CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='2')
import torch
out=Path(__file__).resolve().parent
os.chdir(out.parent/'experiments/cpu5s/electrode5/screen50')
with (out/'weights.csv').open('w') as f:
    table=csv.writer(f)
    table.writerow(['path','bytes','sha256'])
    files=set()
    for pattern in ['P6B/*/FT*/best.pt','P11/H/*/*/*.pt','P11/I3b.pt','P11/final/*/I3b.pt','Plus/FT[12]*/*.pt','P10/*.pt','P8/*.pt']:
        files.update(Path().glob(pattern))
    for p in sorted(files):
        h=hashlib.sha256()
        with p.open('rb') as fp:
            for chunk in iter(lambda:fp.read(1048576),b''): h.update(chunk)
        table.writerow([p,p.stat().st_size,h.hexdigest()])
print(len(files))
def read(path):
    return torch.load(path,map_location='cpu',weights_only=True)
for name in ['FT1','FT2']:
    state=read('P6B/run.LGeDBpTX/'+name+'/best.pt')['model']
    decoder={k.removeprefix('decoder.'):v for k,v in state.items() if k.startswith('decoder.')}
    for p in sorted(Path('P11/H').glob('*/'+name+'/decoder.pt')):
        other=read(p)
        print(name,p,len(decoder),len(other),decoder.keys()==other.keys() and all(torch.equal(v,other[k]) for k,v in decoder.items()))
