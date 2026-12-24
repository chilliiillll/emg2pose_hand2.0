import csv
from pathlib import Path
import torch as t

t.set_num_threads(1)
import sys
root=Path('drive_500' if '--500' in sys.argv else 'drive_300')
with (root/'summary.csv').open('w') as f:
    w=csv.writer(f)
    w.writerow(['model','duration_ms','step','loss','mae_deg','spill_rms_deg','hit_pct_0.5deg'])
    for m in ['896','C1','C3','C0']:
        groups=[]
        for n in [10,20,50,100,0]:
            if n:
                parts=[]
                for rank in range(2):
                    b=t.load(root/f'{m}-{rank}-{n}.pt',weights_only=True)
                    if '--500' in sys.argv:
                        old=t.load(Path('drive_300')/f'{m}-{rank}-{n}.pt',weights_only=True)
                        assert b['points'][:7]==old['points']
                        assert t.equal(b['records'][:7],old['records'])
                    a=b['records'].reshape(len(b['points']),3,500,4)
                    assert (a[:,0].diff(dim=0)<=0).all()
                    idx=a[:,0].argmin(-1)
                    parts.append(a.gather(3,idx[:,None,:,None].expand(-1,3,-1,1)).squeeze(-1))
                groups.append(t.cat(parts,2))
            x=groups[-1] if n else t.cat(groups,2)
            for k,y in zip(b['points'],x.double()):
                row=[m,n*10 or 'all',k,*y.mean(1).tolist(),float((y[1]<=.5).double().mean()*100)]
                w.writerow(row)
                if not n and k>=b['points'][-2]:
                    print(*row)
