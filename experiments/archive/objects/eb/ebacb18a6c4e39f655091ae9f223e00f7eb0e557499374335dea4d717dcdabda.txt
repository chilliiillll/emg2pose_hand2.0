from pathlib import Path
import csv
import torch as t

t.set_num_threads(1)
root=Path('drive_audit')
with (root/'summary.csv').open('w') as f:
    w=csv.writer(f)
    w.writerow(['model','ms','min_grad','min_update','improved_runs','initial','best50','best100','mae50','mae100','gain_gt_0.5deg','loss_drop_gt_10pct'])
    for m in ['896','C1','C3','C0']:
        batches=[]
        for n in [10,20,50,100,0]:
            if n:
                batches.extend(t.load(root/f'{m}-{r}-{n}.pt',weights_only=True) for r in range(2))
            parts=batches[-2:] if n else batches
            assert all(max(b['diff'])==0 for b in parts)
            a=t.cat([b['trace'] for b in parts],2)
            e=t.cat([b['errors'] for b in parts],1).reshape(2,-1,4)
            loss,idx=a[[0,50,100],1].reshape(3,-1,4).min(2)
            x,y=e.gather(2,idx[1:,:,None]).squeeze(2)
            row=[m,n*10,float(a[:50,2].min()),float(a[:50,3].min()),int((a[50,1]<a[0,1]).sum()),
                 *loss.mean(1).tolist(),float(x.mean()),float(y.mean()),int((x-y>.5).sum()),int((loss[2]<.9*loss[1]).sum())]
            w.writerow(row)
            print(*[round(v,5) if isinstance(v,float) else v for v in row])
