import json, pickle, sqlite3, time
from pathlib import Path
import torch
from torch.utils.data import DataLoader, Subset
from emg2pose_hand.data import EMGWindowDataset
from base import load, save

root = Path('P6B/raw')
root.mkdir(parents=True, exist_ok=True)
with open('../e2e896/data.pkl','rb') as f:
    dm = pickle.load(f)
db = sqlite3.connect(f'file:{next(Path("../index").glob("runs-*.sqlite"))}?mode=ro',uri=True)
for split in ('train','val'):
    ds = EMGWindowDataset([],dm.stats,history_samples=1792,rollout_steps=500,window_stride=10000)
    ds.records = ds.sessions = dm.records[split]
    total = 0
    for i,r in enumerate(ds.records):
        spans = db.execute('select spans from runs where path=?',(str(r.path),)).fetchone()[0]
        for a,b in json.loads(spans):
            n = (b-a-ds.sample_length)//10000+1
            if n>0:
                total += n
                ds._blocks.append((i,a,n))
                ds._cumulative.append(total)
    assert total == load(f'glmd/{split}0.count')
    print(split,total)
    starts = [j for j in range(0,total,32) if not (root/f'{split}{j:06}.pt').exists()]
    ids = [i for j in starts for i in range(j,min(total,j+32))]
    batches = DataLoader(Subset(ds,ids),batch_size=32,num_workers=8,prefetch_factor=1)
    for j,b in zip(starts,batches,strict=True):
        x,y = b['emg'],b['joint_angles']
        assert torch.isfinite(x).all()
        if j%3200==0:
            torch.testing.assert_close(y,load(f'glmd/{split}{j:06}.pt')[:,:,40:])
            print(time.ctime(),split,j,x.shape)
        save((x,y),root/f'{split}{j:06}.pt')
    ds.close()
print('complete')
