import time
from pathlib import Path
import torch
from emg2pose_hand.data import load_splits, load_standardizer
from emg2pose_hand.window_cache import CachedWindows

base = Path("/root/autodl-tmp/experiments")
root = Path("/root/host-share/mzy/emg2pose_data")
records = load_splits(root, root/"metadata.csv")["train"]
stats = load_standardizer(next(base.glob("*/round1/b_gru1/normalization.json")), records)
options = dict(history_samples=400,output_stride=20,rollout_steps=50,window_stride=1000)
def dataset(mode):
    ds = CachedWindows(base/"round1-window-cache", "train", records, stats, options)
    ds.pread = mode
    return ds

a,b = dataset(False),dataset(True)
for i in range(0,len(a),5000):
    x,y = a[i],b[i]
    for k in x:
        torch.testing.assert_close(x[k],y[k],rtol=0,atol=0) if torch.is_tensor(x[k]) else None
        if not torch.is_tensor(x[k]):
            assert x[k]==y[k]
print("samples identical")
for mode in (False,True):
    it = iter(torch.utils.data.DataLoader(dataset(mode),batch_size=192,num_workers=8,
              shuffle=True,generator=torch.Generator().manual_seed(42)))
    for _ in range(20):
        next(it)
    t = time.monotonic()
    for _ in range(64):
        next(it)
    print(mode,12288/(time.monotonic()-t))
    del it
