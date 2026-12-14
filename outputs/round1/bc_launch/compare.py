"""Paired validation, including the original thumb event and the 12 fixed events."""
import csv
import importlib.util
import sys
from pathlib import Path
import numpy as np
import torch
from emg2pose_hand.training import HandModule

job=Path(__file__).resolve().parent
outputs=job.parents[1]
spec=importlib.util.spec_from_file_location('fixed',outputs/'b48_lr_sweep/score.py')
fixed=importlib.util.module_from_spec(spec)
spec.loader.exec_module(fixed)
with (outputs/'paired_fast_hold/events.csv').open(encoding='utf-8-sig') as f:
    anchor,=[r for r in csv.DictReader(f) if r['selection']=='anchor']
fixed.events[anchor['session']].append(anchor)
rows=[]
torch.set_num_threads(2)
for label,path in zip(['B','BC'],sys.argv[1:],strict=True):
    m=HandModule.load_from_checkpoint(path,map_location='cpu')
    assert m.model.gru_groups==1 and m.model.decoder_type=='gru' and m.model.num_drives==40
    batch=fixed.score(m.model.to('cuda').eval(),m.stats)
    assert len(batch)==13
    rows.extend(dict(model=label,checkpoint=str(Path(path).resolve()),**r) for r in batch)
    del m
p=Path(sys.argv[2]).resolve().parents[1]/'paired_validation.csv'
with p.with_suffix('.tmp').open('w',newline='',encoding='utf-8-sig') as f:
    w=csv.DictWriter(f,fieldnames=rows[0])
    w.writeheader()
    w.writerows(rows)
p.with_suffix('.tmp').replace(p)
