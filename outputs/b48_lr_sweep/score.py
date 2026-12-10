"""Score the fixed twelve movement-and-hold events, using whole-session rollouts."""
from pathlib import Path
from collections import defaultdict
import csv
import json
import numpy as np
import torch
from emg2pose_hand.training import HandModule
from emg2pose_hand.evaluation import predict_session

out = Path(__file__).resolve().parent
outputs = out.parent
data = Path('/root/host-share/mzy/emg2pose_data')
events = defaultdict(list)
with (outputs/'paired_fast_hold/events.csv').open(encoding='utf-8-sig') as f:
    for row in csv.DictReader(f):
        if row['selection']=='selected':
            events[row['session']].append(row)
assert sum(map(len,events.values()))==12

def half_time(angles,t,amplitude):
    hits=np.flatnonzero(angles[0]-angles >= amplitude/2)
    if not len(hits):
        return None
    k=hits[0]
    fraction=(angles[k-1]-(angles[0]-amplitude/2))/(angles[k-1]-angles[k])
    return t[k-1]+fraction*(t[k]-t[k-1])

def score(model,stats):
    rows=[]
    for session,selected in events.items():
        path=data/(selected[0]['recording']+'.hdf5')
        prediction=predict_session(model,path,stats,device='cuda',chunk_steps=256)
        with np.load(outputs/'interim_compare/predictions'/f'{session}.npz') as reference:
            for key in ['target','timestamps','run_id','initialized']:
                np.testing.assert_array_equal(prediction[key],reference[key])
        for event in selected:
            a,b,h,j=(int(event[k]) for k in ('start','end','hold_end','joint_index'))
            q=np.rad2deg(prediction['angles'][a:h+1,j].astype(float))
            truth=np.rad2deg(prediction['target'][a:h+1,j].astype(float))
            t=prediction['timestamps'][a:h+1]-prediction['timestamps'][a]
            amp=truth[0]-truth[b-a]
            pred_amp=q[0]-q[b-a]
            crossing=half_time(q,t,amp)
            rows.append(dict(event=event['event'],true_deg=amp,pred_deg=pred_amp,ratio=pred_amp/amp,
                             start_error_deg=q[0]-truth[0],
                             half_delay_ms=None if crossing is None else (crossing-half_time(truth,t,amp))*1000,
                             hold_drift_deg=q[-1]-q[b-a]))
    return rows

if __name__=='__main__':
    torch.set_num_threads(1)
    runs=json.loads((out/'status.json').read_text())['finished']
    rows=[]
    for run in runs:
        ck=run['checkpoint']
        module=HandModule.load_from_checkpoint(ck,map_location='cpu')
        model=module.model.to('cuda').eval()
        results=score(model,module.stats)
        rows.extend(dict(branch=run['branch'],**r) for r in results)
        run.update(median_amplitude_ratio=float(np.median([r['ratio'] for r in results])),
                   reached_half=sum(r['half_delay_ms'] is not None for r in results),
                   median_absolute_hold_drift_deg=float(np.median([abs(r['hold_drift_deg']) for r in results])))
        del model,module
    def save(name, records):
        tmp=out/(name+'.tmp')
        with tmp.open('w',newline='',encoding='utf-8-sig') as f:
            writer=csv.DictWriter(f,fieldnames=records[0])
            writer.writeheader()
            writer.writerows(records)
        tmp.replace(out/name)
    save('fixed12.csv',rows)
    save('comparison.csv',runs)
