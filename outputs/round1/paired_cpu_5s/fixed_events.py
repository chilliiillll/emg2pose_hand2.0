"""Re-score the 12 previously selected validation events and their following holds."""
import csv
from pathlib import Path
import numpy as np

import evaluate as ev
from emg2pose_hand.evaluation import predict_session

PAIRED = ev.PROJECT / 'outputs/paired_fast_hold'


def records(path):
    with path.open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def main():
    ev.load_models()
    selected = [e for e in records(PAIRED/'events.csv') if e['selection']=='selected']
    previous = {r['event']:r for r in records(PAIRED/'pose_reset_B97/events_metrics.csv')}
    rows = []
    for session in sorted({e['session'] for e in selected}):
        group = [e for e in selected if e['session']==session]
        path = ev.DATA/(group[0]['recording']+'.hdf5')
        outputs = []
        for model,(mean,std) in zip(ev.MODELS,ev.STATS):
            # The public utility validates all normalization metadata.
            import torch
            stats = torch.load(ev.CHECKPOINTS[len(outputs)],map_location='cpu',weights_only=False)['normalization']
            outputs.append(predict_session(model,path,stats,chunk_steps=256))
        with np.load(ev.PROJECT/'outputs/interim_compare/predictions'/f'{session}.npz') as old:
            for p in outputs:
                for field in ('target','timestamps','initialized','run_id'):
                    np.testing.assert_array_equal(p[field],old[field])
        for e in group:
            a,b,h,j = (int(e[k]) for k in ('start','end','hold_end','joint_index'))
            target = np.rad2deg(outputs[0]['target'][a:h+1,j].astype(float))
            end = b-a
            actual = target[0]-target[end]
            r = dict(event=e['event'],session=session,joint=e['joint'],true_extension_deg=actual)
            for name,p in zip(('B','BC'),outputs):
                pos = np.rad2deg(p['angles'][a:h+1,j].astype(float))
                ext = pos[0]-pos[end]
                r.update({name+'_extension_deg':ext,name+'_ratio':ext/actual,
                          name+'_endpoint_error_deg':abs(pos[end]-target[end]),
                          name+'_hold_mae_deg':float(np.abs(pos[end+1:]-target[end+1:]).mean()),
                          name+'_hold_drift_abs_deg':abs(pos[-1]-pos[end])})
            np.testing.assert_allclose(r['B_endpoint_error_deg'],
                         float(previous[e['event']]['baseline_endpoint_abs_error_deg']),atol=.002,rtol=0)
            rows.append(r)
    assert len(rows)==12
    ev.write_csv(ev.OUT/'fixed_events.csv',rows)
    stats = {key:float(np.median([r[key] for r in rows])) for key in list(rows[0])[3:]}
    gains = np.array([r['B_endpoint_error_deg']-r['BC_endpoint_error_deg'] for r in rows])
    stats.update(n=len(rows),recordings=6,endpoint_improvements=int((gains>0).sum()),
                 median_paired_endpoint_gain_deg=float(np.median(gains)))
    ev.save(ev.OUT/'fixed_events_summary.json',stats)
    print(stats,flush=True)


if __name__=='__main__':
    main()
