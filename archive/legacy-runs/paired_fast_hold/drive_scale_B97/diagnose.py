"""Replay the fixed rapid-extension events and fit a surrogate to the original B97 rollouts."""
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

OUT = Path(__file__).resolve().parent
PROJECT = OUT.parents[2]
sys.path.insert(0, str(PROJECT))
from emg2pose_hand.evaluation import predict_session
from emg2pose_hand.training import HandModule

PAIRED = OUT.parent
RUN = PROJECT / 'outputs/round1/b_gru1'
CHECKPOINT = RUN / 'checkpoints/best.ckpt'
MODES = {'0': 0., '0.5': .5, '1': 1., '2': 2., '2_clipped': 2.}


def read_csv(path):
    with path.open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def write_csv(name, rows):
    with (OUT / name).open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def event_replay(model, pred, event, archived):
    start, end, stop, joint = (int(event[k]) for k in ('start', 'end', 'hold_end', 'joint_index'))
    run = int(event['run'])
    first = int(np.flatnonzero(pred['run_id'] == run)[0])
    assert pred['initialized'][first] and np.all(pred['run_id'][first:stop+1] == run)
    drives = torch.from_numpy(pred['activations'])
    onset = model.decoder(drives[None, first:start+1], torch.from_numpy(pred['target'][first:first+1]))
    q, hidden = onset['angles'][:, -1], onset['final_hidden']
    target = np.rad2deg(pred['target'][start:stop+1].astype('float64'))
    original = np.rad2deg(pred['angles'][start:stop+1].astype('float64'))
    observed = [float(r['B97']) for r in archived if r['event'] == event['event']]
    np.testing.assert_allclose(original[:, joint], observed, rtol=0, atol=.002)
    raw = drives[None, start:stop+1]
    last = end - start
    gt_extension = float(target[0, joint] - target[last, joint])
    rows, trace = [], []
    for mode, gain in MODES.items():
        feed = raw * gain
        if mode == '2_clipped':
            feed = feed.clamp(max=1.)
        prediction = model.decoder(feed, q, hidden=hidden)['angles'][0].numpy()
        deg = np.rad2deg(prediction.astype('float64'))
        if mode == '1':
            np.testing.assert_allclose(deg, original, rtol=0, atol=.002)
        delta = deg - original
        ext = float(deg[0,joint] - deg[last,joint])
        rows.append(dict(event=event['event'], session=event['session'], joint=event['joint'], mode=mode,
                         true_extension_deg=gt_extension, extension_deg=ext, amplitude_ratio=ext/gt_extension,
                         endpoint_error_deg=abs(float(deg[last,joint]-target[last,joint])),
                         endpoint_diff_signed_deg=float(delta[last,joint]),
                         endpoint_diff_abs_deg=abs(float(delta[last,joint])),
                         mean_abs_target_trajectory_diff_deg=float(np.abs(delta[1:last+1,joint]).mean()),
                         whole_hand_endpoint_diff_deg=float(np.abs(delta[last]).mean()),
                         target_diff_50ms_deg=abs(float(delta[5,joint])),
                         above_one_fraction=float((feed[0,:last]>1).float().mean())))
        for t in range(len(deg)):
            trace.append(dict(event=event['event'], mode=mode, frame=t,
                              predicted_joint_deg=deg[t,joint], true_joint_deg=target[t,joint]))
    return rows, trace


def fit(x, y):
    center, scale = x.mean(axis=0), x.std(axis=0)
    scale = np.where(scale > 0, scale, 1.)
    ymean = y.mean(axis=0)
    w = np.linalg.lstsq((x-center)/scale, y-ymean, rcond=None)[0]
    return center, scale, w, ymean


def surrogate(sessions):
    """Fit q_next in radians. Standardized weights use unit-SD predictors, same output units."""
    def combine(ids, index):
        return np.concatenate([sessions[i][index] for i in ids])
    ids = list(sessions)
    folds = []
    for test in ids:
        training = [i for i in ids if i != test]
        x, y = combine(training, 0), combine(training, 1)
        xt, yt = sessions[test]
        errors = {}
        for size, name in [(20,'q'), (60,'qu')]:
            center, scale, w, offset = fit(x[:,:size], y)
            guess = ((xt[:,:size]-center)/scale) @ w + offset
            errors[name] = float(np.rad2deg(np.abs(guess-yt)).mean())
        folds.append(dict(session=test, transitions=len(yt), q_only_mae_deg=errors['q'],
                          q_and_u_mae_deg=errors['qu']))
    _, scale, w, _ = fit(combine(ids,0),combine(ids,1))
    w_raw = w/scale[:,None]
    def ratio(matrix):
        return float(np.linalg.norm(matrix[20:])/np.linalg.norm(matrix[:20]))
    return dict(transitions=sum(r['transitions'] for r in folds), recordings=len(ids),
                frobenius_ratio_inputs_radians_and_native_u=ratio(w_raw),
                frobenius_ratio_inputs_standardized=ratio(w),
                held_out_q_only_mae_deg=float(np.mean([r['q_only_mae_deg'] for r in folds])),
                held_out_q_and_u_mae_deg=float(np.mean([r['q_and_u_mae_deg'] for r in folds])),
                leave_one_recording_out=folds)


@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    digest = hashlib.sha256(CHECKPOINT.read_bytes()).hexdigest()
    assert digest == json.loads((PAIRED / 'checkpoints.json').read_text())['final_B']['sha256']
    module = HandModule.load_from_checkpoint(str(CHECKPOINT), map_location='cpu')
    model = module.model.eval()
    assert model.encoder_type == 'transformer_b' and model.decoder_type == 'gru' and model.gru_groups == 1
    root = Path(json.loads((RUN/'config.json').read_text())['data']['root'])
    events = [e for e in read_csv(PAIRED/'events.csv') if e['selection'] == 'selected']
    archived = read_csv(PAIRED/'traces.csv')
    rows, traces, sessions = [], [], {}
    for session in sorted({e['session'] for e in events}):
        selected = [e for e in events if e['session'] == session]
        path = root / (selected[0]['recording'] + '.hdf5')
        pred = predict_session(model, path, module.stats, chunk_steps=256)
        with np.load(PROJECT/'outputs/interim_compare/predictions'/f'{session}.npz') as old:
            for field in ['target','run_id','initialized','timestamps']:
                np.testing.assert_array_equal(old[field],pred[field])
        for e in selected:
            records, curve = event_replay(model, pred, e, archived)
            rows.extend(records)
            traces.extend(curve)
        usable = ~pred['initialized'][1:]
        assert np.array_equal(usable, pred['run_id'][1:] == pred['run_id'][:-1])
        x = np.column_stack([pred['angles'][:-1], pred['activations'][:-1]])
        sessions[session] = (x[usable].astype('float64'), pred['angles'][1:][usable].astype('float64'))
        print(session, int(usable.sum()), flush=True)
    assert len(events) == 12 and len(sessions) == 6
    write_csv('event_metrics.csv',rows)
    write_csv('joint_trajectories.csv',traces)
    by_mode = {k:[r for r in rows if r['mode']==k] for k in MODES}
    summary = {}
    for mode, group in by_mode.items():
        fields = ('true_extension_deg','extension_deg','amplitude_ratio','endpoint_error_deg',
                  'endpoint_diff_abs_deg','mean_abs_target_trajectory_diff_deg','whole_hand_endpoint_diff_deg',
                  'target_diff_50ms_deg','above_one_fraction')
        medians = {key:float(np.median([r[key] for r in group])) for key in fields}
        gains = [b['endpoint_error_deg']-r['endpoint_error_deg'] for b,r in zip(by_mode['1'],group)]
        summary[mode] = dict(medians=medians, endpoints_improved=sum(v>0 for v in gains),
                             median_paired_endpoint_gain_deg=float(np.median(gains)))
    zero_vs_two = [abs(a['extension_deg'] - b['extension_deg']) for a,b in zip(by_mode['0'],by_mode['2'])]
    result = dict(checkpoint_sha256=digest, checkpoint_epoch=97, selected_events=len(events),
                  event_protocol='All 40 drives scaled from onset, matched original predicted pose and hidden state. Target-joint measurements at movement end (200 ms). 2 is unbounded; 2_clipped caps each drive at 1. Event medians.',
                  median_0_vs_2_endpoint_separation_deg=float(np.median(zero_vs_two)),
                  scaling=summary, regression=surrogate(sessions))
    (OUT/'results.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps(result,indent=2))


if __name__ == '__main__':
    main()
