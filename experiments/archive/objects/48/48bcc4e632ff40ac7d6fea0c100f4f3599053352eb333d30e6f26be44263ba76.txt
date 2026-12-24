"""P1 metrics. Units on disk are radians; report errors in degrees."""
from collections import defaultdict

import numpy as np

from emg2pose_hand.constants import JOINT_NAMES

FLEX = np.array([i for i, name in enumerate(JOINT_NAMES) if name.endswith('_FE')])
BUCKETS = [(0.5, 1), (2, 3), (3, 5), (5, 10), (10, 20)]


def motion(q, p):
    truth, pred = np.rad2deg(q), np.rad2deg(p)
    idx = np.arange(0, len(q)-20, 20)[:, None] + np.arange(21)
    y, x = truth[idx][:, :, FLEX], pred[idx][:, :, FLEX]
    hold = np.ptp(y, axis=1) <= 3
    delta = y[:, -1] - y[:, 0]
    ext, flex = delta <= -20, delta >= 20
    end = np.abs(pred[idx[:, -1]] - truth[idx[:, -1]])
    target = end[:, FLEX]
    step = x[:, -1] - x[:, 0]
    threshold = -.1 * delta[:, None]
    yhit = y[:, :1] - y >= threshold
    xhit = x[:, :1] - x >= threshold
    detected = xhit.any(axis=1)
    delay = (xhit.argmax(1) - yhit.argmax(1)) * 10
    return dict(hold_mae_deg=np.abs(x[:,1:]-y[:,1:]).mean(1)[hold],
                hold_drift_deg_s=np.abs(step[hold]) / .2,
                extension_endpoint_deg=target[ext],
                extension_other_deg=((end.sum(1, keepdims=True)-target)/19)[ext],
                flexion_endpoint_deg=target[flex],
                extension_amplitude_ratio=step[ext]/delta[ext],
                extension_miss_fraction=(~detected)[ext],
                extension_onset_delay_ms=delay[ext & detected])


def horizons(y, p, lengths):
    t = np.concatenate([np.arange(n) for n in lengths])/100.
    errors = np.abs(np.rad2deg(p-y)).mean(1)
    return {f'{a}-{b}': float(errors[m].mean()) for a,b in BUCKETS
            if (m := (t >= a) & (t < b)).any()}


def paired(short, long):
    from scripts.p0_common import paired_ci
    if not short or short.keys() != long.keys():
        raise ValueError('Unmatched or empty groups')
    return dict(short=float(np.mean(list(short.values()))), long=float(np.mean(list(long.values()))),
                short_minus_long=paired_ci([v-long[k] for k,v in short.items()]))


def compare_windows(a, b):
    import evaluate_tracking as tracking

    def index(rows):
        by = {(r['filename'], r['target_start']): r for r in rows}
        if len(rows) != len(by):
            raise ValueError('Duplicate tracking windows')
        return by

    left, right = index(a), index(b)
    if left.keys() != right.keys() or not left:
        raise ValueError('Tracking window IDs differ')
    for key, x in left.items():
        y = right[key]
        if any(x[k] != y[k] for k in ('user', 'generalization')) or abs(
                x['static_mae_deg'] - y['static_mae_deg']) > 1e-4:
            raise ValueError(f'Window metadata mismatch {key}')
    def users(rows):
        return {g:{k:v['mae_deg'] for k,v in data['per_user'].items()}
                for g,data in tracking.summarize(rows, True).items()}
    x, y = users(a), users(b)
    return {g:paired(values,y[g]) for g,values in x.items()}


def record_pairs(rows, group='segment'):
    values = defaultdict(dict)
    for row in rows:
        values[row[group]][row['file']] = row
    return {g: paired({k:v['short'] for k,v in pairs.items()}, {k:v['long'] for k,v in pairs.items()})
            for g,pairs in values.items()}
