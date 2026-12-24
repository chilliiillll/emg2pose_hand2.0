"""Frame-weighted errors and joint-event-weighted P1 diagnostics. Inputs in degrees."""
from collections import defaultdict
import numpy as np
from emg2pose_hand.constants import JOINT_NAMES

FE = [j for j, name in enumerate(JOINT_NAMES) if name.endswith('_FE')]


class Stats:
    def __init__(self):
        self.sums = defaultdict(lambda: np.zeros(2))

    def add(self, key, values):
        a = np.asarray(values, dtype=float)
        if a.size:
            if not np.isfinite(a).all():
                raise ValueError(key)
            self.sums[key] += (a.size, a.sum())

    def result(self):
        return {k: dict(n=int(n), mean=float(s/n)) for k, (n, s) in sorted(self.sums.items())}

    def events(self, key, q, p):
        idx = np.arange(0, len(q)-20, 20)[:, None] + np.arange(21)
        if not len(idx):
            return
        y, x = (a[:, FE][idx].transpose(0, 2, 1) for a in (q, p))
        hold = np.ptp(y, axis=-1) <= 3
        h = x[hold]
        if len(h):
            self.add(key+'/hold/mae_deg', abs(h[:, 1:]-y[hold][:, 1:]).mean(1))
            self.add(key+'/hold/net_deg', abs(h[:, -1]-h[:, 0]))
            self.add(key+'/hold/jitter_deg', h.std(1))
            self.add(key+'/hold/path_deg', abs(np.diff(h)).sum(1))
        delta = y[..., -1]-y[..., 0]
        for sign, name in ((-1, 'extension'), (1, 'flexion')):
            m = sign*delta >= 20
            if not m.any():
                continue
            a, b = sign*y[m], sign*x[m]
            d = sign*delta[m]
            prefix = key+'/'+name+'/'
            self.add(prefix+'amplitude_ratio', (b[:, -1]-b[:, 0])/d)
            self.add(prefix+'endpoint_deg', abs(b[:, -1]-a[:, -1]))
            peak = np.maximum(0, np.diff(b).max(1))
            self.add(prefix+'peak_deg_s', peak*100)
            self.add(prefix+'peak_ratio', peak/np.diff(a).max(1))
            gt, hit = (z-z[:, :1] >= .1*d[:, None] for z in (a, b))
            ok = hit.any(1)
            self.add(prefix+'miss', ~ok)
            self.add(prefix+'delay_ms', 10*(hit.argmax(1)-gt.argmax(1))[ok])

    def complement(self, key, q, p, aux, masks):
        x, y = p-q, aux-q
        a, b = abs(x).mean(1), abs(y).mean(1)
        bins = np.searchsorted([5, 10, 20, 30], a, side='left')
        groups = dict(masks)
        groups.update({name: bins == i for i, name in enumerate(('0-5','5-10','10-20','20-30','gt30'))})
        for name, m in groups.items():
            k = key+'/'+name+'/'
            self.add(k+'motion_mae', a[m])
            self.add(k+'tcn_mae', b[m])
            self.add(k+'tcn_better', b[m] < a[m])
            self.add(k+'oracle_mae', np.minimum(a[m], b[m]))
            self.add(k+'oracle_gain', np.maximum(0, a[m]-b[m]))
            self.add(k+'direction', ((aux-p)*(q-p))[m].sum(1) > 0)
            for label, v in zip(('x2','y2','xy'), (a*a,b*b,a*b)):
                self.add(k+label, v[m])

    def correlations(self):
        rows = self.result()
        for k in list(rows):
            if k.endswith('/xy'):
                key = k[:-2]
                a,b,xx,yy,xy = (rows[key+s]['mean'] for s in ('motion_mae','tcn_mae','x2','y2','xy'))
                den = max(0, xx-a*a)*max(0, yy-b*b)
                rows[key+'pearson'] = dict(n=rows[k]['n'], mean=(xy-a*b)/den**.5 if den>1e-14 else None)
                for s in ('x2','y2','xy'):
                    del rows[key+s]
        return rows
