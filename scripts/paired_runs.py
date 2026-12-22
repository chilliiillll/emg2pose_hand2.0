"""Shared-encoder inference for 0.5 s and 5 s frozen decoders."""
from collections import defaultdict

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence

from emg2pose_hand.constants import JOINT_NAMES
from emg2pose_hand.evaluation import AngleMetrics
from scripts.p0_common import prefetch
from scripts.paired_metrics import horizons, motion, record_pairs


@torch.inference_mode()
def decode_batch(models, records, stats, device, chunk):
    """Batch segments by length. Padding is to the right and never scored."""
    items = [(i, u, q) for i, (_, runs) in enumerate(records) for u, q in runs]
    mean, std = [torch.as_tensor(stats[k], device=device, dtype=torch.float32)[:, None]
                 for k in ('mean', 'std')]
    encoded = []
    for _, raw, q in items:
        signal = (torch.from_numpy(raw).to(device)-mean)/std
        encoded.append(signal.unfold(1, 400, 20).transpose(0, 1))
    output = [[] for _ in records]
    if not encoded:
        return output
    encoder = models['long'].encoder
    drives = []
    for windows in encoded:
        drives.append(torch.cat([encoder(block.contiguous()) for block in windows.split(chunk)]))
    result = [None]*len(items)
    order = sorted(range(len(items)), key=lambda i: len(drives[i]))
    for start in range(0, len(order), 64):
        ids = order[start:start+64]
        u = pad_sequence([drives[i] for i in ids], batch_first=True)
        q0 = torch.tensor(np.stack([items[i][2][0] for i in ids]), device=device)
        pred = {k:m.decoder(u, q0)['angles'].cpu().numpy() for k,m in models.items()}
        for j,i in enumerate(ids):
            q = items[i][2]
            result[i] = dict(drive=drives[i].cpu().numpy(), truth=q,
                             **{k:v[j,:len(q)] for k,v in pred.items()})
    for (i, _, _), run in zip(items, result):
        output[i].append(run)
    return output


def run_sessions(models, records, stats, device, root, chunk):
    entries = [dict(filename=r.filename, group=r.generalization) for r in records]
    source = prefetch(entries, root, 2)
    from itertools import islice
    while batch := list(islice(source, 24)):
        for (e,_), runs in zip(batch, decode_batch(models, batch, stats, device, chunk)):
            yield e, runs


def summarize(rows, keys):
    if 'short' in keys:
        return record_pairs(rows)
    groups = defaultdict(list)
    for row in rows:
        groups[row['segment']].append(row['long'])
    return {k:dict(long=float(np.mean(v)), recordings=len(v)) for k,v in groups.items()}


def validation(stream, dest, kind, keys=("short","long")):
    dest.mkdir(parents=True)
    totals, rows, counts = defaultdict(float), [], defaultdict(int)
    ids = []
    for i,(e,runs) in enumerate(stream):
        ids.append(e['filename'])
        if not runs:
            continue
        lengths = np.array([len(r['truth']) for r in runs])
        data = {k:np.concatenate([r[k] for r in runs]) for k in runs[0]}
        np.savez(dest/f'{i:04}.npz', lengths=lengths, **data)
        y = data['truth']
        static = np.concatenate([np.broadcast_to(r['truth'][0],r['truth'].shape) for r in runs])
        hs = {k:horizons(y,p,lengths) for k,p in dict(
            static=static, **{k:data[k] for k in keys}).items()}
        for seg in hs['long']:
            rows.append(dict(file=e['filename'],segment=seg, **{k:v[seg] for k,v in hs.items()}))
        local = defaultdict(list)
        for run in runs:
            for model in keys:
                for metric,v in motion(run['truth'],run[model]).items():
                    totals[model,metric] += float(v.sum(dtype=np.float64))
                    counts[model,metric] += len(v)
                    local[model,metric].extend(v)
        for model, metric in local:
            if model == keys[0] and all(local[k,metric] for k in keys):
                rows.append(dict(file=e['filename'],segment=metric, **{
                    m:float(np.mean(local[m,metric])) for m in keys}))
    summary = summarize(rows, keys)
    for seg,v in summary.items():
        if any('static' in r and r['segment']==seg for r in rows):
            v['static'] = float(np.mean([r['static'] for r in rows if r['segment']==seg]))
    return dict(files=ids, **({"paired_recording" if "short" in keys else "recording_mean":summary}), rows=rows, events={
        m:{metric:dict(count=n, mean=totals[k,metric]/n if n else None)
           for (k,metric),n in counts.items() if k==m} for m in keys})


def full(stream, keys=("short","long")):
    totals = defaultdict(AngleMetrics)
    rows, ids = [], []
    for e,runs in stream:
        ids.append(e['filename'])
        if not runs:
            continue
        data = {k:np.concatenate([r[k][1:] for r in runs]) for k in ('truth',*keys)}
        y = data['truth']
        row = dict(file=e['filename'],segment=e['group'], frames=len(y),
                   lengths=[len(r['truth']) for r in runs])
        for m in keys:
            for group in ('all',e['group']):
                totals[group,m].update(data[m],y)
            row[m] = float(np.abs(np.rad2deg(data[m]-y)).mean())
        rows.append(row)
        if len(ids)%100 == 0:
            print('rollout',len(ids),flush=True)
    return dict(files=ids, rows=rows, **({"recording_pairs" if "short" in keys else "recording_mean": summarize(rows,keys)}),
                frame_weighted={g:{m:totals[g,m].result(JOINT_NAMES) for m in keys}
                                for g in sorted({k[0] for k in totals})})
