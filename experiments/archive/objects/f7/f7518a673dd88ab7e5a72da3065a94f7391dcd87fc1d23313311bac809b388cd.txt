"""A-H and matched Ridge on the P0 validation drive cache."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / 'results/r1_b_matched/p0_2026-12-15'
sys.path[:0] = [str(ROOT), str(ARCHIVE / 'source')]
from emg2pose_hand.fusion import IndependentTCN, arms, inputs, make_gate, references, rollout
from emg2pose_hand.models import CNNHand
from scripts.p0_common import SEED, grouped


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest() if hasattr(hashlib, 'file_digest') else hashlib.sha256(stream.read()).hexdigest()


def checkpoint(path, kind, expected=None):
    # Only use trusted Lightning checkpoints.
    blob = torch.load(path, map_location='cpu', weights_only=False)
    cfg = blob['hyper_parameters']['config']['model']
    weights = blob['state_dict']
    if cfg['decoder_type'] != kind or cfg.get('dt', .01) != .01 or cfg.get('output_stride', 20) != 20:
        raise ValueError(f'Wrong decoder or rate in {path}')
    def part(name):
        prefix = 'model.' + name + '.'
        return {k[len(prefix):]: v for k, v in weights.items() if k.startswith(prefix)}
    enc = part('encoder')
    if not enc or (expected is not None and (enc.keys() != expected.keys() or any(
            not torch.equal(v.cpu(), expected[k].cpu()) for k, v in enc.items()))):
        raise ValueError(f'Frozen encoder mismatch in {path}')
    if kind == 'independent_tcn':
        model = IndependentTCN(20, 40, **cfg['decoder_kwargs'])
    else:
        model = CNNHand(**cfg).decoder
    model.load_state_dict(part('decoder'), strict=True)
    return model.eval(), enc


def batches(cache, entries, fold, batch, device):
    rows = []
    for e in entries:
        if e['fold'] != fold:
            continue
        with np.load(cache / ("%04d.npz" % e['id'])) as data:
            lengths = data['lengths']
            if not len(lengths):
                continue
            if lengths.ndim != 1 or lengths.dtype.kind not in 'iu' or (lengths < 1).any():
                raise ValueError('Invalid run lengths')
            u, q = data['drive'], data['truth']
            if u.shape != (sum(lengths), 40) or q.shape != (len(u), 20):
                raise ValueError(e['filename'])
            offset = 0
            for n in lengths:
                if n > 1:
                    s = slice(offset, offset+n)
                    rows.append((e['filename'], torch.Tensor(u[s]), torch.Tensor(q[s])))
                offset += n
    if not rows:
        raise ValueError(f'Empty {fold} fold')
    rows.sort(key=lambda r: len(r[1]))
    for i in range(0, len(rows), batch):
        names, u, q = zip(*rows[i:i+batch])
        yield names, list(map(len, q)), *(pad_sequence(v, batch_first=True).to(device) for v in (u, q))


def fit_gate(loader, decoder, tcn, epochs, device):
    """Fit on uncorrected trajectories only. Scale selection uses closed-loop tune."""
    samples = []
    start = tcn.context_steps + 1
    with torch.no_grad():
        for _, lengths, u, q in loader('fit'):
            if u.size(1) <= start:
                continue
            pred = decoder(u, q[:, 0])['angles']
            raw, aux = pred[:, start:], tcn(u[:, :-1])
            steps = torch.arange(start, u.size(1), device=device).expand(len(q), -1)
            x = inputs(raw, aux, pred[:, start-1:-1], steps/100.)
            valid = steps < torch.tensor(lengths, device=device)[:, None]
            samples.append(tuple(v[valid].cpu() for v in (x, raw, aux, q[:, start:])))
    if not samples:
        raise ValueError('No complete TCN histories for gate fitting')
    values = [torch.cat(v) for v in zip(*samples)]
    gate = make_gate().to(device)
    opt = torch.optim.AdamW(gate.parameters(), lr=.003)
    for _ in range(epochs):
        for idx in torch.randperm(len(values[0])).split(4096):
            x, raw, aux, truth = (v[idx].to(device) for v in values)
            loss = (raw.lerp(aux, gate(x)) - truth).abs().mean().rad2deg()
            opt.zero_grad()
            loss.backward()
            opt.step()
    return gate.eval()


from scripts.tcn_metrics import Stats


def masks(q):
    # Target indices, excluding q0. Motion masks follow P0.4b (100 ms).
    t = np.arange(1, len(q))
    result = dict(s0_half=t<50, half_1=(t>=50)&(t<100), s1_3=(t>=100)&(t<300), over20=t>=2000, all=t > 0, first_second=t < 100, first_5s=t < 500,
                  over_5s=t >= 500, s3_5=(t >= 300) & (t < 500),
                  s5_10=(t >= 500) & (t < 1000), s10_20=(t >= 1000) & (t < 2000))
    if len(t) > 10:
        from scripts.p0_probes import category_masks
        for key, mask in category_masks(q, t[:-10]).items():
            if key in ('hold', 'slow', 'fast_extension', 'fast_flexion'):
                result[key] = np.pad(mask, (0, 10))
    return result


@torch.inference_mode()
def evaluate(loader, fold, decoder, tcn, ridge, policies, gates, min_length=2, diagnostics=None):
    sums = {}
    for names, lengths, u, q in loader(fold):
        refs = references(u, tcn, ridge)
        before = [] if diagnostics is not None else None
        pred, w = rollout(decoder, u, q[:, 0], refs, policies, gates, before=before)
        if diagnostics is not None:
            raw = torch.stack(before, 2).cpu().numpy()
            targets, poses = q.cpu().numpy(), pred.cpu().numpy()
            for j, n in enumerate(lengths):
                truth = targets[j, :n]
                groups = masks(truth)
                if 'tcn' in refs and n > refs['tcn'][0]:
                    start, ref = refs['tcn']
                    diagnostics.complement('complement', *[np.rad2deg(v.astype(float)) for v in
                        (truth[start:], poses[0,j,start-1:n-1], ref[j,:n-start].cpu().numpy())],
                        {k:m[start-1:] for k,m in groups.items()})
                for i, label in enumerate(policies):
                    post, pre = poses[i,j,:n-1], raw[i,j,:n-1]
                    diagnostics.events(label, np.rad2deg(truth), np.rad2deg(np.vstack((truth[0], post))))
                    delta = np.rad2deg(abs(pre-truth[1:])-abs(post-truth[1:])).mean(1)
                    size = np.rad2deg(abs(post-pre)).mean(1)
                    for seg, mask in groups.items():
                        active = mask & (size > 0)
                        prefix = label+'/'+seg+'/'
                        diagnostics.add(prefix+'effective', delta[active]>0)
                        diagnostics.add(prefix+'harmful', delta[active]<0)
                        diagnostics.add(prefix+'gain_deg', delta[active])
                        diagnostics.add(prefix+'size_deg', size[active])
        err = (pred - q[None, :, 1:]).abs().mean(-1).rad2deg()
        values = torch.stack((err, w), -1).cpu().numpy()
        if not np.isfinite(values).all():
            raise ValueError('Nonfinite predictions')
        for j, (name, n) in enumerate(zip(names, lengths)):
            if n < min_length:
                continue
            for seg, mask in masks(q[j, :n].cpu().numpy()).items():
                if mask.any():
                    item = sums.setdefault((name, seg), [0, np.zeros((len(policies), 2))])
                    item[0] += int(mask.sum())
                    item[1] += values[:, j, :n-1][:, mask].sum(1, dtype=np.float64)
    rows = []
    for (name, seg), (count, total) in sums.items():
        row = dict(file=name, segment=seg, frames=count)
        for key, (mae, weight) in zip(policies, total/count):
            row[key], row[key+'_weight'] = mae, weight
            row[key+'_gain'] = row[next(iter(policies))] - mae
        rows.append(row)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('cache', 'source', 'gru', 'gpm', 'tcn', 'ridge', 'output'):
        parser.add_argument('--'+key, type=Path, required=True)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--batch', type=int, default=16)
    parser.add_argument('--epochs', type=int, default=20)
    args = parser.parse_args()
    if min(args.batch, args.epochs) < 1:
        parser.error('batch and epochs must be positive')
    torch.manual_seed(SEED)
    device = args.device
    if device == 'cpu':
        torch.set_num_threads(2)
    cache = args.cache / 'drives'
    manifest = json.loads((cache / 'manifest.json').read_text())
    ref = json.loads((ARCHIVE / 'recordings.json').read_text())
    if manifest['entries'] != ref['entries']:
        raise ValueError('P0 manifests differ')
    hashes = {k: digest(getattr(args, k)) for k in ('source', 'gru', 'gpm', 'tcn', 'ridge')}
    old = torch.load(args.ridge, map_location='cpu', weights_only=True)
    for obj in (ref, manifest, old):
        if obj['checkpoint_sha256'] != hashes['source']:
            raise ValueError('Wrong B-match source for P0 or Ridge')
    source, encoder = checkpoint(args.source, 'gru')
    tcn = checkpoint(args.tcn, 'independent_tcn', encoder)[0].to(device)
    ridge = [v.to(device, torch.float32) for v in old['ridge']]
    original = make_gate()
    original.load_state_dict(old['gate'])
    original = original.eval().to(device)
    args.output.mkdir(parents=True, exist_ok=False)

    def loader(fold):
        return batches(cache, manifest['entries'], fold, args.batch, device)

    report = dict(sha256=hashes, seed=SEED, fps=100, epochs=args.epochs,
                  batch=args.batch, device=device, torch_version=str(torch.__version__),
                  tcn_first_target=tcn.context_steps+1, ridge_first_target=11,
                  ridge_scale=old['scale'], models={})
    # Reproduce the archived B-match + Ridge control separately. The P0.4b
    # script excluded runs without a full 11-frame history.
    original_policies = {'none': ('none', 'off'), 'fixed': ('ridge', 'fixed'),
                         'delay': ('ridge', 'delay'), 'ramp': ('ridge', 'ramp'),
                         'adaptive': ('ridge', 'adaptive')}
    original_rows = evaluate(loader, 'score', source.to(device), tcn, ridge,
                             original_policies, {'ridge': (original, old['scale'])},
                             min_length=12)
    report['original_ridge'] = dict(rows=original_rows, summary=grouped(
        original_rows, ('segment',), list(original_policies)))
    for kind in ('gru', 'gpm'):
        decoder = checkpoint(getattr(args, kind), kind, encoder)[0].to(device)
        print(kind, 'fit', flush=True)
        gate = fit_gate(loader, decoder, tcn, args.epochs, device)
        scales = (.01, .03, .1, .3, 1.)
        tune = evaluate(loader, 'tune', decoder, tcn, ridge,
                        {str(s): ('tcn', 'adaptive') for s in scales},
                        {'tcn': (gate, 1.), 'scales': {str(s): s for s in scales}})
        scores = {s: float(np.mean([r[str(s)] for r in tune if r['segment'] == 'all'])) for s in scales}
        scale = min(scores, key=scores.get)
        torch.save(dict(gate=gate.state_dict(), scale=scale, sha256=hashes),
                   args.output / (kind+'_gate.pt'))
        diagnostics = Stats()
        policies = arms(kind)
        rows = evaluate(loader, 'score', decoder, tcn, ridge, policies,
                        {'tcn': (gate, scale), 'ridge': (original, old['scale'])}, diagnostics=diagnostics)
        metrics = [k+suffix for k in policies for suffix in ('', '_gain', '_weight')]
        for row in rows:
            for k in policies:
                if k.startswith('ridge_'):
                    row[k+'_minus_tcn'] = row[k] - row[k[6:]]
        metrics.extend(k+'_minus_tcn' for k in policies if k.startswith('ridge_'))
        summary = grouped(rows, ('segment',), metrics)
        report['models'][kind] = dict(diagnostics=diagnostics.correlations(), policies=policies, scale=scale, tune=scores,
                                      summary=summary, rows=rows)
        print(kind, 'score', {k: next(s for s in summary if s['segment']=='all')[k]['mean']
                              for k in policies}, flush=True)
    import csv
    with (args.output/'summary.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['decoder', 'segment', 'metric', 'recordings', 'mean', 'ci_low', 'ci_high'])
        for name, result in {**report['models'], 'original_ridge': report['original_ridge']}.items():
            for group in result['summary']:
                for metric, stat in group.items():
                    if isinstance(stat, dict):
                        writer.writerow([name, group['segment'], metric, stat['recordings'],
                                         stat['mean'], *(stat['ci95'] or ['', ''])])
    (args.output/'results.json').write_text(json.dumps(report, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
