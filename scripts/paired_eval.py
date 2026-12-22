"""Evaluate one architecture's frozen 0.5s/5s pair without a TCN checkpoint."""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.evaluate_fusion import ARCHIVE, digest
from scripts.p0_common import write_json
from scripts.paired_metrics import compare_windows
from scripts.paired_runs import run_sessions, full, validation
from scripts import paired_probes as probes
from scripts.extension_amplitude import score
from scripts.state_dependent_drive import evaluate_decoder
from emg2pose_hand.data import load_splits, validate_standardizer
from emg2pose_hand.models import CNNHand
import evaluate_tracking as tr

FIVE = ROOT/'results/frozen_b_5s'


def load_pair(short,long,kind,device,chunk):
    models = {}
    for label,path,n in [('short',short,50),('long',long,500)]:
        if label == 'short' and path is None:
            continue
        blob = torch.load(path,map_location='cpu',weights_only=False)
        cfg = blob['hyper_parameters']['config']
        if cfg['data']['rollout_steps'] != n:
            raise ValueError(f'Wrong training length: {path}')
        m = CNNHand(**cfg['model'])
        if (m.decoder_type,m.history_samples,m.output_stride,m.dt,m.num_drives) != (kind,400,20,.01,40):
            raise ValueError(f'Unexpected model: {path}')
        m.load_state_dict({k[6:]:v for k,v in blob['state_dict'].items() if k.startswith('model.')})
        norm = blob['normalization']
        validate_standardizer(norm)
        if models:
            for field in ('mean','std'):
                np.testing.assert_array_equal(stats[field],norm[field])
            for k,v in m.encoder.state_dict().items():
                if not torch.equal(v,models['short'].encoder.state_dict()[k]):
                    raise ValueError('Different encoders')
        stats = norm
        m.encoder_chunk_size = chunk
        models[label] = m.eval()
    return {k:m.to(device) for k,m in models.items()},stats


@torch.inference_mode()
def tracking(models,stats,items,device,size):
    rows = {k:[] for k in models}
    batch = []
    def flush():
        for k,m in models.items():
            rows[k].extend(tr.score_batch(m,batch,device,True))
        batch.clear()
    for item in tr.windows(items,stats,2,True):
        batch.append(item)
        if len(batch)==size:
            flush()
    if batch:
        flush()
    return dict(rows=rows,paired_user=compare_windows(rows['short'],rows['long']) if 'short' in rows else None,
                groups={k:tr.summarize(r,True) for k,r in rows.items()})


def controls(models,args,output,reference):
    cache = args.cache
    manifest = json.loads((cache/'drives/manifest.json').read_text())
    if manifest['entries'] != reference['entries'] or manifest['checkpoint_sha256'] != reference['checkpoint_sha256']:
        raise ValueError('Expected archived P0 folds and B-match drive cache')
    if 'ridge' in args.stages:
        old = torch.load(args.ridge,map_location='cpu',weights_only=True)
        if old['checkpoint_sha256'] != manifest['checkpoint_sha256']:
            raise ValueError('Wrong Ridge source')
        for k,m in models.items():
            write_json(output/f'ridge_{k}.json',probes.ridge_eval(
                m.decoder,cache,manifest['entries'],old,args.device))
    if 'interventions' in args.stages:
        runs = list(probes.observed(cache))
        matches, events = probes.selections(runs)
        if not matches['extension'] or not events:
            raise ValueError('No eligible drive pairs or perturbation events')
        for k,m in models.items():
            state = probes.snapshots(m.decoder,runs,args.device)
            write_json(output/f'swap_{k}.json',probes.swap(m.decoder,runs,state,matches,args.device))
            write_json(output/f'perturb_{k}.json',probes.perturb(m.decoder,runs,state,events,args.device))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--kind',choices=['gru','gpm'],required=True)
    for name in ('short','long','output','data','cache','ridge'):
        parser.add_argument('--'+name,type=Path,required=name in ('long','output'))
    parser.add_argument('--stages',nargs='+',choices=['tracking','val','full','ridge','interventions'],
                        default=['val','tracking','full'])
    parser.add_argument('--device',default='cuda:0')
    parser.add_argument('--chunk',type=int,default=2048)
    parser.add_argument('--batch',type=int,default=32)
    parser.add_argument('--limit',type=int,help='Smoke run only, limit dataset recordings')
    parser.add_argument('--long-only',action='store_true')
    args = parser.parse_args()
    if args.long_only != (args.short is None):
        parser.error('Choose --short or --long-only')
    keys = ('long',) if args.long_only else ('short','long')
    core = set(args.stages) & {'tracking','val','full'}
    if args.long_only and set(args.stages)-core: parser.error("core only")
    if (core and not args.data) or (set(args.stages)-core and not args.cache) or (
            'ridge' in args.stages and not args.ridge):
        parser.error('Provide --data for core, --cache for P0, --ridge for Ridge')
    if min(args.batch,args.chunk,args.limit or 1)<1 or args.limit==0:
        parser.error('Expected positive sizes')
    torch.set_num_threads(2)
    ref = json.loads((FIVE/args.kind/'tracking.json').read_text())
    hashes = dict(long=digest(args.long))
    if args.short: hashes["short"] = digest(args.short)
    if hashes['long'] != ref['best_sha256']:
        raise ValueError('5s checkpoint does not match archived best_sha256')
    models,stats = load_pair(args.short,args.long,args.kind,args.device,args.chunk)
    output = args.output
    output.mkdir(parents=True,exist_ok=False)
    meta = dict(kind=args.kind,sha256=hashes,stages=args.stages,limit=args.limit)
    write_json(output/'inputs.json',meta)
    if core:
        data = args.data.resolve()
        splits = load_splits(data,'metadata.csv')
        test = splits['test'][:args.limit]
        if not args.limit and len(test)!=6167:
            raise ValueError('Expected 6167 test recordings')
        def stream(records):
            return run_sessions(models,records,stats,args.device,data,args.chunk)
    if 'val' in core:
        print('validation + state-dependent drive',flush=True)
        dest = output/'predictions'
        val = validation(stream(splits['val'][:min(200,args.limit or 200)]),dest,args.kind,keys)
        write_json(output/'validation.json',val)
        write_json(output/'amplitude.json',score(dest,keys))
        states = {k:evaluate_decoder(dest,m.decoder,args.kind,args.device,key=k) for k,m in models.items()}
        write_json(output/'states.json',states)
        if not args.limit:
            counts = val['events'][keys[0]]
            if len(val['files']) != 200 or [counts[k]['count'] for k in
                ('hold_mae_deg','extension_endpoint_deg','flexion_endpoint_deg')] != [247109,41271,41626]:
                raise ValueError('P1 event counts differ. Inspect validation.json before comparison.')
    if 'tracking' in core:
        print('5s tracking',flush=True)
        with (data/'metadata.csv').open(encoding='utf-8-sig',newline='') as handle:
            users = {r['filename'].strip():r['user'].strip() for r in csv.DictReader(handle)}
        items = [(r,users[r.filename]) for r in test]
        if any(not user for _,user in items):
            raise ValueError('Missing test user')
        report = tracking(models,stats,items,args.device,args.batch)
        if not args.limit:
            report['long_minus_archived_deg'] = {
                k:v['mae_deg']-ref['generalization'][k]['mae_deg']
                for k,v in report['groups']['long'].items()}
        write_json(output/'tracking.json',report)
        if not args.limit and len(report['rows']['long'])!=39806:
            raise ValueError('Unexpected Tracking window count')
        if not args.limit and any(abs(v) > .01 for v in report['long_minus_archived_deg'].values()):
            raise ValueError('5s macro MAE differs from archive by >0.01 degrees')
    if set(args.stages)-core:
        print('P0 controls',flush=True)
        controls(models,args,output,json.loads((ARCHIVE/'recordings.json').read_text()))
    if 'full' in core:
        print('full test rollout',flush=True)
        report = full(stream(test),keys)
        write_json(output/'full.json',report)
        if not args.limit and (len(report['rows']),sum(r['frames'] for r in report['rows']))!=(6135,31599444):
            raise ValueError('Unexpected full test coverage')
    write_json(output/'completed.json',meta)


if __name__ == '__main__':
    main()
