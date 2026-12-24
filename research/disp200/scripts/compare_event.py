"""Check cross-GPU alignment and write a four-model CSV plus paired intervals."""
import argparse
import csv
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.paired_eval import compare_windows, write_json


def compare(root):
    def read(k,name):
        return json.loads((root/k/(name+'.json')).read_text())
    kinds = ('gru','gpm')
    g,h = [read(k,'completed') for k in kinds]
    if (g['kind'],h['kind'])!=kinds or g['limit']!=h['limit'] or g['stages']!=h['stages']:
        raise ValueError('Different protocols')
    table, comparisons = [], {}
    def emit(metric,values):
        a,b,c,d = values
        if None not in values:
            table.append([metric,a,b,a-b,c,d,c-d,b-d])
    def pair(name):
        return [read(k,name) for k in kinds]
    if 'tracking' in g['stages']:
        a,b = pair('tracking')
        for period in ('short','long'):
            comparisons['tracking_'+dict(short='event',long='baseline')[period]] = compare_windows(a['rows'][period],b['rows'][period])
        for seg in a['paired_user']:
            emit('tracking/'+seg,[x['paired_user'][seg][t] for x in (a,b) for t in ('short','long')])
    if 'val' in g['stages']:
        a,b = pair('validation')
        if a['files'] != b['files']:
            raise ValueError('Different validation recordings')
        for seg,x in a['paired_recording'].items():
            if 'static' in x:
                emit('val/'+seg,[r['paired_recording'][seg][t] for r in (a,b) for t in ('short','long')])
        for name in a['events']['long']:
            emit('event/'+name,[r['events'][t][name]['mean'] for r in (a,b) for t in ('short','long')])
        a,b = pair('amplitude')
        for name in a['metrics']['short']:
            emit('amplitude/'+name,[r['metrics'][t][name]['mean'] for r in (a,b) for t in ('short','long')])
    if 'full' in g['stages']:
        a,b = pair('full')
        if a['files']!=b['files'] or [(x['file'],x['lengths']) for x in a['rows']]!=[
                (x['file'],x['lengths']) for x in b['rows']]:
            raise ValueError('Unpaired long runs')
        for seg in a['frame_weighted']:
            for metric in ('mae_deg','rmse_deg','mean_r2'):
                emit('full/'+seg+'/'+metric,[r['frame_weighted'][seg][t][metric]
                                             for r in (a,b) for t in ('short','long')])
    if 'val' in g['stages']:
        # Natural state matches may differ across decoders; keep counts visible.
        states = [r[t] for r in pair('states') for t in ('short','long')]
        emit('state/groups', [len(groups) for groups in states])
        for angle in (20,45,70):
            for field in ('added_target_deg','shared_extends','other_joint_effect_deg'):
                vals = []
                for groups in states:
                    rows = [s for group in groups for s in group['states'] if s['target_deg']==angle]
                    values = [s[field] for s in rows]
                    if field=='other_joint_effect_deg':
                        values = [sum(map(abs,v.values()))/len(v) for v in values]
                    vals.append(sum(values)/len(rows) if rows else None)
                emit(f'state/{angle}/{field}', vals)
    for stage,names in [('ridge',['ridge']),('interventions',['perturb','swap'])]:
        if stage not in g['stages']:
            continue
        for name in names:
            results = [read(k,name+'_'+t) for k in kinds for t in ('short','long')]
            keys = {'ridge':['segment'],'perturb':['sign','step'],'swap':['task','condition']}[name]
            def unpack(result):
                return {'/'.join([name,*(str(row[k]) for k in keys),metric]):stat['mean']
                        for row in result['summary'] for metric,stat in row.items() if isinstance(stat,dict)}
            vals = list(map(unpack,results))
            for key in vals[0]:
                emit(key,[v[key] for v in vals])
    write_json(root/'cross_decoder.json', comparisons)
    with (root/'comparison.csv').open('w',newline='') as out:
        writer = csv.writer(out)
        writer.writerow(['metric','gru_event','gru_baseline','gru_event_minus_baseline',
                         'gpm_event','gpm_baseline','gpm_event_minus_baseline','gru5_minus_gpm5'])
        writer.writerows(table)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    compare(parser.parse_args().root)
