"""Produce the same-session comparison while evaluation runs and replace it with final metrics."""
import csv
import json
import os
import statistics
import time
from pathlib import Path

out = Path(__file__).resolve().parent
bc = out.parent
base = bc.with_name('b_gru1')

def read(path):
    return json.loads(path.read_text())

bfull = read(base/'test_results.json')
reference = {row['session']: row for row in bfull['sessions']}
bshort = read(base/'test_5s_table5/comparison.json')
cache = {}
groups = ['user','stage','user_stage']

def make_report():
    rows = []
    def add(protocol, split, metric, status, count, left, right):
        rows.append([protocol,split,metric,status,count,round(left,6),round(right,6),round(right-left,6)])
    if (bc/'test_results.json').exists():
        other = read(bc/'test_results.json')
        assert {s['session'] for s in other['sessions']}==set(reference)
        for group in ['overall',*groups]:
            a,b = [(r['overall'] if group=='overall' else r['generalization'][group]) for r in (bfull,other)]
            assert a['samples']==b['samples']
            n=other['selected_sessions'] if group=='overall' else sum(s.get('generalization')==group for s in other['sessions'])
            for metric in ('mae_deg','rmse_deg','mean_r2'):
                add('full_rollout',group,metric,'final',n,a[metric],b[metric])
    else:
        folders=[p for p in (bc/'full_test_resume').iterdir() if p.is_dir() and len(p.name)==64]
        assert len(folders)==1
        for p in folders[0].glob('[0-9]*.json'):
            if p.name in cache: continue
            s=read(p)
            a=reference[s['session']]
            assert a['samples']==s['count']
            n=s['count']
            cache[p.name]=(n,0 if not n else a['mae_deg']*n,sum(s['absolute_error'])/20.)
        n=sum(v[0] for v in cache.values())
        if n: add('full_rollout','same_sessions','mae_deg','interim',len(cache),sum(v[1] for v in cache.values())/n,sum(v[2] for v in cache.values())/n)
    if (bc/'test_5s_table5/comparison.json').exists():
        other=read(bc/'test_5s_table5/comparison.json')
        assert other['metadata_sha256']==bshort['metadata_sha256'] and other['windows']==bshort['windows']
        for group in groups:
            a,b=bshort['table'][group],other['table'][group]
            assert (a['users'],a['windows'])==(b['users'],b['windows'])
            add('5s_user_macro',group,'mae_deg','final',b['windows'],a['B_5s_deg'],b['BC_5s_deg'])
    else:
        for group in groups:
            a=bshort['table'][group]
            rows.append(['5s_user_macro',group,'mae_deg','awaiting_BC',a['windows'],round(a['B_5s_deg'],6),'',''])
    temp=out/'comparison.csv.tmp'
    with temp.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f)
        w.writerow(['protocol','scope','metric','status','sessions_or_5s_windows','B','B_plus_C','B_plus_C_minus_B'])
        w.writerows(rows)
    os.replace(temp,out/'comparison.csv')
    print(time.strftime('%H:%M:%S'),rows[0],flush=True)
    return all(row[3]=='final' for row in rows)

if __name__=='__main__':
    while True:
        if make_report() or read(bc/'post_eval_status.json')['stage']=='failed': break
        time.sleep(60)
