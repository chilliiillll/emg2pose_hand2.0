import sys
import json
from pathlib import Path
from collections import defaultdict
import numpy as np
import pandas as pd
import torch as t
from p6 import items, tr, model896, GLMD, GRU512, official, load
from base import save
import os
os.environ.setdefault('RUN','p6b_eval')
from four_stats import events
from emg2pose_hand.data import validate_timeseries
import h5py

def select(run):
    selected = {}
    for name in ('FT1','FT2'):
        folder = run/name
        rows = [json.loads(line) for line in (folder/'metrics.jsonl').read_text().splitlines()]
        assert [r['epoch'] for r in rows] == list(range(1,16))
        assert all(np.isfinite(r['val/mae_deg']) for r in rows)
        best = min(rows,key=lambda r:r['val/mae_deg'])
        ck = load(folder/'best.pt')
        assert all(ck[k]==v for k,v in best.items())
        selected[name] = best
    assert selected['FT1']['init']==selected['FT2']['init']
    return selected

def network(name,run):
    if name=='official':
        return official(),None
    m,stats=model896()
    m.decoder=(GRU512() if name=='B1' else GLMD()).cuda()
    if name.startswith('FT'):
        m.load_state_dict(load(run/name/'best.pt')['model'])
    else:
        path='glmd/B1/best.pt' if name=='B1' else 'glmd/evaluation/locked.pt'
        m.decoder.load_state_dict(load(path)['model'])
    return m.eval(),stats

def drives(m,x,stats,steps):
    z=(x-t.as_tensor(stats['mean'],device=x.device,dtype=x.dtype))/t.as_tensor(stats['std'],device=x.device,dtype=x.dtype)
    z=t.cat([z[:,:1],z],1).transpose(1,2)
    return t.cat([m.encode_drives(z[:,:,i*20:(min(steps,i+512)-1)*20+1792])
                  for i in range(0,steps,512)],1)

def predict(m,stats,x,q):
    if stats is None:
        return m._predict_pose(x.transpose(1,2),q).transpose(1,2)
    n=(x.shape[1]-1790)//20
    u=drives(m,x,stats,n)
    y=m.decoder(t.cat([u,q[:,None].expand(-1,n,-1)],2))
    return t.cat([q[:,None],y],1)

@t.inference_mode()
def tracking(m,stats,records,path):
    tr.LEFT,tr.STRIDE=1790,1
    batch=[]
    tables=[]
    def flush():
        info,x,y=zip(*batch)
        x,y=[t.from_numpy(np.stack(a)).cuda() for a in (x,y)]
        v=predict(m,stats,x,y[:,0])
        z=t.nn.functional.interpolate(v.transpose(1,2),10000,mode='linear',align_corners=False)
        table=pd.DataFrame(info)
        table['score']=(z.transpose(1,2)-y).abs().mean((1,2)).rad2deg().cpu().numpy()
        tables.append(table)
        batch.clear()
    for entry in tr.windows(records,dict(mean=0,std=1),4,True):
        batch.append(entry)
        if len(batch)==32:
            flush()
            if len(tables)%100==0:print('tracking',len(tables)*32)
    if batch:flush()
    df=pd.concat(tables,ignore_index=True)
    keys=['filename','user','generalization','target_start']
    base=pd.read_csv('P6/windows.csv',dtype={'user':str})
    assert len(df)==39806 and np.isfinite(df.score).all()
    assert len(base.merge(df,on=keys,validate='one_to_one'))==39806
    df.to_csv(path,index=False)

def segments(rec):
    with h5py.File(rec.path,'r') as f:
        data=validate_timeseries(f)[:]
    valid=~np.isclose(data['joint_angles'],0).all(1)
    bounds=np.flatnonzero(np.diff(np.r_[False,valid,False])).reshape(-1,2)
    for a,b in bounds:
        n=(b-a-1790)//40*40
        if n>=40:
            yield int(a),data['emg'][a:a+1790+n].astype('f'),data['joint_angles'][a+1790:a+1790+n:20].astype('f')

@t.inference_mode()
def rolling(m,stats,records,path,rank):
    path.mkdir(exist_ok=True)
    for i in range(rank,len(records),2):
        file=path/f'{i}.pt'
        if file.exists():continue
        rec,user=records[i]
        rows=[]
        for start,x,y in segments(rec):
            q=t.from_numpy(y).cuda()
            pred=predict(m,stats,t.from_numpy(x).cuda()[None],q[:1])
            pred=t.nn.functional.interpolate(pred.transpose(1,2),len(y)*20,mode='linear',align_corners=False)
            z=pred[0,:,::20].T.rad2deg().cpu().numpy()
            assert np.isfinite(z).all()
            row=dict(filename=rec.filename,user=user,generalization=rec.generalization,start=start,frames=len(y))
            def collect(key,v):
                if key.startswith(('mae_','ext_all_','flex_all_')) or key in ('hold','drift'):
                    v=np.asarray(v).reshape(-1)
                    v=v[np.isfinite(v)]
                    if len(v):
                        row[key]=float(v.mean())
                        row[key+'_count']=int(len(v))
            events(np.rad2deg(y),z[None],collect)
            rows.append(row)
        save(rows,file)
        if i%100<2:print(path.name,i)

def summarize(root):
    keys=['filename','user','generalization','target_start']
    df=pd.read_csv('P6/windows.csv',dtype={'user':str})
    for k in ('FT1','FT2'):
        x=pd.read_csv(root/f'{k}.csv',dtype={'user':str})
        df=df.merge(x.rename(columns={'score':k}),on=keys,validate='one_to_one')
    assert len(df)==39806
    bootstrap(df.groupby(['generalization','user'])[['official','B1','GLMD','FT1','FT2']].mean(),root,'tracking')
    tables=[]
    keys=['filename','user','generalization','start','frames']
    for name in ('official','B1','GLMD','FT1','FT2'):
        df=pd.DataFrame(r for i in range(6167) for r in load(root/name/f'{i}.pt'))
        if not tables:ref=df[keys]
        else:pd.testing.assert_frame_equal(ref,df[keys])
        df.to_csv(root/f'{name}_segments.csv',index=False)
        for col in df.filter(regex='_count$'):
            key=col[:-6]
            by=[df.generalization,df.user]
            val=(df[key]*df[col]).groupby(by).sum()/df[col].groupby(by).sum()
            tables.append(val.rename((key,name)))
    data=pd.concat(tables,axis=1)
    data.to_csv(root/'rolling_users.csv')
    for key in data.columns.levels[0]:
        x=data[key].dropna()
        if len(x):bootstrap(x,root,key)

def bootstrap(x,root,key):
    rng=np.random.default_rng(42)
    indices={}
    draws={}
    for group,u in x.groupby(level=0):
        ids=tuple(u.index.get_level_values(1))
        if ids not in indices:
            indices[ids]=rng.integers(len(ids),size=(5000,len(ids)))
        draws[group]=u.values[indices[ids]].mean(1)
    draws['mean']=np.mean(list(draws.values()),0)
    result=x.groupby(level=0).mean()
    result.loc['mean']=result.mean()
    result.to_csv(root/f'{key}.csv')
    rows=[]
    for group,d in draws.items():
        for a,b in [('FT1','GLMD'),('FT2','GLMD'),('FT2','FT1'),('FT1','official'),('FT2','official'),('FT1','B1'),('FT2','B1')]:
            delta=d[:,x.columns.get_loc(a)]-d[:,x.columns.get_loc(b)]
            rows.append([group,a,b,result.loc[group,a]-result.loc[group,b],*np.percentile(delta,[2.5,97.5])])
    pd.DataFrame(rows,columns=['group','model','reference','diff','low','high']).to_csv(root/f'{key}_ci.csv',index=False)

if __name__=='__main__':
    run=Path(sys.argv[1])
    root=run/'evaluation'
    root.mkdir(exist_ok=True)
    if sys.argv[2]=='select':
        (root/'selection.json').write_text(json.dumps(select(run),indent=2))
    elif sys.argv[2]=='summary':
        summarize(root)
    else:
        rank=int(sys.argv[2])
        t.cuda.set_device(rank)
        records=items('test')
        assert len(records)==6167
        assert json.loads((root/'selection.json').read_text())==select(run)
        for name in (f'FT{rank+1}','official','B1','GLMD',f'FT{2-rank}'):
            m,stats=network(name,run)
            if name==f'FT{rank+1}':
                tracking(m,stats,records,root/f'{name}.csv')
            rolling(m,stats,records,root/name,rank)
