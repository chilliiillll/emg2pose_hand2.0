from pathlib import Path
import csv
import json
import hashlib
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import h5py
import torch
from emg2pose_hand.training import HandModule

out=Path(__file__).resolve().parent
base=out.parent/'interim_compare'
def save_csv(name,rows):
    with (out/name).open('w',newline='',encoding='utf-8-sig') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
events=[]
sessions={}
for path in sorted((base/'predictions').glob('session*.npz')):
    with np.load(path) as z:
        q=np.rad2deg(z['target'].astype(float))
        runs=z['run_id']
        times=z['timestamps']
        names=z['joint_names']
        sessions[path.stem]=str(z['filename'])
    picks=[]
    if path.stem=='session01':
        start=np.flatnonzero(runs==3)[0]
        picks.append((start+38,start+59,3,'anchor'))
    candidates=[]
    for rid in np.unique(runs):
        idx=np.flatnonzero(runs==rid)
        if len(idx)<40: continue
        for joint,name in enumerate(names):
            if not name.endswith('_FE'): continue
            angle=q[idx,joint]
            hold_range=np.ptp(sliding_window_view(angle,16),axis=1)
            n=len(angle)-35
            amp=angle[:n]-angle[20:20+n]
            peak_speed=np.max(sliding_window_view(angle[:-1]-angle[1:],20)[:n],axis=1)*100
            for a in np.flatnonzero((amp>=20)&(peak_speed>=150)&(hold_range[20:20+n]<=3)):
                if a<5: continue
                b=idx[a]+20
                if np.any(abs(np.diff(times[idx[a]:b+16])-.01)>.001): continue
                candidates.append((float(amp[a]),idx[a],b,joint))
    for amp,a,b,joint in sorted(candidates,reverse=True):
        if any(runs[a]==runs[x] and a<=y+15 and x<=b+15 for x,y,_,_ in picks): continue
        picks.append((a,b,joint,'selected'))
        if sum(v[3]=='selected' for v in picks)==2: break
    for a,b,c,kind in picks:
        events.append(dict(event=f'E{len(events)+1:02d}',session=path.stem,recording=sessions[path.stem],run=int(runs[a]),joint=str(names[c]),joint_index=c,start=int(a),end=int(b),hold_end=int(b+15),selection=kind))
save_csv('events.csv',events)
print('Fixed',len(events),'events',flush=True)

torch.set_num_threads(1)
torch.set_num_interop_threads(1)
ckpath=out.parent/'round1/b_gru1/checkpoints/best.ckpt'
ck=torch.load(ckpath,map_location='cpu',weights_only=False)
model=HandModule.load_from_checkpoint(ckpath,map_location='cpu').model.eval()
stats=ck['normalization']
assert ck['epoch']+1==97 and model.encoder_type=='transformer_b' and model.decoder_type=='gru'
with (base/'selection.json').open() as f: provenance=json.load(f)['checkpoints']
provenance['final_B']=dict(epoch_1_based=int(ck['epoch'])+1,sha256=hashlib.sha256(ckpath.read_bytes()).hexdigest())
(out/'checkpoints.json').write_text(json.dumps(provenance,indent=2))

def half_time(series,t,amplitude):
    crossing=np.flatnonzero(series[0]-series>=amplitude/2)
    if not len(crossing): return None
    k=crossing[0]
    threshold=series[0]-amplitude/2
    return float(t[k-1]+(t[k]-t[k-1])*(threshold-series[k-1])/(series[k]-series[k-1]))

rows=[]
traces=[]
with PdfPages(out/'trajectories.pdf') as pdf,torch.inference_mode():
    for session,filename in sessions.items():
        with np.load(base/'predictions'/f'{session}.npz') as z:
            data={key:z[key] for key in ('run_id','timestamps','initialized','target','cnn','b')}
        events_here=[v for v in events if v['session']==session]
        with h5py.File(Path('/root/host-share/mzy/emg2pose_data')/(filename+'.hdf5'),'r') as h:
            ds=h['emg2pose/timeseries']
            raw_t=ds['time'][:]
            for event in events_here:
                a,b,end,c=[event[k] for k in ('start','end','hold_end','joint_index')]
                first=np.flatnonzero(data['run_id']==event['run'])[0]
                assert data['initialized'][first] and np.all(data['run_id'][first:end+1]==event['run'])
                anchor,=np.flatnonzero(raw_t==data['timestamps'][first])
                raw=ds[anchor-399:anchor+20*(end-first)+1]
                np.testing.assert_array_equal(raw['time'][399::20],data['timestamps'][first:end+1])
                np.testing.assert_array_equal(raw['joint_angles'][399::20].astype(np.float32),data['target'][first:end+1])
                norm=(raw['emg'].astype(np.float32)-np.array(stats['mean'],np.float32))/np.array(stats['std'],np.float32)
                pose=torch.from_numpy(data['target'][first:first+1])
                hidden=None
                angles=[]
                for offset in range(0,end-first,255):
                    stop=min(offset+256,end-first+1)
                    inp=torch.from_numpy(np.ascontiguousarray(norm[offset*20:(stop-1)*20+400].T))[None]
                    pred=model(inp,pose,hidden=hidden)
                    pose=pred['angles'][:,-1]
                    hidden=pred['final_hidden']
                    angles.extend(pred['angles'][0,int(offset>0):,c].tolist())
                assert len(angles)==end-first+1
                t=data['timestamps'][a:end+1]-data['timestamps'][a]
                series={label:np.rad2deg(data[key][a:end+1,c].astype(float)) for label,key in [('Measured','target'),('CNN100','cnn'),('B48','b')]}
                series['B97']=np.rad2deg(np.array(angles[a-first:]))
                true_amp=series['Measured'][0]-series['Measured'][b-a]
                ref_hit=half_time(series['Measured'],t,true_amp)
                fig,ax=plt.subplots(figsize=(8,4.3),layout='constrained')
                for label,y in series.items():
                    amp=y[0]-y[b-a]
                    hit=half_time(y,t,true_amp)
                    rows.append(dict(event=event['event'],model=label,true_deg=true_amp,extension_deg=amp,ratio=amp/true_amp,half_delay_ms='未达到' if hit is None else round((hit-ref_hit)*1000,2),hold_drift_deg=y[-1]-y[b-a],hold_range_deg=np.ptp(y[b-a:]),true_hold_drift_deg=series['Measured'][-1]-series['Measured'][b-a]))
                    ax.plot(t,y,label=label)
                for k,tt in enumerate(t):
                    traces.append(dict(event=event['event'],relative_s=tt,**{label:y[k] for label,y in series.items()}))
                ax.axvspan(t[b-a],t[-1],color='gray',alpha=.15,label='Hold')
                ax.legend(ncol=3);ax.set(xlabel='Time from movement start (s)',ylabel='Flexion angle (deg)',title=f"{event['event']} | {event['joint']} | {session}, run {event['run']}")
                pdf.savefig(fig)
                if event['selection']=='anchor': fig.savefig(out/'thumb.png',dpi=180)
                plt.close(fig)
        print(session,'done',flush=True)
save_csv('metrics.csv',rows)
save_csv('traces.csv',traces)
for row in rows[:4]: print(row)
for m in ('CNN100','B48','B97'):
    subset=[r for r in rows if r['model']==m and r['event']!='E01']
    print(m,len(subset),np.median([r['ratio'] for r in subset]),sum(r['half_delay_ms']!='未达到' for r in subset),np.median([abs(r['hold_drift_deg']) for r in subset]))
