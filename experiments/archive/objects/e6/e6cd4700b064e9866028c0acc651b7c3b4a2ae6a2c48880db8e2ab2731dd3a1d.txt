from pathlib import Path
import csv,json,hashlib
import numpy as np
import h5py
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from emg2pose_hand.training import HandModule

out=Path(__file__).resolve().parent
base=out.parent
def read(name):
    with (base/name).open(encoding='utf-8-sig') as stream:
        return list(csv.DictReader(stream))
def write(name, rows):
    with (out/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)

events=[e for e in read('events.csv') if e['selection']=='selected']
assert len(events)==12
traces=read('traces.csv')
labels=['Measured','CNN100','B48','B97']
colors=['#252525','#dc850c','#7987ba','#007a73']
starts=[]
with PdfPages(out/'relative_12.pdf') as pdf:
    for group in range(3):
        fig,axes=plt.subplots(2,2,figsize=(13,8),sharex=True,layout='constrained')
        fig.suptitle('Motion from each curve’s own start   |   negative = extension',fontsize=17)
        for e,ax in zip(events[group*4:group*4+4],axes.flat):
            rows=[r for r in traces if r['event']==e['event']]
            t=np.array([float(r['relative_s'])*1000 for r in rows])
            hold=int(e['end'])-int(e['start'])
            ax.axvspan(t[hold],t[-1],color='.93')
            ax.axhline(0,color='.7',lw=.7)
            notes=['Start error','pred − true']
            for label,color in zip(labels,colors):
                angle=np.array([float(r[label]) for r in rows])
                ax.plot(t,angle-angle[0],label=label,color=color,lw=2)
                error=angle[0]-float(rows[0]['Measured'])
                starts.append(dict(event=e['event'],joint=e['joint'],curve=label,start_deg=angle[0],start_error_deg=error))
                if label!='Measured': notes.append(f'{label}  {error:+.1f}°')
            ax.text(1.02,.68,'\n'.join(notes),transform=ax.transAxes,va='top',fontsize=9,linespacing=1.6)
            ax.set(title=f"{e['event']}   {e['joint']}",xlabel='From onset (ms)   |   shaded = hold',ylabel='Angle change (deg)')
            ax.legend(loc='lower left',ncol=2,fontsize=8)
        pdf.savefig(fig)
        plt.close(fig)
write('start_errors.csv',starts)
ck=base.parent/'round1/b_gru1/checkpoints/best.ckpt'
assert hashlib.sha256(ck.read_bytes()).hexdigest()==json.loads((base/'checkpoints.json').read_text())['final_B']['sha256']
torch.set_num_threads(1)
stats=torch.load(ck,map_location='cpu',weights_only=False)['normalization']
model=HandModule.load_from_checkpoint(str(ck),map_location='cpu').model.eval()
assert model.decoder_type=='gru'
pose_rows=[]
drive_rows=[]
details={}
for e in (x for x in events if x['event'] in ('E08','E10')):
    key=e['event']
    with np.load(base.parent/'interim_compare/predictions'/f"{e['session']}.npz") as z:
        first=np.flatnonzero(z['run_id']==int(e['run']))[0]
        a,b,end=(int(e[k]) for k in ('start','end','hold_end'))
        ts=z['timestamps'][first:end+1]
        target=z['target'][first:end+1]
        names=z['joint_names']
        assert z['initialized'][first] and not z['initialized'][first+1:end+1].any()
    with h5py.File(Path('/root/host-share/mzy/emg2pose_data')/(e['recording']+'.hdf5')) as h:
        ds=h['emg2pose/timeseries']
        anchor,=np.flatnonzero(ds['time'][:]==ts[0])
        raw=ds[anchor-399:anchor+20*(len(ts)-1)+1]
    np.testing.assert_array_equal(raw['time'][399::20],ts)
    np.testing.assert_array_equal(raw['joint_angles'][399::20].astype(np.float32),target)
    norm=(raw['emg'].astype(np.float32)-np.array(stats['mean'],np.float32))/np.array(stats['std'],np.float32)
    q=torch.from_numpy(target[:1]); hidden=None; poses=[]; drives=[]
    with torch.inference_mode():
        for off in range(0,len(ts)-1,255):
            stop=min(len(ts),off+256)
            x=torch.from_numpy(np.ascontiguousarray(norm[20*off:20*(stop-1)+400].T))[None]
            result=model(x,q,hidden=hidden)
            q=result['angles'][:,-1]
            hidden=result['final_hidden']
            poses.extend(result['angles'][0,int(off>0):].numpy())
            drives.extend(result['activations'][0,int(off>0):].numpy())
    i=a-first
    p=np.rad2deg(np.array(poses)[i:].astype(float)); g=np.rad2deg(target[i:].astype(float))
    u=np.array(drives)[i:]
    t=(ts[i:]-ts[i])*1000
    n=b-a
    joint=int(e['joint_index'])
    expected=[float(r['B97']) for r in traces if r['event']==key]
    np.testing.assert_allclose(p[:,joint],expected,atol=.0001,rtol=0)
    for j,name in enumerate(names):
        pose_rows.append(dict(event=key,joint=name,measured_start_deg=g[0,j],B97_start_deg=p[0,j],start_error_deg=p[0,j]-g[0,j]))
    for k,time in enumerate(t):
        drive_rows.append(dict(event=key,time_ms=time,**{f'u{j+1:02d}':v for j,v in enumerate(u[k])}))
    # The drive sampled at the end advances the next pose, outside the movement.
    ranges=np.ptp(u[:n],axis=0)
    idx=np.argsort(-ranges)[:3]
    print(key,'start ring measured, predicted',g[0,13:16],p[0,13:16],'onset MAE',abs(p[0]-g[0]).mean(),'end change',g[n,joint]-g[0,joint],p[n,joint]-p[0,joint],'hold',p[-1,joint]-p[n,joint],'drive median',np.median(ranges),'top',list(zip(idx+1,ranges[idx])))
    details[key]=(t,n,g,p,u,joint)
write('focus_pose.csv',pose_rows)
write('focus_drives.csv',drive_rows)
fig,axs=plt.subplots(4,2,figsize=(13,14),layout='constrained',sharey='row',height_ratios=[1,1.5,1.5,1.25])
limit=max(abs(u-u[0]).max() for _,_,_,_,u,_ in details.values())
for col,(key,(t,n,g,p,u,j)) in enumerate(details.items()):
    ax=axs[0,col]
    joints=np.arange(12,16)
    ax.plot(joints,g[0,joints],'o-',label='Measured',color=colors[0])
    ax.plot(joints,p[0,joints],'o-',label='B97',color=colors[-1])
    ax.set_xticks(joints,['MCP AA','MCP FE','PIP FE','DIP FE'])
    ax.set(title=f'{key}   |   ring-finger starting pose',ylabel='Angle (deg)')
    ax.legend()
    for r,data,cmap,vmin,vmax in [(1,u,'viridis',0,1),(2,u-u[0],'RdBu_r',-limit,limit)]:
        ax=axs[r,col]
        m=ax.pcolormesh(np.r_[t,t[-1]+10],np.arange(41)+.5,data.T,cmap=cmap,vmin=vmin,vmax=vmax)
        fig.colorbar(m,ax=ax,shrink=.8)
        ax.axvline(t[n],color='white',ls='--')
        ax.set(ylabel='Drive channel (1–40)',title='Absolute drive' if r==1 else 'Drive change from onset')
    ax=axs[3,col]
    ax.axvspan(t[n],t[-1],color='.92')
    ax.plot(t,g[:,j]-g[0,j],color=colors[0],label='Measured')
    ax.plot(t,p[:,j]-p[0,j],color=colors[-1],label='B97')
    ax.set(xlabel='Time from onset (ms)',ylabel='PIP angle change (deg)');ax.legend()
fig.suptitle('Ring PIP extension   |   final Transformer B + GRU',fontsize=17)
fig.savefig(out/'E08_E10.png',dpi=160)
plt.close(fig)
