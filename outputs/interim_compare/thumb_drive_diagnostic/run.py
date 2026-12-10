import csv, hashlib, io, json
from pathlib import Path
import h5py
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from emg2pose_hand.training import HandModule
from emg2pose_hand.constants import JOINT_NAMES
from inspect_activation import compare_activation

torch.set_num_threads(2)
out=Path(__file__).resolve().parent
base=out.parent
z=np.load(base/'thumb_event_data.npz')
old=np.load(base/'predictions/session01.npz')
t=z['t']
ref=old['target'][old['run_id']==3][:len(t)]
i,j=[int(np.argmin(abs(t-x))) for x in (.38,.59)]
k=int(np.argmin(abs(t-.44)))
target=np.rad2deg(ref[:,3])
amp=float(target[i]-target[j])
focus=(t>=.30)&(t<=.75)
sources={'snapshot':base/'snapshots/b.ckpt','latest_best':base.parent/'round1/b_gru1/checkpoints/best.ckpt'}
summary={}
with h5py.File(Path('/root/host-share/mzy/emg2pose_data')/(str(z['session'])+'.hdf5'),'r') as h:
    ds=h['emg2pose/timeseries']
    anchor,=np.flatnonzero(ds['time'][:]==z['timestamp_origin'])
    end=anchor+20*(len(t)-1)
    raw=ds[anchor-399:end+1]
    np.testing.assert_array_equal(raw['time'][399::20],z['frame_timestamp'])
    emg=raw['emg'].astype(np.float32)
for label,path in sources.items():
    blob=path.read_bytes()
    ck=torch.load(io.BytesIO(blob),map_location='cpu',weights_only=False)
    model=HandModule.load_from_checkpoint(io.BytesIO(blob),map_location='cpu').model.eval()
    assert model.history_samples==400 and model.output_stride==20 and model.decoder_type=='gru' and model.encoder_type=='transformer_b'
    stats=ck['normalization']
    x=(emg-np.asarray(stats['mean'],np.float32))/np.asarray(stats['std'],np.float32)
    with torch.inference_mode():
        y=model(torch.from_numpy(np.ascontiguousarray(x.T))[None],torch.from_numpy(ref[:1]))
    q=y['angles'][0].numpy()
    u=y['activations'][0].numpy()
    if label=='snapshot':
        np.testing.assert_allclose(q,old['b'][old['run_id']==3][:len(t)],atol=1e-4)
        np.testing.assert_allclose(u,z['b_drives'],atol=1e-4)
    pred=np.rad2deg(q[:,3])
    event_drop=float(pred[i]-pred[j])
    peak_drop=float(pred[i]-pred[i:j+1].min())
    def hit(a):
        d=a[i:j+1]
        threshold=d[0]-amp/2
        ids=np.flatnonzero(d<=threshold)
        if not len(ids): return None
        n=i+ids[0]
        return float(t[n-1]+(t[n]-t[n-1])*(a[n-1]-threshold)/(a[n-1]-a[n]))
    hit_extended=np.flatnonzero(pred[i:]-pred[i]<=-amp/2)
    peak=np.ptp(u[i:j+1],axis=0)
    top=np.argsort(peak)[-5:][::-1]
    strongest=int(top[0])
    payload=dict(run_id=np.full(len(t),3), initialized=np.arange(len(t))==0, activations=u, angles=q,target=ref,timestamps=z['frame_timestamp'])
    results={}
    joint_rows=[]
    for c in dict.fromkeys([strongest,2,3]):
        args=dict(run_id=3,channel=int(c),start=k,duration=5)
        identity=compare_activation(model,payload,factor=1,**args)
        np.testing.assert_allclose(identity['modified'],q,atol=1e-5)
        intervention=compare_activation(model,payload,factor=.5,**args)
        delta=np.rad2deg(intervention['modified']-q)
        np.testing.assert_allclose(delta[:k+1],0,atol=1e-4)
        span=np.arange(k+1,min(k+21,len(t)))
        maxima=np.max(np.abs(delta[span]),axis=0)
        for a,n in enumerate(JOINT_NAMES):
            m=span[np.argmax(np.abs(delta[span,a]))]
            joint_rows.append([c+1,c,n,float(t[m]),float(delta[m,a])])
        g=int(maxima.argmax())
        results[str(c+1)]=dict(zero_based=c,thumb_peak_deg=float(maxima[3]),largest_joint=JOINT_NAMES[g],largest_deg=float(maxima[g]),range_event=float(peak[c]))
        fig,axes=plt.subplots(2,1,sharex=True,figsize=(8.6,5.4),layout='constrained')
        axes[0].plot(t,u[:,c],label='Original')
        axes[0].plot(t,intervention['modified_control'],'--',label='Attenuated')
        axes[0].set_ylabel('Drive'); axes[0].legend()
        for a in dict.fromkeys([3,*np.argsort(maxima)[-3:][::-1]]):
            axes[1].plot(t,delta[:,a],label=JOINT_NAMES[a])
        axes[1].legend();axes[1].set_ylabel('Angle change (deg)');axes[1].set_xlabel('Time (s)')
        for ax in axes: ax.axvspan(t[k],t[k+5],alpha=.15,color='orange')
        axes[1].set_xlim(.36,.75)
        fig.suptitle(f'{label}, epoch {ck["epoch"]+1} | drive {c+1} (index {c})')
        fig.savefig(out/f'{label}_drive_{c+1}.png',dpi=150);plt.close(fig)
    with (out/f'{label}_all_joints.csv').open('w') as f:
        w=csv.writer(f);w.writerow(['channel_1_based','index_0_based','joint','time_s','signed_peak_deg_first_200ms']);w.writerows(joint_rows)
    fig,axes=plt.subplots(2,1,sharex=True,figsize=(9,6),layout='constrained')
    ft=t[focus]; mesh=axes[0].pcolormesh(np.r_[ft-.005,ft[-1]+.005],np.arange(41)+.5,u[focus].T,cmap='viridis',vmin=0,vmax=1)
    fig.colorbar(mesh,ax=axes[0],label='Drive magnitude')
    axes[0].set_ylabel('Drive (1-based)')
    axes[1].plot(t,target,label='Measured');axes[1].plot(t,pred,label='Predicted')
    axes[1].hlines(target[i]-amp/2,t[i],t[j],linestyles=':',color='C0')
    axes[1].hlines(pred[i]-amp/2,t[i],t[j],linestyles=':',color='C1')
    axes[1].set_ylabel('Thumb IP flexion (deg)');axes[1].set_xlabel('Time since segment start (s)');axes[1].legend()
    axes[1].set_xlim(ft[0],ft[-1])
    for ax in axes:
        for b in (i,j): ax.axvline(t[b],color='0.5',linestyle='--')
    fig.suptitle(f'{label}, epoch {ck["epoch"]+1} | measured event and 40 drives')
    fig.savefig(out/f'{label}_aligned.png',dpi=175);plt.close(fig)
    def top_changes():
        result=[]
        for c in top:
            v=u[i:j+1,c]; m=i+int(np.argmax(abs(np.diff(v))))+1
            result.append(dict(channel=int(c)+1,range=float(peak[c]),steepest_change_s=float(t[m])))
        return result
    summary[label]=dict(epoch=int(ck['epoch'])+1,sha256=hashlib.sha256(blob).hexdigest(),true_deg=amp,pred_end_drop_deg=event_drop,pred_max_drop_event_deg=peak_drop,true_half_s=hit(target),pred_half_s=hit(pred),pred_half_through_1_2_s=float(t[i+hit_extended[0]]) if len(hit_extended) else None,top_changes=top_changes(),interventions=results)
report=dict(recording=str(z['session']),segment=3,joint='THUMB_IP_FE',event_s=[float(t[i]),float(t[j])],attenuation_s=[float(t[k]),float(t[k+5])],models=summary)
(out/'results.json').write_text(json.dumps(report,indent=2))
print(json.dumps(report,indent=2))
