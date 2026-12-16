"""One observation of 20 true angles at onset; use identical drives and pre-onset hidden state."""
import csv
import hashlib
import json
from pathlib import Path
import h5py
import numpy as np
import torch
from emg2pose_hand.training import HandModule

out=Path(__file__).resolve().parent
paired=out.parent
outputs=paired.parent
checkpoint=outputs/'round1/b_gru1/checkpoints/best.ckpt'
def read(path):
    with path.open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))
def write(name,rows):
    tmp=out/(name+'.tmp')
    with tmp.open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader(); w.writerows(rows)
    tmp.replace(out/name)

def duration(t,gain):
    # Exclude the trivially corrected onset. Mark loss when 5 consecutive output
    # frames have <1 degree improvement; return the start of this interval.
    weak=(gain[1:]<1.)
    for start in range(len(weak)-4):
        if weak[start:start+5].all():
            return float(t[1+start]),'below_1deg_for_5_frames'
    return float(t[-1]),'right_censored_no_confirmed_loss'

@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    ckid=hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    assert ckid==json.loads((paired/'checkpoints.json').read_text())['final_B']['sha256']
    module=HandModule.load_from_checkpoint(str(checkpoint),map_location='cpu')
    model=module.model.eval()
    assert model.encoder_type=='transformer_b' and model.decoder_type=='gru' and model.gru_groups==1
    mean=np.asarray(module.stats['mean'],np.float32)
    std=np.asarray(module.stats['std'],np.float32)
    events=read(paired/'events.csv')
    saved=read(paired/'traces.csv')
    assert len(events)==13 and sum(e['selection']=='selected' for e in events)==12
    metrics=[]; traces=[]
    for e in events:
        a,b,h,j,rid=map(int,(e['start'],e['end'],e['hold_end'],e['joint_index'],e['run']))
        with np.load(outputs/'interim_compare/predictions'/f"{e['session']}.npz") as z:
            idx=np.flatnonzero(z['run_id']==rid)
            first=int(idx[0])
            end=min(a+500,int(idx[-1]))
            assert np.all(np.diff(idx)==1) and first<a<b<=h<=end
            assert z['initialized'][first] and not z['initialized'][first+1:end+1].any()
            ts=z['timestamps'][first:end+1]
            target=z['target'][first:end+1]
        with h5py.File(Path('/root/host-share/mzy/emg2pose_data')/(e['recording']+'.hdf5')) as f:
            ds=f['emg2pose/timeseries']
            anchor,=np.flatnonzero(ds['time'][:]==ts[0])
            raw=ds[anchor-399:anchor+20*(end-first)+1]
        np.testing.assert_array_equal(raw['time'][399::20],ts)
        np.testing.assert_array_equal(raw['joint_angles'][399::20].astype(np.float32),target)
        x=torch.from_numpy(np.ascontiguousarray(((raw['emg'].astype(np.float32)-mean)/std).T))
        windows=x.unfold(1,400,20).permute(1,0,2)
        drives=torch.cat([model.encoder(chunk.contiguous()) for chunk in windows.split(256)],dim=0)[None]
        assert drives.shape==(1,len(ts),40)
        decoder=model.decoder
        i=a-first
        prefix=decoder(drives[:,:i+1],torch.from_numpy(target[:1]),dt=model.dt)
        hidden=prefix['final_hidden']
        q_pred=prefix['angles'][:,-1]
        suffix=drives[:,i:]
        baseline=decoder(suffix,q_pred.clone(),hidden=hidden.clone(),dt=model.dt)['angles'][0]
        corrected=decoder(suffix,torch.from_numpy(target[i:i+1].copy()),hidden=hidden.clone(),dt=model.dt)['angles'][0]
        # A split with unchanged state must reproduce an uninterrupted rollout.
        direct=decoder(drives,torch.from_numpy(target[:1]),dt=model.dt)['angles'][0,i:]
        torch.testing.assert_close(direct,baseline,atol=1e-6,rtol=1e-6)
        base=np.rad2deg(baseline.numpy().astype(float))
        reset=np.rad2deg(corrected.numpy().astype(float))
        truth=np.rad2deg(target[i:].astype(float))
        prior=[float(x['B97']) for x in saved if x['event']==e['event']]
        np.testing.assert_allclose(base[:len(prior),j],prior,atol=.002,rtol=0)
        np.testing.assert_allclose(reset[0],truth[0],atol=1e-6)
        t=(ts[i:]-ts[i])*1000
        assert np.all(np.diff(t)>0)
        ab=np.abs(base-truth); ar=np.abs(reset-truth)
        gain=ab[:,j]-ar[:,j]
        global_gain=(ab-ar).mean(axis=1)
        last=b-a
        refamp=truth[0,j]-truth[last,j]
        amps=[q[0,j]-q[last,j] for q in (base,reset)]
        loss_ms,flag=duration(t,gain)
        hand_ms,handflag=duration(t,global_gain)
        row=dict(event=e['event'],selection=e['selection'],joint=e['joint'],movement_end_ms=t[last],
            horizon_ms=t[-1],truth_extension_deg=refamp,baseline_extension_deg=amps[0],reset_extension_deg=amps[1],
            baseline_amplitude_ratio=amps[0]/refamp,reset_amplitude_ratio=amps[1]/refamp,
            baseline_endpoint_abs_error_deg=ab[last,j],reset_endpoint_abs_error_deg=ar[last,j],
            endpoint_gain_deg=gain[last],whole_hand_endpoint_gain_deg=global_gain[last],hold_end_gain_deg=gain[h-a],
            first_sustained_loss_ms=loss_ms,duration_status=flag,hand_first_sustained_loss_ms=hand_ms,hand_duration_status=handflag)
        metrics.append(row)
        for k,ms in enumerate(t):
            traces.append(dict(event=e['event'],ms=ms,measured_deg=truth[k,j],baseline_deg=base[k,j],reset_deg=reset[k,j],
                               joint_abs_error_gain_deg=gain[k],whole_hand_mae_gain_deg=global_gain[k]))
        print(e['event'],row['endpoint_gain_deg'],flush=True)
    write('events_metrics.csv',metrics)
    write('paired_trajectories.csv',traces)
    select=[r for r in metrics if r['selection']=='selected']
    result=dict(checkpoint_sha256=ckid,events=13,selected_events=len(select),anchor='E01',
        median_endpoint_gain_deg=float(np.median([r['endpoint_gain_deg'] for r in select])),
        positive_endpoint_gain_count=sum(float(r['endpoint_gain_deg'])>0 for r in select),
        median_baseline_ratio=float(np.median([r['baseline_amplitude_ratio'] for r in select])),
        median_reset_ratio=float(np.median([r['reset_amplitude_ratio'] for r in select])),
        duration_definition='From first free frame, first interval of 5 consecutive frames with <1 degree improvement. Time is measured from onset. Otherwise right-censored at 5 s or valid segment end.')
    tmp=out/'done.tmp'; tmp.write_text(json.dumps(result,indent=2,allow_nan=False)); tmp.replace(out/'done.json')
if __name__=='__main__':
    main()
