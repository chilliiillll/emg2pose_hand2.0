"""Paired frozen-drive and raw-EMG validation interventions on the native 100 Hz grid."""
import csv
import json
import os
from pathlib import Path
from collections import defaultdict
import numpy as np
import torch
import h5py
from intervention_baseline import MODELS, load, decode
from intervention_data import OUT, digest, save_json
from emg2pose_hand.constants import JOINT_NAMES

FLEX=np.array([i for i,j in enumerate(JOINT_NAMES) if j.endswith("_FE")])
MODES=("normal","zero_drive","segment_mean","adjacent_hold")
HOLD_MODES=(*MODES,"hold_predicted_block_start","hold_true_window_start")
EMG_MODES=("normal","permuted","zero_emg","reverse_emg")
METRICS=("target_mae_deg","target_net_drift_deg_s","target_drift_error_deg_s",
         "non_target_mae_deg","non_target_shift_from_normal_deg","whole_hand_mae_deg","true_net_drift_deg_s")
EMG_METRICS=("whole_hand_mae_deg","hold_mae_deg","slow_extension_mae_deg","fast_extension_mae_deg",
             "flexion_mae_deg","fast_endpoint_error_deg","fast_non_target_mae_deg")

def classify(y):
    truth=y.reshape(25,20,20)
    span=np.ptp(truth,axis=1)
    ext=truth[:,0]-truth[:,-1]
    return [mask[:,FLEX] for mask in (span<=3, (ext>3)&(ext<20), ext>=20, ext < -3)]

def pack(values):
    return [float(np.sum(values,dtype=np.float64)), int(np.size(values))]

def emg_metrics(pred,y,masks):
    # Leave out supplied q0. Restrict movement strata to intervals whose 20 samples include only free poses.
    error=np.abs(pred-y)
    blocks=error.reshape(25,20,20)
    cells=[pack(error[1:])]
    for m in masks:
        cells.append(pack(blocks[1:].mean(1)[:,FLEX][m[1:]]))
    bi,j=np.where(masks[2][1:])
    bi=bi+1
    j=FLEX[j]
    cells.append(pack(blocks[bi,-1,j]))
    end_errors=blocks[bi,-1]
    cells.append(pack(end_errors[np.arange(20)[None,:]!=j[:,None]]))
    return cells

def hold_branches(dec,z,y,masks):
    # Events are joint-block pairs: the nearest earlier holding block for this very joint supplies the donor.
    holds=masks[0]
    loc=[]
    for ij,j in enumerate(FLEX):
        indices=np.flatnonzero(holds[:,ij])
        for src,dst in zip(indices[:-1],indices[1:]):
            loc.append((dst,j,src))
    if not loc:
        return {mode:[[0.,0] for _ in METRICS] for mode in HOLD_MODES},len(loc)
    b,j,don=np.array(loc).T
    ix=b[:,None]*20+np.arange(20)
    norm=z["q"][ix]
    ref=y[ix]  # degrees; other arrays stored in radians
    def tensor(a):
        return torch.as_tensor(a,device="cuda")
    u=z["u"][ix[:,:-1]]
    src=z["u"][don[:,None]*20+np.arange(19)]
    inputs=[u,np.zeros_like(u),np.broadcast_to(u.mean(axis=1,keepdims=True),u.shape),src]
    qt=tensor(np.tile(norm[:,0],(4,1)))
    ht=tensor(np.tile(z["h"][ix[:,0]],(4,1)))
    pred=np.rad2deg(decode(dec,tensor(np.concatenate(inputs)),qt,ht)[0].cpu().numpy()).reshape(4,len(j),20,20)
    np.testing.assert_allclose(pred[0],np.rad2deg(norm),atol=.0002,rtol=1e-5)
    vals={}
    select=np.arange(20)[None,:]!=j[:,None]
    t=np.arange(len(j))
    block_static=np.broadcast_to(pred[0,:,:1],ref.shape)
    window_static=np.broadcast_to(y[0],ref.shape)
    for label,q in zip(HOLD_MODES,[*pred,block_static,window_static]):
        err=np.abs(q[:,1:]-ref[:,1:])
        shift=np.abs(q[:,1:]-pred[0,:,1:]).mean(1)
        dq=q[t,-1,j]-q[t,0,j]
        dy=ref[t,-1,j]-ref[t,0,j]
        vals[label]=[pack(v) for v in (err[t,:,j],np.abs(dq)/.19,np.abs(dq-dy)/.19,
                     err.mean(1)[select],shift[select],err,np.abs(dy)/.19)]
    return vals,len(loc)

def bootstrap(rows,key,metrics):
    modes=HOLD_MODES if key=="hold" else EMG_MODES
    users=sorted({r["user"] for r in rows})
    res={}
    for mode in modes:
        for k,metric in enumerate(metrics):
            sample=[]
            for user in users:
                vals=[r[key] for r in rows if r["user"]==user and r.get(key)]
                pairs=np.array([[v[mode][k],v["normal"][k]] for v in vals],dtype=float)
                if len(pairs):
                    sums=pairs.sum(0)
                    if min(sums[:,1])>0:
                        sample.append(sums[:,0]/sums[:,1])
            if not sample:
                continue
            paired=np.array(sample)
            delta=paired[:,0]-paired[:,1]
            indices=np.random.default_rng(20261209).integers(0,len(delta),(4000,len(delta)))
            low,high=np.quantile(delta[indices].mean(1),[.025,.975])
            res.setdefault(mode,{})[metric]=dict(mean=float(paired[:,0].mean()),delta_vs_normal=float(delta.mean()),
                ci95=[float(low),float(high)],users=len(paired))
    return res

def drive_stats(u,masks):
    x=u.reshape(25,20,40)[:,:19]
    stats=[]
    for m in masks[:2]:
        # Weight once for each qualifying flexion/extension joint per block.
        weights=m.sum(axis=1)
        per_t=np.broadcast_to(weights[:,None],x.shape[:2]).ravel()
        xx=x.reshape(-1,40)
        hist=np.stack([np.histogram(xx[:,c],bins=50,range=(0,1),weights=per_t)[0] for c in range(40)])
        stats.append(dict(n=int(per_t.sum()),n_events=int(weights.sum()),s=weights@x.sum(1),
                     ss=weights@(x*x).sum(1),within=weights@x.std(1),hist=hist))
    return stats

def pool_stats(acc):
    vals=[]
    for a in acc:
        mean=a["s"]/a["n"]
        var=np.maximum(0.,a["ss"]/a["n"]-mean**2)
        vals.append((mean,np.sqrt(var),a["within"]/a["n_events"],a["hist"]/a["n"]))
    data=[]
    for c in range(40):
        data.append(dict(channel=c,hold_mean=float(vals[0][0][c]),slow_mean=float(vals[1][0][c]),
           hold_std=float(vals[0][1][c]),slow_std=float(vals[1][1][c]),
           hold_mean_within_block_std=float(vals[0][2][c]),slow_mean_within_block_std=float(vals[1][2][c]),
           histogram_overlap=float(np.minimum(vals[0][3][c],vals[1][3][c]).sum())))
    return data

def donor(row,infos):
    valid=[r["index"] for r in infos if r["user"]==row["user"] and r["side"]==row["side"] and
           r["generalization"]==row["generalization"] and r["session"]!=row["session"]]
    if not valid:
        return None
    return row["donor"] if row["donor"] in valid else valid[row["index"]%len(valid)]

@torch.inference_mode()
def main():
    infos=json.loads((OUT/"windows.json").read_text())["windows"]
    report={"protocol":{
       "sample":"One selected 5s validation window per recording, stratified by user, side and generalization. Native 100Hz grids; first pose observed, zero initial GRU state.",
       "hold":"25 nonoverlapping blocks of 20 native angle samples. Flexion/extension joint range <=3 deg. All conditions use the same target joint-blocks with an earlier hold of that joint in that window; other joints may be moving. Reset to original predicted pre-block q and hidden state. Use 19 transitions; initial pose excluded. Whole-hand error is conditional on these target events. The same window may contribute multiple target joints.",
       "mean_and_donor":"Mean of the same 19 original drive vectors (offline); adjacent donor is the nearest preceding same-joint hold block, true encoder drive, including contiguous holds.",
       "drift":"Absolute final-minus-initial angle / 0.19s. Drift error uses the difference of predicted and true signed movements. Matched static references hold the original predicted block-start pose or the true 5s-window-start pose constant.",
       "emg":"B97 full EMG including 399 past samples. Matched, independent session of same validation user/side/generalization/length, receiver true q0. Derive donor drives with identical frozen encoder and re-decode from receiver q0. Window reversal is offline. Native frames 1..499 for whole-hand; motion scores cover 24 complete 20-frame blocks after the first 200ms. Fast endpoint and non-target metric are absolute pose errors at block end.",
       "aggregation":"Metric elements are pooled within each user then users equally weighted. Paired percentile CI resamples users 4000 times with seed 20261209. Drive distribution moments pool qualifying joint-blocks; overlap is sum of minimum probabilities in 50 fixed bins over [0,1].",
       "interpretation":"Zero drive is outside typical encoder output, and inherited position bias contributes to hold MAE. An intervention cannot uniquely attribute the biological cause of drift."}}
    files={}
    for name in MODELS:
        model,_,sha=load(name)
        record=json.loads((OUT/(name+"_baseline.json")).read_text())
        assert record["checkpoint_sha256"]==sha
        path=OUT/record["directory"]
        rows=[]
        stats=[{},{}]
        with h5py.File(OUT/"windows.h5") as raw:
            for i,row in enumerate(infos):
                assert i==row["index"]
                y=np.rad2deg(raw[str(i)]["q"][:])
                with np.load(path/f"{i:04d}.npz") as zfile:
                    z=dict(zfile.items())
                masks=classify(y)
                hold,n=hold_branches(model.decoder,z,y,masks)
                rec=dict(user=row["user"],index=i,filename=row["filename"],hold=hold,matched_hold_events=n)
                for acc,block in zip(stats,drive_stats(z["u"],masks)):
                    for k,v in block.items():
                        acc[k]=acc.get(k,0)+v
                j=donor(row,infos)
                if name=="B97" and j is not None:
                    with np.load(path/f"{j:04d}.npz") as donor_z:
                        donor_u=torch.as_tensor(donor_z["u"][None],device="cuda")
                    recipient_q0=torch.as_tensor(raw[str(i)]["q"][:1],device="cuda")
                    perm=model.decoder(donor_u,recipient_q0)["angles"][0].cpu().numpy()
                    rec["donor_index"]=j
                    rec["emg"]={k:emg_metrics(np.rad2deg(q),y,masks) for k,q in zip(EMG_MODES,
                        [z["q"],perm,z["emg_zero"],z["emg_reverse"]])}
                rows.append(rec)
                if i%20==0:
                    save_json(OUT/"interventions_progress.json",dict(model=name,windows=i+1,total=len(infos)))
        csvpath=OUT/(name+"_drive_distribution.csv")
        channels=pool_stats(stats)
        with csvpath.with_suffix(".tmp").open("w") as f:
            writer=csv.DictWriter(f,fieldnames=channels[0].keys());writer.writeheader();writer.writerows(channels)
        os.replace(csvpath.with_suffix(".tmp"),csvpath)
        save_json(OUT/(name+"_paired_window_metrics.json"),rows)
        report[name]=dict(windows=len(rows),users=len({r["user"] for r in rows}),matched_hold_joint_blocks=sum(r["matched_hold_events"] for r in rows),
            checkpoint_sha256=sha,n_hold_joint_blocks=stats[0]["n_events"],n_slow_joint_blocks=stats[1]["n_events"],
            channel_overlap_median=float(np.median([d["histogram_overlap"] for d in channels])),drive_distribution=csvpath.name,
            hold=bootstrap(rows,"hold",METRICS))
        if name=="B97":
            paired=[r for r in rows if r.get("emg")]
            report[name].update(emg_windows=len(paired),emg_users=len({r["user"] for r in paired}),emg=bootstrap(paired,"emg",EMG_METRICS))
        print(name,"analyzed",len(rows),"windows",flush=True)
    save_json(OUT/"interventions_summary.json",report)
    save_json(OUT/"interventions_progress.json",dict(finished=True,windows=len(infos),models=list(MODELS)))

if __name__=="__main__":
    torch.set_num_threads(1)
    main()
