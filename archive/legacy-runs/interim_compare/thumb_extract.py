"""Export the thumb-extension example using original recording time stamps."""
from pathlib import Path
import numpy as np
import h5py
root = Path(__file__).resolve().parent
z = np.load(root/'predictions/session01.npz', allow_pickle=False)
seg = np.flatnonzero(z['run_id'] == 3)
assert z['initialized'][seg[0]] and not z['initialized'][seg[1:]].any()
ts = z['timestamps'][seg]
t0 = ts[0]
ix = seg[ts-t0 <= 1.20025]
f = Path('/root/host-share/mzy/emg2pose_data')/(str(z['filename'])+'.hdf5')
with h5py.File(f,'r') as h:
    ds = h['emg2pose/timeseries']
    timestamps = ds['time'][:]
    # Locate the anchor exactly, even if there is a clock discontinuity elsewhere.
    hits = np.flatnonzero(timestamps == t0)
    assert len(hits)==1
    anchors = hits[0] + 20*np.arange(len(ix))
    np.testing.assert_array_equal(timestamps[anchors],z['timestamps'][ix])
    rows = ds[hits[0]:anchors[-1]+1]
assert np.allclose(np.diff(rows['time']),1/2000,rtol=.05,atol=1e-6)
np.testing.assert_array_equal(rows['joint_angles'][::20,:4].astype(np.float32),z['target'][ix,:4])
v=dict(raw_t=rows['time']-t0,emg=rows['emg'],t=z['timestamps'][ix]-t0, timestamp_origin=t0,
       raw_timestamp=rows['time'],frame_timestamp=z['timestamps'][ix],
       session=z['filename'],run_id=3,joints=z['joint_names'][:4])
for k in ['target','b','cnn']:
    v[k+'_deg']=np.rad2deg(z[k][ix,:4].astype(np.float64))
for k in ['b','cnn']: v[k+'_drives']=z[k+'_drives'][ix]
np.savez_compressed(root/'thumb_event_data.npz',**v)
print('Raw',v['emg'].shape,'output',v['t'].shape,'t range',v['raw_t'][[0,-1]],'EMG percentiles',np.percentile(np.abs(v['emg']),[90,99,100]))
for sec in (.35,.4,.45,.5,.55,.6,.65):
    j=np.argmin(np.abs(v['t']-sec));print(v['t'][j],*(round(v[k+'_deg'][j,3],2) for k in ('target','b','cnn')))
