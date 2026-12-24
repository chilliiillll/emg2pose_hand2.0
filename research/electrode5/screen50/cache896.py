from tracking import *
from history_grid import first_frame, signal_slice
import h5py
from emg2pose_hand.data import valid_runs,validate_timeseries
from io import BytesIO
import hashlib
cache=Path('../../disp200/event_eval/b_electrode/drives')
out=Path('eval/896/full_history/drives')
out.mkdir(parents=True,exist_ok=True)
manifest=json.loads((cache/'manifest.json').read_text())
manifest['checkpoint_sha256']=hashlib.sha256(next(Path('../e2e896/checkpoints').glob('best*.ckpt')).read_bytes()).hexdigest()
m,stats=model896()
skip=first_frame(m.history_samples)
manifest['skip_frames_per_run']=skip
mean=np.asarray(stats['mean'],dtype='f')
std=np.asarray(stats['std'],dtype='f')
@torch.inference_mode()
def encode(e):
    file=Path(cfg['data']['root'])/e['filename']
    if not file.suffix:file=file.with_suffix('.hdf5')
    with h5py.File(BytesIO(file.read_bytes()),'r') as f:
        rows=validate_timeseries(f)[:]
    name="%04d.npz"%e['id']
    with np.load(cache/name) as orig:
        lengths=orig['lengths']
        target=orig['truth'] if len(lengths) else np.empty((0,20),'f')
    drives=[]
    truths=[]
    original_sizes=[]
    sizes=[]
    pos=0
    for a,b in valid_runs(rows):
        q=rows['joint_angles'][a+399:b:20]
        if len(q)<2: continue
        np.testing.assert_allclose(q,target[pos:pos+len(q)],atol=1e-6)
        original_sizes.append(len(q))
        pos+=len(q)
        q=q[skip:]
        if len(q)<2: continue
        sizes.append(len(q))
        truths.append(q)
        window=signal_slice(a,skip,m.history_samples,len(q))
        signal=(rows['emg'][window].astype('f')-mean)/std
        x=torch.from_numpy(signal.T).cuda()
        for j in range(0,len(q),4096):
            drives.append(m._encode_windows(x[None,:,20*j:20*(j+4095)+1792])[0].cpu().numpy())
    np.testing.assert_array_equal(original_sizes,lengths)
    lengths=np.asarray(sizes,dtype=lengths.dtype)
    target=np.concatenate(truths).astype('f') if truths else target[:0]
    u=np.concatenate(drives) if drives else np.empty((0,40),'f')
    assert len(u)==len(target)
    np.savez(out/name,drive=u,truth=target,lengths=lengths,gru=np.zeros_like(target))
for e in manifest['entries']:
    encode(e)
    if e['id']%10==0: print(time.ctime(),e['id'])
(out/'manifest.json').write_text(json.dumps(manifest))
print('done')
