from pathlib import Path
import json
import numpy as np
import torch
from emg2pose_hand.training import HandModule
from emg2pose_hand.evaluation import predict_session
from emg2pose.UmeTrack.lib.common.hand import HandModel
import emg2pose
from emg2pose.UmeTrack.lib.common.hand_skinning import _skin_points

out = Path(__file__).resolve().parent
runs = [out.parents[1].with_name('b_gru1'), out.parents[1]]
clips = json.loads((out.parent/'clips.json').read_text())
data = Path('/root/host-share/mzy/emg2pose_data')
models = [HandModule.load_from_checkpoint(str(run/'checkpoints/best.ckpt'), map_location='cpu').eval() for run in runs]
torch.set_num_threads(2)
profile_file = Path(emg2pose.__file__).parent/'UmeTrack/dataset/generic_hand_model.json'
profile = HandModel(**{name: torch.tensor(value) for name, value in json.loads(profile_file.read_text()).items()})
def skin(q):
    meshes = []
    for part in torch.from_numpy(q).split(20):
        n = len(part)
        angles = torch.nn.functional.pad(part, (0,2))
        def batch(t):
            return t.expand(n,*t.shape)
        meshes.append(_skin_points(batch(profile.joint_rest_positions), batch(profile.joint_rotation_axes),
                      batch(profile.dense_bone_weights), angles, batch(profile.mesh_vertices), batch(torch.eye(4))))
    return torch.cat(meshes).numpy()
assert np.allclose(skin(np.zeros((1,20),np.float32))[0],profile.mesh_vertices.numpy(),atol=1e-4)
segments = []
for clip in clips:
    a,b = [predict_session(m.model,data/(clip['session']+'.hdf5'),m.stats) for m in models]
    assert all(np.array_equal(a[k],b[k]) for k in ('timestamps','initialized','target'))
    i = np.searchsorted(a['timestamps'],clip['start_timestamp'])
    assert a['timestamps'][i]==clip['start_timestamp']
    mask=~a['initialized'][i:i+600]
    for p,key in [(a,'B_mae_deg'),(b,'BC_mae_deg')]:
        err = np.rad2deg(abs(p['target'][i:i+600]-p['angles'][i:i+600]))[mask].mean()
        assert abs(err-clip[key])<1e-3
    ts = a['timestamps'][i:i+600]-a['timestamps'][i]
    ix = i+np.minimum(599,np.searchsorted(ts,np.arange(150)/25))
    segments.append(np.stack([skin(q[ix]) for q in (a['target'],a['angles'],b['angles'])],axis=1))
mesh=np.concatenate(segments)
assert mesh.shape==(450,3,788,3) and np.isfinite(mesh).all()
np.savez_compressed(out/'mesh.npz', verts=np.rint(mesh*100).astype(np.int16),tri=profile.mesh_triangles.numpy().astype(np.uint16))
print(mesh.min((0,1,2)),mesh.max((0,1,2)))
