import json
import sys
from pathlib import Path

import h5py
import numpy as np
import pytest
import torch

from scripts import paired_eval as ev
from scripts.compare_paired import compare
from scripts.paired_metrics import motion, compare_windows
from emg2pose_hand.fusion import make_gate


def test_windows_reject_wrong_ids():
    a = dict(filename='a',target_start=1790, static_mae_deg=5)
    with pytest.raises(ValueError,match='IDs'):
        compare_windows([a],[dict(a,target_start=1800)])
    with pytest.raises(ValueError,match='Duplicate'):
        compare_windows([a,a],[a,a])


def test_p1_event():
    y = np.zeros((21,20))
    y[:,5] = np.deg2rad(np.linspace(40,0,21))
    x = y.copy()
    x[:,5] = np.deg2rad(np.linspace(40,20,21))
    r = motion(y,x)
    np.testing.assert_allclose(r['extension_amplitude_ratio'], [.5])
    np.testing.assert_allclose(r['extension_endpoint_deg'], [20])
    assert len(r['hold_mae_deg']) == 14
    assert len(r['flexion_endpoint_deg']) == 0


def test_four_models(tmp_path,monkeypatch):
    torch.manual_seed(2)
    torch.set_num_threads(1)
    rng = np.random.default_rng(5)
    data = tmp_path/'data'
    data.mkdir()
    (data/'metadata.csv').write_text('filename,split,generalization,user\na,val,user,u\nb,test,user,u\nc,train,user,u\n')
    for name in 'abc':
        x = np.zeros(12500,dtype=[('time','f8'),('emg','f4',(16,)),('joint_angles','f4',(20,))])
        x['time'] = np.arange(len(x))/2000
        x['emg'] = rng.normal(size=(len(x),16))
        x['joint_angles'] = .2
        x['joint_angles'][:,5] += np.sin(np.arange(len(x))*.004)
        with h5py.File(data/(name+'.hdf5'),'w') as f:
            group=f.create_group('emg2pose')
            group.attrs['sample_rate']=2000
            group['timeseries']=x
    cache=tmp_path/'drives'
    cache.mkdir()
    entries=[]
    for i in range(3):
        y=np.full((330,20),.2,np.float32)
        if i:
            y[11:21,5]+=np.linspace(0, -.45 if i==1 else .45,10)
        np.savez(cache/f'{i:04d}.npz',truth=y,gru=y,drive=rng.random((330,40),dtype=np.float32),
                 lengths=[330])
        entries.append(dict(filename=str(i),id=i,fold='score'))
    meta=json.dumps(dict(entries=entries,checkpoint_sha256='a'))
    (tmp_path/'recordings.json').write_text(meta)
    (cache/'manifest.json').write_text(meta)
    monkeypatch.setattr(ev,'ARCHIVE',tmp_path)
    monkeypatch.setattr(ev,'FIVE',tmp_path/'ref')
    torch.save(dict(checkpoint_sha256='a',ridge=[torch.zeros(440,20),torch.zeros(20)],
                    scale=.1,gate=make_gate().state_dict()),tmp_path/'gate.pt')
    out=tmp_path/'report'
    for kind in ('gru','gpm'):
        cfg=dict(encoder_type='transformer_b',decoder_type=kind)
        m=ev.CNNHand(**cfg)
        norm=dict(version=1,sample_rate=2000,count=1,fitted_split='train',mean=[0]*16,std=[1]*16)
        for arm,n in [('short',50),('long',500)]:
            torch.save(dict(hyper_parameters={'config':dict(model=cfg,data=dict(rollout_steps=n))},
                            state_dict={'model.'+k:v for k,v in m.state_dict().items()},
                            normalization=norm),tmp_path/arm)
        dest=ev.FIVE/kind
        dest.mkdir(parents=True)
        (dest/'tracking.json').write_text(json.dumps(dict(best_sha256=ev.digest(tmp_path/'long'))))
        monkeypatch.setattr(sys,'argv',['paired','--kind',kind,'--device','cpu','--short',str(tmp_path/'short'),
            '--long',str(tmp_path/'long'),'--data',str(data),'--output',str(out/kind),
            '--limit','1','--ridge',str(tmp_path/'gate.pt'),'--cache',str(tmp_path),
            '--stages','tracking','full','val','interventions','ridge'])
        ev.main()
        def read(name):
            return json.loads((out/kind/(name+'.json')).read_text())
        assert read('tracking')['paired_user']['user']['short_minus_long']['mean']==0
        assert read('full')['frame_weighted']['all']['long']['samples']==605
        assert read('validation')['events']['long']['extension_endpoint_deg']['count']>0
        assert read('ridge_short')['summary']
        assert read('perturb_long')['rows']
        assert any(x['task']=='reverse' for x in read('swap_long')['rows'])
        assert all(abs(x['target_deg'])<1e-4 for x in read('swap_long')['rows'] if x['condition']=='self')
    compare(out)
    assert 'full/all/mae_deg' in (out/'comparison.csv').read_text()


def test_dual_launcher(tmp_path):
    import os
    import subprocess
    root = Path(__file__).resolve().parents[1]
    fake = tmp_path/'mock'
    fake.write_text("""#!/bin/bash
echo "$CUDA_VISIBLE_DEVICES $*" >> "$OUT/invocations"
""")
    fake.chmod(0o755)
    out = tmp_path/'logs'
    env = dict(os.environ, WORK='/five', SHORT='/half', DATA='/dataset', OUT=str(out),
               GRU_GPU='0', GPM_GPU='1', PYTHON=str(fake), CACHE='/p0', RIDGE='/gate.pt')
    subprocess.run(['bash',str(root/'scripts/run_paired_4090.sh'),'all'],env=env,check=True)
    commands = (out/'invocations').read_text().splitlines()
    assert any(c.startswith('0 scripts/paired_eval.py --kind gru') and '/five/run5/' in c for c in commands)
    assert any(c.startswith('1 scripts/paired_eval.py --kind gpm') and '/five/run_gpm5/' in c for c in commands)
    assert 'compare_paired.py' in commands[-1]


@pytest.mark.parametrize('kind',['gru','gpm'])
def test_snapshot_equivalence(kind):
    model = ev.CNNHand(encoder_type='transformer_b',decoder_type=kind).eval()
    u = torch.rand(130,40)
    q = torch.rand(130,20)
    st = ev.probes.snapshots(model.decoder,[('r',u.numpy(),q.numpy(),q.numpy())],'cpu')
    ref = model.decoder(u[None], q[:1])['angles']
    for (_,t),v in st.items():
        torch.testing.assert_close(v[0],ref[0,t])
