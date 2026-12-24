import json
import sys

import numpy as np
import pytest
import torch

from emg2pose_hand.fusion import IndependentTCN, arms, make_gate, references, rollout
from emg2pose_hand.models import CNNHand
from scripts import evaluate_fusion as ev


@pytest.mark.parametrize('kind', ['gru', 'gpm'])
def test_feedback(kind):
    torch.manual_seed(42)
    torch.set_num_threads(1)
    decoder = CNNHand(encoder_type='transformer_b', decoder_type=kind).decoder.eval()
    u, q = torch.rand(2, 503, 40), torch.rand(2, 20)
    aux = torch.ones(2, 442, 20)
    gate = make_gate()
    for p in gate.parameters():
        p.data.zero_()
    pred, weights = rollout(decoder, u, q, {'tcn': (61, aux)}, arms(kind),
                            {'tcn': (gate, .1)})
    with torch.no_grad():
        base = decoder(u, q)['angles'][:, 1:]
    torch.testing.assert_close(pred[0], base)
    torch.testing.assert_close(pred[1, :, :60], base[:, :60])
    torch.testing.assert_close(pred[1, :, 60], base[:, 60].lerp(aux[:, 0], .3))
    assert not torch.allclose(pred[1, :, 61], base[:, 61].lerp(aux[:, 1], .3))
    torch.testing.assert_close(pred[2, :, :499], base[:, :499])
    assert weights[2, :, :499].count_nonzero() == 0
    assert (weights[2, :, 499] == .3).all()
    assert (weights[3, :, 60:] == .05).all()


def test_alignment():
    u = torch.randn(1, 90, 40)
    ridge = torch.rand(440, 20), torch.rand(20)
    tcn = IndependentTCN(20, 40).eval()
    refs = references(u, tcn, ridge)
    assert refs['tcn'][0] == 61
    assert refs['ridge'][0] == 11
    torch.testing.assert_close(refs['ridge'][1][:, 0], u[:, :11].flatten(1) @ ridge[0]+ridge[1])
    u[:, 61:] = 0
    changed = references(u, tcn, ridge)
    torch.testing.assert_close(refs['tcn'][1][:, 0], changed['tcn'][1][:, 0])
    assert not references(u[:, :11], tcn, ridge)


def test_cli(tmp_path, monkeypatch):
    torch.manual_seed(1)
    cache = tmp_path / 'drives'
    cache.mkdir()
    args = ['fusion', '--cache', str(tmp_path), '--epochs', '1', '--output', str(tmp_path/'out')]
    enc = CNNHand(encoder_type='transformer_b', decoder_type='gru').encoder.state_dict()
    for key, kind in [('source','gru'), ('gru','gru'), ('gpm','gpm'), ('tcn','independent_tcn')]:
        cfg = dict(encoder_type='transformer_b', decoder_type=kind, decoder_kwargs={})
        decoder = IndependentTCN(20, 40) if key == 'tcn' else CNNHand(**cfg).decoder
        weights = {'model.encoder.'+k:v for k,v in enc.items()}
        weights.update({'model.decoder.'+k:v for k,v in decoder.state_dict().items()})
        torch.save(dict(hyper_parameters={'config': {'model': cfg}}, state_dict=weights), tmp_path/key)
        args.extend(['--'+key, str(tmp_path/key)])
    sha = ev.digest(tmp_path/'source')
    torch.save(dict(checkpoint_sha256=sha, scale=.1, gate=make_gate().state_dict(),
                    ridge=[torch.zeros(440,20),torch.zeros(20)]), tmp_path/'gate.pt')
    entries = []
    for i, fold in enumerate(['fit','tune','score','score']):
        entries.append(dict(id=i, fold=fold, filename=str(i)))
        np.savez(cache/f'{i:04d}.npz', drive=np.random.rand(93,40),
                 truth=np.random.rand(93,20), lengths=[12, 81])
    manifest = json.dumps(dict(entries=entries, checkpoint_sha256=sha))
    (cache/'manifest.json').write_text(manifest)
    (tmp_path/'recordings.json').write_text(manifest)
    monkeypatch.setattr(ev, 'ARCHIVE', tmp_path)
    monkeypatch.setattr(sys, 'argv', args+['--ridge', str(tmp_path/'gate.pt')])
    ev.main()
    result = json.loads((tmp_path/'out/results.json').read_text())
    assert 'ramp' in result['original_ridge']['rows'][0]
    assert 'ridge_B_minus_tcn' in (tmp_path/'out/summary.csv').read_text()
    for kind in ('gru', 'gpm'):
        rows = [x for x in result['models'][kind]['rows'] if x['segment']=='all']
        assert {r['file'] for r in rows} == {'2','3'}
        assert all(r['frames']==91 and set(arms(kind)) <= r.keys() for r in rows)
        assert rows[0][('ridge_B' if kind=='gru' else 'ridge_F')+'_weight'] > 0
