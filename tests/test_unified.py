import json
from pathlib import Path

import numpy as np
import torch

from emg2pose_hand.controls import train, load_model
from emg2pose_hand.models import CNNHand
from emg2pose_hand.intervention import edit_drive
from emg2pose_hand.compare import events, summary
from emg2pose_hand.prepare_controls import pair_holds
from emg2pose_hand.objectives import match_states


def test_pairs():
    pose = np.zeros((3, 51, 20))
    pose[1] = 4
    pose[2, 10:, 2] = -15
    pairs = pair_holds(pose, np.array(["a", "b", "c"]))
    assert pairs.tolist() == [[0, 2, 2, -1], [1, 2, 2, -1]]
    q = torch.tensor(pose[:, 0]).deg2rad()
    assert match_states(pairs, q, 3).tolist() == [1, 0]
    assert match_states(pairs, q, 5).tolist() == [-1, -1]


def test_edits():
    x = torch.ones(2, 10, 40)
    y = edit_drive(x, 14, "gain", 1.5, start=2, steps=3)
    assert y[..., 14].sum() == 23 and x.sum() == 800
    assert edit_drive(y, 14, "freeze").equal(x)
    assert edit_drive(x, 14, "suppress").sum() == 780
    assert edit_drive(x, 14, "replace", 2).sum() == 820


def test_paired():
    x = np.zeros((21, 20))
    x[:, 2] = -np.arange(21)
    a, b = events(x, x), events(x, x * 0)
    assert a["extension_delay_ms"] == 0 and b["extension_delay_ms"] is None
    assert summary([[a, b]])["extension_miss_rate"]["difference"] == [0., 1.]


def test_controls(tmp_path):
    params = dict(encoder_type="transformer_b", encoder_kwargs=dict(electrode_projection=True),
                  decoder_type="gru", decoder_kwargs=dict(hidden_size=128), history_samples=400,
                  output_stride=20, num_drives=40, dt=.01)
    model = CNNHand(**params)
    path = tmp_path / "gru/checkpoints"
    path.mkdir(parents=True)
    torch.save(dict(hyper_parameters=dict(config=dict(model=params)), normalization={},
                    state_dict={"model."+k: v for k,v in model.state_dict().items()}), path/"best.ckpt")
    cache = tmp_path / "screen50"
    for split in ("train", "val"):
        (cache/split).mkdir(parents=True)
        torch.save((torch.rand(3,500,40), torch.rand(3,500,20)), cache/split/"000000.pt")
    torch.save(torch.tensor([[0,2,5,1],[1,2,5,1]]), cache/"pairs.pt")
    cfg = json.loads(Path("config/controls.json").read_text())
    cfg.update(epochs=1, pairs=2)
    (tmp_path/"cfg").write_text(json.dumps(cfg))
    for arm in cfg["arms"]:
        args = [arm, "--root", str(tmp_path), "--device", "cpu", "--out", str(tmp_path),
                "--config", str(tmp_path/"cfg")]
        train(args)
        train(args + ["--resume"])
        new, ck = load_model(tmp_path/arm/"best.ckpt", "cpu")
        assert ck["epoch"] == 1
        assert all(a.equal(b) for a,b in zip(new.encoder.parameters(), model.encoder.parameters()))
        assert not new.decoder.readout.weight.equal(model.decoder.readout.weight)
