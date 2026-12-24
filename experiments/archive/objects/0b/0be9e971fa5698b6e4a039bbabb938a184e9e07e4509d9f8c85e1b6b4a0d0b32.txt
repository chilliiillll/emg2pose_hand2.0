import json

import hydra
import numpy as np
import pytest
import torch

from emg2pose_hand.models import CNNHand
from scripts import run_input_queue as queue
from scripts.input_metrics import diagnostics


@pytest.mark.parametrize("arm,mav,electrode", [
    ("b_mav", True, False),
    ("b_electrode", False, True),
    ("b_mav_electrode", True, True),
])
def test_ablation(arm, mav, electrode, tmp_path):
    with hydra.initialize(version_base="1.3", config_path="../config"):
        for epoch, effective in [(0, 3072), (2, 3456)]:
            overrides = queue.train_args(arm, tmp_path, epoch, 192)[3:]
            cfg = hydra.compose(config_name="base", overrides=overrides)
            assert cfg.batch_size * cfg.trainer.accumulate_grad_batches == effective
            assert cfg.trainer.max_epochs == (2 if not epoch else 100)
    model = CNNHand(**cfg.model).eval()
    assert model.decoder_type == "gru" and cfg.model.gru_groups == 1 and model.num_drives == 40
    enc = model.encoder
    assert (enc.mav_projection is not None) == mav
    assert enc.electrode_projection == electrode
    assert enc.electrode_adapter is None
    x = torch.randn(2, 16, 400)
    seen = []
    if mav:
        handle = enc.mav_projection.register_forward_pre_hook(lambda _, args: seen.append(args[0]))
    tokens = enc.encode_tokens(x)
    if mav:
        handle.remove()
        torch.testing.assert_close(seen[0][:, 0], x[:, :, :20].abs().mean(-1))
        torch.testing.assert_close(seen[0][:, -1], x[:, :, -20:].abs().mean(-1))
    torch.testing.assert_close(tokens[:, :5], enc.encode_tokens(x[:, :, :100]), atol=1e-5, rtol=1e-4)
    out = model.train()(torch.randn(2, 16, 460), torch.randn(2, 20))
    out["angles"].square().mean().backward()
    for p in model.parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all()


def test_diagnostics():
    q = np.zeros((41, 20))
    q[13:, 5] = np.deg2rad(-15)
    perfect = diagnostics(q, q)
    assert perfect["finger_accuracy"].all() and len(perfect["index_accuracy"])
    assert perfect["extension_amplitude_mae_deg"].max() == 0
    assert perfect["onset_delay_ms"].tolist() == [0]
    assert diagnostics(q, np.roll(q, 2, axis=0))["onset_delay_ms"].tolist() == [20]
    assert diagnostics(q, q * 0)["onset_miss_rate"].tolist() == [True]
    assert diagnostics(q * 0, q * 0)["onset_miss_rate"].size == 0


def test_l2_gate(tmp_path):
    ckpts = tmp_path / "checkpoints"
    ckpts.mkdir()
    files = {key: str(ckpts / f"{key}.ckpt") for key in ("last", "best")}
    for key in files:
        (ckpts / f"{key}.ckpt").touch()
    for epoch in [2, 99, 100]:
        (tmp_path / "fit_result.json").write_text(json.dumps(dict(epochs=epoch, **files)))
        assert bool(queue.fit_result(tmp_path)) == (epoch == 100)


@pytest.mark.parametrize("fail", [True, False])
def test_order(monkeypatch, tmp_path, fail):
    stages = []
    monkeypatch.setattr(queue, "OUT", tmp_path)
    monkeypatch.setattr(queue, "probe", lambda lock: stages.append("probe"))
    monkeypatch.setattr(queue, "fit_result", lambda _: True)
    monkeypatch.setattr(queue, "l2_active", lambda: False)
    monkeypatch.setattr(queue, "read", lambda _: {})

    def train(name, directory, lock):
        stages.append(name)
        return {"best": name}

    def evaluate(cmd, logfile, lock):
        if fail and "b_electrode" in cmd:
            raise RuntimeError("failed independent evaluation")

    monkeypatch.setattr(queue, "train", train)
    monkeypatch.setattr(queue, "run", evaluate)
    if fail:
        with pytest.raises(RuntimeError):
            queue.queue(None)
        assert stages == ["probe", "b_mav", "b_electrode"]
    else:
        queue.queue(None)
        assert stages == ["probe", "b_mav", "b_electrode", "b_mav_electrode"]
