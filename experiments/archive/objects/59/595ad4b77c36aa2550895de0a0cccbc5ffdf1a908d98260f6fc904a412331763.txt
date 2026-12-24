import hydra
import torch

from emg2pose_hand.models import CNNHand
from emg2pose_hand.transformer import ControlTransformer
from scripts.layer_probe import extract


@torch.inference_mode()
def test_l2_fixed_condition_and_causality():
    with hydra.initialize(version_base="1.3", config_path="../config"):
        cfg = hydra.compose(config_name="base", overrides=["experiment=l2_direct"])
    model = CNNHand(**cfg.model).eval()
    assert model.num_drives == 0 and not hasattr(model.encoder, "shared_head")
    emg, q = torch.randn(2, 16, 480), torch.randn(2, 20)
    full = model(emg, q)["angles"]
    assert full.shape == (2, 5, 20)
    torch.testing.assert_close(full[:, 0], q)
    first = model(emg[:, :, :440], q)
    second = model(emg[:, :, 40:], first["angles"][:, -1], hidden=first["final_hidden"])
    torch.testing.assert_close(full[:, 2:], second["angles"])
    emg[:, :, 400:] = 0
    torch.testing.assert_close(full[:, 1], model(emg, q)["angles"][:, 1])


@torch.inference_mode()
def test_frozen_endpoints():
    encoder = ControlTransformer(40).eval()
    x = torch.randn(3, 16, 400)
    patch, token, logits, drive = torch.from_numpy(extract(encoder, x)).split([128,128,40,40], dim=1)
    torch.testing.assert_close(patch, encoder.patch_projection(x)[:, :, -1])
    torch.testing.assert_close(token, encoder.encode_tokens(x)[:, -1])
    torch.testing.assert_close(logits, encoder.shared_head(token))
    torch.testing.assert_close(drive, encoder(x))
    torch.testing.assert_close(logits.sigmoid(), drive)


def test_rate_with_frozen_batch():
    from types import SimpleNamespace
    from train import TrainingRate

    rate = TrainingRate()
    trainer = SimpleNamespace(is_global_zero=True, world_size=1)
    rate.on_train_epoch_start(trainer, None)
    for i in range(2):
        rate.on_train_batch_end(trainer, None, None, {"q0": torch.zeros(3, 20)}, i)
    assert rate.windows == 3
