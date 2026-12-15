import copy
import unittest

import torch

from emg2pose_hand.training import HandModule
from train import initialize_comparison


class FixedDecoderTest(unittest.TestCase):
    def test_gpm_and_gru_share_only_the_frozen_drive_encoder(self):
        torch.manual_seed(2)
        opts = dict(encoder_type="transformer_b", decoder_type="gru", history_samples=40,
                    output_stride=20, encoder_kwargs={"d_model": 16, "token_samples": 5, "num_heads": 2},
                    decoder_kwargs={"hidden_size": 8}, dt=0.01, num_drives=40, dropout=0.5)
        parent = HandModule({"model": opts}).eval()
        source = {"state_dict": parent.state_dict(), "hyper_parameters": {"config": parent.config}}
        signal, pose = torch.randn(2, 16, 100), torch.randn(2, 20)
        for decoder in ("gru", "gpm"):
            cfg = {"model": {**opts, "decoder_type": decoder}, "source_weights": "encoder", "fit_scope": "decoder"}
            module = HandModule(cfg)
            initial = copy.deepcopy(module.model.decoder.state_dict())
            initialize_comparison(module, source, cfg)
            module.train()
            result = module(signal, pose)
            torch.testing.assert_close(result["activations"], parent(signal, pose)["activations"], rtol=0, atol=0)
            for name, value in module.model.decoder.state_dict().items():
                torch.testing.assert_close(value, initial[name])
            result["angles"][:, 1:].sum().backward()
            self.assertFalse(module.model.encoder.training)
            self.assertTrue(all(p.grad is None for p in module.model.encoder.parameters()))
            self.assertTrue(all(p.grad is not None and p.grad.isfinite().all() for p in module.model.decoder.parameters()))

    def test_frozen_pair_and_adapter(self):
        torch.manual_seed(1)
        opts = dict(encoder_type="transformer_b", decoder_type="gru", history_samples=40,
                    encoder_kwargs={"d_model": 16, "token_samples": 5, "num_heads": 2},
                    decoder_kwargs={"hidden_size": 16}, dropout=0.5)
        config = {"model": opts, "fit_scope": "decoder"}
        parent = HandModule(config)
        emg = torch.randn(2, 16, 100)
        pose = torch.zeros(2, 20)

        def checkpoint(module):
            return {"state_dict": module.state_dict(), "hyper_parameters": {"config": module.config}}

        for electrodes in (False, True):
            common = copy.deepcopy(config)
            source = checkpoint(parent)
            if electrodes:
                common["model"]["encoder_kwargs"]["electrode_attention"] = True
                with self.assertRaises(ValueError):
                    initialize_comparison(HandModule(common), source, common)
                prep = dict(common, fit_scope="electrode_adapter")
                teacher = HandModule(prep)
                initialize_comparison(teacher, source, prep)
                torch.testing.assert_close(teacher(emg, pose)["angles"], parent(emg, pose)["angles"])
                teacher(emg, pose)["angles"].sum().backward()
                adapter = teacher.model.encoder.electrode_adapter
                self.assertGreater(adapter.output.weight.grad.abs().sum().item(), 0)
                self.assertIsNone(teacher.model.encoder.shared_head.weight.grad)
                torch.optim.SGD(adapter.parameters(), lr=0.01).step()
                source = checkpoint(teacher)

            baseline = HandModule(common)
            initialize_comparison(baseline, source, common)
            qkv_config = copy.deepcopy(common)
            qkv_config["model"]["decoder_kwargs"]["joint_qkv"] = True
            treatment = HandModule(qkv_config)
            initialize_comparison(treatment, source, qkv_config)
            baseline.train()
            treatment.train()
            ref, actual = baseline(emg, pose), treatment(emg, pose)
            torch.testing.assert_close(ref["activations"], actual["activations"], atol=0, rtol=0)
            torch.testing.assert_close(ref["angles"], actual["angles"], atol=0, rtol=0)
            actual["angles"].sum().backward()
            self.assertTrue(all(p.grad is None for p in treatment.model.encoder.parameters()))
            self.assertGreater(treatment.model.decoder.joint_qkv.output.weight.grad.abs().sum().item(), 0)
            optimizer = torch.optim.AdamW(p for p in treatment.parameters() if p.requires_grad)
            optimizer.step()
            treatment.eval()
            with torch.no_grad():
                full = treatment(emg, pose)
                torch.testing.assert_close(full["activations"], ref["activations"], rtol=0, atol=0)
                prefix = treatment(emg[:, :, :80], pose)
                suffix = treatment.model(emg[:, :, 40:], prefix["angles"][:, -1],
                                         hidden=prefix["final_hidden"])
                torch.testing.assert_close(suffix["angles"], full["angles"][:, 2:])
