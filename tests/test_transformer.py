import unittest
from pathlib import Path

import torch
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

from emg2pose_hand.models import CNNHand


class TransformerTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(11)
        torch.set_num_threads(1)

    def make_model(self, experiment, memory=False):
        config_dir = Path(__file__).resolve().parents[1] / "config"
        with initialize_config_dir(version_base="1.3", config_dir=str(config_dir)):
            cfg = compose(config_name="base", overrides=[
                f"experiment={experiment}",
                "model.num_drives=7",
                f"model.activation_memory={str(memory).lower()}",
                "model.history_samples=40",
                "model.encoder_kwargs.token_samples=5",
                "model.encoder_kwargs.d_model=16",
                "model.decoder_kwargs.hidden_size=16",
                "model.dropout=0",
            ])
        self.assertEqual(cfg.experiment_name, experiment)
        self.assertEqual(cfg.model.gru_groups, 4)
        return CNNHand(**OmegaConf.to_container(cfg.model, resolve=True)).eval()

    def test_b_plus_c_adds_only_the_query_correction_to_shared_logits(self):
        b = self.make_model("transformer_b_gru").encoder
        bc = self.make_model("transformer_bc_gru").encoder
        bc.load_state_dict(b.state_dict(), strict=False)
        windows = torch.randn(2, 16, 40)
        with torch.no_grad():
            # Changing one learned query must leave the other drives unchanged.
            original = bc(windows)
            bc.control_queries[3].add_(torch.randn_like(bc.control_queries[3]))
            changed = bc(windows)
            others = [0, 1, 2, 4, 5, 6]
            torch.testing.assert_close(changed[:, others], original[:, others])
            self.assertGreater((changed[:, 3] - original[:, 3]).abs().max().item(), 1e-7)

            # A known constant correction is added to the B logits before sigmoid.
            bc.correction_head.weight.zero_()
            bc.correction_head.bias.fill_(0.5)
            torch.testing.assert_close(bc(windows), (b(windows).logit() + 0.5).sigmoid())

    def test_causal_tokens_and_rolling_predictions(self):
        model = self.make_model("transformer_bc_gru", memory=True)
        emg = torch.randn(1, 16, 140)
        with torch.no_grad():
            window = emg[:, :, :40]
            changed_window = window.clone()
            changed_window[:, :, 15:] += 1.0
            original_tokens = model.encoder.encode_tokens(window)
            changed_tokens = model.encoder.encode_tokens(changed_window)
            torch.testing.assert_close(original_tokens[:, :3], changed_tokens[:, :3])
            self.assertGreater((original_tokens[:, 3:] - changed_tokens[:, 3:]).abs().max().item(), 0.0)

            initial = torch.randn(1, 20)
            full = model(emg, initial)
            prefix = model(emg[:, :, :80], initial)
            suffix = model(emg[:, :, 40:], prefix["angles"][:, -1], prefix["velocities"][:, -1],
                           hidden=prefix["final_hidden"], previous_activation=prefix["final_previous_activation"])
            for name in ("drives", "activations", "angles", "velocities"):
                joined = torch.cat([prefix[name][:, :-1], suffix[name]], dim=1)
                torch.testing.assert_close(joined, full[name], atol=1e-5, rtol=1e-5)

    def test_pose_loss_reaches_both_readouts_groups_and_optional_memory(self):
        for experiment in ("transformer_b_gru", "transformer_bc_gru"):
            for memory in (False, True):
                with self.subTest(experiment=experiment, memory=memory):
                    model = self.make_model(experiment, memory)
                    result = model(torch.randn(2, 16, 140), torch.zeros(2, 20))
                    self.assertEqual(result["activations"].shape, (2, 6, 7))
                    self.assertEqual(result["angles"].shape, (2, 6, 20))
                    self.assertEqual("drives" in result, memory)
                    if memory:
                        self.assertEqual(model.decoder.alpha.shape, (7,))
                        torch.testing.assert_close(result["activations"][:, 0],
                                                   model.decoder.alpha * result["drives"][:, 0])
                    result["angles"][:, 1:].square().mean().backward()
                    parameters = [model.encoder.shared_head.weight, model.encoder.patch_projection.weight]
                    parameters.extend(cell.weight_ih for cell in model.decoder.cell.cells)
                    if memory:
                        parameters.append(model.decoder.alpha_logits)
                    if experiment == "transformer_bc_gru":
                        parameters.extend([model.encoder.control_queries, model.encoder.correction_head.weight])
                    for parameter in parameters:
                        self.assertIsNotNone(parameter.grad)
                        self.assertTrue(torch.isfinite(parameter.grad).all())
                        self.assertGreater(parameter.grad.abs().sum().item(), 0.0)


if __name__ == "__main__":
    unittest.main()
