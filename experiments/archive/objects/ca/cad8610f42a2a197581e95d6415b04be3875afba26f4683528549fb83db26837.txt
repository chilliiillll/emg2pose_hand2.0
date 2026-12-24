import unittest

import numpy as np
import torch

from emg2pose_hand.models import CNNMSK
from inspect_activation import compare_activation


class ActivationCheckTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(17)
        self.model = CNNMSK(num_joints=2, decoder_type="gru", decoder_kwargs={"hidden_size": 8}).eval()
        activation = torch.rand(1, 7, 4)
        target = torch.rand(1, 7, 2)
        with torch.no_grad():
            angles = self.model.decoder(activation, target[:, 0])["angles"]
        self.data = {
            "angles": angles[0].numpy(), "target": target[0].numpy(),
            "activations": activation[0].numpy(), "timestamps": np.arange(7) * self.model.dt,
            "initialized": np.arange(7) == 0, "run_id": np.full(7, 3),
        }
        self.options = dict(run_id=3, channel=0, start=2, duration=2, factor=0.3)

    def test_branch_applies_single_channel_on_the_correct_transitions(self):
        result = compare_activation(self.model, self.data, **self.options)
        changed = torch.from_numpy(self.data["activations"].copy()).unsqueeze(0)
        changed[:, 2:4, 0] *= 0.3
        with torch.no_grad():
            expected = self.model.decoder(changed, torch.from_numpy(self.data["target"][:1]))["angles"]
        np.testing.assert_allclose(result["modified"], expected[0].numpy(), atol=1e-6)
        np.testing.assert_array_equal(result["modified"][:3], result["original"][:3])
        self.assertGreater(np.abs(result["modified"][3] - result["original"][3]).max(), 0)
        np.testing.assert_array_equal(result["modified_control"], changed[0, :, 0].numpy())

    def test_gpm_intervention_reuses_pre_edit_drive_history_and_displacement(self):
        model = CNNMSK(num_joints=2, decoder_type="gpm",
                       decoder_kwargs={"hidden_size": 8, "history_steps": 4}).eval()
        drive = torch.from_numpy(self.data["activations"])[None]
        initial = torch.from_numpy(self.data["target"][:1])
        with torch.no_grad():
            original = model.decoder(drive, initial)
            data = {**self.data, "angles": original["angles"][0].numpy()}
            for start in (0, 2, 4):
                result = compare_activation(model, data, **(self.options | dict(start=start)))
                changed = drive.clone()
                changed[:, start:start + 2, 0] *= 0.3
                expected = model.decoder(changed, initial)["angles"][0].numpy()
                np.testing.assert_allclose(result["modified"], expected, atol=1e-6)
                np.testing.assert_array_equal(result["modified"][:start+1], data["angles"][:start+1])
                self.assertGreater(np.abs(expected - data["angles"]).max(), 0)

    def test_skip_invalid_transitions_and_mismatched_checkpoint(self):
        for override in (dict(start=6), dict(duration=0), dict(run_id=99), dict(channel=4), dict(factor=1.3)):
            with self.subTest(override=override), self.assertRaises(ValueError):
                compare_activation(self.model, self.data, **(self.options | override))
        self.data["angles"][5, 1] += 0.1
        with self.assertRaisesRegex(ValueError, "Replay disagrees"):
            compare_activation(self.model, self.data, **self.options)

    def test_memory_drive_intervention_matches_full_replay_from_frame_zero_and_mid_run(self):
        model = CNNMSK(num_joints=2, decoder_type="gru_activation_memory", decoder_kwargs={"hidden_size": 8}).eval()
        drives = torch.from_numpy(self.data["activations"]).unsqueeze(0)
        q0 = torch.from_numpy(self.data["target"][:1])
        with torch.no_grad():
            original = model.decoder(drives, q0)
            prediction = {**self.data, "drives": drives[0].numpy(), "angles": original["angles"][0].numpy(),
                          "activations": original["activations"][0].numpy()}
            for start in (0, 2):
                for factor in (0.8, 1.0):
                    result = compare_activation(model, prediction, **(self.options | dict(start=start, factor=factor)))
                    changed = drives.clone()
                    changed[:, start:start + 2, 0] *= factor
                    expected = model.decoder(changed, q0)
                    np.testing.assert_allclose(result["modified_activation"], expected["activations"][0, :, 0].numpy())
                    np.testing.assert_allclose(result["modified"], expected["angles"][0].numpy(), atol=1e-7)
                    np.testing.assert_array_equal(result["modified"][:start + 1], result["original"][:start + 1])
                    end = start + 2
                    self.assertEqual(result["modified_control"][end], result["control"][end])
                    if factor < 1:
                        self.assertLess(result["modified_activation"][end], result["activation"][end])
                    else:
                        np.testing.assert_array_equal(result["modified"], result["original"])


if __name__ == "__main__":
    unittest.main()
