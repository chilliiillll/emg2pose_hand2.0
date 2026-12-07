import unittest

import torch

from emg2pose_hand.models import ActivationMemoryGRUDecoder, CNNHand, CNNMSK, GRUAngleDecoder, LumpedMSKDecoder


class ModelTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(4)
        torch.set_num_threads(1)

    def test_shapes_and_end_to_end_gradients(self):
        model = CNNMSK(history_samples=40, output_stride=20, encoder_chunk_size=4)
        output = model(torch.randn(2, 16, 100), torch.zeros(2, 20))
        self.assertEqual(output["angles"].shape, (2, 4, 20))
        self.assertEqual(output["velocities"].shape, (2, 4, 20))
        self.assertEqual(output["activations"].shape, (2, 4, 40))
        self.assertEqual(output["forces"].shape, (2, 4, 40))
        self.assertEqual(output["torques"].shape, (2, 4, 20))
        torch.testing.assert_close(output["angles"][:, 0], torch.zeros(2, 20))
        self.assertTrue(bool(((output["activations"] > 0) & (output["activations"] < 1)).all()))
        loss = (output["angles"][:, 1:] - 0.2).square().mean()
        loss.backward()
        gradient = model.encoder.convolutions[0].weight.grad
        self.assertTrue(bool(torch.isfinite(gradient).all()))
        self.assertGreater(float(gradient.abs().sum()), 0.0)
        force_gradient = model.decoder.raw_max_force.grad
        self.assertTrue(bool(torch.isfinite(force_gradient).all()))
        self.assertGreater(float(force_gradient.abs().sum()), 0.0)
        self.assertTrue(bool((model.decoder.maximum_forces > 0.1).all()))
        self.assertTrue(bool((model.decoder.maximum_forces < 20.0).all()))

    def test_opposing_units_generate_opposing_motion(self):
        decoder = LumpedMSKDecoder(num_joints=1)
        q = torch.zeros(1, 1)
        v = torch.zeros_like(q)
        positive = torch.tensor([[1.0, 0.0]])
        negative = torch.tensor([[0.0, 1.0]])
        q_positive, _ = decoder.step(positive, q, v)
        q_negative, _ = decoder.step(negative, q, v)
        self.assertGreater(float(q_positive.item()), 0.0)
        self.assertLess(float(q_negative.item()), 0.0)
        torch.testing.assert_close(q_positive, -q_negative)
        q_balanced, v_balanced = decoder.step(torch.full((1, 2), 0.5), q, v)
        torch.testing.assert_close(q_balanced, q)
        torch.testing.assert_close(v_balanced, v)

    def test_rollout_restart_preserves_state(self):
        decoder = LumpedMSKDecoder(num_joints=2)
        activation = torch.rand(1, 9, 4)
        full = decoder(activation, torch.zeros(1, 2))
        first = decoder(activation[:, :5], torch.zeros(1, 2))
        second = decoder(activation[:, 4:], first["angles"][:, -1], first["velocities"][:, -1])
        for key in ("angles", "velocities", "forces", "torques"):
            joined = torch.cat((first[key][:, :-1], second[key]), dim=1)
            torch.testing.assert_close(joined, full[key])

    def test_gru_reads_absolute_angles_and_backpropagates_to_encoder(self):
        model = CNNHand(history_samples=40, output_stride=20, decoder_type="gru",
                        decoder_kwargs={"hidden_size": 16})
        q0 = torch.rand(2, 20)
        output = model(torch.randn(2, 16, 100), q0)
        self.assertEqual(set(output), {"angles", "velocities", "activations", "final_hidden"})
        self.assertEqual(output["angles"].shape, (2, 4, 20))
        self.assertEqual(output["activations"].shape, (2, 4, 40))
        self.assertEqual(output["final_hidden"].shape, (2, 16))
        torch.testing.assert_close(output["angles"][:, 0], q0)
        torch.testing.assert_close(output["angles"][:, -1], model.decoder.readout(output["final_hidden"]))
        torch.testing.assert_close(output["velocities"][:, 1:], output["angles"].diff(dim=1) / model.dt)
        output["angles"][:, -1].square().mean().backward()
        for parameter in (model.encoder.output.weight, model.decoder.cell.weight_hh, model.decoder.readout.weight):
            self.assertTrue(torch.isfinite(parameter.grad).all())
            self.assertGreater(float(parameter.grad.abs().sum()), 0.0)

    def test_gru_advances_once_per_activation_and_carries_hidden_state(self):
        decoder = GRUAngleDecoder(num_joints=2, hidden_size=8)
        activations = torch.rand(2, 7, 4)
        q0 = torch.rand(2, 2)
        full = decoder(activations, q0)
        prefix = decoder(activations[:, :4], q0)
        continuation = decoder(activations[:, 3:], prefix["angles"][:, -1],
                               prefix["velocities"][:, -1], hidden=prefix["final_hidden"])
        for key in ("angles", "velocities"):
            joined = torch.cat((prefix[key][:, :-1], continuation[key]), dim=1)
            torch.testing.assert_close(joined, full[key])
        torch.testing.assert_close(continuation["final_hidden"], full["final_hidden"])
        changed = activations.clone()
        changed[:, 3, 0] += 0.1
        perturbed = decoder(changed, q0)
        torch.testing.assert_close(perturbed["angles"][:, :4], full["angles"][:, :4])
        self.assertGreater((perturbed["angles"][:, 4] - full["angles"][:, 4]).abs().max().item(), 0.0)

    def test_single_frame_gru_rollout_preserves_supplied_state(self):
        decoder = GRUAngleDecoder(num_joints=2, hidden_size=8)
        activations = torch.rand(1, 1, 4)
        q0, v0, hidden = torch.rand(1, 2), torch.rand(1, 2), torch.rand(1, 8)
        result = decoder(activations, q0, v0, hidden=hidden)
        torch.testing.assert_close(result["angles"][:, 0], q0)
        torch.testing.assert_close(result["velocities"][:, 0], v0)
        torch.testing.assert_close(result["final_hidden"], hidden)

    def test_activation_memory_is_channelwise_and_carries_the_pre_anchor_state(self):
        decoder = ActivationMemoryGRUDecoder(num_joints=1, hidden_size=5)
        with torch.no_grad():
            decoder.alpha_logits.copy_(torch.logit(torch.tensor([0.25, 0.75])))
        drives = torch.tensor([[[1., 1.], [1., 0.], [0., 0.]]])
        q0 = torch.zeros(1, 1)
        result = decoder(drives, q0)
        expected = torch.tensor([[[0.25, 0.75], [0.4375, 0.1875], [0.328125, 0.046875]]])
        torch.testing.assert_close(result["activations"], expected)
        torch.testing.assert_close(result["final_previous_activation"], expected[:, -2])
        direct = GRUAngleDecoder(num_joints=1, hidden_size=5)
        direct.cell.load_state_dict(decoder.cell.state_dict())
        direct.readout.load_state_dict(decoder.readout.state_dict())
        torch.testing.assert_close(result["angles"], direct(expected, q0)["angles"])
        prior = torch.tensor([[0.2, 0.3]])
        single = decoder(drives[:, :1], q0, previous_activation=prior)
        torch.testing.assert_close(single["final_previous_activation"], prior)
        torch.testing.assert_close(single["angles"][:, 0], q0)

    def test_angle_supervision_trains_the_cnn_memory_and_gru(self):
        model = CNNHand(history_samples=40, output_stride=20, decoder_type="gru_activation_memory")
        result = model(torch.randn(2, 16, 100), torch.zeros(2, 20))
        self.assertEqual(result["drives"].shape, (2, 4, 40))
        self.assertEqual(model.decoder.alpha.shape, (40,))
        result["angles"][:, 1:].square().mean().backward()
        for parameter in (model.encoder.output.weight, model.decoder.alpha_logits, model.decoder.cell.weight_ih):
            self.assertTrue(bool(torch.isfinite(parameter.grad).all()))
            self.assertGreater(parameter.grad.abs().sum().item(), 0)
        for invalid in (0.0, 1.0, float("nan")):
            with self.assertRaises(ValueError):
                ActivationMemoryGRUDecoder(initial_alpha=invalid)

    def test_future_samples_cannot_change_past_outputs(self):
        model = CNNMSK(history_samples=40, output_stride=20, dropout=0.0, encoder_chunk_size=3).eval()
        emg = torch.randn(1, 16, 120)
        changed = emg.clone()
        changed[:, :, 80:] += 30.0
        with torch.no_grad():
            first = model(emg, torch.zeros(1, 20))
            second = model(changed, torch.zeros(1, 20))
        for key in first:
            torch.testing.assert_close(first[key][:, :3], second[key][:, :3])
        self.assertGreater(float((first["activations"][:, 3:] - second["activations"][:, 3:]).abs().sum()), 0.0)

    def test_chunk_size_does_not_change_eval_prediction(self):
        model = CNNMSK(history_samples=40, output_stride=20, encoder_chunk_size=2).eval()
        emg = torch.randn(2, 16, 120)
        with torch.no_grad():
            chunked = model(emg, torch.zeros(2, 20))
            model.encoder_chunk_size = 1024
            whole = model(emg, torch.zeros(2, 20))
        for key in whole:
            torch.testing.assert_close(chunked[key], whole[key])

    def test_hill_velocity_and_geometry(self):
        velocity = torch.tensor([-2.0, -1.0, -0.5, 0.0, 0.5, 1.0])
        force = LumpedMSKDecoder.force_velocity(velocity)
        self.assertTrue(bool(torch.isfinite(force).all()))
        self.assertTrue(bool((force >= 0).all()))
        torch.testing.assert_close(force[:2], torch.zeros(2))
        torch.testing.assert_close(force[3], torch.tensor(1.0))
        self.assertTrue(bool((force[1:] >= force[:-1]).all()))
        decoder = LumpedMSKDecoder(num_joints=1)
        q = torch.zeros(1, 1, requires_grad=True)
        lengths = decoder.optimal_lengths - decoder.moment_arms * q.unsqueeze(-1)
        length_gradient = torch.autograd.grad(lengths[0, 0, 0], q)[0]
        torch.testing.assert_close(length_gradient, -decoder.moment_arms[:, 0].unsqueeze(0))

    def test_reject_invalid_time_grid_and_initial_state(self):
        model = CNNMSK(history_samples=40, output_stride=20)
        with self.assertRaises(ValueError):
            model(torch.randn(1, 16, 41), torch.zeros(1, 20))
        with self.assertRaises(ValueError):
            model(torch.randn(1, 16, 60), torch.zeros(1, 19))
        with self.assertRaises(ValueError):
            model(torch.randn(1, 16, 60), torch.zeros(1, 20), dt=0)


if __name__ == "__main__":
    unittest.main()
