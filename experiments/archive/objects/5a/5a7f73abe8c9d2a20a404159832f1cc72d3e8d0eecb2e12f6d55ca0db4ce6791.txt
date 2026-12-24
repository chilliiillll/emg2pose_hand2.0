"""Regression checks for stateful evaluation and sample-weighted metrics."""
import tempfile
import unittest
from pathlib import Path

import h5py
import numpy as np
import torch

from emg2pose_hand.evaluation import AngleMetrics, predict_session
from emg2pose_hand.data import valid_runs
from emg2pose_hand.models import CNNMSK


class EvaluationTests(unittest.TestCase):
    def test_metrics_are_sample_weighted_and_constant_r2_is_undefined(self):
        metric = AngleMetrics(num_joints=2)
        target = np.deg2rad(np.array([[1.0, 2.0], [3.0, 2.0], [5.0, 2.0]]))
        predicted = target + np.deg2rad(1.0)
        metric.update(predicted[:1], target[:1])
        metric.update(predicted[1:], target[1:])
        result = metric.result(["a", "b"])
        self.assertEqual(result["samples"], 3)
        self.assertAlmostEqual(result["mae_deg"], 1.0)
        self.assertAlmostEqual(result["rmse_deg"], 1.0)
        self.assertIsNone(result["per_joint"]["b"]["r2"])

    def test_chunked_rollout_preserves_state(self):
        torch.manual_seed(2)
        count = 161
        array = np.zeros(count, dtype=[("time", "f8"), ("emg", "f4", (16,)), ("joint_angles", "f4", (20,))])
        array["time"] = np.arange(count) / 2000
        # Identical EMG and initial poses on either side of an IK gap should
        # produce identical trajectories after the new valid run starts.
        array["emg"][:80] = np.random.default_rng(3).normal(size=(80, 16))
        array["emg"][81:] = array["emg"][:80]
        array["joint_angles"] = 0.2
        array["joint_angles"][80] = 0
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "session.hdf5"
            with h5py.File(path, "w") as handle:
                group = handle.create_group("emg2pose")
                group.attrs["sample_rate"] = 2000
                group["timeseries"] = array
            stats = {"version": 1, "sample_rate": 2000, "mean": [0.0] * 16, "std": [1.0] * 16, "count": count, "fitted_split": "train"}
            for decoder in ("msk", "gru", "gru_activation_memory", "gpm"):
                with self.subTest(decoder=decoder):
                    model = CNNMSK(history_samples=8, output_stride=4, dropout=0, dt=0.002, decoder_type=decoder)
                    full = predict_session(model, path, stats, chunk_steps=200)
                    chunked = predict_session(model, path, stats, chunk_steps=4)
                    np.testing.assert_array_equal(np.flatnonzero(chunked["initialized"]), [0, 19])
                    self.assertEqual(np.count_nonzero(~chunked["initialized"]), 36)
                    np.testing.assert_allclose(chunked["angles"][:19], chunked["angles"][19:], atol=1e-6)
                    np.testing.assert_allclose(full["angles"], chunked["angles"], atol=1e-6)
                    # GRU velocities differentiate angles over a 2 ms step.
                    velocity_atol = 1e-6 if decoder == "msk" else 1e-4
                    np.testing.assert_allclose(full["velocities"], chunked["velocities"], atol=velocity_atol)
                    np.testing.assert_allclose(full["activations"], chunked["activations"], atol=1e-6)
                    self.assertEqual("drives" in full, decoder == "gru_activation_memory")
                    if "drives" in full:
                        np.testing.assert_allclose(full["drives"], chunked["drives"], atol=1e-6)
                        for initial in np.flatnonzero(full["initialized"]):
                            np.testing.assert_allclose(full["activations"][initial], 0.5 * full["drives"][initial])
                    for key in ("initialized", "run_id", "target", "timestamps"):
                        np.testing.assert_array_equal(full[key], chunked[key])
                    self.assertEqual("forces" in full, decoder == "msk")
                    self.assertEqual("torques" in full, decoder == "msk")
                    self.assertNotIn("final_hidden", full)

    def test_validity_breaks_at_timestamp_gap(self):
        emg = np.ones((10, 16))
        target = np.ones((10, 20))
        time = np.arange(10) / 2000
        time[5:] += 1
        array = np.zeros(10, dtype=[("time", "f8"), ("emg", "f4", (16,)), ("joint_angles", "f4", (20,))])
        array["time"], array["emg"], array["joint_angles"] = time, emg, target
        with tempfile.TemporaryDirectory() as directory:
            with h5py.File(Path(directory) / "session.hdf5", "w") as handle:
                dataset = handle.create_dataset("timeseries", data=array)
                self.assertEqual(valid_runs(dataset), [(0, 5), (5, 10)])


if __name__ == "__main__":
    unittest.main()
