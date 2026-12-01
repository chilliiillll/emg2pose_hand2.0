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
        model = CNNMSK(history_samples=8, output_stride=4, dropout=0, dt=0.002)
        model.eval()
        count = 160
        array = np.zeros(count, dtype=[("time", "f8"), ("emg", "f4", (16,)), ("joint_angles", "f4", (20,))])
        array["time"] = np.arange(count) / 2000
        array["emg"] = np.random.default_rng(3).normal(size=(count, 16))
        array["joint_angles"] = 0.2
        array["joint_angles"][80] = 0
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "session.hdf5"
            with h5py.File(path, "w") as handle:
                group = handle.create_group("emg2pose")
                group.attrs["sample_rate"] = 2000
                group["timeseries"] = array
            stats = {"version": 1, "sample_rate": 2000, "mean": [0.0] * 16, "std": [1.0] * 16, "count": count, "fitted_split": "train"}
            full = predict_session(model, path, stats, chunk_steps=200)
            chunked = predict_session(model, path, stats, chunk_steps=4)
        self.assertEqual(int(full["initialized"].sum()), 2)
        self.assertEqual(len(full["angles"]), len(chunked["angles"]))
        np.testing.assert_allclose(full["angles"], chunked["angles"], atol=1e-6)
        np.testing.assert_allclose(full["velocities"], chunked["velocities"], atol=1e-6)
        np.testing.assert_array_equal(full["target"], chunked["target"])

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
