"""Regression checks for leakage, exact alignment, and HDF5 worker safety."""
import csv
import pickle
import tempfile
import unittest
from pathlib import Path

import h5py
import numpy as np
import torch
from torch.utils.data import DataLoader

from emg2pose_hand.data import (
    EMGWindowDataset,
    SessionRecord,
    valid_runs,
    fit_standardizer,
    load_splits,
    load_standardizer,
    validate_standardizer,
)


def write_session(path, count=120, offset=0.0):
    dtype = np.dtype([("emg", "f4", (16,)), ("joint_angles", "f4", (20,)), ("time", "f8")])
    rows = np.empty(count, dtype=dtype)
    rows["emg"] = np.arange(count)[:, None] + np.arange(16)[None] + offset
    rows["joint_angles"] = np.arange(count)[:, None] / 100 + np.arange(20)[None] / 10 + 0.1
    rows["time"] = 1_700_000_000 + np.arange(count) / 2000
    with h5py.File(path, "w") as handle:
        group = handle.create_group("emg2pose")
        group.attrs["sample_rate"] = 2000
        group.create_dataset("timeseries", data=rows)
    return rows


class DataPipelineTest(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.train = self.root / "train.hdf5"
        self.val = self.root / "val.hdf5"
        self.test = self.root / "test.hdf5"
        self.rows = write_session(self.train)
        write_session(self.val, offset=10000)
        write_session(self.test, offset=-10000)
        with (self.root / "metadata.csv").open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=["filename", "split", "generalization"])
            writer.writeheader()
            writer.writerows([
                {"filename": "train", "split": "train", "generalization": ""},
                {"filename": "val.hdf5", "split": "val", "generalization": "user"},
                {"filename": "test.hdf5", "split": "test", "generalization": "stage"},
            ])
        self.records = load_splits(self.root, "metadata.csv")
        self.stats = fit_standardizer(self.records["train"], self.root / "stats.json", chunk_size=7)

    def tearDown(self):
        self.temporary.cleanup()

    def dataset(self, records=None, **kwargs):
        config = dict(history_samples=4, output_stride=2, rollout_steps=4, window_stride=1)
        config.update(kwargs)
        return EMGWindowDataset(records or self.records["train"], self.stats, **config)

    def test_official_split_and_generalization_preserved(self):
        self.assertEqual(self.records["val"][0].generalization, "user")
        self.assertEqual(self.records["test"][0].path, self.test)
        self.assertEqual(self.records["train"][0].split, "train")

    def test_statistics_use_train_once_and_match_population_statistics(self):
        np.testing.assert_allclose(self.stats["mean"], self.rows["emg"].mean(axis=0), rtol=1e-6)
        np.testing.assert_allclose(self.stats["std"], self.rows["emg"].std(axis=0), rtol=1e-6)
        self.assertEqual(self.stats["count"], len(self.rows))
        with self.assertRaisesRegex(ValueError, "exclusively train"):
            fit_standardizer(self.records["train"] + self.records["val"], self.root / "bad.json")
        self.assertFalse((self.root / "bad.json").exists())

    def test_cache_rejects_changed_source_files(self):
        self.assertEqual(load_standardizer(self.root / "stats.json", self.records["train"]), self.stats)
        validate_standardizer(self.stats, self.records["train"])
        with h5py.File(self.train, "a") as handle:
            handle.attrs["changed"] = True
        with self.assertRaisesRegex(ValueError, "does not match"):
            validate_standardizer(self.stats, self.records["train"])
        with self.assertRaisesRegex(ValueError, "does not match"):
            load_standardizer(self.root / "stats.json", self.records["train"])

    def test_causal_window_targets_and_initial_pose_are_exact(self):
        dataset = self.dataset()
        self.assertEqual(len(dataset), 111)
        item = dataset[5]
        self.assertEqual(tuple(item["emg"].shape), (16, 10))
        self.assertEqual(tuple(item["joint_angles"].shape), (4, 20))
        indices = np.array([8, 10, 12, 14])
        np.testing.assert_array_equal(item["joint_angles"].numpy(), self.rows["joint_angles"][indices])
        np.testing.assert_array_equal(item["timestamps"].numpy(), self.rows["time"][indices])
        np.testing.assert_array_equal(item["q0"].numpy(), self.rows["joint_angles"][8])
        self.assertTrue(torch.equal(item["v0"], torch.zeros(20)))
        expected = (self.rows["emg"][5:15] - np.array(self.stats["mean"])) / np.array(self.stats["std"])
        np.testing.assert_allclose(item["emg"].numpy(), expected.T, rtol=1e-5, atol=1e-6)
        np.testing.assert_allclose(item["dt"].numpy(), np.diff(self.rows["time"][indices]), rtol=1e-6)
        self.assertTrue(torch.equal(dataset[-1]["emg"], dataset[len(dataset) - 1]["emg"]))
        with self.assertRaises(IndexError):
            dataset[len(dataset)]
        dataset.close()

    def test_windows_never_cross_ik_failures_nans_or_time_gaps(self):
        rows = self.rows.copy()
        rows["joint_angles"][35] = 1e-12  # The official IK mask uses isclose.
        rows["time"][70:] += 0.1
        rows["emg"][96, 3] = np.nan
        with h5py.File(self.train, "a") as handle:
            handle["emg2pose/timeseries"][:] = rows
        with h5py.File(self.train, "r") as handle:
            self.assertEqual(valid_runs(handle["emg2pose/timeseries"], chunk_size=7),
                             [(0, 35), (36, 70), (70, 96), (97, 120)])
        dataset = self.dataset()
        expected = sum(max(0, end - start - 10 + 1) for start, end in [(0, 35), (36, 70), (70, 96), (97, 120)])
        self.assertEqual(len(dataset), expected)
        for index in range(len(dataset)):
            item = dataset[index]
            self.assertTrue(torch.isfinite(item["emg"]).all())
            self.assertTrue(torch.all(item["dt"] > 0))
            self.assertLess(float(item["dt"].max()), 0.002)
            start = item["start_index"]
            self.assertTrue(any(start >= low and start + 10 <= high for low, high in [(0, 35), (36, 70), (70, 96), (97, 120)]))
        dataset.close()

    def test_duplicate_cross_split_records_are_rejected(self):
        with (self.root / "metadata.csv").open("a", newline="") as handle:
            csv.writer(handle).writerow(["train.hdf5", "test", "user"])
        with self.assertRaisesRegex(ValueError, "Duplicate session"):
            load_splits(self.root, "metadata.csv")

    def test_missing_data_requires_explicit_subset_option(self):
        with (self.root / "metadata.csv").open("a", newline="") as handle:
            csv.writer(handle).writerow(["missing", "train", ""])
        with self.assertRaises(FileNotFoundError):
            load_splits(self.root, "metadata.csv")
        self.assertEqual(len(load_splits(self.root, "metadata.csv", allow_missing=True)["train"]), 1)

    def test_hdf5_handles_are_not_pickled_and_spawn_worker_reads(self):
        dataset = self.dataset(window_stride=20)
        expected = dataset[0]["emg"]
        self.assertEqual(len(dataset._handles), 1)
        cloned = pickle.loads(pickle.dumps(dataset))
        self.assertEqual(len(cloned._handles), 0)
        self.assertTrue(torch.equal(cloned[0]["emg"], expected))
        loader = DataLoader(dataset, batch_size=2, num_workers=1, multiprocessing_context="spawn")
        first = next(iter(loader))
        self.assertTrue(torch.equal(first["emg"][0], expected))
        cloned.close()
        dataset.close()


if __name__ == "__main__":
    unittest.main()
