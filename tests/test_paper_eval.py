import unittest
from types import SimpleNamespace

from research.electrode5.screen50.paper_eval import (
    assert_strict_train_only_calibration, paired_ci,
)


class ProtocolTest(unittest.TestCase):
    def test_overlap(self):
        meta = [dict(rec=str(i), user=str(i)) for i in range(200)]

        def items(split):
            rows = meta[:100] if split == "train" else meta[100:]
            pairs = [(SimpleNamespace(filename=s["rec"]), s["user"]) for s in rows]
            if split == "test":
                pairs.append((SimpleNamespace(filename="stage"), "0"))
            return pairs

        assert_strict_train_only_calibration(meta, items)
        meta[0]["user"] = meta[100]["user"]
        with self.assertRaises(ValueError):
            assert_strict_train_only_calibration(meta, items)

    def test_bootstrap(self):
        self.assertEqual(paired_ci([2, 2]), (2, 2, 2))
        with self.assertRaises(ValueError):
            paired_ci([1, float("nan")])
