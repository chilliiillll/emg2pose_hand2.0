import unittest

import torch

from research.disp200.evaluate_tracking import sample_grid


class TrackingGridTest(unittest.TestCase):
    def test_uniform_motion(self):
        q = torch.arange(501, dtype=torch.float32)[None, :, None]
        expected = torch.arange(10000)[None, :, None] / 20
        torch.testing.assert_close(sample_grid(q[:, 1:], q[:, 0], False), expected)
        torch.testing.assert_close(sample_grid(q[:, :-1], q[:, 0], True),
                                   expected.clamp_max(499))
