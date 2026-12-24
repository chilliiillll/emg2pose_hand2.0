import unittest

import numpy as np
from horizon_curve import per_run_seconds, static_drift


class DriftTest(unittest.TestCase):
    def test_motion_and_run_break(self):
        rollout = dict(
            timestamps=np.array([0, .01, .02, .03, .04, .06]),
            run_id=np.array([0, 0, 0, 0, 1, 1]),
            target=np.repeat(np.array([[0], [0], [1], [1], [1], [1]]), 20, axis=1),
            angles=np.deg2rad([[0], [.01], [20], [20.01], [90], [90.02]]),
        )
        self.assertAlmostEqual(static_drift(rollout, per_run_seconds(rollout)), 1.)


if __name__ == "__main__":
    unittest.main()
