"""Protocol helpers independent of local paths and CUDA."""
import numpy as np


def assert_strict_train_only_calibration(meta, items):
    train = {(r.filename, u) for r, u in items("train")}
    test = {(r.filename, u) for r, u in items("test")}
    if len(meta) != 200 or len({s["rec"] for s in meta}) != 200:
        raise ValueError("Expected 200 distinct recordings")
    test_users = {u for _, u in test}
    test_files = {f for f, _ in test}
    for i, s in enumerate(meta):
        pair = s["rec"], s["user"]
        if not all(pair):
            raise ValueError("Missing recording or user")
        if i < 100:
            if pair not in train or pair[1] in test_users or pair[0] in test_files:
                raise ValueError("Calibration requires train recordings outside all test users")
        elif pair not in test:
            raise ValueError("Expected held-out test recording")


def paired_ci(user_deltas, seed=42):
    """One paired difference per user after session and seed averaging."""
    x = np.asarray(user_deltas, dtype=float)
    if x.ndim != 1 or x.size < 2 or not np.isfinite(x).all():
        raise ValueError("Expected finite paired differences for at least two users")
    rng = np.random.default_rng(seed)
    means = rng.choice(x, size=(20000, x.size)).mean(axis=1)
    return x.mean(), *np.quantile(means, [.025, .975])
