"""Protocol helpers independent of local paths and CUDA."""
import numpy as np


def assert_strict_train_only_calibration(meta, items):
    train = {(r.filename, u) for r, u in items("train")}
    test = {(r.filename, u) for r, u in items("test")}
    if len(meta) != 200 or len({s["rec"] for s in meta}) != 200:
        raise ValueError("Expected 200 distinct recordings")
    train_users = {u for _, u in train}
    test_files = {f for f, _ in test}
    for i, s in enumerate(meta):
        pair = s["rec"], s["user"]
        if not all(pair):
            raise ValueError("Missing recording or user")
        if i < 100:
            if pair not in train or pair[0] in test_files:
                raise ValueError("Calibration requires exclusively train recordings")
        elif pair not in test or pair[1] in train_users:
            raise ValueError("Editing evaluation requires unseen test users")


def paired_ci(user_deltas, seed=42):
    """One paired difference per user after session and seed averaging."""
    x = np.asarray(user_deltas, dtype=float)
    if x.ndim != 1 or x.size < 2 or not np.isfinite(x).all():
        raise ValueError("Expected finite paired differences for at least two users")
    rng = np.random.default_rng(seed)
    means = rng.choice(x, size=(20000, x.size)).mean(axis=1)
    return x.mean(), *np.quantile(means, [.025, .975])
