"""P0.1 / P0.6. Predict held-out users' signed, ground-truth 100 ms displacements."""
import argparse
import csv
import fcntl
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
from emg2pose_hand.constants import JOINT_NAMES

OUTPUT = PROJECT / "outputs/plan_v2/phase0_truth_probe"
SEED = 20261209
PENALTIES = np.array([1e-6, 1e-4, .001, .01, .1, 1., 10.])
BOOTSTRAPS = 2000
MODELS = ("B97", "BC88")
METHODS = ("u_only", "mean_only", "pose_only", "pose_u", "pose_mean")


def atomic_json(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    tmp.replace(path)


def atomic_csv(path, rows):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="") as fp:
        writer = csv.DictWriter(fp, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def ready(out):
    path = out / "extraction_progress.json"
    if not path.is_file():
        return False
    state = json.loads(path.read_text())
    return state.get("complete") and state["done"] == state["total"]


def wait_for_features(out, smoke):
    if ready(out):
        return
    atomic_json(out / "fit_progress.json", {"phase": "waiting_for_features", "pid": os.getpid()})
    # The real-data extractor and this recovery path use the same advisory lock.
    with (out / "extract.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not ready(out):
            args = [sys.executable, "-u", str(Path(__file__).with_name("truth_probe_extract.py")),
                    "--device", "cpu"]
            if smoke:
                args.append("--smoke")
            with (out / "extract.log").open("a") as log:
                subprocess.run(args, check=True, stdout=log, stderr=subprocess.STDOUT)
    if not ready(out):
        raise RuntimeError("Extractor finished without a complete progress record.")


def read_features(out, manifest):
    # Concatenate only the final target windows and feature vectors, never raw EMG.
    buckets = {}
    records = manifest["records"]
    for i, record in enumerate(records):
        split = record["split"]
        bucket = buckets.setdefault(split, {})
        with np.load(out / "features" / f"{i:04d}.npz", allow_pickle=False) as f:
            nwin, nanchor, nj = f["y"].shape
            assert nj == 20 and nwin == len(record["starts"]) and nanchor == len(manifest["anchors"])
            for key in f.files:
                a = f[key]
                if key.endswith("_mean"):
                    a = np.broadcast_to(a[:, None], (nwin, nanchor, a.shape[-1]))
                assert a.shape[:2] == (nwin, nanchor) and np.isfinite(a).all()
                bucket.setdefault(key, []).append(a.reshape(nwin*nanchor, -1))
            bucket.setdefault("users", []).append(np.repeat(record["user"], nwin*nanchor))
    data = {s: {key: np.concatenate(v) for key, v in b.items()} for s, b in buckets.items()}
    assert set(data) == {"train", "val"}
    assert not set(np.unique(data["train"]["users"])) & set(np.unique(data["val"]["users"]))
    sessions = {s: {r["session"] for r in records if r["split"] == s} for s in data}
    assert not sessions["train"] & sessions["val"]
    return data


def make_x(data, model, source, method):
    pose = data["true_pose"] if source == "true" else data[model + "_pose"]
    if method == "u_only":
        return data[model + "_u"]
    if method == "mean_only":
        return data[model + "_mean"]
    if method == "pose_only":
        return pose
    name = model + ("_u" if method == "pose_u" else "_mean")
    return np.concatenate((pose, data[name]), axis=1)


def user_folds(users):
    distinct = np.unique(users)
    rng = np.random.default_rng(SEED)
    assignment = {u: f for f, vals in enumerate(np.array_split(rng.permutation(distinct), min(5, len(distinct))))
                  for u in vals}
    assert len(set(assignment.values())) >= 2
    return np.array([assignment[u] for u in users]), assignment


def train_probe(x, y, users, folds):
    # Build each fold's weighted moments. Each training user contributes total
    # weight one. Training folds supply all moments for centering and scaling.
    ids, counts = np.unique(users, return_inverse=True, return_counts=True)[1:]
    weights = 1. / counts[ids]
    moments = []
    for fold in sorted(set(folds)):
        mask = folds == fold
        z = np.column_stack((np.ones(mask.sum()), x[mask], y[mask])).astype(np.float64)
        z *= np.sqrt(weights[mask, None])
        moments.append(z.T @ z)
    ninputs = x.shape[1]
    feature_ix = slice(1, ninputs+1)
    target_ix = slice(ninputs+1, None)

    def coefficients(m, penalty):
        moment = m / m[0, 0]
        xm = moment[0, feature_ix]
        ym = moment[0, target_ix]
        cov = moment[feature_ix, feature_ix] - np.outer(xm, xm)
        cross = moment[feature_ix, target_ix] - np.outer(xm, ym)
        variance = np.diag(cov).copy()
        variance[variance < 1e-14] = 1.
        # Equivalent to ridge on standardized inputs, with an unpenalized intercept.
        cov.flat[::ninputs+1] += penalty * variance
        w = np.linalg.solve(cov, cross)
        return np.row_stack((ym - xm @ w, w))

    total = np.sum(moments, axis=0)
    scores = []
    for penalty in PENALTIES:
        loss = 0.
        for held in moments:
            w = coefficients(total - held, penalty)
            residual = np.row_stack((w, -np.eye(y.shape[1])))
            loss += (residual * (held @ residual)).sum()
        scores.append(float(loss / (total[0, 0] * y.shape[1])))
    best = int(np.argmin(scores))
    return float(PENALTIES[best]), coefficients(total, PENALTIES[best]), scores


def conditional_masks(y, span):
    fe = np.array([j.endswith("_FE") for j in JOINT_NAMES])
    # 100 ms analogue of 200 ms tracking strata: 10 deg/100 ms = 20 deg/200 ms.
    return {"all": np.ones_like(y, dtype=bool), "hold": (span <= 3) & fe,
            "slow_extension": (y < -3) & (y > -10) & fe, "fast_extension": (y <= -10) & fe,
            "slow_flexion": (y > 3) & (y < 10) & fe, "fast_flexion": (y >= 10) & fe}


def grouped_stats(y, pred, masks, slices):
    # Every entry is [users, all joints combined + 20 individual joints, moments].
    error = pred - y
    arrays = [np.ones_like(y), np.abs(error), error**2, y, y**2]
    output = {}
    for name, mask in masks.items():
        by_user = []
        for sl in slices:
            joint = np.stack([np.sum(a[sl]*mask[sl], axis=0, dtype=np.float64) for a in arrays], axis=1)
            by_user.append(np.row_stack((joint.sum(axis=0), joint)))
        output[name] = np.stack(by_user)
    return output


def label(number):
    return "all" if number == 0 else JOINT_NAMES[number-1]


def metrics(stats, prefix):
    rows = []
    for motion, arr in stats.items():
        for j, group in enumerate(arr.transpose(1, 0, 2)):
            valid = group[group[:, 0] > 0]
            mae = r2 = None
            if len(valid):
                mae, mse, ym, y2 = np.mean(valid[:, 1:] / valid[:, :1], axis=0)
                r2 = float(1 - mse / (y2 - ym**2)) if y2 - ym**2 > 1e-10 else None
            rows.append(dict(**prefix, stratum=motion, joint=label(j), users=len(valid),
                             elements=int(valid[:, 0].sum()), mae_deg=mae, r2=r2))
    return rows


def compare(ref, candidate, prefix, boot_samples):
    rows = []
    for name, a in ref.items():
        b = candidate[name]
        assert np.array_equal(a[..., 0], b[..., 0])
        for j in range(a.shape[1]):
            count = a[:, j, 0]
            take = count > 0
            n = int(take.sum())
            delta = (a[take, j, 1]-b[take, j, 1]) / count[take]
            mean = float(delta.mean()) if n else None
            low = high = None
            if n >= 3:
                low, high = np.quantile(delta[boot_samples[n]].mean(axis=1), [.025, .975])
            rows.append(dict(**prefix,stratum=name,joint=label(j),users=n,
                             elements=int(count.sum()),mae_improvement_deg=mean,ci_low=low,ci_high=high))
    return rows


def fit_all(out):
    manifest = json.loads((out/"selection.json").read_text())
    signature = hashlib.sha256((manifest["signature"] +
        hashlib.sha256(Path(__file__).read_bytes()).hexdigest()).encode()).hexdigest()
    dest = out / "fits" / signature[:16]
    dest.mkdir(parents=True, exist_ok=True)
    data = read_features(out, manifest)
    train, val = data["train"], data["val"]
    folds, assign = user_folds(train["users"])
    atomic_json(dest/"cv_user_assignment.json",assign)
    val_users, first, sizes = np.unique(val["users"], return_index=True, return_counts=True)
    slices = []
    for user, i, n in zip(val_users,first,sizes):
        assert np.all(val["users"][i:i+n]==user)
        slices.append(slice(i,i+n))
    y = val["y"].astype(np.float64)
    masks = conditional_masks(y,val["span"])
    boots = {n:np.random.default_rng(SEED+n).integers(n,size=(BOOTSTRAPS,n)) for n in range(3,len(val_users)+1)}
    all_metrics, all_contrasts, decisions = [], [], []
    for model in MODELS:
        for source in ("true","feedback"):
            predictions = {}
            for method in METHODS:
                pose_key = "any_pose" if method in ("mean_only","u_only") else source
                model_key = "shared" if method=="pose_only" and source=="true" else model
                key = f"{model_key}-{pose_key}-{method}"
                coeff_path = dest/(key+".npz")
                if not coeff_path.exists():
                    x = make_x(train,model,source,method)
                    lam, w, cv = train_probe(x, train["y"], train["users"], folds)
                    temp = coeff_path.with_suffix(".tmp")
                    with temp.open("wb") as fp:
                        np.savez(fp,coef=w,penalty=lam,penalty_grid=PENALTIES,cv_mse=cv)
                    os.replace(temp, coeff_path)
                with np.load(coeff_path) as fit:
                    w, lam = fit["coef"], float(fit["penalty"])
                x = make_x(val,model,source,method)
                pred = x @ w[1:] + w[0]
                assert np.isfinite(pred).all()
                predictions[method] = grouped_stats(y,pred,masks,slices)
                all_metrics.extend(metrics(predictions[method],dict(model=model,pose_source=source,features=method,penalty=lam)))
                atomic_json(out/"fit_progress.json",dict(phase="fitting",model=model,pose_source=source,
                            features=method,pid=os.getpid(),signature=signature))
                print("Scored",model,source,method,flush=True)
            for a,b in [("pose_only","pose_u"),("mean_only","u_only"),("pose_mean","pose_u")]:
                rows = compare(predictions[a],predictions[b],dict(model=model,pose_source=source,
                               reference=a,candidate=b),boots)
                all_contrasts.extend(rows)
                if a=="pose_only":
                    decisions.extend([r for r in rows if r["joint"]=="all" and r["stratum"] in ("all","hold","fast_extension")])
    atomic_csv(out/"metrics.csv",all_metrics)
    atomic_csv(out/"paired_contrasts.csv",all_contrasts)
    atomic_csv(out/"thumb_metrics.csv",[r for r in all_metrics if r["joint"].startswith("THUMB")])
    atomic_csv(out/"thumb_paired_contrasts.csv",[r for r in all_contrasts if r["joint"].startswith("THUMB")])
    rows = manifest["records"]
    coverage = {}
    for split,d in data.items():
        records = [r for r in rows if r["split"]==split]
        coverage[split] = dict(users=len(set(r["user"] for r in records)),sessions=len(set(r["session"] for r in records)),
            recordings=len(records),windows=sum(len(r["starts"]) for r in records),transitions=len(d["y"]))
    result=dict(complete=True,signature=signature,selection_signature=manifest["signature"],
        weights=str(dest),coverage=coverage,primary=decisions,
        target="20 signed true-angle displacements at t+10 minus t (100 ms), degrees.",
        features="u_t alone; pose at t and backward one-frame displacement; concatenations. true or autoregressively predicted pose. mean drives across applied full-window inputs are offline noncausal diagnostics.",
        cv="Train user-group folds with disjoint sessions, training-fold centering and variance scaling, equal user weighting. Minimize train-fold out-of-group MSE to select lambda then refit all train users. Validation users are disjoint.",
        strata="Predefined from 100 ms truth: FE holds range <=3 deg; signed displacement below -3 for extension, above +3 for flexion; fast if |displacement|>=10 deg. Excluded ambiguous transitions still count in 'all'. Meanings differ from 200 ms tracking strata.",
        uncertainty="MAE averaged across users with available elements. Percentile paired user bootstrap, 2000 draws; positive improvement means reference minus candidate MAE. Confidence interval omitted for <3 users; exploratory per-joint rows have no multiplicity adjustment. R2 uses equal-user weighted target variance within each stratum.",
        decision="Read paired held-out reductions for both overall and fast extension. The plan gives no numerical concentration cutoff. Report contrasts and uncertainty; no automatic causal conclusion or architecture change.")
    atomic_json(out/"results.json",result)
    atomic_json(out/"fit_progress.json",dict(phase="complete",coverage=coverage,signature=signature))


def main():
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--smoke",action="store_true")
    args.add_argument("--wait",action="store_true")
    opt=args.parse_args()
    directory = OUTPUT/"smoke" if opt.smoke else OUTPUT
    directory.mkdir(parents=True,exist_ok=True)
    with (directory/"fit.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if opt.wait:
            wait_for_features(directory,opt.smoke)
        if not ready(directory):
            raise RuntimeError("Feature extraction is unfinished. Use --wait for a dependent job.")
        fit_all(directory)


if __name__=="__main__":
    main()
