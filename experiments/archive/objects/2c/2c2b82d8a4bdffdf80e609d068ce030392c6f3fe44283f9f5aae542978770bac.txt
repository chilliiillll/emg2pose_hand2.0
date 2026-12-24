"""Paired frozen drive interventions on sampled Table 5 test windows.

Run with the project environment: ../emg2pose/bin/python outputs/round1/decoder_drive_probe/run.py
"""
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

OUT = Path(__file__).resolve().parent
RUNS = OUT.parent
PROJECT = RUNS.parents[1]
RUN_DIRS = {"B": RUNS/"b_gru1", "B+C": RUNS/"bc_gru1_lr3e-4"}
REF = RUN_DIRS["B"]/"test_5s_table5"
sys.path[:0] = [str(PROJECT), str(REF)]
from emg2pose.data import WindowedEmgDataset
from emg2pose_hand.training import HandModule

DATA = Path(json.loads((RUN_DIRS["B"]/"config.json").read_text())["data"]["root"])
GROUPS = ("user", "stage", "user_stage")
SEED = 20261209
FILES_PER_GROUP = 80
MODES = ("0", "0.5", "1", "2", "2_clipped", "constant_mean")


def read_json(path):
    return json.loads(path.read_text())


def dump_csv(name, rows):
    with (OUT/name).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sample():
    rng = np.random.default_rng(SEED)
    ref = read_json(REF/"comparison.json")
    assert digest(DATA/"metadata.csv") == ref["metadata_sha256"]
    key = hashlib.sha256((ref["sha256"]+ref["metadata_sha256"]+ref["protocol"]).encode()).hexdigest()
    with (DATA/"metadata.csv").open() as f:
        metadata = [r for r in csv.DictReader(f) if r["split"] == "test"]
    pool = {g: [] for g in GROUPS}
    for i, row in enumerate(metadata):
        cached = read_json(REF/key/f"{i:04d}.json")
        assert row["filename"] == cached["filename"]
        if cached["windows"]:
            pool[row["generalization"]].append((row, cached["windows"]))
    selected = []
    for group, entries in pool.items():
        for index in rng.choice(len(entries), FILES_PER_GROUP, replace=False):
            row, count = entries[index]
            selected.append(dict(group=group, user=row["user"], filename=row["filename"],
                                 expected=count, indices=sorted(rng.choice(count, min(2,count), replace=False))))
    return selected


def batches(selected):
    items = []
    for row in selected:
        ds = WindowedEmgDataset(DATA/(row["filename"]+".hdf5"), window_length=11790,
                                stride=None, padding=(0,0), jitter=False, skip_ik_failures=True, use_cache=False)
        assert len(ds) == row["expected"]
        with ds.session as session:
            for index in row["indices"]:
                s = int(ds.windows[index][0])
                raw = session.timeseries[s:s+11790]
                assert session.no_ik_failure[s+1790:s+11790].all()
                info = dict(group=row["group"], user=row["user"], filename=row["filename"], start=s)
                # 399 samples of history precede the first anchor. Last anchor is at 11770.
                items.append((info, raw["emg"][1391:11771], raw["joint_angles"][1790::20]))
        if len(items) >= 8:
            yield items
            items = []
    if items:
        yield items


def fit_regression(parts, users):
    # SVD-based least squares in float64, centering predictors and target to fit an intercept.
    data = np.concatenate(parts).astype(np.float64)
    folds = np.arange(len(set(users))) % 5
    rng = np.random.default_rng(SEED)
    rng.shuffle(folds)
    by_user = dict(zip(sorted(set(users)), folds))
    fold_rows = np.repeat([by_user[u] for u in users], 499)
    x, y = data[:,:60], data[:,60:]
    def fit(x0, y0):
        mu, sd = x0.mean(axis=0), x0.std(axis=0)
        centered = (x0-mu)/sd
        bias = y0.mean(axis=0)
        w, _, rank, svals = np.linalg.lstsq(centered, y0-bias, rcond=None)
        assert rank == x0.shape[1]
        return w, sd, mu, bias, svals
    w, sd, _, _, sv = fit(x, y)
    def norms(w):
        q, u = map(float, (np.linalg.norm(w[:20]), np.linalg.norm(w[20:])))
        return {"Wq_F": q, "Wu_F": u, "ratio": u/q}
    errors = {}
    for dim, label in [(20,"q_only"), (60,"q_and_u")]:
        total = 0.
        for i in range(5):
            train = fold_rows != i
            w1, sd1, mu, bias, _ = fit(x[train,:dim], y[train])
            guess = ((x[~train,:dim]-mu)/sd1) @ w1 + bias
            total += np.abs(guess-y[~train]).sum()
        errors[label] = float(np.rad2deg(total/y.size))
    return dict(transitions=len(y), users=len(by_user), raw=norms(w/sd[:,None]),
                standardized_inputs=norms(w), standardized_design_condition=float(sv[0]/sv[-1]),
                out_of_user_5fold_MAE_deg=errors,
                persistence_MAE_deg=float(np.rad2deg(np.abs(y-x[:,:20]).mean())))


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    # Match the float32 precision of the archived evaluation.
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    selected = sample()
    models, checkpoints = {}, {}
    for name, directory in RUN_DIRS.items():
        path = directory/"checkpoints/best.ckpt"
        sha = digest(path)
        assert sha == read_json(directory/"test_5s_table5/comparison.json")["sha256"]
        module = HandModule.load_from_checkpoint(str(path), map_location="cpu")
        model = module.model.requires_grad_(False).eval().cuda()
        assert model.decoder_type == "gru" and model.num_drives == 40 and model.dt == .01
        models[name] = (model, *[np.array(module.stats[k], np.float32) for k in ("mean","std")])
        checkpoints[name] = dict(path=str(path), sha256=sha)
    rows, windows, users = [], [], []
    parts = {key: [] for key in models}
    for batch_index, items in enumerate(batches(selected)):
        infos, emg, targets = zip(*items)
        windows.extend(infos)
        users.extend(i["user"] for i in infos)
        truth = torch.as_tensor(np.stack(targets), dtype=torch.float32, device="cuda")
        pose = truth[:,0].contiguous()
        assert truth.shape == (len(items),500,20)
        for name, (model, mean, std) in models.items():
            x = np.ascontiguousarray(((np.stack(emg)-mean)/std).transpose(0,2,1), dtype=np.float32)
            base = model(torch.from_numpy(x).cuda(), pose)
            u, original = base["activations"], base["angles"]
            feeds = [u*0, .5*u, u, 2*u, (2*u).clamp(max=1),
                     u[:,:-1].mean(dim=1, keepdim=True).expand_as(u)]
            # Evaluate through the same GRU with independently initialized states.
            replay = model.decoder(torch.cat(feeds), pose.repeat(len(feeds),1), dt=model.dt)["angles"]
            branches = dict(zip(MODES, replay.split(len(items))))
            torch.testing.assert_close(branches["1"], original, atol=2e-4, rtol=1e-4)
            parts[name].append(torch.cat((original[:,:-1],u[:,:-1],original[:,1:]), dim=2)
                               .reshape(-1,80).cpu().numpy())
            def per_window(diff):
                return diff[:,1:].abs().rad2deg().mean(dim=(1,2)).tolist()
            gap = per_window(branches["0"]-branches["2"])
            outside = (2*u[:,:-1]>1).float().mean(dim=(1,2)).tolist()
            for mode, branch in branches.items():
                gt_error = per_window(branch-truth)
                shift = per_window(branch-original)
                for j, info in enumerate(infos):
                    rows.append(dict(**info, model=name, mode=mode, mae_deg=gt_error[j],
                                     shift_from_1_deg=shift[j], gap_0_vs_2_deg=gap[j],
                                     fraction_double_above_1=outside[j]))
        if batch_index % 10 == 0:
            print(f"Scored {len(windows)} paired windows", flush=True)
    dump_csv("windows.csv", windows)
    dump_csv("metrics_by_window.csv", rows)
    metrics = {}
    for name in models:
        metrics[name] = {}
        for group in ("all", *GROUPS):
            subset = [r for r in rows if r["model"]==name and (group=="all" or r["group"]==group)]
            def avg(rows, key):
                return float(np.mean([r[key] for r in rows]))
            original = [r for r in subset if r["mode"]=="1"]
            gap = [r["gap_0_vs_2_deg"] for r in original]
            metrics[name][group] = dict(windows=len(original), users=len({r["user"] for r in original}),
                    modes={m:{k:avg([r for r in subset if r["mode"]==m],k)
                              for k in ("mae_deg","shift_from_1_deg")} for m in MODES},
                    gap_0_vs_2_deg=float(np.mean(gap)), gap_0_vs_2_p10_median_p90_deg=np.percentile(gap,[10,50,90]).tolist(),
                    fraction_double_above_1=avg(original,"fraction_double_above_1"))
    result = dict(seed=SEED, files=len(selected), windows=len(windows), users=len(set(users)),
                  checkpoints=checkpoints, protocol="At most 2 random valid Table 5 windows per sampled test file; 80 files per group. 100 Hz, native angles, exclude q0. Equal window weight. Fixed true q0, zero h0. Constant_mean holds each channel at its within-window mean of the 499 applied drives.",
                  metrics=metrics, regression={name:fit_regression(p,users) for name,p in parts.items()})
    (OUT/"results.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
    print("Saved", OUT/"results.json", flush=True)


if __name__ == "__main__":
    main()
