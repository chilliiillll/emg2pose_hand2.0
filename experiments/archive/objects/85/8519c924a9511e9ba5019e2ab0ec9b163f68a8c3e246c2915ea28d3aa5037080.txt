"""P0.3 paired full-session rollouts and additive motion-error decomposition."""
import csv
import fcntl
import hashlib
import json
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
import numpy as np
import torch

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
from emg2pose_hand.constants import JOINT_NAMES
from emg2pose_hand.data import load_splits
from emg2pose_hand.evaluation import predict_session
from emg2pose_hand.training import HandModule

OUT = PROJECT / "outputs/plan_v2/phase0_long"
RUNS = PROJECT / "outputs/round1"
MODELS = ("q0", "B97", "BC88")
EXPERIMENTS = ("b_gru1", "bc_gru1_lr3e-4")
HORIZONS = (5, 10, 20, 30, 60)
STRATA = ("hold", "slow_extension", "fast_extension", "slow_flexion",
          "fast_flexion", "other_FE", "other_joints", "incomplete_block")
FLEX = np.array([name.endswith("_FE") for name in JOINT_NAMES])


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def save(path, obj):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(obj, allow_nan=False) + "\n")
    temp.replace(path)


def csv_save(name, rows):
    path = OUT / name
    temp = path.with_suffix(".tmp")
    with temp.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


def totals():
    return dict(errors=np.zeros(3), frames=np.zeros(1, dtype=np.int64),
                classes=np.zeros((len(STRATA), 3)), elements=np.zeros(len(STRATA), dtype=np.int64),
                hold_rates=np.zeros(5), hold_blocks=np.zeros(1, dtype=np.int64),
                horizons=np.zeros((2, 5, 3)), horizon_runs=np.zeros((2, 5), dtype=np.int64),
                horizon_sessions=np.zeros((2, 5), dtype=np.int64))


def measure_run(target, b, bc, timestamps, counts):
    # Keep full precision through the error accumulator to match AngleMetrics.
    q = np.rad2deg(target.astype(np.float64))
    pred = np.stack((np.broadcast_to(q[0], q.shape),
                     np.rad2deg(b.astype(np.float64)), np.rad2deg(bc.astype(np.float64))))
    errors = np.abs(pred[:, 1:] - q[None, 1:])
    n = errors.shape[1]
    counts["errors"] += errors.sum(axis=(1, 2))
    counts["frames"][0] += n
    for j, horizon in enumerate(HORIZONS):
        i = 100 * horizon
        if n >= i:
            binsum = errors[:, i-100:i].sum(axis=(1, 2))
            for cohort in range(2 if n >= 6000 else 1):
                counts["horizons"][cohort, j] += binsum
                counts["horizon_runs"][cohort, j] += 1
                counts["horizon_sessions"][cohort, j] = 1
    k = n // 20
    tail = n % 20
    if tail:
        counts["elements"][-1] += tail * q.shape[1]
        counts["classes"][-1] += errors[:, -tail:].sum(axis=(1, 2))
    if not k:
        return
    # A block spans [t,t+200ms]. Score only the 20 subsequent predictions.
    endpoints = np.arange(k + 1) * 20
    qf = q[:, FLEX]
    qblocks = qf[1:20*k+1].reshape(k, 20, -1)
    span = (np.maximum(qblocks.max(axis=1), qf[endpoints[:-1]]) -
            np.minimum(qblocks.min(axis=1), qf[endpoints[:-1]]))
    extension = qf[endpoints[:-1]] - qf[endpoints[1:]]
    hold = span <= 3
    masks = [hold, (~hold) & (extension > 3) & (extension < 20), (~hold) & (extension >= 20),
             (~hold) & (extension < -3) & (extension > -20), (~hold) & (extension <= -20)]
    masks.append(~np.logical_or.reduce(masks))
    blocksums = errors[:, :20*k].reshape(3, k, 20, -1).sum(axis=2)
    fe_sums = blocksums[:, :, FLEX]
    for idx, mask in enumerate(masks):
        counts["elements"][idx] += int(mask.sum()) * 20
        counts["classes"][idx] += fe_sums[:, mask].sum(axis=1)
    counts["elements"][-2] += int((~FLEX).sum()) * k * 20
    counts["classes"][-2] += blocksums[:, :, ~FLEX].sum(axis=(1, 2))
    seconds = np.diff(timestamps[endpoints])
    assert np.isfinite(seconds).all() and np.all(seconds > 0)
    displacement = np.diff(pred[:, endpoints][:, :, FLEX], axis=1)
    truth_disp = -extension
    counts["hold_blocks"][0] += int(hold.sum())
    # Report raw net speed and residual net speed for B/BC, alongside GT.
    rates = [np.abs(truth_disp), np.abs(displacement[1]), np.abs(displacement[2]),
             np.abs(displacement[1] - truth_disp), np.abs(displacement[2] - truth_disp)]
    counts["hold_rates"] += [(v / seconds[:, None])[hold].sum() for v in rates]


def score(i):
    path = CACHE / f"{i:05d}.json"
    record = RECORDS[i]
    if path.exists():
        row = json.loads(path.read_text())
        assert row["session"] == record.filename
        return row
    counts = totals()
    x, y = [predict_session(model, record.path, stats, device="cpu", chunk_steps=256)
            for model, stats in NETWORKS]
    assert (x is None) == (y is None)
    if x is not None:
        for key in ("target", "initialized", "run_id", "timestamps"):
            if not np.array_equal(x[key], y[key]):
                raise RuntimeError(f"Anchor mismatch for {record.filename}: {key}")
        split = np.flatnonzero(x["initialized"])
        assert split[0] == 0
        for lo, hi in zip(split, [*split[1:], len(x["target"])]):
            measure_run(x["target"][lo:hi], x["angles"][lo:hi], y["angles"][lo:hi],
                        x["timestamps"][lo:hi], counts)
    n = int(counts["frames"][0])
    assert n == REF[0][record.filename]["samples"] == REF[1][record.filename]["samples"]
    assert counts["elements"].sum() == n * 20
    np.testing.assert_allclose(counts["classes"].sum(axis=0), counts["errors"], atol=1e-5)
    diffs = ([float(counts["errors"][j+1]/(n*20) - ref[record.filename]["mae_deg"])
              for j, ref in enumerate(REF)] if n else [0, 0])
    row = dict(session=record.filename, group=record.generalization,
               reference_mae_diff_deg=diffs, **{k:v.tolist() for k,v in counts.items()})
    save(path, row)
    return row


def aggregate(rows, signature):
    total = totals()
    for row in rows:
        for k in total:
            total[k] += row[k]
    frames = int(total["frames"][0])
    assert frames == 31599444 and int(total["elements"].sum()) == frames * 20
    mae = total["errors"] / (frames*20)
    ref_mae = [sum(r["samples"] * r.get("mae_deg", 0) for r in ref.values())/frames for ref in REF]
    assert np.allclose(mae[1:], ref_mae, rtol=0, atol=.01), (mae, ref_mae)
    horizon_rows, motion_rows = [], []
    for cohort, subset in enumerate(("eligible_at_horizon", "same_runs_reaching_60s")):
        for j,t in enumerate(HORIZONS):
            runs = int(total["horizon_runs"][cohort,j])
            vals = total["horizons"][cohort,j] / (runs*100*20) if runs else [None]*3
            horizon_rows.append(dict(cohort=subset, horizon_s=t, records=int(total["horizon_sessions"][cohort,j]),
                                     valid_runs=runs, frames=100*runs, **dict(zip(MODELS, vals))))
    for j,name in enumerate(STRATA):
        count = int(total["elements"][j])
        errors = total["classes"][j]
        motion_rows.append(dict(motion=name, frame_joint_elements=count,
                                fraction_of_all=count/(20*frames),
                                **{m+"_mae":float(val/count) if count else None for m,val in zip(MODELS,errors)},
                                **{m+"_whole_hand_contribution":float(val/(20*frames)) for m,val in zip(MODELS,errors)}))
    csv_save("long_horizon.csv", horizon_rows)
    csv_save("long_motion.csv", motion_rows)
    csv_save("long_sessions.csv",[dict(session=r["session"],group=r["group"],frames=r["frames"][0],
             B97_minus_historical=r["reference_mae_diff_deg"][0],BC88_minus_historical=r["reference_mae_diff_deg"][1]) for r in rows])
    hold_n = int(total["hold_blocks"][0])
    rates = total["hold_rates"] / hold_n
    save(OUT/"long_summary.json",dict(signature=signature, recording_entries=len(rows),frames=frames,
         scored_sessions=sum(bool(r["frames"][0]) for r in rows), overall_mae_deg=dict(zip(MODELS,mae)),
         history_overall_mae_deg=dict(zip(MODELS[1:],ref_mae)),
         maximum_abs_session_reference_diff_deg=np.max(np.abs([r["reference_mae_diff_deg"] for r in rows]),axis=0).tolist(),
         hold_joint_blocks=hold_n, hold_deg_per_second=dict(truth=rates[0],q0=0.,B97=rates[1],BC88=rates[2],
            q0_residual=rates[0],B97_residual=rates[3],BC88_residual=rates[4]),
         protocol="100 Hz native output. True q0 once per contiguous valid run, initial frame excluded. At horizon H, score the last second (H-1,H] on the 100 Hz grid. All-eligible and common >=60s runs both reported.",
         strata="Complete nonoverlapping 200 ms blocks measure truth over both endpoints and score the following 20 frames per joint. FE range <=3deg is hold. Net extension/flexion magnitude >3 and <20deg is slow, >=20deg fast. Other FE, AA, and incomplete tails are exclusive residuals. Contributions sum to whole-hand MAE.",
         drift="Degree/s: block-weighted mean absolute endpoint displacement divided by actual elapsed time in true hold joint-blocks. Residual subtracts the corresponding true displacement before taking absolute value."))


def main():
    global CACHE, RECORDS, NETWORKS, REF
    OUT.mkdir(parents=True,exist_ok=True)
    guard = (OUT/"long.lock").open("a")
    fcntl.flock(guard,fcntl.LOCK_EX | fcntl.LOCK_NB)
    cfg = json.loads((RUNS/"b_gru1/config.json").read_text())
    data = Path(cfg["data"]["root"])
    RECORDS = load_splits(data,cfg["data"]["metadata_file"])["test"]
    assert len(RECORDS)==6167
    ckpts = [RUNS/r/"checkpoints/best.ckpt" for r in EXPERIMENTS]
    refs = [RUNS/r/"test_results.json" for r in EXPERIMENTS]
    hashes = {str(p):digest(p) for p in [Path(__file__),data/cfg["data"]["metadata_file"],*ckpts,*refs]}
    signature = hashlib.sha256(json.dumps(hashes,sort_keys=True).encode()).hexdigest()
    CACHE = OUT/("long_sessions_"+signature[:16])
    CACHE.mkdir(exist_ok=True)
    NETWORKS, REF = [], []
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    for c, r in zip(ckpts, refs):
        module = HandModule.load_from_checkpoint(str(c),map_location="cpu").eval()
        NETWORKS.append((module.model.requires_grad_(False),module.stats))
        REF.append({v["session"]:v for v in json.loads(r.read_text())["sessions"]})
    save(OUT/"long_manifest.json",dict(signature=signature,sha256=hashes,cache=CACHE.name,workers=4,pid=os.getpid()))
    # Shuffle recordings so an interrupted run still covers all groups.
    order = np.random.default_rng(20261209).permutation(len(RECORDS))
    results = []
    start = time.monotonic()
    with mp.get_context("fork").Pool(4) as pool:
        for row in pool.imap_unordered(score, order):
            results.append(row)
            n = len(results)
            if n==1 or n%10==0:
                state=dict(done=n,total=len(order),last_session=row["session"],
                           elapsed_s=round(time.monotonic()-start),pid=os.getpid())
                save(OUT/"long_progress.json", state)
                print(state,flush=True)
    aggregate(results,signature)
    save(OUT/"long_progress.json",dict(done=len(results),total=len(order),finished=True,
                                       elapsed_s=round(time.monotonic()-start),pid=os.getpid()))


if __name__ == "__main__":
    main()
