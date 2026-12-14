"""Recording-held-out ridge probes and closed-loop pose fusion."""
import numpy as np
import torch

from emg2pose_hand.constants import JOINT_NAMES
from scripts._rollout import load_model
from scripts.p0_common import ALPHAS, FLEXION, HOLD, FAST, HORIZON, grouped, motion, paired_ci, recordings, step

LAGS = 10
FIT_STRIDE = 5


def features(drive, truth, anchors, displacement):
    history = drive[anchors[:, None] - np.arange(LAGS, -1, -1)]
    history = history.reshape(len(anchors), (LAGS + 1) * drive.shape[1])
    if not displacement:
        return (history,)
    baseline = np.concatenate([truth[anchors], truth[anchors] - truth[anchors-1]], axis=1)
    return baseline, np.concatenate([baseline, history], axis=1), np.concatenate(
        [baseline, drive[anchors]], axis=1
    )


def examples(args, fold, displacement, stride):
    horizon = HORIZON if displacement else 1
    for entry, runs in recordings(args, {fold}):
        for drive, truth, gru in runs:
            anchors = np.arange(LAGS, len(truth) - horizon, stride)
            if len(anchors):
                target = truth[anchors + horizon]
                if displacement:
                    target = target - truth[anchors]
                yield entry, features(drive, truth, anchors, displacement), target, gru[anchors + horizon]


class Ridge:
    def __init__(self, design, target):
        self.center = design.mean(axis=0)
        self.scale = design.std(axis=0)
        self.scale[self.scale < 1e-8] = 1
        self.offset = target.mean(axis=0)
        x = (design - self.center) / self.scale
        cov = x.T @ x
        self.eigen, self.rotation = np.linalg.eigh(cov.astype(np.float64))
        self.projected = self.rotation.T @ (x.T @ (target - self.offset))

    def fit(self, alpha):
        coeff = self.rotation @ (self.projected / (self.eigen.clip(0) + alpha)[:, None])
        weights = coeff / self.scale[:, None]
        return weights.astype(np.float32), (self.offset - self.center @ weights).astype(np.float32)


def predict(design, model):
    weight, offset = model
    return design @ weight + offset


def fit_probes(args, displacement):
    batches = list(examples(args, "fit", displacement, FIT_STRIDE))
    if not batches:
        raise ValueError("No fitting frames with full causal history")
    target = np.concatenate([row[2] for row in batches])
    alternatives = [
        [ridge.fit(alpha) for alpha in ALPHAS]
        for column in zip(*(row[1] for row in batches))
        for ridge in [Ridge(np.concatenate(column), target)]
    ]
    scores = np.zeros((len(alternatives), len(ALPHAS)), dtype=np.float64)
    frames = 0
    for _, columns, target, _ in examples(args, "tune", displacement, FIT_STRIDE):
        frames += len(target)
        for i, (design, models) in enumerate(zip(columns, alternatives)):
            for j, model in enumerate(models):
                scores[i, j] += np.abs(predict(design, model) - target).sum(dtype=np.float64)
    if not frames:
        raise ValueError("No tuning frames with full causal history")
    best = scores.argmin(axis=1)
    return [alternatives[i][j] for i, j in enumerate(best)], [ALPHAS[j] for j in best]


def category_masks(truth, anchors):
    strata, delta = motion(truth, anchors)
    return {
        "all": np.ones(len(anchors), dtype=bool),
        "hold": strata == "hold",
        "slow": strata == "slow",
        "fast_extension": delta[:, FLEXION].min(axis=1) <= -FAST,
        "fast_flexion": delta[:, FLEXION].max(axis=1) >= FAST,
    }


def extend_sums(groups, masks, errors):
    for group, mask in masks.items():
        if mask.any():
            selected = errors[mask]
            count, sums = groups.get(group, (0, 0))
            groups[group] = (count + len(selected), sums + selected.sum(axis=0, dtype=np.float64))


def motion_probe(args):
    models, alphas = fit_probes(args, True)
    names = ("pose_velocity", "pose_velocity_drive_history", "pose_velocity_current_drive")
    rows = []
    count = 0
    truth_sum = np.zeros(len(JOINT_NAMES))
    truth_square = truth_sum.copy()
    residual_square = np.zeros((len(names), len(JOINT_NAMES)))
    for entry, runs in recordings(args, {"score"}):
        totals = {}
        for drive, truth, _ in runs:
            anchors = np.arange(LAGS, len(truth) - HORIZON)
            if not len(anchors):
                continue
            design = features(drive, truth, anchors, True)
            target = truth[anchors+HORIZON] - truth[anchors]
            errors = np.stack([predict(x, model) - target for x, model in zip(design, models)], axis=1)
            count += len(target)
            truth_sum += target.sum(axis=0, dtype=np.float64)
            truth_square += np.square(target).sum(axis=0, dtype=np.float64)
            residual_square += np.square(errors).sum(axis=0, dtype=np.float64)
            extend_sums(totals, category_masks(truth, anchors), np.rad2deg(np.abs(errors)).mean(axis=2))
        for group, (frames, sums) in totals.items():
            means = sums / frames
            rows.append(dict(file=entry["filename"], motion=group, frames=frames, **dict(zip(names, means)),
                             history_gain=means[0]-means[1], current_gain=means[0]-means[2]))
    if not count:
        raise ValueError("No scored P0.1 frames")
    variance = truth_square - truth_sum**2/count
    r2 = {name: {joint: float(1 - error / var) if var > 0 else None
                 for joint, error, var in zip(JOINT_NAMES, residual_square[i], variance)}
          for i, name in enumerate(names)}
    return dict(target_ms=100, ridge_alpha=dict(zip(names, alphas)), scored_frames=count, joint_r2=r2,
                summaries=grouped(rows, ("motion",), (*names, "history_gain", "current_gain")), rows=rows)


@torch.inference_mode()
def closed_loop(model, cache, independent, weight, device):
    order = sorted(range(len(cache)), key=lambda i: len(cache[i][1]))
    result = [None] * len(cache)
    for offset in range(0, len(order), 32):
        group = order[offset:offset+32]
        length = max(len(cache[i][1]) for i in group)
        drive = np.zeros((len(group), length, cache[group[0]][0].shape[1]), dtype=np.float32)
        aux = np.zeros((len(group), length, len(JOINT_NAMES)), dtype=np.float32)
        for j, i in enumerate(group):
            drive[j, :len(cache[i][0])] = cache[i][0]
            aux[j, LAGS+1:len(cache[i][0])] = independent[i]
        pose = torch.as_tensor(np.stack([cache[i][1][0] for i in group]), device=device)
        hidden = pose.new_zeros((len(group), model.decoder.cell.hidden_size))
        control_pose, control_hidden = pose, hidden
        drives = torch.from_numpy(drive).to(device)
        auxiliary = torch.from_numpy(aux).to(device)
        poses = [pose]
        controls = [control_pose]
        for t in range(length-1):
            control_pose, control_hidden = step(model.decoder, drives[:, t], control_pose, control_hidden)
            pose, hidden = step(model.decoder, drives[:, t], pose, hidden)
            if t >= LAGS:
                pose = pose.lerp(auxiliary[:, t+1], weight)
            controls.append(control_pose)
            poses.append(pose)
        predicted = torch.stack(poses, dim=1).cpu().numpy()
        baseline = torch.stack(controls, dim=1).cpu().numpy()
        for j, i in enumerate(group):
            n = len(cache[i][0])
            result[i] = (baseline[j, :n], predicted[j, :n])
    return result


def pose_probe(args):
    models, alphas = fit_probes(args, False)
    ridge = models[0]
    weights = np.linspace(0, 1, 21)
    tuning_errors = np.zeros_like(weights)
    gru_errors = []
    for _, (design,), target, gru in examples(args, "tune", False, FIT_STRIDE):
        independent = predict(design, ridge)
        gru_errors.append(np.rad2deg(np.abs(gru-target)).mean(axis=1))
        for i, weight in enumerate(weights):
            tuning_errors[i] += np.abs((1-weight)*gru + weight*independent - target).sum(dtype=np.float64)
    threshold = float(np.quantile(np.concatenate(gru_errors), 0.90))
    weight = float(weights[tuning_errors.argmin()])
    model, _ = load_model(args.checkpoint, args.device)
    names = ("gru", "independent", "offline_fusion", "closed_loop_gru", "closed_loop_fusion")
    rows = []
    correlations = []
    for entry, runs in recordings(args, {"score"}):
        runs = [run for run in runs if len(run[0]) > LAGS+1]
        if not runs:
            continue
        independent = [predict(features(u, q, np.arange(LAGS, len(q)-1), False)[0], ridge)
                       for u, q, _ in runs]
        trajectories = closed_loop(model, runs, independent, weight, args.device)
        totals = {}
        fast_motion = {}
        err_pairs = []
        for (_, truth, gru), aux, (control, fused) in zip(runs, independent, trajectories):
            predictions = np.stack([gru[LAGS+1:], aux, (1-weight)*gru[LAGS+1:] + weight*aux,
                                    control[LAGS+1:], fused[LAGS+1:]], axis=1)
            errors = predictions - truth[LAGS+1:, None]
            mae = np.rad2deg(np.abs(errors)).mean(axis=2)
            err_pairs.append(errors[:, :2])
            frames = np.arange(LAGS+1, len(gru))
            masks = {
                "all": np.ones(len(frames), dtype=bool),
                "gru_high_error": mae[:, 0] >= threshold,
                "0_to_1s": frames < 100, "1_to_3s": (frames >= 100) & (frames < 300),
                "3_to_5s": (frames >= 300) & (frames < 500), "over_5s": frames >= 500,
            }
            valid = frames < len(truth)-HORIZON
            movement = category_masks(truth, frames[valid])
            for label in ("hold", "fast_extension"):
                masks[label] = np.pad(movement[label], (0, len(frames)-valid.sum()))
            independent_win = (mae[:, 1] < mae[:, 0]).astype(float)
            extend_sums(totals, masks, np.column_stack((mae, independent_win)))
            if len(frames) > HORIZON:
                _, delta = motion(truth, frames[valid])
                extension = movement["fast_extension"]
                target_joint = FLEXION[np.argmin(delta[:, FLEXION], axis=1)]
                idx = np.arange(len(delta))
                pred_delta = np.rad2deg(predictions[HORIZON:] - predictions[:-HORIZON])
                amplitude_error = np.abs(pred_delta[idx, :, target_joint] - delta[idx, target_joint, None])
                extend_sums(fast_motion, {"fast_extension": extension}, amplitude_error)
        pair = np.concatenate(err_pairs, axis=0).astype(np.float64)
        pair -= pair.mean(axis=0)
        norm = np.sqrt(np.square(pair).sum(axis=0).prod(axis=0))
        correlations.append((pair[:, 0] * pair[:, 1]).sum(axis=0) / np.where(norm > 0, norm, np.nan))
        for metric, groups in (("pose_mae_deg", totals), ("extension_100ms_delta_mae_deg", fast_motion)):
            for segment, (frames, sums) in groups.items():
                vals = sums / frames
                row = dict(file=entry["filename"], metric=metric, segment=segment, frames=frames,
                           **dict(zip(names, vals)), offline_gain=vals[0]-vals[2], closed_loop_gain=vals[3]-vals[4])
                if metric == "pose_mae_deg":
                    row["independent_wins_fraction"] = vals[5]
                rows.append(row)
    if not rows:
        raise ValueError("No scored P0.4 runs")
    metrics = (*names, "offline_gain", "closed_loop_gain")
    pose_rows = [row for row in rows if row["metric"] == "pose_mae_deg"]
    displacement_rows = [row for row in rows if row["metric"] != "pose_mae_deg"]
    return dict(target_ms=10, ridge_alpha=alphas[0], independent_weight=weight,
                gru_high_error_threshold_deg=threshold,
                signed_residual_correlation={joint: paired_ci([r[i] for r in correlations if np.isfinite(r[i])])
                                             for i, joint in enumerate(JOINT_NAMES)},
                pose_summaries=grouped(pose_rows, ("segment",), (*metrics, "independent_wins_fraction")),
                extension_amplitude_summaries=grouped(displacement_rows, ("segment",), metrics), rows=rows)
