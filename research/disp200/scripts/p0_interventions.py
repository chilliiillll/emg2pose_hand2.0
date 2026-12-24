"""Paired pose and drive interventions on a frozen B-match decoder."""
import math

import numpy as np
from scipy.spatial import cKDTree
import torch

from emg2pose_hand.constants import JOINT_NAMES
from scripts._rollout import load_model
from scripts.p0_common import FAST, FLEXION, HORIZON, SEED, grouped, motion, recordings, step


def events(args, lookahead, spacing):
    for entry, runs in recordings(args, {"score"}, hidden=True):
        for drive, truth, gru, hidden in runs:
            starts = np.arange(10, len(truth) - max(lookahead, HORIZON), spacing)
            strata, deltas = motion(truth, starts)
            for start, stratum, delta in zip(starts, strata, deltas):
                yield entry["filename"], stratum, delta, (
                    drive[start:start+lookahead], truth[start:start+lookahead+1],
                    gru[start], hidden[start],
                )


def tensor(array, device):
    return torch.from_numpy(np.asarray(array)).to(device)


@torch.inference_mode()
def perturb(args):
    model, _ = load_model(args.checkpoint, args.device)
    rng = np.random.default_rng(SEED)
    horizons = (10, 50, 100, 300)
    samples = list(events(args, 300, 100))
    rows = []
    for offset in range(0, len(samples), 48):
        batch = samples[offset:offset+48]
        drives, truth, poses, states = map(np.stack, zip(*(event[3] for event in batch)))
        joints = rng.choice(FLEXION, size=len(batch))
        select = torch.arange(len(batch), device=args.device)
        joint = tensor(joints, args.device)
        pose = tensor(poses, args.device)
        plus, minus = pose.clone(), pose.clone()
        plus[select, joint] += math.radians(5)
        minus[select, joint] -= math.radians(5)
        pose = torch.cat([pose, plus, minus])
        state = tensor(states, args.device).repeat(3, 1)
        truth = tensor(truth, args.device)
        for t, drive in enumerate(tensor(drives, args.device).unbind(dim=1), 1):
            pose, state = step(model.decoder, drive.repeat(3, 1), pose, state)
            if t not in horizons:
                continue
            control, *modified = pose.chunk(3)
            baseline = (control - truth[:, t]).abs().mean(dim=1).rad2deg()
            for sign, changed in zip((5, -5), modified):
                gap = (changed - control).abs().rad2deg()
                target_gap = gap[select, joint]
                non_target = (gap.sum(dim=1) - target_gap) / (gap.shape[1] - 1)
                error = (changed - truth[:, t]).abs().mean(dim=1).rad2deg()
                metrics = torch.stack([target_gap, non_target, baseline, error, error - baseline], dim=1)
                for event, joint_id, scores in zip(batch, joints, metrics.cpu().tolist()):
                    rows.append(dict(file=event[0], motion=event[1], sign_deg=sign, horizon_s=t/100,
                                     joint=JOINT_NAMES[joint_id], **dict(zip(
                                         ("joint_gap_deg", "other_gap_deg", "control_mae_deg",
                                          "perturbed_mae_deg", "paired_delta_deg"), scores))))
    if not rows:
        raise ValueError("No valid three-second intervention windows")
    keys = ("joint_gap_deg", "other_gap_deg", "control_mae_deg", "perturbed_mae_deg", "paired_delta_deg")
    return dict(events=len(samples), summaries=grouped(rows, ("motion", "sign_deg", "horizon_s"), keys),
                rows=rows)


@torch.inference_mode()
def swap(args):
    model, _ = load_model(args.checkpoint, args.device)
    rng = np.random.default_rng(SEED)
    candidates = list(events(args, HORIZON, 50))
    holds = [event for event in candidates if event[1] == "hold"]
    # Positive flexion is the angle convention. Extension decreases these angles.
    donors = [event for event in candidates if event[2][FLEXION].min() <= -FAST]
    if not holds or not donors:
        raise ValueError("Drive swap needs holding and extension events")
    # Match incoming drives to the actual shared GRU starting pose.
    donor_poses = np.stack([event[3][1][0] for event in donors])
    tree = cKDTree(donor_poses)
    distance_limit = math.radians(15) * math.sqrt(len(JOINT_NAMES))
    pairs = []
    for donor in donors:
        joint = int(FLEXION[np.argmin(donor[2][FLEXION])])
        # Find receivers whose model pose matches the donor ground-truth pose.
        # Receiver hold drift is thus included in the matching criterion.
        pairs.append((joint, donor))
    matches = []
    for hold in holds:
        distances, indices = tree.query(hold[3][2], k=np.arange(1, min(32, len(donors))+1),
                                        distance_upper_bound=distance_limit)
        for distance, index in zip(distances, indices):
            if index < len(pairs) and hold[0] != pairs[index][1][0]:
                joint, donor = pairs[index]
                matches.append((hold, donor, joint, math.degrees(distance/math.sqrt(len(JOINT_NAMES)))))
                break
    if not matches:
        raise ValueError("No matched hold and extension pairs within 15 degrees RMSE")
    rows = []
    channels = []
    for offset in range(0, len(matches), 128):
        batch = matches[offset:offset+128]
        own, truth, pose, state = map(np.stack, zip(*(pair[0][3] for pair in batch)))
        donor_drive = np.stack([pair[1][3][0] for pair in batch])
        shuffled = np.stack([d[rng.permutation(len(d))] for d in donor_drive])
        condition_names = ("self_swap", "donor", "shuffled")
        u = tensor(np.concatenate((own, own, donor_drive, shuffled)), args.device)
        state = tensor(state, args.device)
        pose = tensor(pose, args.device)
        truth = tensor(truth, args.device)
        indices = torch.arange(len(batch), device=args.device)
        joints = tensor([pair[2] for pair in batch], args.device)
        hidden = state.repeat(4, 1)
        reference = pose
        for t in range(HORIZON):
            pred, hidden = step(model.decoder, u[:, t], reference.repeat(4, 1), hidden)
            control, *conditions = pred.chunk(4)
            for name, changed in zip(condition_names, conditions):
                delta = (changed - control).rad2deg()
                target = delta[indices, joints]
                other = (delta.abs().sum(1) - target.abs()) / (delta.shape[1] - 1)
                measured = torch.stack((target, (target < 0).float(), other), dim=1).cpu().tolist()
                for pair, values in zip(batch, measured):
                    rows.append(dict(file=pair[0][0], donor_file=pair[1][0], joint=JOINT_NAMES[pair[2]],
                                     pose_rmse_deg=pair[3], condition=name, horizon_ms=(t+1)*10,
                                     target_delta_deg=values[0], extension_hit=values[1], other_mae_deg=values[2]))
            # Use the same reference pose for all branches after the first step.
            reference = truth[:, t+1]
        first = tensor(own[:, 0], args.device)
        baseline, _ = step(model.decoder, first, pose, state)
        for channel in range(first.shape[1]):
            for gain in (0.5, 1.5):
                modified = first.clone()
                modified[:, channel] = (modified[:, channel] * gain).clamp(0, 1)
                changed, _ = step(model.decoder, modified, pose, state)
                delta = (changed - baseline).rad2deg()
                target = delta[indices, joints]
                other = (delta.abs().sum(1) - target.abs()) / (delta.shape[1] - 1)
                for pair, values in zip(batch, torch.stack((target, other), dim=1).cpu().tolist()):
                    channels.append(dict(file=pair[0][0], channel=channel, gain=gain,
                                         target_delta_deg=values[0], other_mae_deg=values[1]))
    return dict(pairs=len(matches), hold_candidates=len(holds), donor_candidates=len(donors),
                max_pose_rmse_deg=15, extension_convention="negative flexion displacement",
                reference="shared cached GRU pose initially, shared true pose after one step",
                summaries=grouped(rows, ("condition", "horizon_ms"),
                                  ("target_delta_deg", "extension_hit", "other_mae_deg")),
                channel_scan=grouped(channels, ("channel", "gain"), ("target_delta_deg", "other_mae_deg")),
                rows=rows)
