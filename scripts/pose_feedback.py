"""Compare free rollout, pose feedback, and onset resets of pose and GRU state."""
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from emg2pose_hand.constants import JOINT_NAMES
from emg2pose_hand.training import HandModule
from scripts.extension_amplitude import DT, FLEX, WIDTH

ARMS = ("A_free", "B_true_pose", "C_correct_onset", "D_zero_hidden", "E_correct_onset_zero_hidden")
PAIRS = ((ARMS[2], ARMS[0]), (ARMS[3], ARMS[0]), (ARMS[4], ARMS[2]))
PAIRED_METRICS = ("recovery", "remaining_steps_recovery", "remaining_steps_peak_speed_ratio",
                  "endpoint_mae_deg", "non_target_mae_deg", "non_target_endpoint_mae_deg")


def replay(decoder, drive, truth, starts):
    """Replay each continuous run and snapshot A's hidden state before each event."""
    poses = truth[0].expand(2, -1)
    hidden = truth.new_zeros(2, decoder.cell.hidden_size)
    predictions = [poses]
    snapshots = []
    for frame, activation in enumerate(drive[:-1]):
        if frame % WIDTH == 0 and frame <= starts[-1]:
            snapshots.append(hidden[0])
        inputs = torch.stack((poses[0], truth[frame]))
        expanded = activation.expand(2, -1)
        hidden = decoder.cell(torch.cat((expanded, inputs), dim=-1), hidden)
        poses = decoder.readout(hidden)
        if decoder.joint_qkv is not None:
            poses = poses + decoder.joint_qkv(hidden, inputs, expanded)
        predictions.append(poses)
    return torch.stack(predictions, dim=1), torch.stack(snapshots)


@torch.inference_mode()
def evaluate(directory, checkpoint):
    decoder = HandModule.load_from_checkpoint(checkpoint, map_location="cpu").model.decoder.eval()
    totals = defaultdict(lambda: defaultdict(lambda: [0, 0.0]))
    paired = []
    max_replay_error = 0.0
    files = sorted(directory.glob("*.npz"))
    if not files:
        raise ValueError(f"No predictions in {directory}")

    def add(arm, metric, values):
        entry = totals[arm][metric]
        entry[0] += values.size
        entry[1] += float(values.sum(dtype=np.float64))

    for file_index, path in enumerate(files, 1):
        if file_index % 25 == 0:
            print(f"Reading recording {file_index}/{len(files)}", file=sys.stderr, flush=True)
        file_differences = defaultdict(lambda: [0, 0.0])
        with np.load(path) as saved:
            limits = np.cumsum(np.r_[0, saved["lengths"]]).astype(int)
            if len(limits) == 1:
                continue
            truth_all, drive_all, baseline = (saved[key] for key in ("truth", "drive", "gru"))
            for left, right in zip(limits, limits[1:]):
                truth_np = truth_all[left:right]
                truth_deg = np.rad2deg(truth_np)
                starts = np.arange(0, len(truth_deg) - WIDTH, WIDTH)
                events, flex_joints = np.where(
                    (truth_deg[starts] - truth_deg[starts + WIDTH])[:, FLEX] >= 20
                )
                if not len(events):
                    continue
                joints = FLEX[flex_joints]
                indices = starts[:, None] + np.arange(WIDTH + 1)
                truth = torch.from_numpy(truth_np)
                drive = torch.from_numpy(drive_all[left:right])
                predictions, hidden = replay(decoder, drive, truth, starts)
                replay_error = (predictions[0] - torch.from_numpy(baseline[left:right])).abs().max()
                max_replay_error = max(max_replay_error, float(replay_error.rad2deg()))
                torch.testing.assert_close(predictions[0], torch.from_numpy(baseline[left:right]),
                                           atol=1e-4, rtol=1e-3)
                window_drive = drive[indices]
                corrected = decoder(window_drive, truth[starts], hidden=hidden)["angles"]
                reset_hidden = decoder(window_drive, predictions[0][starts])["angles"]
                reset_both = decoder(window_drive, truth[starts])["angles"]
                gold = truth_deg[indices]
                target = gold[events, :, joints]
                gold_delta = np.diff(target, axis=1)
                gold_peak = np.abs(gold_delta).max(axis=1) / DT
                amplitude = target[:, 0] - target[:, -1]
                active_windows, window_ids = np.unique(events, return_inverse=True)
                non_target = np.ones((active_windows.size, gold.shape[-1]), dtype=bool)
                non_target[window_ids, joints] = False
                scores = {}
                trajectories = (predictions[0][indices], predictions[1][indices],
                                corrected, reset_hidden, reset_both)
                for arm, poses in zip(ARMS, trajectories):
                    poses_deg = poses.rad2deg().numpy()
                    motion = poses_deg[events, :, joints]
                    if arm == "B_true_pose":
                        delta = motion[:, 1:] - target[:, :-1]
                    else:
                        delta = np.diff(motion, axis=1)
                    recovery = -delta.sum(axis=1) / amplitude
                    non_target_errors = np.abs(poses_deg[active_windows, 1:] - gold[active_windows, 1:])
                    non_target_errors = non_target_errors.transpose(0, 2, 1)[non_target]
                    scores[arm] = (recovery, -delta[:, 1:].sum(axis=1) / amplitude,
                                   (np.abs(delta[:, 1:]).max(axis=1) / DT) / gold_peak,
                                   np.abs(motion[:, -1] - target[:, -1]),
                                   non_target_errors, non_target_errors[:, -1])
                    for metric, values in zip(PAIRED_METRICS, scores[arm]):
                        add(arm, metric, values)
                    add(arm, "first_step_recovery", -delta[:, 0] / amplitude)
                    add(arm, "step_displacement_mae_deg", np.abs(delta - gold_delta))
                    add(arm, "first_step_displacement_mae_deg", np.abs(delta[:, 0] - gold_delta[:, 0]))
                    add(arm, "peak_speed_ratio", (np.abs(delta).max(axis=1) / DT) / gold_peak)
                    for joint in np.unique(joints):
                        add(arm, f"recovery_{JOINT_NAMES[joint]}", recovery[joints == joint])
                for left_arm, right_arm in PAIRS:
                    pair = f"{left_arm[0]}_minus_{right_arm[0]}"
                    for metric, left_values, right_values in zip(
                        PAIRED_METRICS, scores[left_arm], scores[right_arm]
                    ):
                        differences = left_values - right_values
                        entry = file_differences[pair, metric]
                        entry[0] += differences.size
                        entry[1] += differences.sum(dtype=np.float64)
        if file_differences:
            paired.append(file_differences)
    if not paired:
        raise ValueError("No P1 fast-extension events found")
    sampled = np.random.default_rng(42).integers(len(paired), size=(10000, len(paired)))
    comparisons = defaultdict(dict)
    for pair, metric in paired[0]:
        counts, sums = np.array([recording[pair, metric] for recording in paired]).T
        bootstrap = sums[sampled].sum(axis=1) / counts[sampled].sum(axis=1)
        comparisons[pair][metric] = {
            "mean": float(sums.sum() / counts.sum()),
            "recording_bootstrap_95_ci": np.quantile(bootstrap, [0.025, 0.975]).tolist(),
        }
    return {
        "recording_files": len(files),
        "recordings_with_events": len(paired),
        "events": totals[ARMS[0]]["recovery"][0],
        "window_ms": int(WIDTH * DT * 1000),
        "baseline_max_replay_error_deg": max_replay_error,
        "B_recovery_definition": "sum of signed one-step displacements relative to true input poses, divided by true signed net displacement",
        "remaining_steps_definition": "exclude the first predicted step; retain full-window true amplitude and peak speed as denominators",
        "non_target_definition": "all joints that do not meet the fast-extension criterion in each distinct event window, scored on predicted frames 1 through 20 or frame 20 for endpoint MAE",
        "C_minus_A_recovery": comparisons["C_minus_A"]["recovery"],
        "paired_differences": comparisons,
        "metrics": {arm: {name: {"count": n, "mean": value / n} for name, (n, value) in values.items()}
                    for arm, values in totals.items()},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("predictions", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    result = evaluate(args.predictions, args.checkpoint)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
