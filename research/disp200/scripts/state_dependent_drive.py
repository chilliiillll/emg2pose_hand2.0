"""Compare identical extension drive across matched natural decoder states."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from emg2pose_hand.constants import JOINT_NAMES
from emg2pose_hand.training import HandModule

JOINT = next(i for i, name in enumerate(JOINT_NAMES) if "INDEX" in name.upper() and name.endswith("_FE"))
OTHER = np.arange(len(JOINT_NAMES)) != JOINT
TARGETS = (20, 45, 70)
STEPS = 20


def load_runs(directory, arm):
    for path in sorted(directory.glob("*.npz")):
        with np.load(path) as saved:
            cursor = 0
            for length in saved["lengths"]:
                if length >= STEPS + 2:
                    section = slice(cursor, cursor + length)
                    yield path.name, cursor, saved["truth"][section], saved[arm][section]
                cursor += int(length)


@torch.inference_mode()
def evaluate(directory, checkpoint, arm, device):
    decoder = HandModule.load_from_checkpoint(checkpoint, map_location="cpu").model.decoder.eval().to(device)
    return evaluate_decoder(directory, decoder, arm, device)


@torch.inference_mode()
def evaluate_decoder(directory, decoder, arm, device, key=None):
    runs = []
    donors = []
    candidates = {target: [] for target in TARGETS}
    for index, (filename, offset, truth, poses) in enumerate(load_runs(directory, key or arm)):
        runs.append((filename, offset, len(poses)))
        degrees = np.rad2deg(poses)
        for frame in range(STEPS, len(poses) - STEPS, STEPS):
            extension = np.rad2deg(truth[frame, JOINT] - truth[frame + STEPS, JOINT])
            if extension >= 20:
                donors.append((extension, index, frame, degrees[frame].copy()))
            for target in TARGETS:
                if abs(degrees[frame, JOINT] - target) <= 5:
                    candidates[target].append((index, frame, degrees[frame].copy()))
    candidate_poses = {
        target: np.asarray([pose[OTHER] for _, _, pose in entries])
        for target, entries in candidates.items()
    }
    candidate_files = {
        target: np.asarray([runs[index][0] for index, _, _ in entries])
        for target, entries in candidates.items()
    }
    groups = []
    used = set()
    for _, donor_index, donor_frame, reference in sorted(donors, key=lambda row: row[:3], reverse=True):
        donor_file = runs[donor_index][0]
        if donor_file in used:
            continue
        matched = []
        for target in TARGETS:
            if not candidates[target]:
                break
            distances = np.sqrt(np.mean((candidate_poses[target] - reference[OTHER]) ** 2, axis=1))
            eligible = ~np.isin(candidate_files[target], list(used | {donor_file, *(
                runs[index][0] for _, index, _ in matched
            )}))
            distances[~eligible] = np.inf
            best = int(np.argmin(distances))
            if distances[best] > 12:
                break
            index, frame, _ = candidates[target][best]
            matched.append((float(distances[best]), index, frame))
        if len(matched) != len(TARGETS):
            continue
        donor_start = runs[donor_index][1] + donor_frame
        with np.load(directory / donor_file) as saved:
            donor = saved["drive"][donor_start:donor_start + STEPS + 1].copy()
        rows = []
        for target, (distance, index, frame) in zip(TARGETS, matched):
            filename, offset, _ = runs[index]
            with np.load(directory / filename) as saved:
                drive = saved["drive"][offset:offset + frame + STEPS + 1].copy()
                truth = saved["truth"][offset:offset + 1].copy()
                pose = saved[key or arm][offset + frame:offset + frame + 1].copy()
            u = torch.from_numpy(drive).to(device)[None]
            q0 = torch.from_numpy(truth[:1]).to(device)
            prefix = decoder(u[:, :frame + 1], q0)
            q = prefix["angles"][:, -1]
            torch.testing.assert_close(q.cpu(), torch.from_numpy(pose), rtol=1e-3, atol=1e-4)
            state = {"hidden": prefix["final_hidden"].expand(2, -1)}
            if arm == "gpm":
                state["drive_history"] = prefix["final_drive_history"].expand(2, -1, -1)
            pair = torch.stack((u[0, frame:frame + STEPS + 1], torch.from_numpy(donor).to(device)))
            response = decoder(pair, q.expand(2, -1), prefix["velocities"][:, -1].expand(2, -1), **state)
            delta = (response["angles"] - q[:, None]).rad2deg().cpu().numpy()
            effect = delta[1] - delta[0]
            rows.append(dict(target_deg=target, initial_deg=float(q[0, JOINT].rad2deg()), recording=filename,
                             frame=offset + frame, other_pose_rmse_deg=distance,
                             own_target_trajectory_deg=delta[0, :, JOINT].tolist(),
                             shared_target_trajectory_deg=delta[1, :, JOINT].tolist(),
                             shared_extends=bool(delta[1, -1, JOINT] < 0),
                             added_target_deg=float(effect[-1, JOINT]),
                             other_joint_effect_deg=dict(zip(np.asarray(JOINT_NAMES)[OTHER],
                                                             effect[-1, OTHER].tolist()))))
        groups.append(dict(donor_recording=donor_file, donor_frame=runs[donor_index][1] + donor_frame, states=rows))
        used.update([donor_file, *(row["recording"] for row in rows)])
        if len(groups) == 8:
            break
    return groups


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("predictions", type=Path)
    parser.add_argument("gru", type=Path)
    parser.add_argument("gpm", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    torch.set_num_threads(1)
    result = {arm: evaluate(args.predictions, getattr(args, arm), arm, args.device) for arm in ("gru", "gpm")}
    args.output.write_text(json.dumps(dict(joint=JOINT_NAMES[JOINT], groups=result), indent=2, allow_nan=False) + "\n")
