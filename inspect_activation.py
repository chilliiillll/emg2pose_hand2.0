"""Replay a saved CNN-GRU session while briefly attenuating one activation channel."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from emg2pose_hand.constants import JOINT_NAMES


@torch.inference_mode()
def compare_activation(model, prediction, *, run_id, channel, start, duration, factor):
    """Use the same saved activations and initial pose for both free rollouts."""
    if model.decoder_type != "gru":
        raise ValueError("This check requires a CNN-GRU checkpoint")
    run_ids = prediction["run_id"]
    selected = run_ids[0] if run_id is None else run_id
    indices = np.flatnonzero(run_ids == selected)
    if not indices.size or np.any(np.diff(indices) != 1):
        raise ValueError(f"Expected one contiguous segment with run ID {selected}")
    segment = slice(indices[0], indices[-1] + 1)
    initialized = prediction["initialized"][segment]
    if not initialized[0] or np.count_nonzero(initialized) != 1:
        raise ValueError("Expected exactly one initial pose at the start of the segment")
    device = next(model.parameters()).device
    activations = torch.from_numpy(prediction["activations"][segment]).to(device).unsqueeze(0)
    end = start + duration
    if start < 0 or duration <= 0 or end > len(indices) - 1:
        raise ValueError(f"The intervention must fit within the {len(indices) - 1} transitions of run {selected}")
    if not 0 <= channel < activations.shape[-1] or not 0 <= factor <= 1:
        raise ValueError("Choose a valid activation channel and a factor between 0 and 1")

    target = prediction["target"][segment]
    q0 = torch.from_numpy(target[:1]).to(device)
    decoder = model.decoder.eval()
    original = decoder(activations, q0, dt=model.dt)["angles"][0].cpu().numpy()
    if not np.allclose(original, prediction["angles"][segment], atol=1e-4, rtol=1e-4):
        raise ValueError("Replay disagrees with the saved trajectory. Use the checkpoint that produced the NPZ.")

    # Branch just before activation[start] is consumed. The overlapping last
    # activation of the prefix is reported by the decoder but does not advance it.
    prefix = decoder(activations[:, :start + 1], q0, dt=model.dt)
    changed = activations[:, start:].clone()
    changed[:, :duration, channel] *= factor
    suffix = decoder(changed, prefix["angles"][:, -1], hidden=prefix["final_hidden"], dt=model.dt)
    modified = np.concatenate((original[:start], suffix["angles"][0].cpu().numpy()))
    control = activations[0, :, channel].cpu().numpy()
    modified_control = control.copy()
    modified_control[start:end] *= factor
    timestamps = prediction["timestamps"][segment]
    return {
        "time": timestamps - timestamps[0],
        "control": control,
        "modified_control": modified_control,
        "original": original,
        "modified": modified,
        "target": target,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--prediction", required=True, type=Path, help="NPZ from evaluate.py --save-predictions")
    parser.add_argument("--run-id", type=int, help="Valid segment ID (default: first available)")
    parser.add_argument("--channel", required=True, type=int, help="Zero-based activation channel")
    parser.add_argument("--start", required=True, type=int, help="First affected activation frame, relative to segment start")
    parser.add_argument("--duration", required=True, type=int, help="Number of consecutive activation frames to change")
    parser.add_argument("--factor", default=0.5, type=float, help="Multiply the selected activation by this factor in [0, 1]")
    parser.add_argument("--joint", type=int, choices=range(len(JOINT_NAMES)), help="Joint to plot (default: largest peak response)")
    parser.add_argument("--output", type=Path, default=Path("intervention.png"))
    args = parser.parse_args()
    from emg2pose_hand.training import HandModule

    model = HandModule.load_from_checkpoint(str(args.checkpoint), map_location="cpu").model.eval()
    with np.load(args.prediction, allow_pickle=False) as prediction:
        result = compare_activation(model, prediction, run_id=args.run_id, channel=args.channel,
                                    start=args.start, duration=args.duration, factor=args.factor)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    difference = np.rad2deg(result["modified"] - result["original"])
    peak = np.abs(difference).max(axis=0)
    joint = int(peak.argmax()) if args.joint is None else args.joint
    time = result["time"]
    figure, axes = plt.subplots(3, 1, sharex=True, figsize=(10, 7))
    axes[0].step(time, result["control"], where="post", label="Original")
    axes[0].step(time, result["modified_control"], "--", where="post", label="Attenuated")
    axes[0].set_ylabel(f"Activation {args.channel}")
    for key, label in (("target", "Reference"), ("original", "Original"), ("modified", "Intervention")):
        axes[1].plot(time, np.rad2deg(result[key][:, joint]), label=label)
    axes[1].set_ylabel(f"{JOINT_NAMES[joint]} (deg)")
    axes[2].plot(time, difference[:, joint], label="Intervention minus original")
    axes[2].set_ylabel("Change (deg)")
    axes[2].set_xlabel("Time from segment start (s)")
    for axis in axes:
        axis.axvspan(time[args.start], time[args.start + args.duration], color="grey", alpha=0.15)
        axis.legend()
    figure.tight_layout()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.output)
    plt.close(figure)
    for index in np.argsort(-peak)[:3]:
        print(f"{JOINT_NAMES[index]}: peak absolute change {peak[index]:.4f} deg")
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
