"""Replay a recurrent decoder session while attenuating one encoder output before the body decoder."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from emg2pose_hand.constants import JOINT_NAMES


@torch.inference_mode()
def compare_activation(model, prediction, *, run_id, channel, start, duration, factor):
    """Change one encoder output, carrying all pre-intervention state into the branch."""
    has_memory = model.decoder_type == "gru_activation_memory"
    if model.decoder_type not in ("gru", "gru_activation_memory", "gpm"):
        raise ValueError("This check requires a GRU or GPM body decoder")
    if "decoder_type" in prediction and str(prediction["decoder_type"]) != model.decoder_type:
        raise ValueError("The prediction and checkpoint have different decoder types")
    if "encoder_type" in prediction and str(prediction["encoder_type"]) != model.encoder_type:
        raise ValueError("The prediction and checkpoint have different encoder types")
    if has_memory and "drives" not in prediction:
        raise ValueError("Drive interventions require a prediction saved with the activation-memory model")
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
    control_key = "drives" if has_memory else "activations"
    controls = torch.from_numpy(prediction[control_key][segment]).to(device).unsqueeze(0)
    if controls.shape[-1] != model.num_drives:
        raise ValueError("The prediction and checkpoint have different control dimensions")
    end = start + duration
    if start < 0 or duration <= 0 or end > len(indices) - 1:
        raise ValueError(f"The intervention must fit within the {len(indices) - 1} transitions of run {selected}")
    if not 0 <= channel < controls.shape[-1] or not 0 <= factor <= 1:
        raise ValueError("Choose a valid activation channel and a factor between 0 and 1")

    target = prediction["target"][segment]
    q0 = torch.from_numpy(target[:1]).to(device)
    decoder = model.decoder.eval()
    replay = decoder(controls, q0, dt=model.dt)
    original = replay["angles"][0].cpu().numpy()
    if not np.allclose(original, prediction["angles"][segment], atol=1e-4, rtol=1e-4):
        raise ValueError("Replay disagrees with the saved trajectory. Use the checkpoint that produced the NPZ.")

    if has_memory and not np.allclose(replay["activations"][0].cpu().numpy(), prediction["activations"][segment],
                                      atol=1e-5, rtol=1e-5):
        raise ValueError("Replayed activations disagree with the saved activation memory")

    # Fork at q[start], before the drive at start advances the next pose.
    prefix = decoder(controls[:, :start + 1], q0, dt=model.dt)
    carry = {"hidden": prefix["final_hidden"]}
    if has_memory:
        carry["previous_activation"] = prefix["final_previous_activation"]
    if model.decoder_type == "gpm":
        carry["drive_history"] = prefix["final_drive_history"]
    changed = controls[:, start:].clone()
    changed[:, :duration, channel] *= factor
    suffix = decoder(changed, prefix["angles"][:, -1], prefix["velocities"][:, -1], dt=model.dt, **carry)
    modified = np.concatenate((original[:start], suffix["angles"][0].cpu().numpy()))
    control = controls[0, :, channel].cpu().numpy()
    modified_control = control.copy()
    modified_control[start:end] *= factor
    timestamps = prediction["timestamps"][segment]
    result = {
        "time": timestamps - timestamps[0],
        "control": control,
        "modified_control": modified_control,
        "original": original,
        "modified": modified,
        "target": target,
    }
    if has_memory:
        activation = replay["activations"][0, :, channel].cpu().numpy()
        result["activation"] = activation
        result["modified_activation"] = np.concatenate((activation[:start], suffix["activations"][0, :, channel].cpu().numpy()))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--prediction", required=True, type=Path, help="NPZ from evaluate.py --save-predictions")
    parser.add_argument("--run-id", type=int, help="Valid segment ID (default: first available)")
    parser.add_argument("--channel", required=True, type=int, help="Zero-based encoder output channel (drive u for activation memory)")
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
    has_memory = "activation" in result
    panels = 4 if has_memory else 3
    figure, axes = plt.subplots(panels, 1, sharex=True, figsize=(10, 2.4 * panels))
    axes[0].step(time, result["control"], where="post", label="Original")
    axes[0].step(time, result["modified_control"], "--", where="post", label="Attenuated")
    axes[0].set_ylabel(f"Drive u[{args.channel}]" if has_memory else f"Activation {args.channel}")
    if has_memory:
        axes[1].plot(time, result["activation"], label="Original")
        axes[1].plot(time, result["modified_activation"], "--", label="After drive intervention")
        axes[1].set_ylabel(f"Activation a[{args.channel}]")
    for key, label in (("target", "Reference"), ("original", "Original"), ("modified", "Intervention")):
        axes[-2].plot(time, np.rad2deg(result[key][:, joint]), label=label)
    axes[-2].set_ylabel(f"{JOINT_NAMES[joint]} (deg)")
    axes[-1].plot(time, difference[:, joint], label="Intervention minus original")
    axes[-1].set_ylabel("Change (deg)")
    axes[-1].set_xlabel("Time from segment start (s)")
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
