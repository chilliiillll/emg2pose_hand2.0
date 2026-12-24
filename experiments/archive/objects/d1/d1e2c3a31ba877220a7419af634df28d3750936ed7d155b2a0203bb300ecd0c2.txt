"""Evaluate complete sessions while carrying the decoder state across chunks."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from emg2pose_hand.constants import JOINT_NAMES
from emg2pose_hand.data import load_splits
from emg2pose_hand.evaluation import AngleMetrics, predict_session, save_prediction
from emg2pose_hand.training import HandModule


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--metadata", type=Path)
    parser.add_argument("--split", choices=("val", "test"), default="test")
    parser.add_argument("--output", type=Path, default=Path("evaluation.json"))
    parser.add_argument("--save-predictions", type=Path)
    parser.add_argument("--prediction-session", action="append", metavar="FILENAME",
                        help="Save NPZ only for this exact metadata filename. Repeat for more. Metrics still cover the selected split.")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--chunk-steps", type=int, default=256)
    parser.add_argument("--max-sessions", type=int)
    arguments = parser.parse_args()
    arguments.data_root = arguments.data_root.expanduser().resolve()
    metadata = arguments.metadata or arguments.data_root / "metadata.csv"
    if not metadata.is_absolute():
        metadata = arguments.data_root / metadata
    splits = load_splits(arguments.data_root, metadata)
    checkpoint = torch.load(arguments.checkpoint, map_location="cpu", weights_only=False)
    if "normalization" not in checkpoint:
        raise ValueError("Checkpoint does not contain training-only normalization statistics")
    stats = checkpoint["normalization"]
    module = HandModule.load_from_checkpoint(str(arguments.checkpoint), map_location="cpu")
    model = module.model.to(arguments.device).eval()
    metrics = AngleMetrics()
    grouped = {}
    sessions = []
    records = splits[arguments.split]
    if arguments.max_sessions is not None:
        if arguments.max_sessions < 1:
            raise ValueError("max-sessions must be positive")
        records = records[: arguments.max_sessions]
    requested_predictions = set(arguments.prediction_session or ())
    if requested_predictions:
        if arguments.save_predictions is None:
            parser.error("--prediction-session requires --save-predictions")
        missing = requested_predictions.difference(record.filename for record in records)
        if missing:
            parser.error(f"Prediction sessions outside the selected records: {sorted(missing)}")
    for index, record in enumerate(records):
        prediction = predict_session(model, record.path, stats, device=arguments.device, chunk_steps=arguments.chunk_steps)
        if prediction is None:
            sessions.append({"session": record.filename, "samples": 0, "reason": "No valid run with enough samples for a prediction"})
            continue
        scored = ~prediction["initialized"]
        predicted = prediction["angles"][scored]
        target = prediction["target"][scored]
        metrics.update(predicted, target)
        generalization = record.generalization or "unspecified"
        grouped.setdefault(generalization, AngleMetrics()).update(predicted, target)
        session_metrics = AngleMetrics()
        session_metrics.update(predicted, target)
        sessions.append({"session": record.filename, "generalization": generalization, **session_metrics.result(JOINT_NAMES)})
        if arguments.save_predictions and (not requested_predictions or record.filename in requested_predictions):
            filename = Path(record.filename).stem + ".npz"
            if requested_predictions:
                filename = record.path.relative_to(arguments.data_root).with_suffix(".npz")
            save_prediction(arguments.save_predictions / filename,
                            prediction, record.filename, decoder_type=model.decoder_type,
                            encoder_type=model.encoder_type)
        print(f"[{index + 1}/{len(records)}] {record.filename}: {len(target)} scored samples", flush=True)
    if metrics.count == 0:
        raise ValueError("No evaluable samples found in the selected official split")
    result = {
        "checkpoint": str(arguments.checkpoint.resolve()),
        "metadata": str(metadata.resolve()),
        "split": arguments.split,
        "subset": arguments.max_sessions is not None,
        "selected_sessions": len(records),
        "encoder_type": model.encoder_type,
        "num_drives": model.num_drives,
        "decoder_type": model.decoder_type,
        "protocol": (
            "Next-frame prediction after a full causal drive history in each contiguous valid run"
            if model.decoder_type == "independent_tcn"
            else "Initial GT pose per contiguous valid run; zero initial velocity and zero initial recurrent state when applicable; full decoder state carried across chunks; initialized poses excluded from metrics"
        ),
        "emg_sample_rate_hz": 2000,
        "output_sample_rate_hz": 2000 / model.output_stride,
        "config": checkpoint.get("hyper_parameters", {}).get("config", {}),
        "overall": metrics.result(JOINT_NAMES),
        "generalization": {name: group.result(JOINT_NAMES) for name, group in grouped.items()},
        "sessions": sessions,
    }
    if model.decoder_type == "gru_activation_memory":
        result["activation_memory"] = {
            "initial_previous_activation": 0.0,
            "alpha_by_channel": model.decoder.alpha.detach().cpu().tolist(),
        }
    if model.decoder_type in ("gru", "gru_activation_memory"):
        result["gru_groups"] = model.gru_groups
    if module.config.get("experiment_name") == "fixed_b_gru":
        result["fixed_b_comparison"] = {
            "fit_scope": module.fit_scope,
            "source_checkpoint": module.config.get("source_checkpoint"),
            "electrode_attention": model.encoder.electrode_adapter is not None,
            "joint_qkv": model.decoder.joint_qkv is not None,
        }
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    arguments.output.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps(result["overall"], indent=2))
    print(f"Saved {arguments.output}")


if __name__ == "__main__":
    main()
