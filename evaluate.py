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
    for index, record in enumerate(records):
        prediction = predict_session(model, record.path, stats, device=arguments.device, chunk_steps=arguments.chunk_steps)
        if prediction is None:
            sessions.append({"session": record.filename, "samples": 0, "reason": "No valid run with at least two output samples"})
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
        if arguments.save_predictions:
            save_prediction(arguments.save_predictions / f"{Path(record.filename).stem}.npz",
                            prediction, record.filename, decoder_type=model.decoder_type)
        print(f"[{index + 1}/{len(records)}] {record.filename}: {len(target)} scored samples", flush=True)
    if metrics.count == 0:
        raise ValueError("No evaluable samples found in the selected official split")
    result = {
        "checkpoint": str(arguments.checkpoint.resolve()),
        "metadata": str(metadata.resolve()),
        "split": arguments.split,
        "subset": arguments.max_sessions is not None,
        "selected_sessions": len(records),
        "decoder_type": model.decoder_type,
        "protocol": "Initial GT pose per contiguous valid run; zero initial velocity and zero GRU hidden state when applicable; full decoder state carried across chunks; initialized poses excluded from metrics",
        "emg_sample_rate_hz": 2000,
        "output_sample_rate_hz": 2000 / model.output_stride,
        "config": checkpoint.get("hyper_parameters", {}).get("config", {}),
        "overall": metrics.result(JOINT_NAMES),
        "generalization": {name: group.result(JOINT_NAMES) for name, group in grouped.items()},
        "sessions": sessions,
    }
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    arguments.output.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps(result["overall"], indent=2))
    print(f"Saved {arguments.output}")


if __name__ == "__main__":
    main()
