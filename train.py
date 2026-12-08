"""Train a wrist EMG encoder and a stateful hand decoder."""
from __future__ import annotations

import json
from pathlib import Path

import hydra
import pytorch_lightning as pl
import torch
from omegaconf import DictConfig, OmegaConf
from pytorch_lightning.callbacks import EarlyStopping, ModelCheckpoint
from pytorch_lightning.loggers import CSVLogger

from emg2pose_hand.synthetic import make_smoke_data
from emg2pose_hand.training import HandDataModule, HandModule


def write_json(path: Path, value: dict):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def resume_model_config(model: dict) -> dict:
    """Compare effective model options, including defaults absent in older checkpoints."""
    options = {"encoder_type": "cnn", "encoder_kwargs": {}, "gru_groups": 1, **model}
    if options.get("num_drives") is None:
        options["num_drives"] = 2 * options.get("num_joints", 20)
    decoder = options.get("decoder_type", "msk")
    if options.get("activation_memory") is None:
        options["activation_memory"] = decoder == "gru_activation_memory"
    if decoder in ("gru", "gru_activation_memory"):
        options["decoder_type"] = "gru"
        decoder_options = dict(options.get("decoder_kwargs", {}))
        if options["activation_memory"]:
            decoder_options.setdefault("initial_alpha", 0.5)
        else:
            decoder_options.pop("initial_alpha", None)
        options["decoder_kwargs"] = decoder_options
    return options


@hydra.main(version_base="1.3", config_path="config", config_name="base")
def main(cfg: DictConfig):
    config = OmegaConf.to_container(cfg, resolve=True)
    pl.seed_everything(config["seed"], workers=True)
    output = Path(config["output_dir"]).resolve()
    output.mkdir(parents=True, exist_ok=True)
    if config["data"]["synthetic"]:
        synthetic_root = output / "synthetic_data"
        metadata = make_smoke_data(synthetic_root, config["seed"])
        config["data"]["root"] = str(synthetic_root)
        config["data"]["metadata_file"] = str(metadata)
    if not config["data"]["root"] or not config["data"]["metadata_file"]:
        raise ValueError("Set data.root=<HDF5 directory> and data.metadata_file=<official metadata.csv>, or experiment=smoke")
    if config["model"]["dt"] != config["data"]["output_stride"] / 2000:
        raise ValueError("model.dt must equal data.output_stride / 2000")
    checkpoint_path = config["checkpoint"]
    stats = None
    if checkpoint_path:
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        saved_config = checkpoint["hyper_parameters"]["config"]
        if resume_model_config(saved_config["model"]) != resume_model_config(config["model"]):
            raise ValueError("Resume must preserve checkpoint model configuration")
        for key in ("optimizer", "loss"):
            if saved_config[key] != config[key]:
                raise ValueError(f"Resume must preserve checkpoint {key} configuration")
        stats = checkpoint["normalization"]
    data = HandDataModule(config, stats=stats)
    data.setup("fit")
    config["normalization_file"] = str(output / "normalization.json")
    write_json(output / "normalization.json", data.stats)
    write_json(output / "config.json", config)
    write_json(output / "data_summary.json", {
        "synthetic": config["data"]["synthetic"],
        "split_source": config["data"]["metadata_file"],
        "sessions": {key: len(value) for key, value in data.records.items()},
        "windows": {key: len(value) for key, value in data.datasets.items()},
        "normalization_source": data.stats["source_fingerprint"],
    })
    module = HandModule(config, stats=data.stats)
    checkpoint_callback = ModelCheckpoint(
        dirpath=output / "checkpoints", filename="best", monitor="val/loss",
        mode="min", save_last=True, save_top_k=1,
    )
    trainer = pl.Trainer(
        default_root_dir=output,
        logger=CSVLogger(save_dir=output, name="metrics"),
        callbacks=[checkpoint_callback, EarlyStopping(monitor="val/loss", patience=30, mode="min")],
        **config["trainer"],
    )
    trainer.fit(module, datamodule=data, ckpt_path=checkpoint_path)
    # Full-session evaluation carries state and resets only at invalid-data gaps.
    # This is distinct from the short-window validation used for early stopping.
    if trainer.is_global_zero and config["evaluation"]["after_fit"]:
        # Use the same public full-session evaluation entry point as standalone runs.
        import subprocess
        import sys
        command = [sys.executable, str(Path(__file__).with_name("evaluate.py")),
                   "--checkpoint", checkpoint_callback.best_model_path,
                   "--data-root", config["data"]["root"],
                   "--metadata", config["data"]["metadata_file"],
                   "--split", "test", "--output", str(output / "test_results.json"), "--save-predictions", str(output / "predictions")]
        subprocess.run(command, check=True)
    print(f"Run saved to {output}")
    print(f"Best checkpoint {checkpoint_callback.best_model_path}")


if __name__ == "__main__":
    main()


