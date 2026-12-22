"""Train a wrist EMG encoder and a stateful hand decoder."""
from __future__ import annotations

import json
import os
import time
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
    # Encoder chunks partition independent windows within an optimizer batch.
    options.pop("encoder_chunk_size", None)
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


def initialize_comparison(module, source, config):
    """Load the shared B encoder or the existing fixed-B residual comparison."""
    saved = resume_model_config(source["hyper_parameters"]["config"]["model"])
    wanted = resume_model_config(config["model"])
    if config.get("source_weights") == "encoder":
        if config["fit_scope"] != "decoder" or wanted["encoder_type"] != "transformer_b":
            raise ValueError("The B-match decoder comparison requires a frozen B encoder")
        for key in ("encoder_type", "encoder_kwargs", "num_drives", "history_samples", "output_stride", "dt"):
            if saved[key] != wanted[key]:
                raise ValueError(f"Source and target encoders differ in {key}")
        prefix = "model.encoder."
        encoder_weights = {k[len(prefix):]: v for k, v in source["state_dict"].items() if k.startswith(prefix)}
        module.model.encoder.load_state_dict(encoder_weights, strict=True)
        return
    if wanted["encoder_type"] != "transformer_b" or wanted["decoder_type"] != "gru" or wanted["activation_memory"]:
        raise ValueError("The fixed-B comparison requires B with a GRU and activation memory off")
    allowed = set()
    for options, switch, prefix in (
        ("encoder_kwargs", "electrode_attention", "model.encoder.electrode_adapter."),
        ("decoder_kwargs", "joint_qkv", "model.decoder.joint_qkv."),
    ):
        old = saved[options].get(switch, False)
        new = wanted[options].get(switch, False)
        if new and not old:
            if switch == "electrode_attention" and config["fit_scope"] != "electrode_adapter":
                raise ValueError("Train the electrode adapter once before freezing it for both decoders")
            allowed.update(k for k in module.state_dict() if k.startswith(prefix))
        elif old and not new:
            raise ValueError(f"Source checkpoint has {switch}=true; requested model disables it")
        saved[options] = {k: v for k, v in saved[options].items() if k != switch}
        wanted[options] = {k: v for k, v in wanted[options].items() if k != switch}
    # Chunk size controls memory use only; frozen windows are encoded independently.
    saved.pop("encoder_chunk_size", None)
    wanted.pop("encoder_chunk_size", None)
    if saved != wanted:
        raise ValueError(f"Source model configuration mismatch: {saved} vs {wanted}")
    missing, unexpected = module.load_state_dict(source["state_dict"], strict=False)
    if set(missing) != allowed or unexpected:
        raise ValueError(f"Incompatible comparison weights: {missing}, {unexpected}")


class TrainingRate(pl.Callback):
    def on_train_epoch_start(self, trainer, pl_module):
        self.windows = 0
        self.started = None

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        if not trainer.is_global_zero:
            return
        now = time.monotonic()
        if self.started is None:
            self.started = now
            return
        self.windows += batch["q0"].shape[0] * trainer.world_size
        if now - self.started >= 30:
            print(f"epoch={trainer.current_epoch + 1} batch={batch_idx + 1} "
                  f"step={trainer.global_step} windows/s={self.windows / (now - self.started):.0f}",
                  flush=True)
            self.started = now
            self.windows = 0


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
    source = None
    stats = None
    if config.get("source_checkpoint") and not checkpoint_path:
        source = torch.load(config["source_checkpoint"], map_location="cpu", weights_only=False)
        stats = source["normalization"]
    elif config.get("fit_scope", "all") != "all" and not checkpoint_path:
        raise ValueError("Supply source_checkpoint=<trained B checkpoint> for this experiment")
    if checkpoint_path:
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        saved_config = checkpoint["hyper_parameters"]["config"]
        resume_chunk = config.get("resume_encoder_chunk_size")
        if resume_chunk and checkpoint.get("epoch", -1) >= 1:
            config["model"]["encoder_chunk_size"] = resume_chunk
            print(f"Resuming with encoder_chunk_size={resume_chunk}", flush=True)
        if saved_config.get("fit_scope", "all") != config.get("fit_scope", "all"):
            raise ValueError("Resume must preserve fit_scope")
        if resume_model_config(saved_config["model"]) != resume_model_config(config["model"]):
            raise ValueError("Resume must preserve checkpoint model configuration")
        for key in ("optimizer", "loss"):
            defaults = (dict(angle_mae_weight=0, disp_200ms_weight=0, event_weighting=False)
                        if key == "loss" else {})
            if {**defaults, **saved_config[key]} != {**defaults, **config[key]}:
                raise ValueError(f"Resume must preserve checkpoint {key} configuration")
        stats = checkpoint["normalization"]
    data = HandDataModule(config, stats=stats)
    data.setup("fit")
    config["normalization_file"] = str(output / "normalization.json")
    if int(os.environ.get("RANK", "0")) == 0:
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
    module.model.share_patches = config.get("share_patches", False)
    if source is not None:
        initialize_comparison(module, source, config)
        del source
        # New residual parameters consume RNG during construction. Align loader seeds.
        pl.seed_everything(config["seed"], workers=True)
    checkpoint_callback = ModelCheckpoint(
        dirpath=output / "checkpoints", filename="best", monitor=config["monitor"],
        mode="min", save_top_k=1,
    )
    latest_checkpoint = ModelCheckpoint(
        dirpath=output / "checkpoints", filename="last", monitor=None,
        save_on_train_epoch_end=True, save_top_k=1, enable_version_counter=False,
    )
    callbacks = [checkpoint_callback, latest_checkpoint, TrainingRate()]
    patience = config.get("early_stopping_patience", 30)
    if patience is not None:
        callbacks.append(EarlyStopping(monitor=config["monitor"], patience=patience, mode="min"))
    trainer = pl.Trainer(
        default_root_dir=output,
        logger=CSVLogger(save_dir=output, name="metrics"),
        callbacks=callbacks,
        **config["trainer"],
    )
    trainer.fit(module, datamodule=data, ckpt_path=checkpoint_path)
    if trainer.is_global_zero:
        write_json(output / "fit_result.json", {
            "last": latest_checkpoint.best_model_path, "best": checkpoint_callback.best_model_path,
            "epochs": trainer.current_epoch, "steps": trainer.global_step,
        })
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
    import sys
    if sys.argv[1:2] == ["controls"]:
        from emg2pose_hand.controls import train
        train(sys.argv[2:])
    else:
        main()


