"""Lightning training with shared supervision for both hand decoders."""
from __future__ import annotations

from pathlib import Path

import pytorch_lightning as pl
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from .data import EMGWindowDataset, fit_standardizer, load_splits, load_standardizer, validate_standardizer
from .models import CNNHand


class HandDataModule(pl.LightningDataModule):
    def __init__(self, config: dict, stats: dict | None = None):
        super().__init__()
        self.config = config
        self.stats = stats
        self.datasets: dict[str, EMGWindowDataset] = {}
        self.drive_caches = {}

    def setup(self, stage: str | None = None):
        splits = ("train", "val") if stage == "fit" and self.config["data"].get("skip_test_index_in_fit") else (
            ("test",) if stage == "test" and self.config["data"].get("skip_test_index_in_fit")
            else ("train", "val", "test")
        )
        if all(split in self.datasets for split in splits):
            return
        data = self.config["data"]
        self.records = load_splits(data["root"], data["metadata_file"])
        stats_path = Path(self.config["normalization_file"] or Path(self.config["output_dir"]) / "normalization.json")
        if self.stats is not None:
            validate_standardizer(self.stats, self.records["train"])
        elif stats_path.exists():
            self.stats = load_standardizer(stats_path, self.records["train"])
        else:
            self.stats = fit_standardizer(self.records["train"], stats_path)
        options = {name: data[name] for name in (
            "history_samples", "output_stride", "rollout_steps", "window_stride", "max_open_files"
        )}
        for split in splits:
            if split in self.datasets:
                continue
            records = self.records[split]
            if data.get("window_cache"):
                from .window_cache import CachedWindows
                dataset = CachedWindows(data["window_cache"], split, records, self.stats, options)
            else:
                if data.get("context_steps") is not None:
                    print(f"Indexing {split} across {len(records)} recordings", flush=True)
                dataset = EMGWindowDataset(records, self.stats, **options, index_workers=data.get("index_workers", 0))
            if not len(dataset):
                raise ValueError(f"No valid {split} windows. Check metadata, sequence length and timestamps.")
            self.datasets[split] = dataset
            if data.get("context_steps") is not None:
                print(f"Indexed {split}: {len(dataset)} windows", flush=True)

    def _loader(self, split: str) -> DataLoader:
        workers = self.config["num_workers"]
        if self.config["data"].get("cache_drives_on_gpu") and split in ("train", "val"):
            from .frozen_drive_cache import FrozenDriveCache

            module = self.trainer.lightning_module
            if module.fit_scope != "decoder" or module.device.type != "cuda" or self.trainer.world_size != 1:
                raise ValueError("GPU drive caching requires a single GPU and a frozen encoder")
            if split not in self.drive_caches:
                self.drive_caches[split] = FrozenDriveCache.build(
                    module.model, self.datasets[split], self.config["batch_size"], workers,
                    module.device, self.trainer.precision_plugin.forward_context, split,
                )
            return self.drive_caches[split].loader(split, workers)
        return DataLoader(
            self.datasets[split], batch_size=self.config["batch_size"],
            shuffle=split == "train", num_workers=workers,
            persistent_workers=workers > 0, pin_memory=torch.cuda.is_available(),
        )

    def on_after_batch_transfer(self, batch, dataloader_idx):
        if "indices" in batch:
            return self.drive_caches[batch["split"]].select(batch["indices"])
        return batch

    def train_dataloader(self):
        return self._loader("train")

    def val_dataloader(self):
        return self._loader("val")

    def test_dataloader(self):
        return self._loader("test")

    def teardown(self, stage: str | None = None):
        for dataset in self.datasets.values():
            dataset.close()
        self.datasets.clear()
        self.drive_caches.clear()


class _RolloutAngles(torch.nn.Module):
    def __init__(self, decoder, dt):
        super().__init__()
        self.decoder = decoder
        self.dt = dt

    def forward(self, drives, q0, v0):
        return self.decoder(drives, q0, v0, dt=self.dt)["angles"]


class HandModule(pl.LightningModule):
    def __init__(self, config: dict, stats: dict | None = None):
        super().__init__()
        self.save_hyperparameters({"config": config})
        self.config = config
        self.stats = stats
        self.model = CNNHand(**config["model"])
        if self.model.decoder_type == "independent_tcn":
            data = config["data"]
            if data.get("context_steps") != self.model.decoder.context_steps:
                raise ValueError("data.context_steps must equal the TCN receptive field minus one")
            if data["rollout_steps"] <= data["context_steps"] + 1:
                raise ValueError("The TCN window must contain full context and a next-frame target")
            if config["loss"]["velocity_weight"] != 0:
                raise ValueError("Independent TCN uses angle MAE supervision")
        self.fit_scope = config.get("fit_scope", "all")
        self._graphed_rollout = None
        self._graph_grad_hooks = []
        if self.fit_scope == "decoder":
            self.model.encoder.requires_grad_(False)
        elif self.fit_scope == "electrode_adapter":
            adapter = getattr(self.model.encoder, "electrode_adapter", None)
            if adapter is None:
                raise ValueError("Adapter training requires electrode_attention=true")
            self.model.requires_grad_(False)
            adapter.requires_grad_(True)
        elif self.fit_scope != "all":
            raise ValueError(f"Unknown fit_scope: {self.fit_scope}")
        self.train(self.training)

    def train(self, mode=True):
        super().train(mode)
        if self.fit_scope in ("decoder", "electrode_adapter"):
            self.model.encoder.eval()  # Frozen temporal attention must never sample dropout.
        if self.fit_scope == "electrode_adapter":
            self.model.decoder.eval()
            self.model.encoder.electrode_adapter.train(mode)
        return self

    def forward(self, emg, q0=None, v0=None):
        return self.model(emg, q0, v0)

    def _cached_train_angles(self, drives, q0, v0, dt):
        if self._graphed_rollout is None:
            decoder = self.model.decoder
            rollout = _RolloutAngles(decoder, dt)
            static_inputs = tuple(value.clone() for value in (drives, q0, v0))
            torch.cuda.make_graphed_callables(rollout, static_inputs)
            self._graphed_rollout = rollout.forward
            # Graph replay reuses its gradient buffers. Prevent AccumulateGrad
            # from adopting one as .grad and overwriting an earlier microbatch.
            self._graph_grad_hooks = [param.register_hook(torch.clone) for param in decoder.parameters()]
            self.print(f"{self.model.decoder_type.upper()} training rollout captured with CUDA Graphs")
        return self._graphed_rollout(drives, q0, v0)

    def teardown(self, stage):
        for hook in self._graph_grad_hooks:
            hook.remove()
        self._graph_grad_hooks.clear()
        self._graphed_rollout = None

    def _step(self, batch, stage: str):
        if self.model.decoder_type == "independent_tcn":
            return self._tcn_step(batch, stage)
        expected_dt = self.config["model"]["dt"]
        if not torch.allclose(batch["dt"], torch.full_like(batch["dt"], expected_dt), rtol=0.05, atol=1e-6):
            raise ValueError("Dataset target timestamps disagree with the decoder timestep")
        if "drives" in batch:
            drives, q0, v0 = batch["drives"], batch["q0"], batch["v0"]
            if (self.config.get("cuda_graph_rollout") and self.model.decoder_type in ("gru", "gpm")
                    and stage == "train" and drives.is_cuda and torch.is_autocast_enabled()
                    and not torch.is_autocast_cache_enabled()
                    and self.config["trainer"]["precision"] == "bf16-mixed"
                    and drives.shape[0] == self.config["batch_size"]):
                angles = self._cached_train_angles(drives, q0, v0, expected_dt)
            else:
                angles = self.model.decoder(drives, q0, v0, dt=expected_dt)["angles"]
        else:
            angles = self(batch["emg"], batch["q0"], batch["v0"])["angles"]
        target = batch["joint_angles"]
        # The supplied initial pose is excluded from loss and reported errors.
        prediction = angles[:, 1:]
        truth = target[:, 1:]
        angle_loss = F.mse_loss(prediction, truth)
        predicted_velocity = (angles[:, 1:] - angles[:, :-1]) / expected_dt
        target_velocity = (target[:, 1:] - target[:, :-1]) / expected_dt
        velocity_loss = F.mse_loss(predicted_velocity, target_velocity)
        loss = (self.config["loss"]["angle_weight"] * angle_loss
                + self.config["loss"]["velocity_weight"] * velocity_loss)
        if not torch.isfinite(loss):
            raise FloatingPointError("Non-finite rollout loss. Inspect decoder parameters and step size.")
        mae_deg = torch.rad2deg((prediction - truth).abs()).mean()
        batch_size = len(truth)
        for name, value in (("loss", loss), ("angle_mse_rad2", angle_loss),
                            ("velocity_mse", velocity_loss), ("mae_deg", mae_deg)):
            self.log(f"{stage}/{name}", value, on_step=False, on_epoch=True,
                     batch_size=batch_size, prog_bar=name in ("loss", "mae_deg"))
        return loss

    def _tcn_step(self, batch, stage):
        if "drives" in batch:
            drives = batch["drives"]
            if (self.config.get("cuda_graph_tcn") and stage == "train" and drives.is_cuda
                    and torch.is_autocast_enabled() and not torch.is_autocast_cache_enabled()
                    and self.config["trainer"]["precision"] == "bf16-mixed"
                    and len(drives) == self.config["batch_size"]):
                if self._graphed_rollout is None:
                    rollout = torch.nn.Sequential(self.model.decoder)
                    # Warmup consumes dropout RNG. Restore the state before the first replay.
                    with torch.random.fork_rng(devices=[drives.device]):
                        torch.cuda.make_graphed_callables(rollout, (drives.clone(),))
                    # Replay reuses its buffers across accumulated microbatches.
                    self._graph_grad_hooks = [p.register_hook(torch.clone) for p in rollout.parameters()]
                    self._graphed_rollout = rollout.forward
                    self.print("TCN-M training forward and backward captured with CUDA Graphs")
                prediction = self._graphed_rollout(drives)
            else:
                prediction = self.model.decoder(drives)
            truth = batch["joint_angles"]
        else:
            expected_dt = self.model.dt
            if not torch.allclose(batch["dt"], torch.full_like(batch["dt"], expected_dt), rtol=0.05, atol=1e-6):
                raise ValueError("Dataset target timestamps disagree with the decoder timestep")
            prediction = self(batch["emg"])["angles"]
            truth = batch["joint_angles"][:, self.model.decoder.context_steps + 1:]
        error = prediction.float() - truth
        mae = error.abs().mean()
        loss = self.config["loss"]["angle_weight"] * mae
        if loss.is_cuda:
            torch._assert_async(torch.isfinite(loss), "Non-finite TCN loss")
        elif not torch.isfinite(loss):
            raise FloatingPointError("Non-finite TCN loss")
        for name, value in (("loss", loss), ("angle_mse_rad2", error.detach().square().mean()),
                            ("mae_deg", torch.rad2deg(mae.detach()))):
            self.log(f"{stage}/{name}", value, on_step=False, on_epoch=True,
                     batch_size=len(truth), prog_bar=name in ("loss", "mae_deg"))
        return loss

    def training_step(self, batch, batch_idx):
        return self._step(batch, "train")

    def validation_step(self, batch, batch_idx):
        return self._step(batch, "val")

    def test_step(self, batch, batch_idx):
        return self._step(batch, "test")

    def configure_optimizers(self):
        return torch.optim.AdamW((p for p in self.parameters() if p.requires_grad), **self.config["optimizer"])

    def on_save_checkpoint(self, checkpoint):
        if self.stats is None:
            raise RuntimeError("A checkpoint requires the training normalization statistics")
        checkpoint["normalization"] = self.stats
        checkpoint["protocol"] = {
            "input": "standardized raw 2kHz bracelet EMG",
            "encoder_type": self.model.encoder_type,
            "num_drives": self.model.num_drives,
            "gru_groups": self.model.gru_groups,
            "output": "20 finger joint angles in radians",
            "initialization": ("complete drive history per valid run"
                               if self.model.decoder_type == "independent_tcn"
                               else "first ground-truth pose per window; zero angular velocity"),
            "decoder": {
                "independent_tcn": "Causal drive history to next-frame absolute joint angles",
                "gpm": "Motion-state query over causal per-channel drive histories, gated state and absolute angles",
                "gru": "GRU with zero initial hidden state and absolute joint angle readout",
                "gru_activation_memory": "Per-channel learned drive filtering with zero initial previous activation, "
                                         "followed by the absolute-angle GRU with zero initial hidden state",
                "msk": "assumed lumped antagonist MTUs; unvalidated muscle anatomy",
            }[self.model.decoder_type],
        }

    def on_load_checkpoint(self, checkpoint):
        if "normalization" not in checkpoint:
            raise ValueError("Checkpoint is missing its training normalization")
        self.stats = checkpoint["normalization"]
        validate_standardizer(self.stats)
