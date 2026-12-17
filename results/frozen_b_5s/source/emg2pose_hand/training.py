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
        if self.datasets:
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
        for split, records in self.records.items():
            if split == "test" and data.get("fit_only"):
                continue
            if data.get("window_cache"):
                from .window_cache import CachedWindows
                dataset = CachedWindows(data["window_cache"], split, records, self.stats, options)
                dataset.pread = split == "train" and data.get("pread", False)
            else:
                dataset = EMGWindowDataset(records, self.stats, **options)
            if not len(dataset):
                raise ValueError(f"No valid {split} windows. Check metadata, sequence length and timestamps.")
            self.datasets[split] = dataset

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


class HandModule(pl.LightningModule):
    def __init__(self, config: dict, stats: dict | None = None):
        super().__init__()
        self.save_hyperparameters({"config": config})
        self.config = config
        self.stats = stats
        self.model = CNNHand(**config["model"])
        self.drive_aux_weight = float(config.get("loss", {}).get("drive_aux") or 0.0)
        if self.drive_aux_weight < 0:
            raise ValueError("loss.drive_aux must be nonnegative")
        if self.drive_aux_weight > 0:
            if self.model.decoder_type == "direct":
                raise ValueError("Direct has no auxiliary drive loss")
            # Training-only head: forces the drives to be linearly decodable to
            # pose, so the GRU can integrate an observation instead of inventing one.
            self.drive_head = torch.nn.Linear(self.model.num_drives, self.model.num_joints)
        else:
            self.drive_head = None
        self.fit_scope = config.get("fit_scope", "all")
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

    def forward(self, emg, q0, v0=None):
        return self.model(emg, q0, v0)

    def _step(self, batch, stage: str):
        expected_dt = self.config["model"]["dt"]
        if not torch.allclose(batch["dt"], torch.full_like(batch["dt"], expected_dt), rtol=0.05, atol=1e-6):
            raise ValueError("Dataset target timestamps disagree with the decoder timestep")
        if ("drives" in batch and stage == "train" and self.config.get(
                f"cached_{self.model.decoder_type}_graph", False)
                and self.model.decoder_type in ("gru", "gpm") and expected_dt == 0.01
                and len(batch["drives"]) == self.config["batch_size"]):
            from .gru_graph import capture
            if not hasattr(self, "_cached_graph"):
                self._cached_graph = (capture(self.model.decoder, batch["drives"], batch["q0"], frozen=True),)
                print(f"Cached {self.model.decoder_type} graph ready", flush=True)
            result = {"angles": self._cached_graph[0](batch["drives"], batch["q0"])}
        elif "drives" in batch:
            result = self.model.decoder(batch["drives"], batch["q0"], batch["v0"], dt=expected_dt)
        elif (stage == "train" and self.config.get("gru_graph", False)
              and self.model.decoder_type == "gru" and self.fit_scope == "all"
              and batch["emg"].is_cuda and torch.is_autocast_enabled()
              and len(batch["emg"]) == self.config["batch_size"]):
            from .gru_graph import capture, capture_full
            full = self.config.get("full_graph", False)
            drives = batch["emg"] if full else self.model._encode_windows(batch["emg"])
            captured = self.model if full else self.model.decoder
            if not hasattr(self, "_trajectory_graph"):
                # Keep graph-owned tensors out of the module's state dict.
                build = capture_full if full else capture
                self._trajectory_graph = (build(captured, drives, batch["q0"]),)
                print("Full CUDA graph captured" if full else "GRU CUDA graph captured", flush=True)
            trajectory = self._trajectory_graph[0](drives, batch["q0"])
            def prepare_grads(grad):
                # Do not let AccumulateGrad adopt storage reused by graph replay.
                for p in captured.parameters():
                    if p.grad is None:
                        p.grad = torch.zeros_like(p)
                return grad
            trajectory.register_hook(prepare_grads)
            result = {"angles": trajectory}
        else:
            result = self(batch["emg"], batch["q0"], batch["v0"])
        angles, target = result["angles"], batch["joint_angles"]
        # The supplied initial pose is excluded from loss and reported errors.
        prediction = angles[:, 1:]
        truth = target[:, 1:]
        angle_loss = F.mse_loss(prediction, truth)
        predicted_velocity = (angles[:, 1:] - angles[:, :-1]) / expected_dt
        target_velocity = (target[:, 1:] - target[:, :-1]) / expected_dt
        velocity_loss = F.mse_loss(predicted_velocity, target_velocity)
        loss = (self.config["loss"]["angle_weight"] * angle_loss
                + self.config["loss"]["velocity_weight"] * velocity_loss)
        drive_loss = None
        if self.drive_head is not None:
            drive_loss = F.mse_loss(self.drive_head(result["activations"][:, :-1]), truth)
            loss = loss + self.drive_aux_weight * drive_loss
        if not torch.isfinite(loss):
            raise FloatingPointError("Non-finite rollout loss. Inspect decoder parameters and step size.")
        mae_deg = torch.rad2deg((prediction - truth).abs()).mean()
        batch_size = len(truth)
        tracked = [("loss", loss), ("angle_mse_rad2", angle_loss),
                   ("velocity_mse", velocity_loss), ("mae_deg", mae_deg)]
        if drive_loss is not None:
            tracked.append(("drive_mse_rad2", drive_loss))
        for name, value in tracked:
            self.log(f"{stage}/{name}", value, on_step=False, on_epoch=True,
                     batch_size=batch_size, sync_dist=True, prog_bar=name in ("loss", "mae_deg"))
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
            "initialization": "first ground-truth pose per window; zero angular velocity",
            "decoder": {
                "direct": "Last B token and fixed initial pose to absolute next angles",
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
