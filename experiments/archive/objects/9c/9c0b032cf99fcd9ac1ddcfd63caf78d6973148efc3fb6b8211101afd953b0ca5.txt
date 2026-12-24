"""Device-local cache for exact, deterministic frozen-encoder training."""
from functools import partial

import torch
from torch.utils.data import DataLoader, default_collate


def collate_indices(indices, *, split):
    return {"split": split, "indices": torch.tensor(indices, dtype=torch.long)}


class FrozenDriveCache:
    def __init__(self, dataset, batch_size, fields, device, *, use_cached_tail=False):
        self.dataset = dataset
        self.batch_size = batch_size
        self.fields = fields
        self.device = device
        self.use_cached_tail = use_cached_tail

    @classmethod
    @torch.no_grad()
    def build(cls, model, dataset, batch_size, workers, device, precision_context, split):
        if model.encoder.training or any(p.requires_grad for p in model.encoder.parameters()):
            raise ValueError("Drive caching requires frozen encoder weights and dropout off")
        # A private generator prevents this sequential pass from consuming the
        # RNG used by the real training sampler and by the decoder.
        loader = DataLoader(dataset, batch_size=batch_size, num_workers=workers, pin_memory=True,
                            generator=torch.Generator().manual_seed(0))
        fields = {}
        start = 0
        tcn = model.decoder_type == "independent_tcn"
        encode = model.encode_tcn_drives if tcn else model.encode_drives
        print(f"Preparing {split} drive cache for {len(dataset)} windows", flush=True)
        for batch in loader:
            raw = batch["emg"].to(device, non_blocking=True)
            size = len(raw)
            if size < batch_size:
                raw = torch.cat((raw, raw[:1].expand(batch_size - size, -1, -1)))
            with precision_context():
                encoded = encode(raw)
                if start == 0:
                    # The same window must encode identically at another batch position.
                    shuffled = encode(raw.flip(0)).flip(0)
                    if not torch.equal(shuffled, encoded):
                        raise ValueError("Frozen drive cache failed batch permutation parity")
            if tcn:
                if not torch.allclose(batch["dt"], torch.full_like(batch["dt"], model.dt), rtol=0.05, atol=1e-6):
                    raise ValueError("Dataset target timestamps disagree with the decoder timestep")
                values = {"joint_angles": batch["joint_angles"][:, model.decoder.context_steps + 1:]}
            else:
                values = {key: batch[key] for key in ("joint_angles", "dt", "q0", "v0")}
            values["drives"] = encoded[:size]
            for key, value in values.items():
                if key not in fields:
                    fields[key] = torch.empty((len(dataset), *value.shape[1:]), device=device, dtype=value.dtype)
                fields[key][start:start + size].copy_(value, non_blocking=True)
            start += size
            if start % (batch_size * 100) == 0 or start == len(dataset):
                print(f"{split} cached {start}/{len(dataset)}", flush=True)
        torch.cuda.synchronize(device)
        print(f"{split} drive cache ready", flush=True)
        return cls(dataset, batch_size, fields, device, use_cached_tail=tcn)

    def loader(self, split, workers):
        if self.use_cached_tail:
            workers = 0  # Only integer indices cross the CPU/GPU boundary during TCN fit.
        return DataLoader(range(len(self.dataset)), batch_size=self.batch_size,
                          shuffle=split == "train", num_workers=workers, persistent_workers=workers > 0,
                          collate_fn=partial(collate_indices, split=split), pin_memory=True)

    def select(self, indices):
        if len(indices) != self.batch_size and not self.use_cached_tail:
            # Preserve the original kernel shapes for the last, partial batch.
            batch = default_collate([self.dataset[i] for i in indices.tolist()])
            return {key: batch[key].to(self.device) for key in ("emg", "joint_angles", "dt", "q0", "v0")}
        return {key: value.index_select(0, indices) for key, value in self.fields.items()}
