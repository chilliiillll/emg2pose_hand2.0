"""Device-local cache for exact, deterministic frozen-encoder training."""
from functools import partial

import torch
from torch.utils.data import DataLoader, default_collate


def collate_indices(indices, *, split):
    return {"split": split, "indices": torch.tensor(indices, dtype=torch.long)}


class FrozenDriveCache:
    def __init__(self, dataset, batch_size, fields, device):
        self.dataset = dataset
        self.batch_size = batch_size
        self.fields = fields
        self.device = device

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
        print(f"Preparing {split} drive cache for {len(dataset)} windows", flush=True)
        for batch in loader:
            raw = batch["emg"].to(device, non_blocking=True)
            size = len(raw)
            if size < batch_size:
                raw = torch.cat((raw, raw[:1].expand(batch_size - size, -1, -1)))
            with precision_context():
                encoded = model.encode_drives(raw)
                if start == 0:
                    # The same window must encode identically at another batch position.
                    shuffled = model.encode_drives(raw.flip(0)).flip(0)
                    if not torch.equal(shuffled, encoded):
                        raise ValueError("Frozen drive cache failed batch permutation parity")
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
        return cls(dataset, batch_size, fields, device)

    def loader(self, split, workers):
        return DataLoader(range(len(self.dataset)), batch_size=self.batch_size,
                          shuffle=split == "train", num_workers=workers, persistent_workers=workers > 0,
                          collate_fn=partial(collate_indices, split=split), pin_memory=True)

    def select(self, indices):
        if len(indices) != self.batch_size:
            # Preserve the original kernel shapes for the last, partial batch.
            batch = default_collate([self.dataset[i] for i in indices.tolist()])
            return {key: batch[key].to(self.device) for key in ("emg", "joint_angles", "dt", "q0", "v0")}
        return {key: value.index_select(0, indices) for key, value in self.fields.items()}
