"""Replay the fixed-shape GRU training trajectory without capturing dropout."""
import torch


class FullTrajectory(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, emg, pose):
        torch.clear_autocast_cache()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return self.model(emg, pose)["angles"]


def capture_full(model, emg, pose):
    with torch.random.fork_rng(devices=[emg.device.index]), torch.autocast("cuda", enabled=False):
        return torch.cuda.make_graphed_callables(
            FullTrajectory(model), (emg.clone(), pose.clone())
        )


class Trajectory(torch.nn.Module):
    def __init__(self, decoder):
        super().__init__()
        self.decoder = decoder

    def forward(self, drives, pose):
        torch.clear_autocast_cache()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return self.decoder(drives, pose)["angles"]


def capture(decoder, drives, pose, frozen=False):
    with torch.autocast("cuda", enabled=False):
        return torch.cuda.make_graphed_callables(
            Trajectory(decoder), (drives.detach().clone().requires_grad_(not frozen), pose.clone())
        )
