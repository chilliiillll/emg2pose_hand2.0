"""Closed-loop validation at 100 Hz. Inputs are continuous, gap-free runs."""
from __future__ import annotations

import torch
from torch import nn

from emg2pose_hand.models import GatedPersistentMotionDecoder

# Checkpoint-compatible inference layers from experiment/b-match-tcn-m, d07e3f3.
class _CausalResidualBlock(nn.Module):
    def __init__(self, channels, kernel_size, dilation, dropout):
        super().__init__()
        self.trim = 2 * (kernel_size - 1) * dilation
        self.layers = nn.Sequential(
            nn.Conv1d(channels, channels, kernel_size, dilation=dilation),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Conv1d(channels, channels, kernel_size, dilation=dilation),
            nn.ReLU(),
            nn.Dropout(dropout),
        )

    def forward(self, features):
        # A valid convolution is causal at its right edge. Drop the earlier
        # residual positions so both paths refer to the same drive timestamp.
        return self.layers(features) + features[..., self.trim:]


class IndependentTCN(nn.Module):
    """Predict angles one step ahead from complete drive histories."""

    def __init__(self, num_joints, num_drives, hidden_size=64, kernel_size=3,
                 dilations=(1, 2, 4, 8), dropout=0.1):
        super().__init__()
        dilations = tuple(dilations)
        if kernel_size < 2 or not dilations or any(d < 1 for d in dilations):
            raise ValueError("TCN requires kernel_size >= 2 and positive dilations")
        self.num_drives = num_drives
        self.context_steps = 2 * (kernel_size - 1) * sum(dilations)
        self.input_projection = nn.Conv1d(num_drives, hidden_size, 1)
        self.blocks = nn.Sequential(*(
            _CausalResidualBlock(hidden_size, kernel_size, dilation, dropout)
            for dilation in dilations
        ))
        self.output_projection = nn.Conv1d(hidden_size, num_joints, 1)

    def forward(self, drives):
        if drives.ndim != 3 or drives.shape[-1] != self.num_drives:
            raise ValueError("TCN drives must have shape [batch, time, num_drives]")
        if drives.shape[1] <= self.context_steps:
            raise ValueError(f"TCN requires at least {self.context_steps + 1} drives")
        features = self.input_projection(drives.transpose(1, 2))
        return self.output_projection(self.blocks(features)).transpose(1, 2)


def make_gate():
    return nn.Sequential(nn.Linear(5, 24), nn.SiLU(), nn.Linear(24, 1), nn.Sigmoid())


def inputs(raw, aux, previous, seconds):
    """Same units and order as scripts/p04b.py."""
    gap = (raw - aux).abs().rad2deg()
    speed = (raw - previous).abs().rad2deg() * 100
    return torch.stack([gap.mean(-1), gap.amax(-1), speed.mean(-1),
                        speed.amax(-1), seconds], -1).log1p()


def references(u, tcn, ridge):
    """Each item is (first target index, predictions). Never consume u[-1]."""
    past = u[:, :-1]
    start = tcn.context_steps + 1
    refs = {}
    if past.size(1) >= start:
        refs['tcn'] = (start, tcn(past))
    if past.size(1) >= 11:
        x = past.unfold(1, 11, 1).transpose(-1, -2).flatten(2)
        refs['ridge'] = (11, x @ ridge[0] + ridge[1])
    return refs


def arms(kind):
    base, *labels = 'ABCD' if kind == 'gru' else 'EFGH'
    policies = dict(zip(labels, ('fixed', 'delay', 'adaptive')))
    return {base: ('none', 'off'),
            **{k: ('tcn', v) for k, v in policies.items()},
            **{'ridge_' + k: ('ridge', v) for k, v in policies.items()}}


@torch.no_grad()
def rollout(decoder, u, q0, refs, policies, gates, *, before=None):
    """Vectorize independent policies and runs. Each policy feeds its own pose back."""
    batch, steps, _ = u.shape
    k = len(policies)
    prev = q0.repeat(k, 1)
    velocity = torch.zeros_like(prev)
    state = {}
    poses, weights = [], []
    gpm = isinstance(decoder, GatedPersistentMotionDecoder)
    for t in range(1, steps):
        # The decoder consumes all but the last anchor. Duplicate the unused anchor.
        pair = u[:, t-1:t].expand(-1, 2, -1).repeat(k, 1, 1)
        out = decoder(pair, prev, velocity, **state)
        if before is not None:
            before.append(out['angles'][:, -1].reshape(k, batch, -1))
        state['hidden'] = out['final_hidden']
        if gpm:
            state['drive_history'] = out['final_drive_history']
        mixed, alpha = [], []
        for i, (label, (ref, policy)) in enumerate(policies.items()):
            sl = slice(i*batch, (i+1)*batch)
            raw = out['angles'][sl, -1]
            w = raw.new_zeros(batch, 1)
            if ref in refs and t >= refs[ref][0]:
                start, pred = refs[ref]
                aux = pred[:, t-start]
                if policy == 'adaptive':
                    gate, scale = gates[ref]
                    scale = gates.get("scales", {}).get(label, scale)
                    w = scale * gate(inputs(raw, aux, prev[sl], raw.new_full((batch,), t/100)))
                elif policy == 'ramp':
                    w.fill_(.3 * min(t / 500, 1.))
                elif policy == 'fixed' or (policy == 'delay' and t >= 500):
                    w.fill_(0.3)
                raw = raw.lerp(aux, w)
            mixed.append(raw)
            alpha.append(w[:, 0])
        pose = torch.cat(mixed)
        velocity = (pose - prev) * 100
        prev = pose
        poses.append(torch.stack(mixed))
        weights.append(torch.stack(alpha))
    return torch.stack(poses, 2), torch.stack(weights, 2)

