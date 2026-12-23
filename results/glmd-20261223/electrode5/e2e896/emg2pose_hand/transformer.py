"""Past-window Transformer encoders for virtual hand controls."""

from __future__ import annotations

import torch
from torch import Tensor, nn
from torch.nn import functional as F


def _apply_rotary(x: Tensor, cosine: Tensor, sine: Tensor) -> Tensor:
    """Rotate pairs of features independently in each attention head."""
    even, odd = x[..., 0::2], x[..., 1::2]
    return torch.stack((even * cosine - odd * sine, even * sine + odd * cosine), dim=-1).flatten(-2)


class _TemporalBlock(nn.Module):
    def __init__(self, width: int, heads: int, dropout: float):
        super().__init__()
        self.heads = heads
        self.head_width = width // heads
        self.attention_norm = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width)
        self.projection = nn.Linear(width, width)
        self.residual_dropout = nn.Dropout(dropout)
        self.feed_forward = nn.Sequential(
            nn.LayerNorm(width),
            nn.Linear(width, 4 * width),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(4 * width, width),
            nn.Dropout(dropout),
        )

    def forward(self, tokens: Tensor, cosine: Tensor, sine: Tensor) -> Tensor:
        batch, steps, width = tokens.shape
        qkv = self.qkv(self.attention_norm(tokens))
        query, key, value = qkv.reshape(batch, steps, 3, self.heads, self.head_width).permute(2, 0, 3, 1, 4)
        attended = F.scaled_dot_product_attention(
            _apply_rotary(query, cosine, sine),
            _apply_rotary(key, cosine, sine),
            value,
            dropout_p=self.residual_dropout.p if self.training else 0.0,
            is_causal=True,
        )
        attended = attended.transpose(1, 2).reshape(batch, steps, width)
        tokens = tokens + self.residual_dropout(self.projection(attended))
        return tokens + self.feed_forward(tokens)


class ElectrodeAdapter(nn.Module):
    """Per-patch electrode attention added to the pretrained joint projection."""

    def __init__(self, samples, width, heads):
        super().__init__()
        self.waveform = nn.Linear(samples, width)
        self.identity = nn.Parameter(torch.randn(16, width) * width**-0.5)
        self.attention = nn.MultiheadAttention(width, heads, batch_first=True)
        self.output = nn.Linear(width, width, bias=False)
        nn.init.zeros_(self.output.weight)

    def forward(self, windows):
        patches = windows.unfold(-1, self.waveform.in_features, self.waveform.in_features)
        patches = patches.transpose(1, 2)  # batch, time, electrode, samples
        tokens = self.waveform(patches.flatten(0, 1)) + self.identity
        features, _ = self.attention(tokens, tokens, tokens, need_weights=False)
        return self.output(features.mean(dim=1)).reshape(*patches.shape[:2], -1)


class ElectrodeProjection(nn.Module):
    """Mix electrodes within a patch before any cross-time attention."""

    def __init__(self, samples: int, width: int):
        super().__init__()
        # Keep the electrode axis explicit until after self-attention.
        self.waveform = nn.Linear(samples, 16)
        self.identity = nn.Parameter(torch.randn(16, 16) * 0.25)
        self.attention = nn.MultiheadAttention(16, 2, batch_first=True)
        self.fusion = nn.Linear(16 * 16, width)

    def forward(self, patches: Tensor) -> Tensor:
        batch, steps = patches.shape[:2]
        x = self.waveform(patches.flatten(0, 1))
        tokens = x + self.identity.to(x.dtype)
        context, _ = self.attention(tokens, tokens, tokens, need_weights=False)
        return self.fusion((tokens + context).flatten(1)).reshape(batch, steps, -1)


class ControlTransformer(nn.Module):
    """Map a complete past-only [batch, 16, samples] EMG window to bounded drives."""

    def __init__(
        self,
        num_controls: int,
        readout: str = "b",
        token_samples: int = 20,
        d_model: int = 128,
        num_layers: int = 2,
        num_heads: int = 4,
        dropout: float = 0.1,
        electrode_attention: bool = False,
        drive_activation: str = "sigmoid",
        electrode_projection: bool = False,
        mav_envelope: bool = False,
    ):
        super().__init__()
        if readout not in {"b", "b_plus_c", "features"}:
            raise ValueError("Unknown Transformer readout")
        if drive_activation not in {"sigmoid", "linear"}:
            raise ValueError("drive_activation must be 'sigmoid' or 'linear'")
        if min(token_samples, d_model, num_layers, num_heads) < 1 or (readout != "features" and num_controls < 1):
            raise ValueError("Transformer dimensions, token_samples and num_controls must be positive")
        if d_model % (2 * num_heads):
            raise ValueError("d_model must be divisible by 2 * num_heads for rotary attention")

        self.token_samples = token_samples
        self.readout = readout
        self.drive_activation = drive_activation
        if electrode_projection and electrode_attention:
            raise ValueError("Cannot combine electrode projection with the legacy residual adapter")
        if mav_envelope and token_samples != 20:
            raise ValueError("10 ms MAV requires 20-sample patches at 2 kHz")
        self.electrode_projection = electrode_projection
        self.patch_projection = (
            ElectrodeProjection(token_samples, d_model) if electrode_projection
            else nn.Conv1d(16, d_model, kernel_size=token_samples, stride=token_samples)
        )
        self.mav_projection = nn.Linear(16, d_model, bias=False) if mav_envelope else None
        self.electrode_adapter = None
        if electrode_attention:
            self.electrode_adapter = ElectrodeAdapter(token_samples, d_model, num_heads)
        head_width = d_model // num_heads
        inv_freq = 10000.0 ** (-torch.arange(0, head_width, 2, dtype=torch.float32) / head_width)
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self.blocks = nn.ModuleList(_TemporalBlock(d_model, num_heads, dropout) for _ in range(num_layers))
        self.final_norm = nn.LayerNorm(d_model)
        if readout != "features":
            self.shared_head = nn.Linear(d_model, num_controls)
        if readout == "b_plus_c":
            self.control_queries = nn.Parameter(torch.empty(num_controls, d_model))
            nn.init.normal_(self.control_queries, std=d_model**-0.5)
            self.cross_attention = nn.MultiheadAttention(d_model, num_heads, dropout=dropout, batch_first=True)
            self.correction_head = nn.Linear(d_model, 1)

    def encode_tokens(self, windows: Tensor) -> Tensor:
        """Encode complete nonoverlapping patches, aligned to their last sample."""
        if windows.ndim != 3 or windows.shape[1] != 16:
            raise ValueError("windows must have shape [batch, 16, samples]")
        samples = windows.shape[-1]
        if samples < self.token_samples or samples % self.token_samples:
            raise ValueError("EMG window length must be a positive multiple of token_samples")
        if self.electrode_projection or self.mav_projection is not None:
            patches = windows.unfold(-1, self.token_samples, self.token_samples).transpose(1, 2)
        if self.electrode_projection:
            tokens = self.patch_projection(patches)
        else:
            tokens = self.patch_projection(windows).transpose(1, 2)
        if self.mav_projection is not None:
            # At each patch endpoint the preceding 10 ms include this sample.
            tokens = tokens + self.mav_projection(patches.abs().mean(dim=-1))
        if self.electrode_adapter is not None:
            tokens = tokens + self.electrode_adapter(windows)
        return self.temporal(tokens)

    def temporal(self, tokens):
        positions = torch.arange(tokens.shape[1], device=tokens.device, dtype=torch.float32)
        phase = torch.outer(positions, self.inv_freq.float())
        cosine, sine = phase.cos().to(tokens.dtype), phase.sin().to(tokens.dtype)
        for block in self.blocks:
            tokens = block(tokens, cosine, sine)
        return self.final_norm(tokens)

    def forward(self, windows: Tensor) -> Tensor:
        tokens = self.encode_tokens(windows)
        if self.readout == "features":
            return tokens[:, -1]
        scores = self.shared_head(tokens[:, -1])
        if self.readout == "b_plus_c":
            # All queries describe controls at the window endpoint, so every
            # encoded token is already in their past.
            queries = self.control_queries.unsqueeze(0).expand(tokens.shape[0], -1, -1)
            context, _ = self.cross_attention(queries, tokens, tokens, need_weights=False)
            scores = scores + self.correction_head(context).squeeze(-1)
        if self.drive_activation == "sigmoid":
            return torch.sigmoid(scores)
        return scores
