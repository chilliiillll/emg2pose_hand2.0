"""EMG control encoders with musculoskeletal or recurrent pose decoding.

The MSK decoder uses two opposing virtual muscle-tendon units per joint. Constant
moment arms, diagonal inertia, zero pennation, rigid tendons and passive joint
springs are modeling assumptions. These units are not anatomically identified
muscles and their parameters have not been physiologically validated. Activations,
forces and torques are distinct outputs. Direct prediction is a separate ablation.
"""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn

from .transformer import ControlTransformer


class ActivationCNN(nn.Module):
    """Estimate instantaneous muscle activations from a past-only EMG window.

    The two convolutions, global pooling and residual MLP follow Heng et al.
    (arXiv:2606.07476). This project supplies standardized raw 2 kHz windows,
    whereas that study used MVC-normalized envelopes at 250 Hz.
    """

    def __init__(self, num_muscles: int, dropout: float = 0.2):
        super().__init__()
        self.convolutions = nn.Sequential(
            nn.Conv1d(16, 32, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Conv1d(32, 64, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.AdaptiveAvgPool1d(1),
        )
        self.hidden = nn.Linear(64, 128)
        self.residual = nn.Linear(128, 128)
        self.output = nn.Linear(128, num_muscles)
        self.dropout = nn.Dropout(dropout)

    def forward(self, windows: Tensor) -> Tensor:
        features = self.convolutions(windows).squeeze(-1)
        hidden = torch.relu(self.hidden(features))
        hidden = self.dropout(hidden)
        hidden = torch.relu(hidden + self.residual(hidden))
        return torch.sigmoid(self.output(hidden))


def _positive_scalar(value: float, name: str) -> float:
    value = float(value)
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be finite and positive")
    return value


def _validate_rollout(activations: Tensor, q0: Tensor, v0: Tensor | None, num_joints: int, num_drives: int) -> None:
    if activations.ndim != 3 or activations.shape[1] < 1 or activations.shape[2] != num_drives:
        raise ValueError(f"activations must have shape [batch, steps>=1, {num_drives}]")
    if q0.shape != (activations.shape[0], num_joints):
        raise ValueError(f"q0 must have shape [batch, {num_joints}]")
    if v0 is not None and v0.shape != q0.shape:
        raise ValueError("v0 must have the same shape as q0")


class LumpedMSKDecoder(nn.Module):
    """Generate angles from activations with explicit PyTorch forward dynamics.

    Each joint has a positive and negative virtual MTU, in that order. For signed
    moment arm r, fiber length is lopt-r*(q-rest), fiber velocity is -r*qdot,
    and torque is r*force. This preserves r=-d(length)/dq. Joint resistance is
    damping*qdot + stiffness*(q-rest). The first baseline omits interjoint
    inertial coupling and gravity. SI units are used throughout.

    Only maximum force is learned, bounded by a sigmoid. All other parameters
    are fixed and assumed. Hill force-length/velocity curves follow the paper.
    Numerical guards enforce positive fiber length, nonnegative shortening
    force and an exponent ceiling. Semi-implicit Euler substeps are <=1 ms.
    These are discretized differentiable dynamics, with ordinary PyTorch
    autograd. They do not involve an external simulator or surrogate gradients.
    """

    def __init__(
        self,
        num_joints: int = 20,
        moment_arm: float = 0.005,
        max_force: float = 5.0,
        optimal_length: float = 0.05,
        inertia: float = 0.0002,
        damping: float = 0.01,
        stiffness: float = 0.01,
        rest_angle: float = 0.0,
        max_substep: float = 0.001,
        trainable_force: bool = True,
        force_bounds: tuple[float, float] = (0.1, 20.0),
    ):
        super().__init__()
        if num_joints < 1:
            raise ValueError("num_joints must be positive")
        self.num_joints = num_joints
        self.num_muscles = 2 * num_joints
        self.max_substep = _positive_scalar(max_substep, "max_substep")
        moment_arm = _positive_scalar(moment_arm, "moment_arm")
        optimal_length = _positive_scalar(optimal_length, "optimal_length")
        inertia = _positive_scalar(inertia, "inertia")
        max_force = _positive_scalar(max_force, "max_force")
        if not math.isfinite(damping) or damping < 0:
            raise ValueError("damping must be finite and nonnegative")
        if not math.isfinite(stiffness) or stiffness < 0:
            raise ValueError("stiffness must be finite and nonnegative")
        if not math.isfinite(rest_angle):
            raise ValueError("rest_angle must be finite")
        lower, upper = map(float, force_bounds)
        if not 0 < lower < max_force < upper or not math.isfinite(upper):
            raise ValueError("force_bounds must satisfy 0 < lower < max_force < upper")
        self.force_bounds = (lower, upper)
        fraction = (max_force - lower) / (upper - lower)
        initial_raw_force = math.log(fraction / (1.0 - fraction))
        self.raw_max_force = nn.Parameter(
            torch.full((num_joints, 2), initial_raw_force),
            requires_grad=trainable_force,
        )
        self.register_buffer("moment_arms", torch.tensor([moment_arm, -moment_arm]).repeat(num_joints, 1))
        self.register_buffer("optimal_lengths", torch.full((num_joints, 2), optimal_length))
        self.register_buffer("inertias", torch.full((num_joints,), inertia))
        self.register_buffer("damping", torch.full((num_joints,), damping))
        self.register_buffer("stiffness", torch.full((num_joints,), stiffness))
        self.register_buffer("rest_angles", torch.full((num_joints,), rest_angle))

    @property
    def maximum_forces(self) -> Tensor:
        lower, upper = self.force_bounds
        return lower + (upper - lower) * torch.sigmoid(self.raw_max_force)

    @staticmethod
    def force_velocity(normalized_velocity: Tensor) -> Tensor:
        # At shortening velocities below -vmax the active force is set to zero.
        shortening_velocity = normalized_velocity.clamp(min=-1.0, max=0.0)
        lengthening_velocity = normalized_velocity.clamp(min=0.0)
        shortening = 0.3 * (shortening_velocity + 1.0) / (0.3 - shortening_velocity)
        lengthening = (2.34 * lengthening_velocity + 0.039) / (1.3 * lengthening_velocity + 0.039)
        return torch.where(normalized_velocity <= 0, shortening, lengthening)

    def muscle_forces(self, activation: Tensor, q: Tensor, velocity: Tensor) -> Tensor:
        activation = activation.reshape(*q.shape, 2)
        displacement = (q - self.rest_angles).unsqueeze(-1)
        length = self.optimal_lengths - self.moment_arms * displacement
        length = torch.maximum(length, 0.1 * self.optimal_lengths)
        fiber_velocity = -self.moment_arms * velocity.unsqueeze(-1)
        active_length = length / (self.optimal_lengths * (1.0 + 0.15 * (1.0 - activation)))
        force_length = torch.exp(-((active_length - 1.0) ** 2) / 0.45)
        force_velocity = self.force_velocity(fiber_velocity / (10.0 * self.optimal_lengths))
        normalized_length = length / self.optimal_lengths
        passive_exponent = (10.0 * (normalized_length - 1.0) - 5.0).clamp(max=20.0)
        passive = torch.where(normalized_length > 1.0, torch.exp(passive_exponent), 0.0)
        force = self.maximum_forces * (activation * force_length * force_velocity + passive)
        return force.flatten(-2)

    def muscle_torques(self, force: Tensor) -> Tensor:
        return (force.reshape(*force.shape[:-1], self.num_joints, 2) * self.moment_arms).sum(-1)

    def step(self, activation: Tensor, q: Tensor, velocity: Tensor, dt: float = 0.01) -> tuple[Tensor, Tensor]:
        """Advance one control interval with activation held constant."""
        dt = _positive_scalar(dt, "dt")
        substeps = math.ceil(dt / self.max_substep)
        step_size = dt / substeps
        for _ in range(substeps):
            force = self.muscle_forces(activation, q, velocity)
            torque = self.muscle_torques(force)
            acceleration = (torque - self.damping * velocity - self.stiffness * (q - self.rest_angles)) / self.inertias
            velocity = velocity + step_size * acceleration
            q = q + step_size * velocity
        return q, velocity

    def forward(self, activations: Tensor, q0: Tensor, v0: Tensor | None = None, dt: float = 0.01) -> dict[str, Tensor]:
        """Roll out [B,T,2J] activations, returning q0 at index zero.

        Activation k drives state k to k+1. The final activation is reported
        together with its instantaneous force and torque, without another step.
        """
        _validate_rollout(activations, q0, v0, self.num_joints, self.num_muscles)
        dt = _positive_scalar(dt, "dt")
        q = q0
        velocity = torch.zeros_like(q0) if v0 is None else v0
        angles, velocities, forces, torques = [], [], [], []
        for index in range(activations.shape[1]):
            activation = activations[:, index]
            force = self.muscle_forces(activation, q, velocity)
            angles.append(q)
            velocities.append(velocity)
            forces.append(force)
            torques.append(self.muscle_torques(force))
            if index + 1 < activations.shape[1]:
                q, velocity = self.step(activation, q, velocity, dt)
        return {
            "angles": torch.stack(angles, dim=1),
            "velocities": torch.stack(velocities, dim=1),
            "activations": activations,
            "forces": torch.stack(forces, dim=1),
            "torques": torch.stack(torques, dim=1),
        }


class GroupedGRUCell(nn.Module):
    """Each independent state group learns its own projection of all drives and angles."""

    def __init__(self, input_size: int, hidden_size: int, groups: int):
        super().__init__()
        if hidden_size % groups:
            raise ValueError("hidden_size must be divisible by gru_groups")
        self.hidden_size = hidden_size
        self.group_size = hidden_size // groups
        self.cells = nn.ModuleList(nn.GRUCell(input_size, self.group_size) for _ in range(groups))

    def forward(self, inputs: Tensor, hidden: Tensor) -> Tensor:
        states = hidden.split(self.group_size, dim=-1)
        return torch.cat([cell(inputs, state) for cell, state in zip(self.cells, states)], dim=-1)


class JointDriveReadout(nn.Module):
    """Residual joint-angle readout conditioned on the current pose and GRU state."""

    def __init__(self, joints, drives, hidden_size, width=32):
        super().__init__()
        self.state = nn.Linear(hidden_size + joints, width)
        self.joints = nn.Parameter(torch.randn(joints, width) * width**-0.5)
        self.keys = nn.Parameter(torch.randn(drives, width) * width**-0.5)
        self.strength = nn.Linear(1, width, bias=False)
        self.values = nn.Parameter(torch.randn(drives, width) * width**-0.5)
        self.output = nn.Linear(width, 1)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self, hidden, pose, drive):
        query = self.state(torch.cat((hidden, pose), dim=-1))[:, None] + self.joints
        key = self.keys + self.strength(drive.unsqueeze(-1))
        weights = (query @ key.transpose(1, 2) * key.shape[-1]**-0.5).softmax(dim=-1)
        values = drive.unsqueeze(-1) * self.values
        return self.output(weights @ values).squeeze(-1)


class GRUAngleDecoder(nn.Module):
    """Update hidden state from activation[k] and q[k], then read out absolute q[k+1].

    The first pose and optional initial velocity are included in the result.
    Velocities after frame zero are backward differences of predicted angles.
    The final hidden state belongs to the final returned pose, so a subsequent
    chunk starts at that same pose and consumes its activation exactly once.
    """

    def __init__(self, num_joints: int = 20, hidden_size: int = 128,
                 num_drives: int | None = None, gru_groups: int = 1, joint_qkv: bool = False,
                 output_mode: str = "absolute"):
        super().__init__()
        if num_joints < 1 or hidden_size < 1:
            raise ValueError("num_joints and hidden_size must be positive")
        if output_mode not in {"absolute", "delta"}:
            raise ValueError("output_mode must be 'absolute' or 'delta'")
        self.output_mode = output_mode
        self.num_joints = num_joints
        self.num_muscles = 2 * num_joints if num_drives is None else num_drives
        if type(self.num_muscles) is not int or self.num_muscles < 1:
            raise ValueError("num_drives must be a positive integer")
        if type(gru_groups) is not int or gru_groups < 1:
            raise ValueError("gru_groups must be a positive integer")
        input_size = self.num_muscles + num_joints
        if gru_groups == 1:
            self.cell = nn.GRUCell(input_size, hidden_size)
        else:
            self.cell = GroupedGRUCell(input_size, hidden_size, gru_groups)
        self.readout = nn.Linear(hidden_size, num_joints)
        self.joint_qkv = JointDriveReadout(num_joints, self.num_muscles, hidden_size) if joint_qkv else None

    def forward(
        self,
        activations: Tensor,
        q0: Tensor,
        v0: Tensor | None = None,
        dt: float = 0.01,
        *,
        hidden: Tensor | None = None,
    ) -> dict[str, Tensor]:
        _validate_rollout(activations, q0, v0, self.num_joints, self.num_muscles)
        dt = _positive_scalar(dt, "dt")
        hidden_shape = (q0.shape[0], self.cell.hidden_size)
        if hidden is None:
            hidden = q0.new_zeros(hidden_shape)
        elif hidden.shape != hidden_shape:
            raise ValueError(f"hidden must have shape {hidden_shape}")
        angles = [q0]
        for activation in activations[:, :-1].unbind(dim=1):
            hidden = self.cell(torch.cat((activation, angles[-1]), dim=-1), hidden)
            pose = self.readout(hidden)
            if self.joint_qkv is not None:
                pose = pose + self.joint_qkv(hidden, angles[-1], activation)
            if self.output_mode == "delta":
                pose = angles[-1] + pose
            angles.append(pose.to(q0.dtype))
        trajectory = torch.stack(angles, dim=1)
        initial_velocity = torch.zeros_like(q0) if v0 is None else v0
        velocities = torch.cat((initial_velocity[:, None], trajectory.diff(dim=1) / dt), dim=1)
        return {
            "angles": trajectory,
            "velocities": velocities,
            "activations": activations,
            "final_hidden": hidden,
        }


class GatedPersistentMotionDecoder(nn.Module):
    """Read causal drive histories with a motion-state query and predict absolute pose."""

    def __init__(self, num_joints: int, num_drives: int, hidden_size: int = 128,
                 history_steps: int = 11, attention_width: int = 32, num_heads: int = 4):
        super().__init__()
        if min(num_joints, num_drives, hidden_size, history_steps, attention_width, num_heads) < 1:
            raise ValueError("GPM dimensions must be positive")
        if attention_width % num_heads:
            raise ValueError("attention_width must be divisible by num_heads")
        self.num_joints = num_joints
        self.num_drives = num_drives
        self.hidden_size = hidden_size
        self.history_steps = history_steps
        self.channel_embedding = nn.Embedding(num_drives, attention_width)
        self.history_projection = nn.Linear(history_steps, attention_width)
        self.state_projection = nn.Sequential(
            nn.Linear(2 * num_joints + hidden_size, hidden_size), nn.GELU(),
        )
        self.query = nn.Linear(hidden_size, attention_width)
        self.attention = nn.MultiheadAttention(attention_width, num_heads, batch_first=True)
        self.update = nn.Linear(hidden_size + attention_width, 2 * hidden_size)
        self.readout = nn.Sequential(nn.Linear(hidden_size, hidden_size), nn.GELU(),
                                     nn.Linear(hidden_size, num_joints))

    def forward(self, activations: Tensor, q0: Tensor, v0: Tensor | None = None,
                dt: float = 0.01, *, hidden: Tensor | None = None,
                drive_history: Tensor | None = None) -> dict[str, Tensor]:
        _validate_rollout(activations, q0, v0, self.num_joints, self.num_drives)
        dt = _positive_scalar(dt, "dt")
        batch = q0.shape[0]
        if hidden is None:
            hidden = q0.new_zeros(batch, self.hidden_size)
        elif hidden.shape != (batch, self.hidden_size):
            raise ValueError("Unexpected GPM hidden-state shape")
        prior_shape = (batch, self.history_steps - 1, self.num_drives)
        if drive_history is None:
            drive_history = activations.new_zeros(prior_shape)
        elif drive_history.shape != prior_shape:
            raise ValueError(f"drive_history must have shape {prior_shape}")

        # The last anchor is the first input of the next chunk. Consume it there.
        past = torch.cat((drive_history, activations[:, :-1]), dim=1)
        velocity = torch.zeros_like(q0) if v0 is None else v0
        displacement = velocity * dt
        pose = q0
        poses = [pose]
        for t in range(activations.shape[1] - 1):
            histories = past[:, t:t + self.history_steps].transpose(1, 2)
            tokens = torch.nn.functional.gelu(self.history_projection(histories) + self.channel_embedding.weight)
            state = self.state_projection(torch.cat((pose, displacement, hidden), dim=-1))
            query = self.query(state).unsqueeze(1)
            context, _ = self.attention(query, tokens, tokens, need_weights=False)
            gate, proposal = self.update(torch.cat((state, context.squeeze(1)), dim=-1)).chunk(2, dim=-1)
            gate = gate.sigmoid()
            hidden = (1 - gate) * hidden + gate * proposal.tanh()
            next_pose = self.readout(hidden).to(q0.dtype)
            displacement = next_pose - pose
            pose = next_pose
            poses.append(pose)

        trajectory = torch.stack(poses, dim=1)
        return {
            "angles": trajectory,
            "velocities": torch.cat((velocity[:, None], trajectory.diff(dim=1) / dt), dim=1),
            "activations": activations,
            "final_hidden": hidden,
            "final_drive_history": past[:, activations.shape[1] - 1:].contiguous(),
        }


class ActivationMemoryGRUDecoder(GRUAngleDecoder):
    """Filter each encoder drive before advancing the absolute-angle GRU."""

    def __init__(self, num_joints: int = 20, hidden_size: int = 128, initial_alpha: float = 0.5,
                 num_drives: int | None = None, gru_groups: int = 1):
        super().__init__(num_joints, hidden_size, num_drives, gru_groups)
        if not 0 < initial_alpha < 1:
            raise ValueError("initial_alpha must lie strictly between 0 and 1")
        self.alpha_logits = nn.Parameter(torch.full(
            (self.num_muscles,), math.log(initial_alpha / (1 - initial_alpha))
        ))

    @property
    def alpha(self) -> Tensor:
        return self.alpha_logits.sigmoid()

    def forward(
        self,
        drives: Tensor,
        q0: Tensor,
        v0: Tensor | None = None,
        dt: float = 0.01,
        *,
        hidden: Tensor | None = None,
        previous_activation: Tensor | None = None,
    ) -> dict[str, Tensor]:
        _validate_rollout(drives, q0, v0, self.num_joints, self.num_muscles)
        if previous_activation is None:
            previous_activation = q0.new_zeros(q0.shape[0], self.num_muscles)
        elif previous_activation.shape != drives[:, 0].shape:
            raise ValueError("previous_activation must have shape [batch, num_muscles]")

        # Keep the pre-anchor state. The next chunk (or intervention branch)
        # starts at the same final pose and reads that anchor's drive again.
        states = [previous_activation]
        alpha = self.alpha
        for drive in drives.unbind(dim=1):
            states.append(states[-1] + alpha * (drive - states[-1]))
        result = super().forward(torch.stack(states[1:], dim=1), q0, v0, dt, hidden=hidden)
        result["drives"] = drives
        result["final_previous_activation"] = states[-2]
        return result


class CNNHand(nn.Module):
    """Past-window EMG encoder with a stateful hand decoder.

    Input [B,16,H+(T-1)*S] produces T states. Window k ends at input index
    H-1+k*S. No future input enters an earlier activation or angle. All
    channels use the same train-set standardization before this module.
    """

    def __init__(
        self,
        history_samples: int = 400,
        output_stride: int = 20,
        num_joints: int = 20,
        dropout: float = 0.2,
        encoder_chunk_size: int = 1024,
        dt: float = 0.01,
        decoder_kwargs: dict | None = None,
        decoder_type: str = "msk",
        encoder_type: str = "cnn",
        encoder_kwargs: dict | None = None,
        num_drives: int | None = None,
        activation_memory: bool | None = None,
        gru_groups: int = 1,
        zero_emg: bool = False,
    ):
        super().__init__()
        if history_samples < 1 or output_stride < 1 or encoder_chunk_size < 1:
            raise ValueError("history_samples, output_stride and encoder_chunk_size must be positive")
        self.history_samples = history_samples
        self.output_stride = output_stride
        self.num_joints = num_joints
        self.encoder_chunk_size = encoder_chunk_size
        self.dt = _positive_scalar(dt, "dt")
        self.zero_emg = zero_emg
        self.encoder_type = encoder_type
        self.num_drives = 2 * num_joints if num_drives is None else num_drives
        self.gru_groups = gru_groups
        if type(self.num_drives) is not int or self.num_drives < 1:
            raise ValueError("num_drives must be a positive integer")
        if activation_memory is not None and type(activation_memory) is not bool:
            raise ValueError("activation_memory must be true, false, or null")
        if encoder_type == "cnn":
            if encoder_kwargs:
                raise ValueError("encoder_kwargs are only supported for Transformer encoders")
            self.encoder = ActivationCNN(self.num_drives, dropout=dropout)
        elif encoder_type in ("transformer_b", "transformer_bc"):
            options = dict(encoder_kwargs or {})
            token_samples = options.get("token_samples", 20)
            if type(token_samples) is not int or token_samples < 1 or history_samples % token_samples:
                raise ValueError("history_samples must be divisible by a positive integer token_samples")
            readout = "b" if encoder_type == "transformer_b" else "b_plus_c"
            if decoder_type == "direct":
                if encoder_type != "transformer_b" or activation_memory or num_drives is not None:
                    raise ValueError("Direct requires B without drives or activation memory")
                readout = "features"
                self.num_drives = 0
            self.encoder = ControlTransformer(self.num_drives, readout=readout, dropout=dropout, **options)
        else:
            raise ValueError(f"Unknown encoder_type {encoder_type!r}")

        # An explicit switch overrides the historical gru_activation_memory alias.
        options = dict(decoder_kwargs or {})
        if decoder_type == "msk":
            if activation_memory or gru_groups != 1 or self.num_drives != 2 * num_joints:
                raise ValueError("MSK requires two drives per joint and does not use activation memory or grouped GRUs")
            self.decoder = LumpedMSKDecoder(num_joints=num_joints, **options)
        elif decoder_type == "direct":
            if encoder_type != "transformer_b":
                raise ValueError("Direct requires transformer_b")
            width = self.encoder.final_norm.normalized_shape[0]
            size = options.get("hidden_size", 128)
            self.decoder = nn.Sequential(nn.Linear(width + num_joints, size), nn.GELU(),
                                         nn.Linear(size, num_joints))
        elif decoder_type == "gpm":
            if activation_memory or gru_groups != 1:
                raise ValueError("GPM requires activation_memory off and gru_groups=1")
            self.decoder = GatedPersistentMotionDecoder(num_joints, self.num_drives, **options)
        elif decoder_type in ("gru", "gru_activation_memory"):
            use_memory = decoder_type == "gru_activation_memory" if activation_memory is None else activation_memory
            if use_memory:
                self.decoder = ActivationMemoryGRUDecoder(num_joints=num_joints, num_drives=self.num_drives,
                                                         gru_groups=gru_groups, **options)
                decoder_type = "gru_activation_memory"
            else:
                options.pop("initial_alpha", None)
                self.decoder = GRUAngleDecoder(num_joints=num_joints, num_drives=self.num_drives,
                                              gru_groups=gru_groups, **options)
                decoder_type = "gru"
        else:
            raise ValueError(f"Unknown decoder_type {decoder_type!r}. Choose 'msk', 'gru', 'gru_activation_memory' or 'gpm'.")
        self.decoder_type = decoder_type

    def encode_drives(self, emg: Tensor) -> Tensor:
        if self.decoder_type == "direct":
            raise ValueError("Direct has no drive interface")
        return self._encode_windows(emg)

    def _encode_windows(self, emg: Tensor) -> Tensor:
        """Encode each output anchor with the configured causal EMG window."""
        if emg.ndim != 3 or emg.shape[1] != 16:
            raise ValueError("emg must have shape [batch, 16, samples]")
        remaining = emg.shape[-1] - self.history_samples
        if remaining < 0 or remaining % self.output_stride:
            raise ValueError("EMG length must equal history_samples + (steps-1)*output_stride")
        if self.zero_emg:
            emg = torch.zeros_like(emg)
        windows = emg.unfold(-1, self.history_samples, self.output_stride)
        batch, channels, steps, history = windows.shape
        if getattr(self, 'share_patches', False):
            # Starts of 32-sample patches on a 20-sample hop lie on a 4-sample grid.
            enc = self.encoder
            assert (history, self.output_stride, enc.token_samples) == (1792, 20, 32)
            assert enc.electrode_projection and enc.readout == 'b' and enc.drive_activation == 'sigmoid'
            patches = emg.unfold(-1, 32, 4).transpose(1, 2)
            projected = torch.cat([enc.patch_projection(p) for p in
                                   patches.split(60000 // batch, dim=1)], dim=1)
            ids = (5 * torch.arange(steps, device=emg.device)[:, None] +
                   8 * torch.arange(56, device=emg.device))
            tokens = projected[:, ids].flatten(0, 1)
            outputs = [enc.temporal(t)[:, -1] for t in tokens.split(self.encoder_chunk_size)]
            return enc.shared_head(torch.cat(outputs)).sigmoid().view(batch, steps, -1)
        # Chunk on the window axis before contiguous copies to bound memory.
        activations = []
        windows_per_chunk = max(1, self.encoder_chunk_size // batch)
        for start in range(0, steps, windows_per_chunk):
            stop = min(start + windows_per_chunk, steps)
            block = windows[:, :, start:stop, :].permute(0, 2, 1, 3).reshape(-1, channels, history)
            activation = self.encoder(block).reshape(batch, stop - start, -1)
            activations.append(activation)
        return torch.cat(activations, dim=1)

    def forward(
        self,
        emg: Tensor,
        q0: Tensor,
        v0: Tensor | None = None,
        dt: float | None = None,
        *,
        hidden: Tensor | None = None,
        previous_activation: Tensor | None = None,
        drive_history: Tensor | None = None,
    ) -> dict[str, Tensor]:
        activation_sequence = self._encode_windows(emg)
        step_dt = self.dt if dt is None else dt
        if drive_history is not None and self.decoder_type != "gpm":
            raise ValueError("Only GPM accepts a drive history")
        if self.decoder_type == "gru_activation_memory":
            return self.decoder(activation_sequence, q0, v0, step_dt, hidden=hidden,
                                previous_activation=previous_activation)
        if previous_activation is not None:
            raise ValueError("Only gru_activation_memory accepts a previous activation")
        if self.decoder_type == "direct":
            # Preserve the original window pose across overlapping evaluation chunks.
            initial = q0 if hidden is None else hidden
            features = activation_sequence[:, :-1]
            condition = initial[:, None].expand(-1, features.size(1), -1)
            predicted = self.decoder(torch.cat((features, condition), dim=-1))
            angles = torch.cat((q0[:, None], predicted.to(q0.dtype)), dim=1)
            velocity = torch.zeros_like(q0) if v0 is None else v0
            return dict(angles=angles, final_hidden=initial,
                        velocities=torch.cat((velocity[:, None], angles.diff(dim=1) / step_dt), dim=1))
        if self.decoder_type == "gpm":
            return self.decoder(activation_sequence, q0, v0, step_dt, hidden=hidden, drive_history=drive_history)
        if self.decoder_type == "gru":
            return self.decoder(activation_sequence, q0, v0, step_dt, hidden=hidden)
        if hidden is not None:
            raise ValueError("Only the GRU decoder accepts a hidden state")
        return self.decoder(activation_sequence, q0, v0, step_dt)


# Keep the original constructor and parameter names available to baseline callers.
CNNMSK = CNNHand
