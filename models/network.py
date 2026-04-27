"""MLP emulator: phi (R^5) -> (n_M, n_z, n_bins) tensor of P_emu_i(M, z; phi).

Per emulator_project.tex §7: per-bin sigmoid output (not softmax) because
sum_i P_emu_i <= 1 strictly. Loss trained on logits against the numerical
ground-truth in probability space.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn


@dataclass
class EmulatorSpec:
    input_dim: int        # len(phi) = 5 for HOD
    n_M: int
    n_z: int
    n_bins: int
    hidden: int = 256
    n_layers: int = 5
    activation: str = "silu"  # 'silu', 'gelu', 'relu'


def _act(name: str) -> nn.Module:
    table = {"silu": nn.SiLU, "gelu": nn.GELU, "relu": nn.ReLU}
    return table[name.lower()]()


class PhiNormalizer(nn.Module):
    """Linear rescale of phi from [low, high] to [-1, 1]."""
    def __init__(self, low: np.ndarray, high: np.ndarray):
        super().__init__()
        low = np.asarray(low, dtype=np.float32)
        high = np.asarray(high, dtype=np.float32)
        center = 0.5 * (low + high)
        half = 0.5 * (high - low)
        self.register_buffer("center", torch.from_numpy(center))
        self.register_buffer("half_range", torch.from_numpy(half))

    def forward(self, phi: torch.Tensor) -> torch.Tensor:
        return (phi - self.center) / self.half_range


class Emulator(nn.Module):
    """MLP with sigmoid output; predicts P_emu on the full (M, z, bin) grid."""

    def __init__(self, spec: EmulatorSpec, phi_low: np.ndarray, phi_high: np.ndarray):
        super().__init__()
        self.spec = spec
        self.normalize = PhiNormalizer(phi_low, phi_high)

        d_out = spec.n_M * spec.n_z * spec.n_bins
        layers: list[nn.Module] = [nn.Linear(spec.input_dim, spec.hidden), _act(spec.activation)]
        for _ in range(spec.n_layers - 2):
            layers += [nn.Linear(spec.hidden, spec.hidden), _act(spec.activation)]
        layers += [nn.Linear(spec.hidden, d_out)]
        self.net = nn.Sequential(*layers)

    def forward(self, phi: torch.Tensor) -> torch.Tensor:
        """Returns P_emu, shape (..., n_M, n_z, n_bins), in [0, 1]."""
        return torch.sigmoid(self.logits(phi))

    def logits(self, phi: torch.Tensor) -> torch.Tensor:
        """Raw logits (pre-sigmoid); training target is logit(P_true)."""
        z = self.normalize(phi)
        logits = self.net(z)
        return logits.view(*phi.shape[:-1], self.spec.n_M, self.spec.n_z, self.spec.n_bins)


__all__ = ["EmulatorSpec", "Emulator", "PhiNormalizer"]
