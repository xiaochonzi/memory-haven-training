"""Reduced Gaussian Blendshapes MLP (K=6 compact dynamic micro-region basis weights).

Implements a lightweight expression+jaw conditioned MLP with a strict neutral zero-delta
invariant: ``w = tanh(net(cond) - net(0))``, guaranteeing exact zero output for neutral
condition vectors and all static orbit frames (``timestep == 0``).
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

BS_COND_DIM: int = 103
BS_EXPR_DIM: int = 100
BS_JAW_DIM: int = 3
BS_HIDDEN_DIM: int = 32
BS_DEFAULT_K: int = 6
BS_MAX_WORLD_DXYZ_M: float = 0.0025
SH0_C0: float = 0.28209479177387814
BS_MAX_DDC: float = 0.35 / SH0_C0


def build_blendshape_cond(expr: torch.Tensor, jaw_pose: torch.Tensor) -> torch.Tensor:
    """Concatenate ``expr[:100]`` and ``jaw_pose[:3]`` into a 103-dim conditioning tensor."""
    if expr.ndim == 1:
        expr_100 = expr[:BS_EXPR_DIM]
        if expr_100.shape[0] < BS_EXPR_DIM:
            pad = expr.new_zeros((BS_EXPR_DIM - expr_100.shape[0],))
            expr_100 = torch.cat([expr_100, pad], dim=0)
        jaw_3 = jaw_pose[:BS_JAW_DIM]
        return torch.cat([expr_100, jaw_3], dim=0)

    expr_100 = expr[..., :BS_EXPR_DIM]
    if expr_100.shape[-1] < BS_EXPR_DIM:
        pad_shape = (*expr_100.shape[:-1], BS_EXPR_DIM - expr_100.shape[-1])
        expr_100 = torch.cat([expr_100, expr.new_zeros(pad_shape)], dim=-1)
    jaw_3 = jaw_pose[..., :BS_JAW_DIM]
    return torch.cat([expr_100, jaw_3], dim=-1)


class ReducedBlendshapeMLP(nn.Module):
    """Lightweight 2-layer MLP predicting ``K`` bounded blendshape weights in ``(-1, 1)``.

    Architecture: ``Linear(103, 32) -> SiLU -> Linear(32, K)``, with small final-layer init
    (``std=1e-3, bias=0``) and strict zero-neutral centering ``tanh(net(cond) - net(0))``.
    """

    def __init__(
        self,
        num_bases: int = BS_DEFAULT_K,
        cond_dim: int = BS_COND_DIM,
        hidden_dim: int = BS_HIDDEN_DIM,
    ) -> None:
        super().__init__()
        self.num_bases = int(num_bases)
        self.cond_dim = int(cond_dim)
        self.hidden_dim = int(hidden_dim)
        self.fc1 = nn.Linear(self.cond_dim, self.hidden_dim)
        self.act = nn.SiLU()
        self.fc2 = nn.Linear(self.hidden_dim, self.num_bases)
        nn.init.normal_(self.fc2.weight, mean=0.0, std=1e-3)
        nn.init.zeros_(self.fc2.bias)

    def raw_forward(self, cond: torch.Tensor) -> torch.Tensor:
        """Evaluate raw uncentered MLP logits."""
        return self.fc2(self.act(self.fc1(cond)))

    def forward(self, cond: torch.Tensor) -> torch.Tensor:
        """Evaluate neutral-centered blendshape weights ``tanh(net(cond) - net(0))``."""
        zeros = torch.zeros_like(cond)
        return torch.tanh(self.raw_forward(cond) - self.raw_forward(zeros))

    def export_numpy_weights(self) -> dict[str, np.ndarray]:
        """Return detached float32 NumPy copies of MLP weights for GVB1 serialization."""
        return {
            "w1": self.fc1.weight.detach().cpu().numpy().astype(np.float32),
            "b1": self.fc1.bias.detach().cpu().numpy().astype(np.float32),
            "w2": self.fc2.weight.detach().cpu().numpy().astype(np.float32),
            "b2": self.fc2.bias.detach().cpu().numpy().astype(np.float32),
        }
