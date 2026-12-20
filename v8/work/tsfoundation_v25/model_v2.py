"""Projection and quantile assembly used by both model classes."""
from typing import Optional
import torch
import torch.nn as nn
import torch.nn.functional as F




def _mlp_proj(in_dim: int, hidden_dim: int, out_dim: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(in_dim, hidden_dim),
        nn.GELU(),
        nn.LayerNorm(hidden_dim),
        nn.Linear(hidden_dim, out_dim),
    )


def _assemble_monotone_quantiles(
    anchor: torch.Tensor,
    raw_q: torch.Tensor,
    z_floor: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Convert raw 5-head outputs [r50, d25_lo, d10_lo, d75_hi, d90_hi] into ordered quantiles.

    Guarantees q10 <= q25 <= q50 <= q75 <= q90 by construction (0% quantile crossing).
    Optionally enforces causal non-negativity floor z_floor (-win_mean / scale) for non-negative histories.
    """
    r50 = raw_q[:, :, 0]
    # Softplus gaps initialized cleanly around modest spread (~0.25-0.4 sigma)
    gap_25 = F.softplus(raw_q[:, :, 1] - 1.0)
    gap_10 = F.softplus(raw_q[:, :, 2] - 1.0)
    gap_75 = F.softplus(raw_q[:, :, 3] - 1.0)
    gap_90 = F.softplus(raw_q[:, :, 4] - 1.0)

    q50 = anchor.squeeze(-1) + r50
    q25 = q50 - gap_25
    q10 = q25 - gap_10
    q75 = q50 + gap_75
    q90 = q75 + gap_90
    q_all = torch.stack([q10, q25, q50, q75, q90], dim=-1)

    if z_floor is not None:
        # A common lower bound preserves exact monotonicity (max(a, c) <= max(b, c) if a <= b!)
        q_all = torch.maximum(q_all, z_floor.unsqueeze(-1))
    return q_all
