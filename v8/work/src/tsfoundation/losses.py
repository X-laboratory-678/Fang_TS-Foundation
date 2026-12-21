"""Multi-quantile pinball, first-difference trajectory, and margin preference losses."""
from typing import Optional, Sequence
import torch
import torch.nn.functional as F

QUANTILES = (0.1, 0.25, 0.5, 0.75, 0.9)
Q_WEIGHTS = (0.5, 0.75, 2.0, 0.75, 0.5)
Q_MEDIAN_IDX = 2


def quantile_trajectory_loss(
    q_pred: torch.Tensor,
    y_norm: torch.Tensor,
    z_last: torch.Tensor,
    delta_weight: float = 0.20,
    pref_negatives: Optional[Sequence[torch.Tensor]] = None,
    pref_weight: float = 0.0,
) -> torch.Tensor:
    """Weighted pinball loss + trajectory first-difference L1 + optional margin preference term.

    Args:
        q_pred: Predicted normalized quantiles of shape (B, H, 5).
        y_norm: Target normalized trajectory of shape (B, H).
        z_last: Last observed normalized value of shape (B, 1).
        delta_weight: Weight on first-difference trajectory error.
        pref_negatives: Optional list of negative reference trajectories of shape (B, H).
        pref_weight: Weight on pairwise softplus margin term (used in Stage-2 preference-augmented output calibration).
    """
    y_c = torch.clamp(y_norm, -20.0, 20.0)
    qs = torch.tensor(QUANTILES, device=q_pred.device, dtype=q_pred.dtype).view(1, 1, -1)
    qw = torch.tensor(Q_WEIGHTS, device=q_pred.device, dtype=q_pred.dtype).view(1, 1, -1)

    err = y_c.unsqueeze(-1) - q_pred
    pinball = torch.maximum(qs * err, (qs - 1.0) * err)
    loss = (pinball * qw).sum(dim=-1).mean() / qw.sum()

    med = q_pred[:, :, Q_MEDIAN_IDX]
    d_pred = torch.diff(torch.cat([z_last, med], dim=1), dim=1)
    d_true = torch.diff(torch.cat([z_last, y_c], dim=1), dim=1)
    loss = loss + delta_weight * (d_pred - d_true).abs().mean()

    if pref_weight > 0.0 and pref_negatives:
        e_model = (med - y_c).abs().mean(dim=1)
        margins = [
            F.softplus(2.0 * (e_model - (neg - y_c).abs().mean(dim=1))).mean()
            for neg in pref_negatives
        ]
        loss = loss + pref_weight * sum(margins) / len(margins)

    return loss
