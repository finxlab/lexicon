"""Cross-sectional return prediction loss (LEXICON_design.md §7).

Dispatcher with three modes (ported verbatim from V15 train_joint for continuity):
    "mse"     : MSE on rank-normalized return (magnitude-only)
    "ranknet" : pairwise BCE on score diffs (Burges 2005; listwise within-date)
    "hybrid"  : λ_rank · ranknet + λ_mse · mse
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


def _ranknet(
    pred: torch.Tensor,
    target: torch.Tensor,
    rank_margin: float = 0.0,
) -> torch.Tensor:
    """RankNet pairwise BCE on score diffs. O(N²); fine for N≤500."""
    diff_p = pred.unsqueeze(1) - pred.unsqueeze(0)
    diff_t = target.unsqueeze(1) - target.unsqueeze(0)
    P_ij = (diff_t > 0).float()
    mask = (diff_t.abs() > rank_margin).float()
    n_pairs = mask.sum().clamp(min=1.0)
    return F.binary_cross_entropy_with_logits(
        diff_p, P_ij, weight=mask, reduction="sum",
    ) / n_pairs


def prediction_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    mode: str = "hybrid",
    rank_margin: float = 0.0,
    lam_rank: float = 1.0,
    lam_mse: float = 0.3,
) -> torch.Tensor:
    if mode == "mse":
        return F.mse_loss(pred, target)
    if mode == "ranknet":
        return _ranknet(pred, target, rank_margin=rank_margin)
    if mode == "hybrid":
        return (
            lam_rank * _ranknet(pred, target, rank_margin=rank_margin)
            + lam_mse * F.mse_loss(pred, target)
        )
    raise ValueError(f"Unknown pred_loss mode: {mode!r}")
