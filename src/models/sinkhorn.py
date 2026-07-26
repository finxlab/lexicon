"""Shared log-domain Sinkhorn solver for LEXICON RnR OT components."""
from __future__ import annotations

import torch


def sinkhorn_log(
    cost: torch.Tensor,           # (N, K) non-negative cost matrix
    log_a: torch.Tensor,          # (N,)   log row marginal
    log_b: torch.Tensor,          # (K,)   log column marginal
    tau: float = 0.1,             # entropic regularization temperature
    n_iters: int = 30,            # Sinkhorn iteration count
) -> torch.Tensor:
    """Log-domain Sinkhorn (Cuturi 2013) under entropic regularization τ.

    Same routine works for (N, K) asset→code OT and (K, M) code→concept OT —
    caller passes the appropriate cost and marginals.
    """
    log_K = -cost / tau
    log_u = torch.zeros_like(log_a)
    log_v = torch.zeros_like(log_b)
    for _ in range(n_iters):
        log_u = log_a - torch.logsumexp(log_K + log_v.unsqueeze(0), dim=1)
        log_v = log_b - torch.logsumexp(log_K + log_u.unsqueeze(1), dim=0)
    return log_u.unsqueeze(1) + log_K + log_v.unsqueeze(0)
