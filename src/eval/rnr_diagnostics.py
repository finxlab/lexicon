"""Diagnostics for the LEXICON R&R experiment protocol."""
from __future__ import annotations

import torch
import torch.nn.functional as F


def _effective_rank(x: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    x = x.float()
    if x.ndim != 2 or min(x.shape) == 0:
        return torch.zeros((), device=x.device)
    s = torch.linalg.svdvals(x)
    p = s / s.sum().clamp(min=eps)
    entropy = -(p * p.clamp(min=eps).log()).sum()
    return entropy.exp()


def _entropy(p: torch.Tensor, dim: int = -1, eps: float = 1e-12) -> torch.Tensor:
    p = p.float().clamp(min=eps)
    p = p / p.sum(dim=dim, keepdim=True).clamp(min=eps)
    return -(p * p.log()).sum(dim=dim)


def _name_margin(q_m_given_k: torch.Tensor) -> torch.Tensor:
    if q_m_given_k.shape[-1] < 2:
        return torch.ones((), device=q_m_given_k.device)
    top2 = q_m_given_k.topk(k=2, dim=-1).values
    return (top2[:, 0] - top2[:, 1]).mean()


def _proxy_coverage(q_m_given_k: torch.Tensor, proxy_keys: tuple[str | None, ...] | None) -> torch.Tensor:
    if not proxy_keys:
        return torch.zeros((), device=q_m_given_k.device)
    top_idx = q_m_given_k.argmax(dim=-1).detach().cpu().tolist()
    covered = [bool(proxy_keys[i]) for i in top_idx]
    return torch.tensor(
        sum(covered) / max(len(covered), 1),
        device=q_m_given_k.device,
        dtype=q_m_given_k.dtype,
    )


def _pairwise_cosine_stats(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    if x.shape[0] <= 1:
        zero = x.sum() * 0.0
        return zero, zero
    cos = F.normalize(x, dim=-1) @ F.normalize(x, dim=-1).t()
    mask = ~torch.eye(cos.shape[0], dtype=torch.bool, device=cos.device)
    vals = cos[mask]
    return vals.max(), vals.mean()


def _top_overlap(q_m_given_k: torch.Tensor, top_r: int = 5) -> torch.Tensor:
    K = q_m_given_k.shape[0]
    if K <= 1:
        return q_m_given_k.sum() * 0.0
    top_r = min(top_r, q_m_given_k.shape[1])
    top = q_m_given_k.topk(top_r, dim=-1).indices
    membership = torch.zeros(
        (K, q_m_given_k.shape[1]),
        device=q_m_given_k.device,
        dtype=torch.float32,
    ).scatter_(1, top, 1.0)
    pairwise_overlap = membership @ membership.t()
    rows, cols = torch.triu_indices(K, K, offset=1, device=q_m_given_k.device)
    return (pairwise_overlap[rows, cols] / float(top_r)).mean()


def rnr_diagnostics(
    out,
    concept_embeddings: torch.Tensor,
    proxy_keys: tuple[str | None, ...] | None = None,
) -> dict[str, torch.Tensor]:
    """Return scalar diagnostics aligned with the R&R codebook/residual audits."""
    with torch.no_grad():
        concept_norm = F.normalize(concept_embeddings, dim=-1)
        factor_norm = F.normalize(out.factor_directions, dim=-1)
        name_entropy = _entropy(out.q_m_given_k, dim=-1)
        mu_entropy = _entropy(out.mu, dim=0)
        top5_mass = out.q_m_given_k.topk(min(5, out.q_m_given_k.shape[1]), dim=-1).values.sum(dim=-1)
        pair_max, pair_mean = _pairwise_cosine_stats(factor_norm)
        activation = out.factor_signal.abs().clamp(min=1e-12)
        activation = activation / activation.sum().clamp(min=1e-12)
        activation_entropy = _entropy(activation, dim=0)
        named_abs = out.named_score.abs()
        alpha_abs = out.alpha.abs()
        residual_share = (alpha_abs / (alpha_abs + named_abs).clamp(min=1e-12)).mean()
        router_entropy = _entropy(out.router_probs, dim=-1).mean()
        router_load = out.router_probs.mean(dim=0)

        return {
            "concept_effective_rank": _effective_rank(concept_norm),
            "factor_effective_rank": _effective_rank(factor_norm),
            "mu_entropy_norm": mu_entropy / torch.log(torch.tensor(float(out.mu.numel()), device=out.mu.device)),
            "mu_min": out.mu.min(),
            "mu_max": out.mu.max(),
            "top5_concept_mass": top5_mass.mean(),
            "name_entropy": name_entropy.mean(),
            "name_neff": name_entropy.exp().mean(),
            "name_margin": _name_margin(out.q_m_given_k),
            "top_concept_overlap": _top_overlap(out.q_m_given_k, top_r=5),
            "pairwise_codeword_cos_max": pair_max,
            "pairwise_codeword_cos_mean": pair_mean,
            "activation_entropy_norm": activation_entropy / torch.log(torch.tensor(float(out.factor_signal.numel()), device=out.factor_signal.device)),
            "factor_contribution_abs_mean": out.factor_contributions.abs().mean(),
            "residual_abs_share": residual_share,
            "router_entropy": router_entropy,
            "router_load_max": router_load.max(),
            "proxy_coverage": _proxy_coverage(out.q_m_given_k, proxy_keys),
        }
