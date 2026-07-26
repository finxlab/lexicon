"""Held-out semantic alignment statistics for LEXICON explanations.

The functions in this module deliberately evaluate the prediction path rather
than a post-hoc explainer.  For each atomic family they compare the model's
high-versus-low anchor activation with the observed, same-date
cross-sectional percentile of the corresponding Alpha158 characteristic.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from src.language.concepts import AtomicFamily, percentile_ranks


def prediction_path_family_activation(
    h_pred: torch.Tensor,
    concept_embeddings: torch.Tensor,
    families: Sequence[AtomicFamily],
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return high-minus-low family activation and z-scored anchor exposure.

    The anchor exposure is computed exactly as in the model's ``anchor``
    exposure path: cosine alignment followed by a same-date cross-sectional
    z-score for every anchor.  Anchors must be ordered low/neutral/high within
    each family, as produced by :func:`build_atomic_anchors`.
    """

    expected = 3 * len(families)
    if concept_embeddings.ndim != 2 or concept_embeddings.shape[0] != expected:
        raise ValueError(
            f"Expected {expected} concept embeddings for {len(families)} families, "
            f"got {tuple(concept_embeddings.shape)}"
        )
    if h_pred.ndim != 2 or h_pred.shape[1] != concept_embeddings.shape[1]:
        raise ValueError(
            "h_pred and concept_embeddings must be 2-D with the same embedding dimension"
        )

    anchor_exposure = h_pred @ F.normalize(concept_embeddings, dim=-1).t()
    anchor_exposure = (
        anchor_exposure - anchor_exposure.mean(dim=0, keepdim=True)
    ) / anchor_exposure.std(dim=0, unbiased=False, keepdim=True).clamp(min=eps)
    grouped = anchor_exposure.view(h_pred.shape[0], len(families), 3)
    activation = grouped[:, :, 2] - grouped[:, :, 0]
    return activation, anchor_exposure


def observed_family_percentiles(
    last_features: torch.Tensor,
    families: Sequence[AtomicFamily],
) -> torch.Tensor:
    """Observed same-date characteristic percentiles, oriented low to high."""

    if last_features.ndim != 2:
        raise ValueError(f"last_features must be (N, C), got {tuple(last_features.shape)}")
    indices = torch.as_tensor(
        [family.feature_index for family in families],
        device=last_features.device,
        dtype=torch.long,
    )
    signs = torch.as_tensor(
        [family.feature_sign for family in families],
        device=last_features.device,
        dtype=last_features.dtype,
    )
    oriented = last_features.index_select(1, indices) * signs.unsqueeze(0)
    return percentile_ranks(oriented)


def columnwise_spearman(
    left: torch.Tensor,
    right: torch.Tensor,
    eps: float = 1e-12,
) -> torch.Tensor:
    """Tie-aware Spearman correlation for every column of one cross-section."""

    if left.shape != right.shape or left.ndim != 2:
        raise ValueError(
            f"left and right must have the same (N, F) shape, got {left.shape} and {right.shape}"
        )
    left_rank = percentile_ranks(left)
    right_rank = percentile_ranks(right)
    left_centered = left_rank - left_rank.mean(dim=0, keepdim=True)
    right_centered = right_rank - right_rank.mean(dim=0, keepdim=True)
    numerator = (left_centered * right_centered).sum(dim=0)
    denominator = torch.sqrt(
        left_centered.square().sum(dim=0) * right_centered.square().sum(dim=0)
    )
    correlation = numerator / denominator.clamp(min=eps)
    return torch.where(denominator > eps, correlation, torch.full_like(correlation, torch.nan))


def heldout_family_alignment(
    h_pred: torch.Tensor,
    concept_embeddings: torch.Tensor,
    last_features: torch.Tensor,
    families: Sequence[AtomicFamily],
    split: str = "sem_test",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, tuple[int, ...]]:
    """Compute held-out family correlations and return their underlying values."""

    activation, _ = prediction_path_family_activation(
        h_pred, concept_embeddings, families
    )
    observed = observed_family_percentiles(last_features, families)
    selected = tuple(index for index, family in enumerate(families) if family.split == split)
    if not selected:
        raise ValueError(f"No atomic families found for split={split!r}")
    index = torch.as_tensor(selected, device=h_pred.device, dtype=torch.long)
    selected_activation = activation.index_select(1, index)
    selected_observed = observed.index_select(1, index)
    correlation = columnwise_spearman(selected_activation, selected_observed)
    return correlation, selected_activation, selected_observed, selected


def _finite_1d(values: np.ndarray | Sequence[float]) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64).reshape(-1)
    return array[np.isfinite(array)]


def hierarchical_moving_block_bootstrap(
    daily_by_seed: Mapping[int, np.ndarray | Sequence[float]],
    *,
    comparison_by_seed: Mapping[int, np.ndarray | Sequence[float]] | None = None,
    block_length: int = 30,
    n_boot: int = 2_000,
    seed: int = 42,
) -> dict[str, float | int]:
    """Seed/date bootstrap for a mean alignment or paired alignment difference.

    Seeds are sampled with replacement.  Within each selected seed, dates are
    sampled using circular moving blocks, preserving short-range serial
    dependence.  When ``comparison_by_seed`` is given, identical seed and date
    draws are used for a paired difference.
    """

    if block_length < 1 or n_boot < 1:
        raise ValueError("block_length and n_boot must both be positive")
    seed_ids = sorted(daily_by_seed)
    if comparison_by_seed is not None:
        seed_ids = [seed_id for seed_id in seed_ids if seed_id in comparison_by_seed]
    if not seed_ids:
        raise ValueError("No seed series available for bootstrap")

    series: dict[int, np.ndarray] = {}
    for seed_id in seed_ids:
        primary = np.asarray(daily_by_seed[seed_id], dtype=np.float64).reshape(-1)
        if comparison_by_seed is None:
            clean = _finite_1d(primary)
        else:
            comparison = np.asarray(comparison_by_seed[seed_id], dtype=np.float64).reshape(-1)
            length = min(len(primary), len(comparison))
            paired = primary[:length] - comparison[:length]
            clean = _finite_1d(paired)
        if clean.size:
            series[seed_id] = clean
    seed_ids = sorted(series)
    if not seed_ids:
        raise ValueError("No finite observations available for bootstrap")

    estimate = float(np.mean(np.concatenate([series[seed_id] for seed_id in seed_ids])))
    rng = np.random.default_rng(seed)
    draws = np.empty(n_boot, dtype=np.float64)
    for draw_index in range(n_boot):
        sampled_seeds = rng.choice(seed_ids, size=len(seed_ids), replace=True)
        sampled_values: list[np.ndarray] = []
        for seed_id in sampled_seeds:
            values = series[int(seed_id)]
            length = values.size
            block = min(block_length, length)
            n_blocks = int(np.ceil(length / block))
            starts = rng.integers(0, length, size=n_blocks)
            offsets = np.arange(block)
            indices = ((starts[:, None] + offsets[None, :]) % length).reshape(-1)[:length]
            sampled_values.append(values[indices])
        draws[draw_index] = np.mean(np.concatenate(sampled_values))

    lower, upper = np.quantile(draws, [0.025, 0.975])
    p_value = 2.0 * min(
        (np.count_nonzero(draws <= 0.0) + 1.0) / (n_boot + 1.0),
        (np.count_nonzero(draws >= 0.0) + 1.0) / (n_boot + 1.0),
    )
    return {
        "estimate": estimate,
        "ci_low": float(lower),
        "ci_high": float(upper),
        "p_value_two_sided": float(min(p_value, 1.0)),
        "n_seeds": len(seed_ids),
        "n_daily_observations": int(sum(series[seed_id].size for seed_id in seed_ids)),
        "block_length": int(block_length),
        "n_boot": int(n_boot),
    }
