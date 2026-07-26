"""Return-free semantic and geometry validation for Stage 1 artifacts.

This module has no text encoder, optimizer, return label, or Stage 2 model
dependency.  It only evaluates frozen anchor banks and train-period stock-state
compositions, which keeps the Stage 1 selection protocol auditable.
"""
from __future__ import annotations

from collections.abc import Sequence

import torch
import torch.nn.functional as F

from src.language.concepts import AtomicFamily, compose_atomic_targets

__all__ = [
    "anchor_semantic_report",
    "counterfactual_report",
    "geometry_controls",
    "geometry_report",
    "projection_report",
]


def _effective_rank(values: torch.Tensor) -> float:
    centered = values.float() - values.float().mean(dim=0, keepdim=True)
    singular_values = torch.linalg.svdvals(centered)
    weights = singular_values.square()
    weights = weights / weights.sum().clamp(min=1e-12)
    return float(torch.exp(-(weights * weights.clamp(min=1e-12).log()).sum()))


def projection_report(
    source: torch.Tensor,
    projected: torch.Tensor,
    explained_energy: float = 1.0,
) -> dict:
    """Measure absolute cosine distortion introduced by the SVD projection."""
    source = F.normalize(source.float(), dim=-1)
    projected = F.normalize(projected.float(), dim=-1)
    mask = torch.triu(torch.ones(len(source), len(source), dtype=torch.bool), diagonal=1)
    source_cosine = (source @ source.t())[mask]
    projected_cosine = (projected @ projected.t())[mask]
    correlation = float(torch.corrcoef(torch.stack([source_cosine, projected_cosine]))[0, 1])
    mae = float((source_cosine - projected_cosine).abs().mean())

    # Correlation is diagnostic only: it is unstable when source cosines are
    # tightly concentrated near one. Absolute distortion and retained energy
    # define the frozen gate.
    thresholds = {"cosine_mae_max": 0.02, "explained_energy_min": 0.999}
    failures = []
    if mae > thresholds["cosine_mae_max"]:
        failures.append("projection cosine MAE")
    if explained_energy < thresholds["explained_energy_min"]:
        failures.append("projection explained energy")
    return {
        "passed": not failures,
        "thresholds": thresholds,
        "metrics": {
            "cosine_correlation": correlation,
            "cosine_mae": mae,
            "explained_energy": explained_energy,
        },
        "failures": failures,
    }


def anchor_semantic_report(
    canonical: torch.Tensor,
    paraphrase: torch.Tensor,
    canonical_texts: Sequence[str],
    paraphrase_texts: Sequence[str],
    families: Sequence[AtomicFamily],
) -> dict:
    """Check held-out paraphrase retrieval and low-neutral-high ordering."""
    canonical = F.normalize(canonical.float(), dim=-1)
    paraphrase = F.normalize(paraphrase.float(), dim=-1)
    if canonical.shape != paraphrase.shape or canonical.shape[0] != 3 * len(families):
        raise ValueError("Atomic semantic validation requires aligned three-state anchor banks")

    similarities = paraphrase @ canonical.t()
    target = torch.arange(len(canonical))
    top5 = similarities.topk(k=min(5, len(canonical)), dim=-1).indices
    global_top1 = float((similarities.argmax(dim=-1) == target).float().mean())
    global_top5 = float(top5.eq(target.unsqueeze(-1)).any(dim=-1).float().mean())

    family_top1 = []
    for family_index in range(len(families)):
        start = 3 * family_index
        local = similarities[start:start + 3, start:start + 3]
        family_top1.append(local.argmax(dim=-1).eq(torch.arange(3)))
    family_state_top1 = float(torch.cat(family_top1).float().mean())

    grouped = canonical.view(len(families), 3, -1)
    grouped_paraphrase = paraphrase.view(len(families), 3, -1)
    state_axis = F.normalize(grouped[:, 2] - grouped[:, 0], dim=-1)

    def ordering(bank: torch.Tensor) -> tuple[float, float, float]:
        scores = (bank * state_axis.unsqueeze(1)).sum(dim=-1)
        margins = torch.minimum(scores[:, 1] - scores[:, 0], scores[:, 2] - scores[:, 1])
        return float((margins > 0.0).float().mean()), float(margins.median()), float(margins.min())

    canonical_ordering = ordering(grouped)
    paraphrase_ordering = ordering(grouped_paraphrase)
    exact_text_duplicates = (
        len(canonical_texts) - len(set(canonical_texts))
        + len(paraphrase_texts) - len(set(paraphrase_texts))
    )
    cosine = canonical @ canonical.t()
    cosine.fill_diagonal_(-1.0)
    max_off_diagonal_cosine = float(cosine.max())
    near_duplicate_pairs = int(torch.triu(cosine >= 0.99999, diagonal=1).sum())
    high_cosine_pairs = int(torch.triu(cosine >= 0.99, diagonal=1).sum())
    pairwise_values = cosine[
        torch.triu(torch.ones_like(cosine, dtype=torch.bool), diagonal=1)
    ]
    pairwise_p99 = float(torch.quantile(pairwise_values, 0.99))
    cross_horizon_values = []
    for left, left_family in enumerate(families):
        for right in range(left + 1, len(families)):
            right_family = families[right]
            if (
                left_family.descriptor == right_family.descriptor
                and left_family.horizon != right_family.horizon
            ):
                for state_index in range(3):
                    cross_horizon_values.append(
                        cosine[3 * left + state_index, 3 * right + state_index]
                    )
    cross_horizon_median = (
        float(torch.stack(cross_horizon_values).median())
        if cross_horizon_values
        else None
    )
    anchor_effective_rank = _effective_rank(canonical)
    thresholds = {
        "global_anchor_top1_min": 0.50,
        "global_anchor_top5_min": 0.90,
        "family_state_top1_min": 0.90,
        "canonical_ordering_rate_min": 0.90,
        "paraphrase_ordering_rate_min": 0.90,
        "anchor_effective_rank_min": max(4.0, 0.10 * len(canonical)),
        "pairwise_cosine_p99_max": 0.90,
        "cross_horizon_same_state_median_max": 0.90,
        "high_cosine_pairs_max": 0,
        "near_duplicate_pairs_max": 0,
        "exact_text_duplicates_max": 0,
    }
    metrics = {
        "global_anchor_retrieval_top1": global_top1,
        "global_anchor_retrieval_top5": global_top5,
        "within_family_state_retrieval_top1": family_state_top1,
        "canonical_state_ordering": {
            "pass_rate": canonical_ordering[0],
            "median_margin": canonical_ordering[1],
            "min_margin": canonical_ordering[2],
        },
        "paraphrase_state_ordering": {
            "pass_rate": paraphrase_ordering[0],
            "median_margin": paraphrase_ordering[1],
            "min_margin": paraphrase_ordering[2],
        },
        "anchor_effective_rank": anchor_effective_rank,
        "pairwise_cosine_p99": pairwise_p99,
        "cross_horizon_same_descriptor_state_median": cross_horizon_median,
        "max_off_diagonal_cosine": max_off_diagonal_cosine,
        "high_cosine_pairs_at_0.99": high_cosine_pairs,
        "near_duplicate_pairs": near_duplicate_pairs,
        "exact_text_duplicates": exact_text_duplicates,
    }
    checks = (
        (global_top1 >= thresholds["global_anchor_top1_min"], "global top-1 anchor retrieval"),
        (global_top5 >= thresholds["global_anchor_top5_min"], "global top-5 anchor retrieval"),
        (family_state_top1 >= thresholds["family_state_top1_min"], "within-family state retrieval"),
        (canonical_ordering[0] >= thresholds["canonical_ordering_rate_min"], "canonical state ordering"),
        (paraphrase_ordering[0] >= thresholds["paraphrase_ordering_rate_min"], "paraphrase state ordering"),
        (anchor_effective_rank >= thresholds["anchor_effective_rank_min"], "anchor effective rank"),
        (pairwise_p99 <= thresholds["pairwise_cosine_p99_max"], "pairwise cosine p99"),
        (
            cross_horizon_median is None
            or cross_horizon_median <= thresholds["cross_horizon_same_state_median_max"],
            "cross-horizon same-state cosine",
        ),
        (high_cosine_pairs <= thresholds["high_cosine_pairs_max"], "high-cosine anchors"),
        (near_duplicate_pairs <= thresholds["near_duplicate_pairs_max"], "near-duplicate anchors"),
        (exact_text_duplicates <= thresholds["exact_text_duplicates_max"], "duplicate anchor text"),
    )
    failures = [name for passed, name in checks if not passed]
    return {"passed": not failures, "thresholds": thresholds, "metrics": metrics, "failures": failures}


def _bootstrap_lower_bound(success: torch.Tensor, seed: int) -> float:
    values = success.float().cpu()
    if values.numel() == 0:
        return 0.0
    generator = torch.Generator().manual_seed(seed)
    indices = torch.randint(values.numel(), (1000, values.numel()), generator=generator)
    means = values[indices].mean(dim=1)
    return float(torch.quantile(means, 0.025))


def _retrieval_report(
    states: torch.Tensor,
    basis: torch.Tensor,
    paraphrase_basis: torch.Tensor,
    families: Sequence[AtomicFamily],
    seed: int,
) -> dict:
    candidate_size, max_queries = 128, 1024
    generator = torch.Generator().manual_seed(seed)
    count = min(int(states.shape[0]), max_queries)
    count -= count % candidate_size
    if count < candidate_size:
        return {"top1": 0.0, "top5": 0.0, "top1_lower": 0.0, "top5_lower": 0.0}
    indices = torch.randperm(states.shape[0], generator=generator)[:count]
    selected = states[indices]
    canonical, _ = compose_atomic_targets(selected, basis, families)
    paraphrase, _ = compose_atomic_targets(selected, paraphrase_basis, families)
    canonical = canonical.view(-1, candidate_size, canonical.shape[-1])
    paraphrase = paraphrase.view(-1, candidate_size, paraphrase.shape[-1])
    similarities = torch.bmm(paraphrase, canonical.transpose(1, 2))
    target = torch.arange(candidate_size).view(1, -1).expand(similarities.shape[0], -1)
    top = similarities.topk(k=5, dim=-1).indices
    top1 = top[..., 0].eq(target).reshape(-1)
    top5 = top.eq(target.unsqueeze(-1)).any(dim=-1).reshape(-1)
    return {
        "candidate_size": candidate_size,
        "queries": int(top1.numel()),
        "top1": float(top1.float().mean()),
        "top5": float(top5.float().mean()),
        "top1_lower": _bootstrap_lower_bound(top1, seed + 1),
        "top5_lower": _bootstrap_lower_bound(top5, seed + 2),
    }


def geometry_report(
    states: torch.Tensor,
    basis: torch.Tensor,
    paraphrase_basis: torch.Tensor,
    families: Sequence[AtomicFamily],
    seed: int,
) -> dict:
    """Evaluate whether stock-state compositions are non-collapsed and retrievable."""
    targets, valid = compose_atomic_targets(states, basis, families)
    targets = targets[valid]
    if targets.shape[0] < 128:
        raise ValueError(f"Geometry validation requires at least 128 valid targets, got {len(targets)}")

    generator = torch.Generator().manual_seed(seed)
    pair_count = min(20000, targets.shape[0] * 4)
    left = torch.randint(targets.shape[0], (pair_count,), generator=generator)
    right = torch.randint(targets.shape[0], (pair_count,), generator=generator)
    pairwise = (targets[left] * targets[right]).sum(dim=-1)
    quantiles = torch.quantile(pairwise, torch.tensor([0.05, 0.25, 0.50, 0.75, 0.95]))

    flip_count = min(2048, states.shape[0])
    flip_indices = torch.randperm(states.shape[0], generator=generator)[:flip_count]
    base_states = states[flip_indices]
    base_targets, _ = compose_atomic_targets(base_states, basis, families)
    random_targets = base_targets[torch.randperm(flip_count, generator=generator)]
    random_angle = torch.acos((base_targets * random_targets).sum(dim=-1).clamp(-1.0, 1.0)).median()
    eta = []
    for family_index, family in enumerate(families):
        if family.split != "ground":
            continue
        flipped = base_states.clone()
        current = flipped[:, family_index]
        flipped[:, family_index] = torch.where(current == 0, 2, torch.where(current == 2, 0, 2))
        flipped_targets, _ = compose_atomic_targets(flipped, basis, families)
        angle = torch.acos((base_targets * flipped_targets).sum(dim=-1).clamp(-1.0, 1.0)).median()
        eta.append(float(angle / random_angle.clamp(min=1e-8)))

    retrieval = _retrieval_report(states, basis, paraphrase_basis, families, seed)
    rho = float(targets.mean(dim=0).norm())
    effective_rank = _effective_rank(targets)
    dispersion = float(quantiles[4] - quantiles[0])
    ground_descriptor_count = len({
        family.descriptor for family in families if family.split == "ground"
    })
    thresholds = {
        "rho_max": 0.95,
        "effective_rank_min": max(4.0, 0.5 * ground_descriptor_count),
        "median_pairwise_cosine_max": 0.95,
        "pairwise_p95_minus_p05_min": 0.10,
        "median_eta_min": 0.10,
        "min_eta_min": 0.02,
        "retrieval_top1_lower_min": 10.0 / 128.0,
        "retrieval_top5_lower_min": 25.0 / 128.0,
    }
    metrics = {
        "valid_targets": int(targets.shape[0]),
        "valid_share": float(valid.float().mean()),
        "rho": rho,
        "centered_effective_rank": effective_rank,
        "pairwise_cosine": {
            "p05": float(quantiles[0]),
            "p25": float(quantiles[1]),
            "median": float(quantiles[2]),
            "p75": float(quantiles[3]),
            "p95": float(quantiles[4]),
            "p95_minus_p05": dispersion,
        },
        "state_flip_eta": {
            "median": float(torch.tensor(eta).median()),
            "min": min(eta),
            "per_ground_family": eta,
        },
        "paraphrase_composition_retrieval": retrieval,
    }
    checks = (
        (rho <= thresholds["rho_max"], "mean-direction concentration"),
        (effective_rank >= thresholds["effective_rank_min"], "centered effective rank"),
        (metrics["pairwise_cosine"]["median"] <= thresholds["median_pairwise_cosine_max"], "median pairwise cosine"),
        (dispersion >= thresholds["pairwise_p95_minus_p05_min"], "pairwise cosine dispersion"),
        (metrics["state_flip_eta"]["median"] >= thresholds["median_eta_min"], "median state-flip sensitivity"),
        (metrics["state_flip_eta"]["min"] >= thresholds["min_eta_min"], "minimum state-flip sensitivity"),
        (retrieval["top1_lower"] >= thresholds["retrieval_top1_lower_min"], "top-1 paraphrase retrieval"),
        (retrieval["top5_lower"] >= thresholds["retrieval_top5_lower_min"], "top-5 paraphrase retrieval"),
    )
    failures = [name for passed, name in checks if not passed]
    return {"passed": not failures, "thresholds": thresholds, "metrics": metrics, "failures": failures}


def counterfactual_report(
    states: torch.Tensor,
    basis: torch.Tensor,
    paraphrase_basis: torch.Tensor,
    families: Sequence[AtomicFamily],
    seed: int,
) -> dict:
    """Test whether one changed clause retrieves the changed report composition."""
    generator = torch.Generator().manual_seed(seed)
    count = min(1024, int(states.shape[0]))
    indices = torch.randperm(states.shape[0], generator=generator)[:count]
    base_states = states[indices]
    base_targets, _ = compose_atomic_targets(base_states, basis, families)
    success_rates = []
    margins = []
    for family_index, family in enumerate(families):
        if family.split != "ground":
            continue
        changed = base_states.clone()
        current = changed[:, family_index]
        changed[:, family_index] = torch.where(current == 0, 2, torch.where(current == 2, 0, 2))
        changed_targets, _ = compose_atomic_targets(changed, basis, families)
        changed_paraphrase, _ = compose_atomic_targets(changed, paraphrase_basis, families)
        positive = (changed_paraphrase * changed_targets).sum(dim=-1)
        negative = (changed_paraphrase * base_targets).sum(dim=-1)
        margin = positive - negative
        success_rates.append(float((margin > 0.0).float().mean()))
        margins.append(float(margin.median()))

    rates = torch.tensor(success_rates)
    bootstrap_generator = torch.Generator().manual_seed(seed + 1)
    bootstrap_indices = torch.randint(
        len(rates), (2000, len(rates)), generator=bootstrap_generator
    )
    bootstrap_means = rates[bootstrap_indices].mean(dim=1)
    mean_lower = float(torch.quantile(bootstrap_means, 0.025))
    family_above_chance_share = float((rates > 0.5).float().mean())
    thresholds = {
        "mean_success_lower_min": 0.50,
        "family_above_chance_share_min": 0.80,
    }
    failures = []
    if mean_lower <= thresholds["mean_success_lower_min"]:
        failures.append("mean one-clause counterfactual discrimination")
    if family_above_chance_share < thresholds["family_above_chance_share_min"]:
        failures.append("one-clause counterfactual family coverage")
    return {
        "passed": not failures,
        "thresholds": thresholds,
        "metrics": {
            "queries_per_ground_family": count,
            "mean_success_rate": float(rates.mean()),
            "mean_success_rate_bootstrap_lower": mean_lower,
            "family_above_chance_share": family_above_chance_share,
            "min_family_success_rate": min(success_rates),
            "median_margin": float(torch.tensor(margins).median()),
            "per_ground_family_success_rate": success_rates,
            "below_chance_ground_families": [
                family.family_id
                for family, rate in zip(
                    (family for family in families if family.split == "ground"), success_rates
                )
                if rate <= 0.5
            ],
        },
        "failures": failures,
    }


def geometry_controls(
    states: torch.Tensor,
    families: Sequence[AtomicFamily],
    selected_basis: torch.Tensor,
    paraphrase_basis: torch.Tensor,
    seed: int,
) -> dict:
    """Evaluate symbolic and state-shuffled controls with the same geometry gate."""
    anchor_count = 3 * len(families)
    one_hot = torch.eye(anchor_count)
    shuffled = selected_basis.view(len(families), 3, -1).roll(shifts=1, dims=1).reshape_as(selected_basis)
    return {
        "one_hot": geometry_report(states, one_hot, one_hot, families, seed + 101),
        "state_shuffled": geometry_report(
            states, shuffled, paraphrase_basis, families, seed + 202
        ),
    }
