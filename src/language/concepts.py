"""Financial language artifacts shared by Stage 1 and Stage 2.

Keep this module free of text encoders, optimizers, datasets, and experiment
orchestration. It defines the executable financial grammar and the tensor
operations that must remain identical when a cache is built and consumed.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import torch
import torch.nn.functional as F

__all__ = [
    "ALPHA158_FEATURE_INDEX",
    "ALPHA158_FEATURE_NAMES",
    "ANCHOR_PROMPT_VERSION",
    "AtomicAnchor",
    "AtomicFamily",
    "ConceptVocabulary",
    "DESCRIPTOR_TEMPLATES",
    "DescriptorTemplate",
    "ROLLING_WINDOWS",
    "STATE_KEYS",
    "STATE_PROBABILITIES",
    "state_probabilities",
    "build_atomic_anchors",
    "compose_atomic_targets",
    "default_atomic_families",
    "descriptor_contrast_basis",
    "family_states",
    "load_concept_embeddings",
    "percentile_ranks",
]


STATE_KEYS = ("low", "neutral", "high")
STATE_PROBABILITIES = (0.20, 0.60, 0.20)
ROLLING_WINDOWS = (5, 10, 20, 30, 60)
ANCHOR_PROMPT_VERSION = "horizon_semantics_v2"

# Keep the exact trading-session count and give the encoder a distinct semantic
# time scale.  Changing only "20" to "30" made otherwise identical anchors
# almost collinear in the frozen sentence encoder.
_HORIZON_LANGUAGE = {
    5: {
        "canonical": "an immediate one-trading-week reading from the latest 5 trading sessions",
        "training": "the immediate weekly horizon of 5 trading sessions",
        "paraphrase": "the very short weekly window covering the most recent 5 sessions",
    },
    10: {
        "canonical": "a short tactical two-trading-week reading from the latest 10 trading sessions",
        "training": "the short two-week horizon of 10 trading sessions",
        "paraphrase": "the tactical fortnight window covering the most recent 10 sessions",
    },
    20: {
        "canonical": "a monthly reading from the latest 20 trading sessions",
        "training": "the one-trading-month horizon of 20 trading sessions",
        "paraphrase": "the monthly window covering the most recent 20 sessions",
    },
    30: {
        "canonical": "an intermediate six-trading-week reading from the latest 30 trading sessions",
        "training": "the intermediate six-week horizon of 30 trading sessions",
        "paraphrase": "the intermediate window covering roughly six trading weeks or 30 sessions",
    },
    60: {
        "canonical": "a medium-term one-trading-quarter reading from the latest 60 trading sessions",
        "training": "the medium-term quarterly horizon of 60 trading sessions",
        "paraphrase": "the quarterly window covering roughly three trading months or 60 sessions",
    },
}


@dataclass
class ConceptVocabulary:
    """Frozen language artifact consumed by the prediction model."""

    names: tuple[str, ...]
    embeddings: torch.Tensor
    proxy_keys: tuple[str | None, ...] | None = None
    polarities: tuple[int, ...] | None = None
    metadata: dict | None = None


def load_concept_embeddings(cache_path: str | Path) -> ConceptVocabulary:
    """Load and validate one frozen language artifact."""

    data = torch.load(Path(cache_path), map_location="cpu", weights_only=False)
    if "embeddings" not in data:
        raise KeyError(
            f"Cache {cache_path} must contain 'embeddings'; keys={list(data.keys())}"
        )

    embeddings = torch.as_tensor(data["embeddings"]).float()
    names = tuple(data["names"])
    if embeddings.ndim != 2:
        raise ValueError(f"Expected 2-D concept embeddings, got {tuple(embeddings.shape)}")
    if len(names) != embeddings.shape[0]:
        raise ValueError(
            f"names ({len(names)}) and embeddings ({embeddings.shape[0]}) count mismatch"
        )

    return ConceptVocabulary(
        names=names,
        embeddings=embeddings,
        proxy_keys=tuple(data["proxy_keys"]) if "proxy_keys" in data else None,
        polarities=tuple(int(value) for value in data["polarities"])
        if "polarities" in data
        else None,
        metadata=data.get("metadata"),
    )


ALPHA158_FEATURE_NAMES = tuple(
    [
        "KMID", "KLEN", "KMID2", "KUP", "KUP2", "KLOW", "KLOW2", "KSFT", "KSFT2",
        "OPEN0", "HIGH0", "LOW0", "VWAP0",
    ]
    + [
        f"{prefix}{window}"
        for prefix in (
            "ROC", "MA", "STD", "BETA", "RSQR", "RESI", "MAX", "MIN", "QTLU", "QTLD",
            "RANK", "RSV", "IMAX", "IMIN", "IMXD", "CORR", "CORD", "CNTP", "CNTN", "CNTD",
            "SUMP", "SUMN", "SUMD", "VMA", "VSTD", "WVMA", "VSUMP", "VSUMN", "VSUMD",
        )
        for window in ROLLING_WINDOWS
    ]
)
assert len(ALPHA158_FEATURE_NAMES) == 158
ALPHA158_FEATURE_INDEX = {name: idx for idx, name in enumerate(ALPHA158_FEATURE_NAMES)}


@dataclass(frozen=True)
class DescriptorTemplate:
    key: str
    feature_prefix: str
    phrase: str
    sign: float
    state_clauses: tuple[str, str, str]


DESCRIPTOR_TEMPLATES = (
    DescriptorTemplate(
        "momentum", "ROC", "trailing momentum", -1.0,
        ("weak or negative trailing momentum", "moderate trailing momentum", "strong positive trailing momentum"),
    ),
    DescriptorTemplate(
        "realized_volatility", "STD", "realized volatility", 1.0,
        ("subdued price fluctuations", "typical price fluctuations", "elevated price fluctuations and risk"),
    ),
    DescriptorTemplate(
        "trend_slope", "BETA", "price-trend slope", 1.0,
        ("a downward price trend", "a nearly flat price trend", "an upward price trend"),
    ),
    DescriptorTemplate(
        "trend_strength", "RSQR", "price-trend strength", 1.0,
        ("a weak and irregular trend", "a moderately persistent trend", "a strong and persistent trend"),
    ),
    DescriptorTemplate(
        "range_position", "RSV", "position within the recent trading range", 1.0,
        ("a price near the bottom of its recent range", "a price near the middle of its recent range", "a price near the top of its recent range"),
    ),
    DescriptorTemplate(
        "up_down_balance", "CNTD", "balance of up days versus down days", 1.0,
        ("more down days than up days", "a balanced count of up and down days", "more up days than down days"),
    ),
    DescriptorTemplate(
        "return_balance", "SUMD", "balance of positive versus negative price changes", 1.0,
        ("negative price changes dominating positive changes", "balanced positive and negative price changes", "positive price changes dominating negative changes"),
    ),
    DescriptorTemplate(
        "relative_volume", "VMA", "current trading volume relative to its recent average", -1.0,
        ("unusually low current trading volume", "typical current trading volume", "unusually high current trading volume"),
    ),
    DescriptorTemplate(
        "volume_variability", "VSTD", "trading-volume variability", 1.0,
        ("stable trading volume", "moderately variable trading volume", "highly variable trading volume"),
    ),
    DescriptorTemplate(
        "volume_trend", "VSUMD", "balance of increasing versus decreasing volume", 1.0,
        ("a weakening volume trend", "a stable volume trend", "a strengthening volume trend"),
    ),
    DescriptorTemplate(
        "price_volume_confirmation", "CORD", "price-volume confirmation", 1.0,
        ("price changes opposed by volume changes", "weak price-volume association", "price changes confirmed by volume changes"),
    ),
)
DESCRIPTOR_BY_KEY = {descriptor.key: descriptor for descriptor in DESCRIPTOR_TEMPLATES}


@dataclass(frozen=True)
class AtomicFamily:
    family_id: str
    descriptor: str
    horizon: int
    feature_name: str
    feature_index: int
    feature_sign: float
    split: str
    phrase: str


@dataclass(frozen=True)
class AtomicAnchor:
    anchor_id: str
    family_id: str
    state: str
    state_index: int
    sentence: str
    training_sentence: str
    paraphrase: str
    split: str


def _split_for_window(window: int) -> str:
    if window in {10, 20, 60}:
        return "ground"
    if window == 5:
        return "sem_val"
    if window == 30:
        return "sem_test"
    raise ValueError(f"Unsupported rolling window: {window}")


def default_atomic_families() -> tuple[AtomicFamily, ...]:
    families = []
    for descriptor in DESCRIPTOR_TEMPLATES:
        for horizon in ROLLING_WINDOWS:
            feature_name = f"{descriptor.feature_prefix}{horizon}"
            families.append(
                AtomicFamily(
                    family_id=f"{descriptor.key}_{horizon}d",
                    descriptor=descriptor.key,
                    horizon=horizon,
                    feature_name=feature_name,
                    feature_index=ALPHA158_FEATURE_INDEX[feature_name],
                    feature_sign=descriptor.sign,
                    split=_split_for_window(horizon),
                    phrase=descriptor.phrase,
                )
            )
    return tuple(families)


def state_probabilities(tail_fraction: float = 0.20) -> tuple[float, float, float]:
    """Return the low/neutral/high cross-sectional state proportions."""
    tail_fraction = float(tail_fraction)
    if not 0.0 < tail_fraction < 0.5:
        raise ValueError(
            "state tail fraction must be strictly between 0 and 0.5, "
            f"got {tail_fraction}"
        )
    return tail_fraction, 1.0 - 2.0 * tail_fraction, tail_fraction


def _state_level(state: str, tail_fraction: float) -> str:
    percentage = 100.0 * tail_fraction
    if abs(tail_fraction - 0.20) < 1e-12:
        tail_name = "cross-sectional quintile"
    elif abs(tail_fraction - 0.25) < 1e-12:
        tail_name = "cross-sectional quartile"
    else:
        tail_name = f"{percentage:g}% of the cross-section"
    if state == "low":
        return f"bottom {tail_name}"
    if state == "neutral":
        lower = percentage
        upper = 100.0 - percentage
        return f"middle {lower:g}%--{upper:g}% of the cross-section"
    if state == "high":
        return f"top {tail_name}"
    raise ValueError(f"Unknown state: {state}")


def _state_sentence(
    family: AtomicFamily,
    state: str,
    paraphrase: bool = False,
    state_tail_fraction: float = 0.20,
) -> str:
    level = _state_level(state, state_tail_fraction)
    descriptor = DESCRIPTOR_BY_KEY[family.descriptor]
    state_clause = descriptor.state_clauses[STATE_KEYS.index(state)]
    horizon = _HORIZON_LANGUAGE[family.horizon]
    if paraphrase:
        return (
            f"On {horizon['paraphrase']}, the stock's {family.phrase} measure falls in the "
            f"{level}; relative to same-date peers, this means {state_clause}."
        )
    return (
        f"Compared with other stocks on the same date, the stock's {family.phrase} has "
        f"{horizon['canonical']} characterized by {state_clause}."
    )


def _training_state_sentence(family: AtomicFamily, state: str) -> str:
    descriptor = DESCRIPTOR_BY_KEY[family.descriptor]
    state_clause = descriptor.state_clauses[STATE_KEYS.index(state)]
    horizon = _HORIZON_LANGUAGE[family.horizon]
    return (
        f"For {horizon['training']}, the stock's {family.phrase} indicates {state_clause} "
        f"relative to same-date peers."
    )


def build_atomic_anchors(
    families: Sequence[AtomicFamily],
    state_tail_fraction: float = 0.20,
) -> tuple[AtomicAnchor, ...]:
    state_probabilities(state_tail_fraction)
    anchors = []
    for family in families:
        for state_index, state in enumerate(STATE_KEYS):
            anchors.append(
                AtomicAnchor(
                    anchor_id=f"{family.family_id}::{state}",
                    family_id=family.family_id,
                    state=state,
                    state_index=state_index,
                    sentence=_state_sentence(
                        family,
                        state,
                        paraphrase=False,
                        state_tail_fraction=state_tail_fraction,
                    ),
                    training_sentence=_training_state_sentence(family, state),
                    paraphrase=_state_sentence(
                        family,
                        state,
                        paraphrase=True,
                        state_tail_fraction=state_tail_fraction,
                    ),
                    split=family.split,
                )
            )
    return tuple(anchors)


def descriptor_contrast_basis(
    embeddings: torch.Tensor,
    families: Sequence[AtomicFamily],
    state_probabilities: Sequence[float] = STATE_PROBABILITIES,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Center each three-state family while keeping one shared Stage-2 basis."""
    if embeddings.shape[0] != 3 * len(families):
        raise ValueError(
            f"Expected {3 * len(families)} anchor embeddings, got {embeddings.shape[0]}"
        )
    grouped = embeddings.float().view(len(families), 3, -1)
    probabilities = torch.as_tensor(
        state_probabilities, device=grouped.device, dtype=grouped.dtype
    ).view(1, 3, 1)
    mean = (probabilities * grouped).sum(dim=1, keepdim=True)
    centered = grouped - mean
    scale = torch.sqrt((probabilities * centered.square().sum(dim=-1, keepdim=True)).sum(dim=1, keepdim=True))
    return (centered / scale.clamp(min=eps)).view_as(embeddings)


def percentile_ranks(values: torch.Tensor) -> torch.Tensor:
    """Column-wise stable percentile ranks for one date's stock cross-section."""
    if values.ndim != 2:
        raise ValueError(f"values must be (N, F), got {tuple(values.shape)}")
    clean = torch.nan_to_num(values.float(), nan=0.0, posinf=0.0, neginf=0.0)
    n = clean.shape[0]
    if n <= 1:
        return torch.full_like(clean, 0.5)
    ranks = torch.empty_like(clean)
    positions = torch.arange(n, device=clean.device, dtype=clean.dtype)
    for column in range(clean.shape[1]):
        sorted_values, order = torch.sort(clean[:, column], stable=True)
        starts = torch.ones(n, device=clean.device, dtype=torch.bool)
        starts[1:] = sorted_values[1:] != sorted_values[:-1]
        group_ids = starts.cumsum(dim=0) - 1
        group_count = int(group_ids[-1]) + 1
        sums = torch.zeros(group_count, device=clean.device, dtype=clean.dtype)
        counts = torch.zeros_like(sums)
        sums.scatter_add_(0, group_ids, positions)
        counts.scatter_add_(0, group_ids, torch.ones_like(positions))
        sorted_ranks = (sums / counts.clamp(min=1.0))[group_ids]
        ranks[order, column] = sorted_ranks
    return ranks / float(n - 1)


def family_states(
    last_features: torch.Tensor,
    families: Sequence[AtomicFamily],
    tail_fraction: float = 0.20,
) -> torch.Tensor:
    if last_features.ndim != 2:
        raise ValueError(f"last_features must be (N, C), got {tuple(last_features.shape)}")
    indices = torch.tensor([family.feature_index for family in families], device=last_features.device)
    signs = torch.tensor(
        [family.feature_sign for family in families],
        device=last_features.device,
        dtype=last_features.dtype,
    )
    values = last_features.index_select(1, indices) * signs.unsqueeze(0)
    ranks = percentile_ranks(values)
    low_probability, _, _ = state_probabilities(tail_fraction)
    states = torch.ones_like(ranks, dtype=torch.long)
    states[ranks <= low_probability] = 0
    states[ranks >= 1.0 - low_probability] = 2
    return states


def compose_atomic_targets(
    states: torch.Tensor,
    basis: torch.Tensor,
    families: Sequence[AtomicFamily],
    included_splits: Iterable[str] = ("ground",),
    eps: float = 1e-8,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compose one normalized target per stock from active family-state anchors."""
    if states.shape[1] != len(families):
        raise ValueError(f"Expected {len(families)} state columns, got {states.shape[1]}")
    if basis.shape[0] != 3 * len(families):
        raise ValueError(f"Expected {3 * len(families)} basis vectors, got {basis.shape[0]}")
    split_set = set(included_splits)
    family_indices = [idx for idx, family in enumerate(families) if family.split in split_set]
    if not family_indices:
        raise ValueError(f"No atomic families found for splits {sorted(split_set)}")
    selected_states = states[:, family_indices]
    offsets = torch.tensor(family_indices, device=states.device).view(1, -1) * 3
    anchor_indices = selected_states + offsets
    vectors = basis.to(device=states.device).index_select(0, anchor_indices.reshape(-1))
    vectors = vectors.view(states.shape[0], len(family_indices), -1).sum(dim=1)
    norms = vectors.norm(dim=-1)
    valid = norms > eps
    targets = F.normalize(vectors, dim=-1, eps=eps)
    return targets, valid
