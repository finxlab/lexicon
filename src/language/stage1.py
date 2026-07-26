"""Build and freeze the Stage 1 language artifact."""
from __future__ import annotations

import hashlib
import json
import pickle
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal, Mapping, Sequence

import torch
import torch.nn.functional as F

from dataset.dataset import init_data_loader
from src.language.concepts import (
    ALPHA158_FEATURE_NAMES,
    ANCHOR_PROMPT_VERSION,
    STATE_KEYS,
    STATE_PROBABILITIES,
    AtomicFamily,
    build_atomic_anchors,
    compose_atomic_targets,
    default_atomic_families,
    descriptor_contrast_basis,
    family_states,
    state_probabilities,
)
from src.language.validation import (
    anchor_semantic_report,
    counterfactual_report,
    geometry_controls,
    geometry_report,
    projection_report,
)
from src.language.encoder import (
    AtomicLoRAConfig,
    AtomicTextBank,
    EncodedTextBank,
    build_encoder_bank,
    set_global_seed,
)

REPO = Path(__file__).resolve().parents[2]

__all__ = ["Stage1Config", "build_stage1_artifact"]


@dataclass(frozen=True)
class Stage1Config:
    train_data: Path
    out: Path
    model_name: str
    requested_device: str | None
    projection_dim: int
    max_observations: int
    seed: int
    encoder_mode: Literal["frozen", "lora"]
    allow_failed_validation: bool
    svd_fit_basis: Literal[
        "raw", "raw_plus_descriptor_contrast", "market_composition"
    ] = "raw_plus_descriptor_contrast"
    market_fit_weight: float = 1.0
    contrast_fit_weight: float = 1.0
    market_fit_center: bool = True
    market_fit_max_rows: int = 50_000
    family_identity_basis: Literal[
        "none", "language_residual"
    ] = "language_residual"
    family_identity_strength: float = 0.4
    state_tail_fraction: float = 0.20
    horizon_basis: Literal["none", "orthogonal_state_code"] = "none"
    horizon_basis_strength: float = 0.0
    overwrite: bool = False
    lora: AtomicLoRAConfig = AtomicLoRAConfig()

    @classmethod
    def from_mapping(
        cls,
        data: Mapping[str, Any],
        root: Path = REPO,
    ) -> "Stage1Config":
        def path(key: str) -> Path:
            value = Path(data[key])
            return value if value.is_absolute() else root / value

        lora = data.get("lora", {})
        return cls(
            train_data=path("train_data"),
            out=path("out"),
            model_name=str(data["model_name"]),
            requested_device=data.get("device"),
            projection_dim=int(data["projection_dim"]),
            max_observations=int(data["max_observations"]),
            seed=int(data["seed"]),
            encoder_mode=data["encoder_mode"],
            allow_failed_validation=bool(data.get("allow_failed_validation", False)),
            svd_fit_basis=data.get(
                "svd_fit_basis", "raw_plus_descriptor_contrast"
            ),
            market_fit_weight=float(data.get("market_fit_weight", 1.0)),
            contrast_fit_weight=float(data.get("contrast_fit_weight", 1.0)),
            market_fit_center=bool(data.get("market_fit_center", True)),
            market_fit_max_rows=int(data.get("market_fit_max_rows", 50_000)),
            family_identity_basis=data.get(
                "family_identity_basis", "language_residual"
            ),
            family_identity_strength=float(
                data.get("family_identity_strength", 0.4)
            ),
            state_tail_fraction=float(data.get("state_tail_fraction", 0.20)),
            horizon_basis=data.get("horizon_basis", "none"),
            horizon_basis_strength=float(data.get("horizon_basis_strength", 0.0)),
            lora=AtomicLoRAConfig(**lora),
        )

    def validate(self) -> None:
        if self.projection_dim < 1:
            raise ValueError("projection_dim must be positive")
        if self.max_observations < 1:
            raise ValueError("max_observations must be positive")
        if self.encoder_mode not in ("frozen", "lora"):
            raise ValueError(f"Unsupported encoder_mode: {self.encoder_mode}")
        if self.svd_fit_basis not in (
            "raw",
            "raw_plus_descriptor_contrast",
            "market_composition",
        ):
            raise ValueError(f"Unsupported svd_fit_basis: {self.svd_fit_basis}")
        if self.svd_fit_basis == "market_composition":
            if self.market_fit_weight <= 0.0:
                raise ValueError("market_fit_weight must be positive")
            if self.contrast_fit_weight < 0.0:
                raise ValueError("contrast_fit_weight must be non-negative")
            if self.market_fit_max_rows < 1_000:
                raise ValueError("market_fit_max_rows must be at least 1000")
        if self.family_identity_basis not in ("none", "language_residual"):
            raise ValueError(
                f"Unsupported family_identity_basis: {self.family_identity_basis}"
            )
        if self.family_identity_strength < 0.0:
            raise ValueError("family_identity_strength must be non-negative")
        state_probabilities(self.state_tail_fraction)
        if (
            self.family_identity_basis == "language_residual"
            and self.family_identity_strength == 0.0
        ):
            raise ValueError(
                "family_identity_strength must be positive for language_residual"
            )
        if self.horizon_basis not in ("none", "orthogonal_state_code"):
            raise ValueError(f"Unsupported horizon_basis: {self.horizon_basis}")
        if self.horizon_basis_strength < 0.0:
            raise ValueError("horizon_basis_strength must be non-negative")
        if (
            self.horizon_basis == "orthogonal_state_code"
            and self.horizon_basis_strength == 0.0
        ):
            raise ValueError(
                "orthogonal_state_code requires positive horizon_basis_strength"
            )
        if self.lora.epochs < 1:
            raise ValueError("lora.epochs must be positive")

    def device(self) -> str:
        return self.requested_device or ("cuda" if torch.cuda.is_available() else "cpu")

    def manifest(self) -> dict[str, Any]:
        manifest = {
            "train_data": str(self.train_data),
            "out": str(self.out),
            "model_name": self.model_name,
            "requested_device": self.requested_device,
            "projection_dim": self.projection_dim,
            "max_observations": self.max_observations,
            "seed": self.seed,
            "encoder_mode": self.encoder_mode,
            "allow_failed_validation": self.allow_failed_validation,
            "svd_fit_basis": self.svd_fit_basis,
            "market_fit_weight": self.market_fit_weight,
            "contrast_fit_weight": self.contrast_fit_weight,
            "market_fit_center": self.market_fit_center,
            "market_fit_max_rows": self.market_fit_max_rows,
            "family_identity_basis": self.family_identity_basis,
            "family_identity_strength": self.family_identity_strength,
            "state_tail_fraction": self.state_tail_fraction,
            "horizon_basis": self.horizon_basis,
            "horizon_basis_strength": self.horizon_basis_strength,
        }
        if self.encoder_mode == "lora":
            manifest["lora"] = self.lora.manifest()
        return manifest


def _tensor_sha256(value: torch.Tensor) -> str:
    array = value.detach().cpu().contiguous().numpy()
    return hashlib.sha256(array.tobytes()).hexdigest()


def _normalize_text_bank(encoded: EncodedTextBank) -> EncodedTextBank:
    """Normalize encoder outputs once before both SVD fitting and projection."""
    return EncodedTextBank(
        canonical=F.normalize(encoded.canonical.float(), dim=-1),
        training_view=F.normalize(encoded.training_view.float(), dim=-1),
        heldout_paraphrase=F.normalize(encoded.heldout_paraphrase.float(), dim=-1),
        training_report=encoded.training_report,
        lora_state_dict=encoded.lora_state_dict,
    )


def _descriptor_contrast_text_bank(
    normalized: EncodedTextBank,
    families: Sequence[AtomicFamily],
    probabilities: Sequence[float] = STATE_PROBABILITIES,
) -> EncodedTextBank:
    """Build state contrasts before dimensionality reduction can discard them."""
    return EncodedTextBank(
        canonical=descriptor_contrast_basis(
            normalized.canonical, families, probabilities
        ),
        training_view=descriptor_contrast_basis(
            normalized.training_view, families, probabilities
        ),
        heldout_paraphrase=descriptor_contrast_basis(
            normalized.heldout_paraphrase, families, probabilities
        ),
        training_report=normalized.training_report,
        lora_state_dict=normalized.lora_state_dict,
    )


def _fit_svd(embeddings: torch.Tensor, dim: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Fit uncentered SVD to inputs already normalized by `_normalize_text_bank`."""
    max_rank = min(embeddings.shape)
    if not 1 <= dim <= max_rank:
        raise ValueError(f"SVD dim must be in [1, {max_rank}], got {dim}")
    _, singular_values, vh = torch.linalg.svd(embeddings, full_matrices=False)
    return vh[:dim].t().contiguous(), singular_values.contiguous()


def _project_text_bank(
    encoded: EncodedTextBank,
    components: torch.Tensor,
) -> EncodedTextBank:
    """Project each normalized view onto the SVD basis and renormalize to cosine space."""
    return EncodedTextBank(
        canonical=F.normalize(encoded.canonical.float() @ components, dim=-1),
        training_view=F.normalize(encoded.training_view.float() @ components, dim=-1),
        heldout_paraphrase=F.normalize(encoded.heldout_paraphrase.float() @ components, dim=-1),
        training_report=encoded.training_report,
        lora_state_dict=encoded.lora_state_dict,
    )


def _project_contrast_text_bank(
    contrast: EncodedTextBank,
    components: torch.Tensor,
    families: Sequence[AtomicFamily],
    probabilities: Sequence[float] = STATE_PROBABILITIES,
) -> EncodedTextBank:
    """Linearly project precomputed contrasts and restore exact state centering."""
    return EncodedTextBank(
        canonical=descriptor_contrast_basis(
            contrast.canonical @ components, families, probabilities
        ),
        training_view=descriptor_contrast_basis(
            contrast.training_view @ components, families, probabilities
        ),
        heldout_paraphrase=descriptor_contrast_basis(
            contrast.heldout_paraphrase @ components, families, probabilities
        ),
        training_report=contrast.training_report,
        lora_state_dict=contrast.lora_state_dict,
    )


def _build_projected_text_banks(
    normalized: EncodedTextBank,
    families: Sequence[AtomicFamily],
    projection_dim: int,
    svd_fit_basis: str,
    market_fit_embeddings: torch.Tensor | None = None,
    probabilities: Sequence[float] = STATE_PROBABILITIES,
) -> tuple[EncodedTextBank, EncodedTextBank, torch.Tensor, torch.Tensor]:
    """Fit the requested SVD basis and apply family contrast at the chosen stage."""
    if svd_fit_basis == "raw":
        components, singular_values = _fit_svd(
            normalized.fit_views(), projection_dim
        )
        projected = _project_text_bank(normalized, components)
        projected_contrast = _descriptor_contrast_text_bank(
            projected, families, probabilities
        )
    elif svd_fit_basis == "raw_plus_descriptor_contrast":
        full_contrast = _descriptor_contrast_text_bank(
            normalized, families, probabilities
        )
        fit_embeddings = torch.cat(
            (normalized.fit_views(), F.normalize(full_contrast.fit_views(), dim=-1)),
            dim=0,
        )
        components, singular_values = _fit_svd(fit_embeddings, projection_dim)
        projected = _project_text_bank(normalized, components)
        projected_contrast = _project_contrast_text_bank(
            full_contrast, components, families, probabilities
        )
    elif svd_fit_basis == "market_composition":
        if market_fit_embeddings is None:
            raise ValueError(
                "market_composition requires precomputed market fit embeddings"
            )
        components, singular_values = _fit_svd(
            market_fit_embeddings, projection_dim
        )
        projected = _project_text_bank(normalized, components)
        projected_contrast = _descriptor_contrast_text_bank(
            projected, families, probabilities
        )
    else:
        raise ValueError(f"Unsupported svd_fit_basis: {svd_fit_basis}")
    return projected, projected_contrast, components, singular_values


def _market_composition_fit_embeddings(
    normalized: EncodedTextBank,
    families: Sequence[AtomicFamily],
    states: torch.Tensor,
    config: Stage1Config,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Build the market-weighted rows used by the unmodified SVD solver."""
    probabilities = state_probabilities(config.state_tail_fraction)
    full_contrast = _descriptor_contrast_text_bank(
        normalized, families, probabilities
    )
    targets, valid = compose_atomic_targets(
        states,
        normalized.canonical,
        families,
        included_splits=("ground",),
    )
    market_rows = targets[valid]
    if market_rows.shape[0] == 0:
        raise ValueError("market_composition: no valid composed targets")
    if market_rows.shape[0] > config.market_fit_max_rows:
        generator = torch.Generator().manual_seed(config.seed)
        keep = torch.randperm(
            market_rows.shape[0], generator=generator
        )[: config.market_fit_max_rows]
        market_rows = market_rows.index_select(0, keep.sort().values)
    if config.market_fit_center:
        market_rows = market_rows - market_rows.mean(dim=0, keepdim=True)

    contrast_rows = F.normalize(full_contrast.fit_views(), dim=-1)
    eps = 1e-12
    market_scale = config.market_fit_weight**0.5 / market_rows.norm().clamp(min=eps)
    contrast_scale = (
        config.contrast_fit_weight**0.5
        / contrast_rows.norm().clamp(min=eps)
    )
    fit_embeddings = torch.cat(
        (market_scale * market_rows, contrast_scale * contrast_rows),
        dim=0,
    )
    metadata = {
        "mode": config.svd_fit_basis,
        "market_rows": int(market_rows.shape[0]),
        "contrast_rows": int(contrast_rows.shape[0]),
        "valid_fraction": float(valid.float().mean()),
        "market_fit_weight": config.market_fit_weight,
        "contrast_fit_weight": config.contrast_fit_weight,
        "market_fit_center": config.market_fit_center,
        "states_sha256": _tensor_sha256(states),
    }
    return fit_embeddings, metadata


def _add_language_family_residual(
    projected: EncodedTextBank,
    contrast: EncodedTextBank,
    families: Sequence[AtomicFamily],
    strength: float,
    probabilities: Sequence[float] = STATE_PROBABILITIES,
) -> tuple[EncodedTextBank, torch.Tensor, dict[str, Any]]:
    """Restore family identity without changing composed state differences.

    Canonical and training prompt views define a whitened language prototype for
    each family. Alternating projections then enforce two constraints: each
    residual lies outside its family's state plane, and residuals sum to zero
    within every data split. The latter makes the added identity cancel exactly
    when Stage 2 composes all ground-family anchors for one stock.
    """
    family_count = len(families)
    expected_rows = 3 * family_count
    projected_views = (
        projected.canonical,
        projected.training_view,
        projected.heldout_paraphrase,
    )
    contrast_views = (
        contrast.canonical,
        contrast.training_view,
        contrast.heldout_paraphrase,
    )
    if family_count == 0:
        raise ValueError("At least one atomic family is required")
    if any(
        view.ndim != 2 or view.shape[0] != expected_rows
        for view in projected_views
    ):
        raise ValueError("Projected text views must contain three states per family")
    if any(view.shape != projected.canonical.shape for view in projected_views):
        raise ValueError("Projected text views must be aligned")
    if any(view.shape != projected.canonical.shape for view in contrast_views):
        raise ValueError("Projected and contrast text banks must be aligned")
    if strength <= 0.0:
        raise ValueError("Language family residual strength must be positive")

    fit_view = F.normalize(projected.canonical + projected.training_view, dim=-1)
    state_probabilities = torch.as_tensor(
        probabilities, device=fit_view.device, dtype=fit_view.dtype
    )
    family_centroids = (
        fit_view.view(family_count, 3, -1)
        * state_probabilities.view(1, 3, 1)
    ).sum(dim=1)
    centered_centroids = family_centroids - family_centroids.mean(dim=0, keepdim=True)

    _, singular_values, vh = torch.linalg.svd(centered_centroids, full_matrices=False)
    if singular_values.numel() == 0 or singular_values[0] <= 0:
        raise ValueError("Language family centroids have no usable variation")
    family_rank = int((singular_values > singular_values[0] * 1e-5).sum().item())
    if family_rank == 0:
        raise ValueError("Language family centroid rank is zero")
    family_directions = vh[:family_rank].t()
    retained_singular_values = singular_values[:family_rank]
    singular_value_floor = torch.quantile(retained_singular_values, 0.25)
    whitening_scale = retained_singular_values.clamp(min=singular_value_floor)
    family_residuals = (
        (centered_centroids @ family_directions) / whitening_scale
    ) @ family_directions.t()

    canonical_states = contrast.canonical.view(family_count, 3, -1)
    state_directions = []
    for family_index in range(family_count):
        _, state_singular_values, state_vh = torch.linalg.svd(
            canonical_states[family_index], full_matrices=False
        )
        if state_singular_values[0] <= 0:
            state_rank = 0
        else:
            state_rank = min(
                2,
                int(
                    (
                        state_singular_values
                        > state_singular_values[0] * 1e-6
                    ).sum().item()
                ),
            )
        state_directions.append(state_vh[:state_rank].t())

    def project_state_null(values: torch.Tensor) -> torch.Tensor:
        projected_rows = []
        for value, directions in zip(values, state_directions):
            if directions.shape[1]:
                value = value - (value @ directions) @ directions.t()
            projected_rows.append(value)
        return torch.stack(projected_rows)

    split_names = tuple(dict.fromkeys(family.split for family in families))
    split_indices = {
        split: torch.tensor(
            [index for index, family in enumerate(families) if family.split == split],
            device=family_residuals.device,
        )
        for split in split_names
    }

    def center_split_sums(values: torch.Tensor) -> torch.Tensor:
        centered = values.clone()
        for indices in split_indices.values():
            group = centered.index_select(0, indices)
            centered.index_copy_(0, indices, group - group.mean(dim=0, keepdim=True))
        return centered

    projection_iterations = 200
    for _ in range(projection_iterations):
        family_residuals = center_split_sums(
            project_state_null(family_residuals)
        )
    family_residuals = project_state_null(family_residuals)
    residual_rms = family_residuals.square().sum(dim=-1).mean().sqrt()
    family_residuals = family_residuals / residual_rms
    anchor_residuals = family_residuals.repeat_interleave(3, dim=0)

    def add_residual(view: torch.Tensor) -> torch.Tensor:
        return view + strength * anchor_residuals.to(view)

    augmented = EncodedTextBank(
        canonical=add_residual(contrast.canonical),
        training_view=add_residual(contrast.training_view),
        heldout_paraphrase=add_residual(contrast.heldout_paraphrase),
        training_report=contrast.training_report,
        lora_state_dict=contrast.lora_state_dict,
    )
    metadata = {
        "mode": "language_residual",
        "strength": strength,
        "family_count": family_count,
        "family_rank": family_rank,
        "composition_constraint": "zero_sum_per_split",
        "alternating_projection_iterations": projection_iterations,
        "fit_views": ["canonical", "training"],
        "heldout_paraphrase_used_for_fit": False,
    }
    return augmented, family_residuals, metadata


def _add_orthogonal_horizon_basis(
    canonical: torch.Tensor,
    paraphrase: torch.Tensor,
    families: Sequence[AtomicFamily],
    strength: float,
    probabilities: Sequence[float] = STATE_PROBABILITIES,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, dict[str, Any]]:
    """Add an auditable horizon-by-state code in semantic null directions."""
    if canonical.shape != paraphrase.shape:
        raise ValueError("Canonical and paraphrase contrast banks must be aligned")
    horizons = tuple(dict.fromkeys(family.horizon for family in families))
    horizon_index = {horizon: index for index, horizon in enumerate(horizons)}
    probabilities = torch.as_tensor(
        probabilities, device=canonical.device, dtype=canonical.dtype
    )
    state_contrast = torch.eye(3, device=canonical.device, dtype=canonical.dtype)
    state_contrast = state_contrast - probabilities.unsqueeze(0)
    prototype = torch.kron(
        torch.eye(len(horizons), device=canonical.device, dtype=canonical.dtype),
        state_contrast,
    )
    left, singular_values, _ = torch.linalg.svd(prototype, full_matrices=False)
    code_dim = int(torch.linalg.matrix_rank(prototype).item())
    compact_prototype = left[:, :code_dim] * singular_values[:code_dim]
    codes = torch.stack(
        [
            compact_prototype[3 * horizon_index[family.horizon] + state_index]
            for family in families
            for state_index in range(3)
        ]
    )

    semantic_rank = int(torch.linalg.matrix_rank(canonical.float()).item())
    nullity = canonical.shape[1] - semantic_rank
    if nullity < code_dim:
        raise ValueError(
            f"Horizon code needs {code_dim} semantic null directions, but only {nullity} exist"
        )
    _, _, vh = torch.linalg.svd(canonical.float(), full_matrices=True)
    directions = vh[-code_dim:].t().to(canonical)
    structured_offset = codes @ directions.t()
    structured_canonical = descriptor_contrast_basis(
        canonical + strength * structured_offset, families, probabilities
    )
    structured_paraphrase = descriptor_contrast_basis(
        paraphrase + strength * structured_offset, families, probabilities
    )
    metadata = {
        "mode": "orthogonal_state_code",
        "strength": strength,
        "horizons": list(horizons),
        "state_degrees_of_freedom": 2,
        "code_dim": code_dim,
        "semantic_rank_before_code": semantic_rank,
        "semantic_nullity_before_code": nullity,
        "canonical_null_residual_max": float((canonical @ directions).abs().max()),
        "codes_sha256": _tensor_sha256(codes),
        "directions_sha256": _tensor_sha256(directions),
    }
    return structured_canonical, structured_paraphrase, codes, directions, metadata


def _sample_train_states(
    train_data_path: Path,
    families: Sequence[AtomicFamily],
    max_observations: int,
    seed: int,
    state_tail_fraction: float = 0.20,
) -> torch.Tensor:
    """Sample the return-free train-period states used for fitting and gates."""
    if not train_data_path.exists():
        raise FileNotFoundError(f"Training dataset not found: {train_data_path}")
    with train_data_path.open("rb") as handle:
        train_data = pickle.load(handle)

    set_global_seed(seed)
    loader, _ = init_data_loader(train_data, shuffle=True, num_workers=0)
    state_chunks = []
    observation_count = 0
    for batch in loader:
        last_features = batch.squeeze(0).float()[:, -1, :158]
        batch_states = family_states(
            last_features, families, state_tail_fraction
        ).cpu()
        remaining = max_observations - observation_count
        state_chunks.append(batch_states[:remaining])
        observation_count += min(len(batch_states), remaining)
        if observation_count >= max_observations:
            break
    if not state_chunks:
        raise RuntimeError(
            "No train-period stock-date observations were available for validation"
        )
    return torch.cat(state_chunks, dim=0)


def build_stage1_artifact(config: Stage1Config) -> Path:
    """Create a cache only after Stage 1 geometry and semantic gates pass."""

    config.validate()
    if config.out.exists() and not config.overwrite:
        raise FileExistsError(
            f"Refusing to overwrite frozen Stage 1 artifact: {config.out}. "
            "Use a new --out path, or pass --overwrite deliberately."
        )

    families = default_atomic_families()
    probabilities = state_probabilities(config.state_tail_fraction)
    anchors = build_atomic_anchors(
        families, state_tail_fraction=config.state_tail_fraction
    )
    text_bank = AtomicTextBank.from_anchors(anchors)
    inventory = {
        "schema_version": "stage1_atomic_v2",
        "anchor_prompt_version": ANCHOR_PROMPT_VERSION,
        "state_keys": list(STATE_KEYS),
        "state_probabilities": list(probabilities),
        "feature_names": list(ALPHA158_FEATURE_NAMES),
        "families": [asdict(family) for family in families],
        "anchors": [asdict(anchor) for anchor in anchors],
    }

    set_global_seed(config.seed)
    encoded = build_encoder_bank(
        text_bank,
        families,
        model_name=config.model_name,
        device=config.device(),
        encoder_mode=config.encoder_mode,
        lora=config.lora,
    )
    normalized = _normalize_text_bank(encoded)

    # State sampling is deterministic because the helper resets the configured
    # seed internally. Moving it before SVD does not affect the legacy paths:
    # normalization, SVD, and projection consume no random numbers.
    states = _sample_train_states(
        config.train_data,
        families,
        config.max_observations,
        config.seed,
        config.state_tail_fraction,
    )
    market_fit_embeddings = None
    svd_fit_composition = None
    if config.svd_fit_basis == "market_composition":
        market_fit_embeddings, svd_fit_composition = (
            _market_composition_fit_embeddings(
                normalized,
                families,
                states,
                config,
            )
        )
    projected, projected_contrast, components, singular_values = (
        _build_projected_text_banks(
            normalized,
            families,
            config.projection_dim,
            config.svd_fit_basis,
            market_fit_embeddings=market_fit_embeddings,
            probabilities=probabilities,
        )
    )

    family_identity_residuals = None
    family_identity_metadata: dict[str, Any] = {"mode": "none", "strength": 0.0}
    if config.family_identity_basis == "language_residual":
        (
            projected_contrast,
            family_identity_residuals,
            family_identity_metadata,
        ) = _add_language_family_residual(
            projected,
            projected_contrast,
            families,
            config.family_identity_strength,
            probabilities,
        )
    contrast = projected_contrast.canonical
    contrast_paraphrase = projected_contrast.heldout_paraphrase

    horizon_codes = None
    horizon_directions = None
    horizon_basis_metadata: dict[str, Any] = {"mode": "none", "strength": 0.0}
    if config.horizon_basis == "orthogonal_state_code":
        (
            contrast,
            contrast_paraphrase,
            horizon_codes,
            horizon_directions,
            horizon_basis_metadata,
        ) = _add_orthogonal_horizon_basis(
            contrast,
            contrast_paraphrase,
            families,
            config.horizon_basis_strength,
            probabilities,
        )

    contrast_name = (
        "language_family_residual"
        if config.family_identity_basis == "language_residual"
        else "descriptor_contrast"
    )
    if config.horizon_basis == "orthogonal_state_code":
        contrast_name += "+orthogonal_state_code"
    raw_report = geometry_report(
        states, projected.canonical, projected.heldout_paraphrase, families, config.seed
    )
    contrast_report = geometry_report(
        states, contrast, contrast_paraphrase, families, config.seed
    )
    geometry_gate = {"raw": raw_report, contrast_name: contrast_report}
    prefer_contrast = (
        config.family_identity_basis != "none" or config.horizon_basis != "none"
    )
    if prefer_contrast and contrast_report["passed"]:
        selected_name, selected, selected_paraphrase = (
            contrast_name,
            contrast,
            contrast_paraphrase,
        )
    elif raw_report["passed"]:
        selected_name, selected, selected_paraphrase = (
            "raw",
            projected.canonical,
            projected.heldout_paraphrase,
        )
    elif contrast_report["passed"]:
        selected_name, selected, selected_paraphrase = (
            contrast_name,
            contrast,
            contrast_paraphrase,
        )
    elif config.allow_failed_validation:
        selected_name, selected, selected_paraphrase = (
            f"{contrast_name}_failed",
            contrast,
            contrast_paraphrase,
        )
    else:
        raise ValueError(
            "Both Stage 1 semantic bases failed the geometry gate:\n"
            + json.dumps(geometry_gate, indent=2)
        )
    total_energy = singular_values.square().sum().clamp(min=1e-12)
    svd_fit_explained_energy = float(
        singular_values[: config.projection_dim].square().sum() / total_energy
    )
    normalized_fit_views = normalized.fit_views()
    raw_fit_explained_energy = float(
        (normalized_fit_views.float() @ components).square().sum()
        / normalized_fit_views.float().square().sum().clamp(min=1e-12)
    )

    # Return-free semantic validation: paraphrase retrieval, low<neutral<high
    # ordering, and a one-clause counterfactual. No parameter is trained here.
    projection_diagnostics = projection_report(
        encoded.all_views(), projected.all_views(), raw_fit_explained_energy
    )
    raw_anchor_report = anchor_semantic_report(
        projected.canonical,
        projected.heldout_paraphrase,
        list(text_bank.canonical),
        list(text_bank.heldout_paraphrase),
        families,
    )
    selected_anchor_report = anchor_semantic_report(
        selected,
        selected_paraphrase,
        list(text_bank.canonical),
        list(text_bank.heldout_paraphrase),
        families,
    )
    counterfactual_diagnostics = counterfactual_report(
        states, selected, selected_paraphrase, families, config.seed
    )
    checked_reports = {
        "projection": projection_diagnostics,
        "selected_anchor_semantics": selected_anchor_report,
        "one_clause_counterfactual": counterfactual_diagnostics,
    }
    semantic_validation = {
        "passed": all(report["passed"] for report in checked_reports.values()),
        "projection": projection_diagnostics,
        "raw_anchor_semantics": raw_anchor_report,
        "selected_anchor_semantics": selected_anchor_report,
        "one_clause_counterfactual": counterfactual_diagnostics,
        "failures": [
            f"{name}: {failure}"
            for name, report in checked_reports.items()
            for failure in report["failures"]
        ],
    }
    if not semantic_validation["passed"] and not config.allow_failed_validation:
        raise ValueError(
            "Stage 1 semantic validation failed:\n" + json.dumps(semantic_validation, indent=2)
        )

    geometry_controls_report = geometry_controls(
        states, families, selected, selected_paraphrase, config.seed
    )
    geometry_sample = {
        "train_data": str(config.train_data),
        "observations": int(states.shape[0]),
        "seed": config.seed,
    }
    if config.svd_fit_basis == "market_composition":
        projection_type = (
            "uncentered_svd[market_composition]"
            "+post_projection_family_contrast"
        )
        if config.family_identity_basis == "language_residual":
            projection_type += "+language_family_residual"
        if config.horizon_basis == "orthogonal_state_code":
            projection_type += "+orthogonal_state_code"
    else:
        projection_type = (
            "uncentered_svd+language_family_residual"
            if config.family_identity_basis == "language_residual"
            else "uncentered_svd"
        )

    payload = {
        "names": [anchor.anchor_id for anchor in anchors],
        "embeddings": selected,
        "descriptions": list(text_bank.canonical),
        "texts_per_concept": [
            [anchor.sentence, anchor.training_sentence, anchor.paraphrase] for anchor in anchors
        ],
        "categories": [family.descriptor for family in families for _ in range(3)],
        "proxy_keys": [None] * len(anchors),
        "polarities": [-1, 1, 1] * len(families),
        "metadata": {
            "schema_version": "stage1_atomic_v2_svd",
            "anchor_prompt_version": ANCHOR_PROMPT_VERSION,
            "text_encoder": config.model_name,
            "stage1_config": config.manifest(),
            "text_bank": {"anchors": len(anchors), "views_per_anchor": 3},
            "encoder_training": encoded.training_report,
            "embedding_dim": config.projection_dim,
            "projection_type": projection_type,
            "svd_components": components,
            "svd_explained_energy": svd_fit_explained_energy,
            "raw_fit_explained_energy": raw_fit_explained_energy,
            "selected_basis": selected_name,
            "family_identity_basis": family_identity_metadata,
            "horizon_basis": horizon_basis_metadata,
            "atomic_inventory": inventory,
            "geometry_gate": geometry_gate,
            "geometry_controls": geometry_controls_report,
            "stage1_validation": semantic_validation,
            "geometry_sample": geometry_sample,
        },
        "raw_anchor_embeddings": projected.canonical,
        "training_anchor_embeddings": projected.training_view,
        "raw_paraphrase_embeddings": projected.heldout_paraphrase,
        "paraphrase_embeddings": selected_paraphrase,
        "lora_state_dict": encoded.lora_state_dict,
    }
    if family_identity_residuals is not None:
        payload["family_identity_residuals"] = family_identity_residuals
    if svd_fit_composition is not None:
        payload["metadata"]["svd_fit_composition"] = svd_fit_composition
    if horizon_codes is not None and horizon_directions is not None:
        payload["horizon_codes"] = horizon_codes
        payload["horizon_directions"] = horizon_directions
    config.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, config.out)
    manifest = {
        "selected_basis": selected_name,
        "stage1_config": config.manifest(),
        "encoder_training": encoded.training_report,
        "geometry_gate": geometry_gate,
        "geometry_controls": geometry_controls_report,
        "stage1_validation": semantic_validation,
        "geometry_sample": geometry_sample,
    }
    if svd_fit_composition is not None:
        manifest["svd_fit_composition"] = svd_fit_composition
    (config.out.parent / "validation_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    return config.out
