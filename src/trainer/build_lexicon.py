"""Create the LEXICON model from a frozen language artifact."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F

from src.language.concepts import AtomicFamily, load_concept_embeddings
from src.models.lexicon import LEXICON


DEFAULT_PROXY_ANCHORS = {
    "pos": (
        "momentum_leader",
        "downside_reversal_pressure",
        "high_volatility_style",
        "high_market_beta",
        "high_share_turnover",
        "long_term_trend_alignment",
    ),
    "neg": (
        "momentum_lagger",
        "volume_price_confirmation",
        "low_volatility_style",
        "low_market_beta",
        "low_share_turnover",
        "bear_trend_regime",
    ),
}


@dataclass
class BuiltLEXICON:
    model: LEXICON
    concept_names: tuple[str, ...]
    concept_proxy_keys: tuple[str | None, ...] | None
    concept_polarities: tuple[int, ...] | None


def _repo_path(path: str | Path) -> Path:
    path = Path(path)
    if path.exists() or path.is_absolute():
        return path
    return Path(__file__).resolve().parents[2] / path


def _concept_cache_path(model_cfg) -> Path:
    raw = getattr(model_cfg, "concept_embeddings_path", "auto")
    if raw in {None, "", "auto"}:
        root = getattr(
            model_cfg,
            "concept_embeddings_dir",
            "dataset/embeddings/stage1_rawfit_svd128_postcontrast_family_residual_v1",
        )
        return _repo_path(root) / "embeddings.pt"
    return _repo_path(raw)


def _optional_tuple(values):
    return None if values is None else tuple(values)


def _apply_concept_control(vocab, control: str, seed: int):
    control = str(control or "none").lower()
    names = tuple(vocab.names)
    proxy_keys = _optional_tuple(vocab.proxy_keys)
    polarities = _optional_tuple(vocab.polarities)
    embeddings = vocab.embeddings
    if control in {"none", "main"}:
        return embeddings, names, proxy_keys, polarities

    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    if control == "label_shuffle":
        perm = torch.randperm(len(names), generator=gen).tolist()
        names = tuple(names[i] for i in perm)
        proxy_keys = tuple(proxy_keys[i] for i in perm) if proxy_keys is not None else None
        polarities = tuple(polarities[i] for i in perm) if polarities is not None else None
        return embeddings, names, proxy_keys, polarities
    if control in {
        "sentence_state_shuffle",
        "state_shuffle",
        "within_family_state_shuffle",
    }:
        metadata = vocab.metadata or {}
        raw_families = metadata.get("atomic_inventory", metadata).get("families")
        family_count = len(raw_families or ())
        if family_count == 0 or embeddings.shape[0] != 3 * family_count:
            raise ValueError(
                "sentence_state_shuffle requires an atomic Stage 1 artifact "
                "with exactly three state anchors per family"
            )

    if control in {"sentence_state_shuffle", "state_shuffle"}:
        # Sattolo's algorithm produces one cycle, hence a deterministic
        # derangement for the requested seed: no semantic slot retains its
        # original sentence vector. The exact vector multiset and all of its
        # geometry are preserved, while descriptor/horizon/state correspondence
        # is broken throughout the prediction path.
        row_perm = torch.arange(embeddings.shape[0], dtype=torch.long)
        for index in range(len(row_perm) - 1, 0, -1):
            swap_index = int(torch.randint(index, (1,), generator=gen).item())
            value = int(row_perm[index].item())
            row_perm[index] = row_perm[swap_index]
            row_perm[swap_index] = value
        return embeddings[row_perm], names, proxy_keys, polarities

    if control == "within_family_state_shuffle":
        # Preserve the exact vector set (and therefore its complete geometry),
        # but break each family's low/neutral/high sentence-to-state mapping.
        # Sampling only non-identity permutations guarantees that every family
        # is corrupted while descriptor and horizon membership stay fixed.
        non_identity_state_permutations = torch.tensor(
            [
                [0, 2, 1],
                [1, 0, 2],
                [1, 2, 0],
                [2, 0, 1],
                [2, 1, 0],
            ],
            dtype=torch.long,
        )
        choices = torch.randint(
            len(non_identity_state_permutations),
            (family_count,),
            generator=gen,
        )
        state_perm = non_identity_state_permutations[choices]
        offsets = 3 * torch.arange(family_count, dtype=torch.long).unsqueeze(1)
        row_perm = (offsets + state_perm).reshape(-1)
        return embeddings[row_perm], names, proxy_keys, polarities
    if control in {"random", "random_concepts"}:
        random_embeddings = F.normalize(torch.randn(embeddings.shape, generator=gen), dim=-1)
        return random_embeddings.to(dtype=embeddings.dtype), names, proxy_keys, polarities

    raise ValueError(
        "model.concept_control must be one of "
        "{'none', 'label_shuffle', 'sentence_state_shuffle', "
        "'within_family_state_shuffle', 'random'}"
    )


def _load_proxy_anchors(cache_path: Path, vocab, model_cfg) -> tuple[torch.Tensor, torch.Tensor]:
    anchor_cfg = model_cfg.get("proxy_anchor_names", {}) if hasattr(model_cfg, "get") else {}
    pos_names = tuple(anchor_cfg.get("pos", DEFAULT_PROXY_ANCHORS["pos"]))
    neg_names = tuple(anchor_cfg.get("neg", DEFAULT_PROXY_ANCHORS["neg"]))
    name_to_idx = {name: i for i, name in enumerate(vocab.names)}

    def gather(names: tuple[str, ...], offset: int) -> torch.Tensor:
        idx = [name_to_idx[name] for name in names if name in name_to_idx]
        if len(idx) == len(names):
            return vocab.embeddings[idx].float()
        if vocab.embeddings.shape[0] >= offset + len(names):
            return vocab.embeddings[offset: offset + len(names)].float()
        raise ValueError(f"Missing proxy anchor embeddings for {names}")

    try:
        return gather(pos_names, 0), gather(neg_names, len(pos_names))
    except ValueError:
        raw = torch.load(cache_path, map_location="cpu", weights_only=False)
        if "proxy_anchor_pos_embeddings" in raw and "proxy_anchor_neg_embeddings" in raw:
            return (
                torch.as_tensor(raw["proxy_anchor_pos_embeddings"]).float(),
                torch.as_tensor(raw["proxy_anchor_neg_embeddings"]).float(),
            )
        raise


def _module_kwargs(model_cfg, key: str) -> dict:
    kwargs = dict(model_cfg.get(key, None) or {})
    return {k: v for k, v in kwargs.items() if v not in {None, "", "auto"}}


def build_lexicon_from_config(cfg) -> BuiltLEXICON:
    model_cfg = cfg.model
    cache_path = _concept_cache_path(model_cfg)
    if not cache_path.exists():
        raise FileNotFoundError(
            f"Concept embedding cache not found at {cache_path}. "
            "Build the Stage 1 artifact with: python pre_main.py"
        )

    concept_space = str(getattr(model_cfg, "concept_space", "stage1")).lower()
    if concept_space not in {"cached_pca", "cached_svd", "stage1", "raw"}:
        raise ValueError(
            "model.concept_space must be one of {'cached_pca', 'cached_svd', 'stage1', 'raw'}."
        )

    vocab = load_concept_embeddings(cache_path)
    control_seed = int(getattr(model_cfg, "concept_control_seed", cfg.train.get("seed", 42)))
    embeddings, names, proxy_keys, polarities = _apply_concept_control(
        vocab,
        str(getattr(model_cfg, "concept_control", "none")),
        control_seed,
    )
    metadata = vocab.metadata or {}
    raw_families = metadata.get("atomic_inventory", metadata).get("families")
    atomic_families = tuple(AtomicFamily(**item) for item in raw_families) if raw_families else ()
    if atomic_families:
        requested_tail_fraction = float(
            getattr(model_cfg, "state_tail_fraction", 0.20)
        )
        artifact_tail_fraction = float(
            metadata.get("stage1_config", {}).get("state_tail_fraction", 0.20)
        )
        if abs(requested_tail_fraction - artifact_tail_fraction) > 1e-12:
            raise ValueError(
                "Stage 1/Stage 2 state-tail mismatch: "
                f"artifact={artifact_tail_fraction}, model={requested_tail_fraction}"
            )
        selected_basis = str(metadata.get("selected_basis", ""))
        geometry_gate = metadata.get("geometry_gate", {})
        selected_key = "descriptor_contrast" if selected_basis.startswith("descriptor_contrast") else selected_basis
        selected_report = geometry_gate.get(selected_key, {})
        allow_failed = bool(getattr(model_cfg, "allow_failed_geometry", False))
        if not selected_report.get("passed", False) and not allow_failed:
            raise ValueError(
                f"Grounded cache {cache_path} has no passing geometry report for "
                f"selected basis {selected_basis!r}."
            )
        anchor_pos, anchor_neg = None, None
    else:
        anchor_pos, anchor_neg = _load_proxy_anchors(cache_path, vocab, model_cfg)

    model = LEXICON(
        concept_embeddings=embeddings,
        concept_embeddings_trainable=bool(
            getattr(model_cfg, "concept_embeddings_trainable", False)
        ),
        proxy_anchor_pos=anchor_pos,
        proxy_anchor_neg=anchor_neg,
        input_dim=int(model_cfg.input_dim),
        seq_len=int(getattr(model_cfg, "seq_len", 20)),
        d_h=int(getattr(model_cfg, "d_h", 128)),
        k_factors=int(getattr(model_cfg, "k_factors", 128)),
        codebook_type=str(getattr(model_cfg, "codebook_type", "language_ot")),
        codebook_affinity=str(getattr(model_cfg, "codebook_affinity", "cosine_query")),
        affinity_tau=float(getattr(model_cfg, "affinity_tau", 1.0)),
        use_semantic_adapter=bool(getattr(model_cfg, "use_semantic_adapter", False)),
        detach_adapter_for_pred=bool(getattr(model_cfg, "detach_adapter_for_pred", True)),
        use_residual_moe=bool(getattr(model_cfg, "use_residual_moe", True)),
        use_revin=bool(getattr(model_cfg, "use_revin", False)),
        ot_tau=float(getattr(model_cfg, "ot_tau", 0.07)),
        sinkhorn_iter=int(getattr(model_cfg, "sinkhorn_iter", 30)),
        attn_tau=float(getattr(model_cfg, "attn_tau", 0.5)),
        floor_mass=float(getattr(model_cfg, "floor_mass", 0.08)),
        residual_max_scale=float(getattr(model_cfg, "residual_max_scale", 0.03)),
        learn_marginal=bool(getattr(model_cfg, "learn_marginal", True)),
        atomic_families=atomic_families,
        grounding_mode=str(getattr(model_cfg, "grounding_mode", "family_contrastive")),
        state_tail_fraction=float(
            getattr(model_cfg, "state_tail_fraction", 0.20)
        ),
        exposure_type=str(getattr(model_cfg, "exposure_type", "cs_zscore_cosine")),
        exposure_source=str(getattr(model_cfg, "exposure_source", "anchor")),
        factor_signal_source=str(
            getattr(model_cfg, "factor_signal_source", "cls_linear")
        ),
        use_ot_mass_in_score=getattr(model_cfg, "use_ot_mass_in_score", False),
        score_aggregation=str(getattr(model_cfg, "score_aggregation", "sqrt_k")),
        exposure_eps=float(getattr(model_cfg, "exposure_eps", 1e-6)),
        dlinear_kwargs=_module_kwargs(model_cfg, "dlinear"),
        xs_kwargs=_module_kwargs(model_cfg, "xs"),
        residual_moe_kwargs=_module_kwargs(model_cfg, "residual_moe"),
    )
    return BuiltLEXICON(model, names, proxy_keys, polarities)
