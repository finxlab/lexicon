"""LEXICON Stage 2 model (R&R grounded main spec v4).

The prediction path is intentionally lean:

    x -> DLinear temporal encoder -> cross-sectional encoder -> h
    frozen Stage 1 atomic basis + OT recipe -> language-aligned factor codebook
    h x codewords -> cross-sectionally standardized exposure beta
    shared cross-sectional [CLS] state x codewords -> date-level factor return
    (with legacy codeword-specific stock attention retained as an ablation)
    score = OT-mass-weighted named factor score + centered residual MoE alpha

There is no separate naming loss. Factor names are read from the same
conditional OT recipe that constructs the codewords. The semantic-adapter /
proxy path (`use_semantic_adapter`, `_semantic_loss`) is retained only for the
"original reviewed LEXICON" baseline (spec section 12); the main specification
fixes use_semantic_adapter=false and lambda_sem=0.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.language.concepts import (
    AtomicFamily,
    compose_atomic_targets,
    family_states,
    state_probabilities,
)

from .dlinear import DLinearTemporalEncoder
from .moe import MarketResidualMoE
from .sinkhorn import sinkhorn_log
from .xs_transformer import CrossSectionStack


def _zero_like_scalar(x: torch.Tensor) -> torch.Tensor:
    return x.sum() * 0.0


def _family_state_contrastive_loss(
    h_pred: torch.Tensor,
    states: torch.Tensor,
    concepts: torch.Tensor,
    families: tuple[AtomicFamily, ...],
) -> torch.Tensor:
    """Classify low/neutral/high separately within each ground family."""
    family_indices = [
        index for index, family in enumerate(families) if family.split == "ground"
    ]
    if not family_indices:
        raise ValueError("No atomic families found for split 'ground'.")

    index = torch.tensor(family_indices, device=states.device)
    targets = states.index_select(1, index)
    anchors = concepts.view(len(families), 3, -1).index_select(0, index)
    anchors = F.normalize(anchors, dim=-1)
    logits = torch.einsum("nd,fsd->nfs", h_pred, anchors)
    return F.cross_entropy(logits.reshape(-1, 3), targets.reshape(-1))


@dataclass
class LEXICONOutput:
    score: torch.Tensor                 # (N,) final score
    named_score: torch.Tensor           # (N,) sum_k factor_contributions_ik
    alpha: torch.Tensor                 # (N,) centered residual MoE output
    beta: torch.Tensor                  # (N, K)
    factor_signal: torch.Tensor         # (K,)
    factor_contributions: torch.Tensor  # (N, K)
    concept_contributions: torch.Tensor # (N, M)

    h: torch.Tensor                     # (N, d_h)
    h_pred: torch.Tensor                # (N, d_sem), prediction path
    h_cal: torch.Tensor                 # (N, d_sem), semantic calibration path
    market_state: torch.Tensor          # (d_h,)

    factor_directions: torch.Tensor     # (K, d_sem)
    q_m_given_k: torch.Tensor           # (K, M)
    ot_plan: torch.Tensor               # (K, M)
    mu: torch.Tensor                    # (K,)
    router_probs: torch.Tensor          # (N, E)

    sem_loss: torch.Tensor              # ()
    ground_loss: torch.Tensor           # ()
    residual_loss: torch.Tensor         # ()
    router_loss: torch.Tensor           # ()
    ground_target: torch.Tensor         # (N, d_sem), empty when grounding is disabled
    ground_valid: torch.Tensor          # (N,), false when grounding is disabled


class OTFactorCodebook(nn.Module):
    """Build factor codewords from the frozen atomic basis with OT recipes."""

    def __init__(
        self,
        num_concepts: int,
        d_lang: int,
        k_factors: int = 128,
        codebook_type: str = "language_ot",
        affinity: str = "cosine_query",
        affinity_tau: float = 1.0,
        ot_tau: float = 0.07,
        sinkhorn_iters: int = 30,
        floor_mass: float = 0.08,
        init_std: float = 0.02,
        learn_marginal: bool = True,
        normalize_anchors: bool = True,
    ):
        super().__init__()
        if k_factors < 1:
            raise ValueError(f"k_factors must be positive, got {k_factors}")
        if num_concepts < 1:
            raise ValueError(f"num_concepts must be positive, got {num_concepts}")
        self.num_concepts = int(num_concepts)
        self.d_lang = int(d_lang)
        self.k_factors = int(k_factors)
        self.codebook_type = str(codebook_type)
        self.affinity = str(affinity)
        self.affinity_tau = float(affinity_tau)
        self.ot_tau = float(ot_tau)
        self.sinkhorn_iters = int(sinkhorn_iters)
        self.floor_mass = float(floor_mass)
        self.learn_marginal = bool(learn_marginal)
        self.normalize_anchors = bool(normalize_anchors)
        if self.affinity not in {"free", "cosine_query"}:
            raise ValueError(
                f"affinity must be one of {{'free', 'cosine_query'}}, got {self.affinity!r}"
            )

        if self.codebook_type in {"language_ot", "language_softmax"}:
            if self.affinity == "cosine_query":
                self.query = nn.Parameter(torch.randn(k_factors, d_lang) * init_std)
                self.register_parameter("Gamma", None)
            else:
                self.Gamma = nn.Parameter(torch.randn(num_concepts, k_factors) * init_std)
                self.register_parameter("query", None)
            if self.codebook_type == "language_ot":
                self.eta = nn.Parameter(torch.zeros(k_factors))
            else:
                self.register_parameter("eta", None)
            self.register_parameter("softmax_logits", None)
            self.register_parameter("free_codebook", None)
        elif self.codebook_type == "softmax":
            self.softmax_logits = nn.Parameter(torch.randn(k_factors, num_concepts) * init_std)
            self.register_parameter("Gamma", None)
            self.register_parameter("query", None)
            self.register_parameter("eta", None)
            self.register_parameter("free_codebook", None)
        elif self.codebook_type == "free":
            self.free_codebook = nn.Parameter(torch.randn(k_factors, d_lang) * init_std)
            self.register_parameter("Gamma", None)
            self.register_parameter("query", None)
            self.register_parameter("eta", None)
            self.register_parameter("softmax_logits", None)
        else:
            raise ValueError(
                "codebook_type must be one of "
                "{'language_ot', 'language_softmax', 'softmax', 'free'}, "
                f"got {self.codebook_type!r}"
            )

    def _mu(self, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        if not self.learn_marginal or self.eta is None:
            return torch.full((self.k_factors,), 1.0 / self.k_factors, device=device, dtype=dtype)
        floor = max(0.0, min(float(self.floor_mass), 0.999999)) / self.k_factors
        return floor + (1.0 - self.k_factors * floor) * F.softmax(self.eta.to(device=device, dtype=dtype), dim=0)

    def forward(self, concepts: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if concepts.shape != (self.num_concepts, self.d_lang):
            raise ValueError(
                f"Expected concepts {(self.num_concepts, self.d_lang)}, got {tuple(concepts.shape)}"
            )
        if self.normalize_anchors:
            concepts = F.normalize(concepts, dim=-1)
        device, dtype = concepts.device, concepts.dtype
        K, M = self.k_factors, self.num_concepts
        mu = self._mu(device=device, dtype=dtype)

        if self.codebook_type == "language_ot":
            log_a = torch.full((M,), -math.log(float(M)), device=device, dtype=dtype)
            log_b = mu.clamp(min=1e-12).log()
            if self.affinity == "cosine_query":
                # Affinity tied to the language geometry: codeword k is a learnable
                # query direction in anchor space, Gamma_mk = cos(b_m, u_k) / tau.
                query = F.normalize(self.query.to(device=device, dtype=dtype), dim=-1)
                logits = (F.normalize(concepts, dim=-1) @ query.t()) / max(self.affinity_tau, 1e-6)
            else:
                logits = self.Gamma.to(device=device, dtype=dtype)
            log_pi = sinkhorn_log(-logits, log_a, log_b, tau=self.ot_tau, n_iters=self.sinkhorn_iters)
            pi_mk = torch.exp(log_pi)                                    # (M, K)
            q_mk = pi_mk / mu.unsqueeze(0).clamp(min=1e-12)              # p(m | k)
            q_km = q_mk.t().contiguous()
            plan_km = pi_mk.t().contiguous()
            factors = F.normalize(q_km @ concepts, dim=-1)
            return factors, q_km, plan_km, mu

        if self.codebook_type == "language_softmax":
            if self.affinity == "cosine_query":
                query = F.normalize(self.query.to(device=device, dtype=dtype), dim=-1)
                logits = (F.normalize(concepts, dim=-1) @ query.t()) / max(self.affinity_tau, 1e-6)
            else:
                logits = self.Gamma.to(device=device, dtype=dtype)
            q_km = F.softmax(logits.t(), dim=-1)
            factors = F.normalize(q_km @ concepts, dim=-1)
            uniform_mu = torch.full((K,), 1.0 / K, device=device, dtype=dtype)
            plan_km = q_km * uniform_mu.unsqueeze(-1)
            return factors, q_km, plan_km, uniform_mu

        if self.codebook_type == "softmax":
            q_km = F.softmax(self.softmax_logits.to(device=device, dtype=dtype), dim=-1)
            factors = F.normalize(q_km @ concepts, dim=-1)
            plan_km = q_km * (1.0 / K)
            return factors, q_km, plan_km, torch.full((K,), 1.0 / K, device=device, dtype=dtype)

        factors = F.normalize(self.free_codebook.to(device=device, dtype=dtype), dim=-1)
        q_km = F.softmax((factors @ concepts.t()) / max(self.ot_tau, 1e-6), dim=-1)
        plan_km = q_km * (1.0 / K)
        return factors, q_km, plan_km, torch.full((K,), 1.0 / K, device=device, dtype=dtype)


class LEXICON(nn.Module):
    """LEXICON Stage 2 predictor with a language-aligned factor codebook."""

    def __init__(
        self,
        concept_embeddings: torch.Tensor,
        concept_embeddings_trainable: bool = False,
        proxy_anchor_pos: torch.Tensor | None = None,
        proxy_anchor_neg: torch.Tensor | None = None,
        input_dim: int = 158,
        seq_len: int = 20,
        d_h: int = 128,
        k_factors: int = 128,
        codebook_type: str = "language_ot",
        codebook_affinity: str = "cosine_query",
        affinity_tau: float = 1.0,
        use_semantic_adapter: bool = False,
        detach_adapter_for_pred: bool = True,
        use_residual_moe: bool = True,
        use_revin: bool = False,
        ot_tau: float = 0.07,
        sinkhorn_iter: int = 30,
        attn_tau: float = 0.5,
        floor_mass: float = 0.08,
        residual_max_scale: float = 0.03,
        learn_marginal: bool = True,
        atomic_families: tuple[AtomicFamily, ...] | None = None,
        grounding_mode: str = "family_contrastive",
        state_tail_fraction: float = 0.20,
        exposure_type: str = "cs_zscore_cosine",
        exposure_source: str = "anchor",
        factor_signal_source: str = "cls_linear",
        use_ot_mass_in_score: bool | None = False,
        score_aggregation: str = "sqrt_k",
        exposure_eps: float = 1e-6,
        dlinear_kwargs: dict | None = None,
        xs_kwargs: dict | None = None,
        residual_moe_kwargs: dict | None = None,
    ):
        super().__init__()
        if concept_embeddings.ndim != 2:
            raise ValueError(f"concept_embeddings must be 2-D, got {tuple(concept_embeddings.shape)}")

        num_concepts, d_lang = concept_embeddings.shape
        self.input_dim = int(input_dim)
        self.seq_len = int(seq_len)
        self.d_h = int(d_h)
        self.d_lang = int(d_lang)
        self.k_factors = int(k_factors)
        self.use_semantic_adapter = bool(use_semantic_adapter)
        self.detach_adapter_for_pred = bool(detach_adapter_for_pred)
        self.attn_tau = float(attn_tau)
        self.atomic_families = tuple(atomic_families or ())
        self.state_tail_fraction = float(state_tail_fraction)
        state_probabilities(self.state_tail_fraction)
        self.grounding_mode = str(grounding_mode).lower()
        if self.grounding_mode not in {"centroid", "family_contrastive"}:
            raise ValueError(
                "grounding_mode must be one of {'centroid', 'family_contrastive'}, "
                f"got {grounding_mode!r}"
            )
        self.exposure_type = str(exposure_type).lower()
        self.exposure_source = str(exposure_source).lower()
        self.factor_signal_source = str(factor_signal_source).lower()
        self.use_ot_mass_in_score = (
            self.factor_signal_source == "cls"
            if use_ot_mass_in_score is None
            else bool(use_ot_mass_in_score)
        )
        self.score_aggregation = str(score_aggregation).lower()
        self.exposure_eps = float(exposure_eps)
        if self.exposure_type not in {"cs_zscore_cosine", "affine_cosine"}:
            raise ValueError(
                "exposure_type must be one of {'cs_zscore_cosine', 'affine_cosine'}, "
                f"got {exposure_type!r}"
            )
        if self.exposure_source not in {"codeword", "anchor"}:
            raise ValueError(
                "exposure_source must be one of {'codeword', 'anchor'}, "
                f"got {exposure_source!r}"
            )
        if self.factor_signal_source not in {"cls", "cls_linear", "codeword_attention"}:
            raise ValueError(
                "factor_signal_source must be one of "
                "{'cls', 'cls_linear', 'codeword_attention'}, "
                f"got {factor_signal_source!r}"
            )
        if self.score_aggregation not in {"legacy", "sqrt_k"}:
            raise ValueError(
                "score_aggregation must be one of {'legacy', 'sqrt_k'}, "
                f"got {score_aggregation!r}"
            )
        if self.atomic_families and len(self.atomic_families) * 3 != int(num_concepts):
            raise ValueError(
                "Atomic grounding requires three anchors per family in family-major order; "
                f"got {len(self.atomic_families)} families and {num_concepts} anchors."
            )

        dlinear_kwargs = dict(dlinear_kwargs or {})
        xs_kwargs = dict(xs_kwargs or {})
        residual_moe_kwargs = dict(residual_moe_kwargs or {})
        self.temporal_enc = DLinearTemporalEncoder(
            input_dim=input_dim,
            seq_len=seq_len,
            d_code=self.d_h,
            use_revin=use_revin,
            **dlinear_kwargs,
        )
        self.xs_enc = CrossSectionStack(d_model=self.d_h, **xs_kwargs)
        if not self.use_semantic_adapter and self.d_h != self.d_lang:
            raise ValueError(
                "When use_semantic_adapter=false, encoder dim d_h must match "
                f"concept dim ({self.d_lang}); got d_h={self.d_h}."
            )
        self.semantic_adapter = nn.Linear(self.d_h, self.d_lang, bias=False)

        self.codebook = OTFactorCodebook(
            num_concepts=int(num_concepts),
            d_lang=self.d_lang,
            k_factors=self.k_factors,
            codebook_type=codebook_type,
            affinity=codebook_affinity,
            affinity_tau=affinity_tau,
            ot_tau=ot_tau,
            sinkhorn_iters=sinkhorn_iter,
            floor_mass=floor_mass,
            learn_marginal=learn_marginal,
            normalize_anchors=not bool(self.atomic_families),
        )
        self.residual_moe = MarketResidualMoE(
            d_h=self.d_h,
            residual_max_scale=residual_max_scale,
            enabled=use_residual_moe,
            **residual_moe_kwargs,
        )
        self.cls_payoff_head = (
            nn.Sequential(
                nn.Linear(self.d_h, self.d_h),
                nn.GELU(),
                nn.Linear(self.d_h, self.k_factors),
            )
            if self.factor_signal_source == "cls_linear"
            else None
        )

        unit_scale_init = 0.541324854612918  # inverse softplus(1.0)
        self.exposure_log_scale = nn.Parameter(torch.full((self.k_factors,), unit_scale_init))
        self.exposure_bias = nn.Parameter(torch.zeros(self.k_factors))
        signal_scale = 1.0 / math.sqrt(self.k_factors) if self.exposure_type == "cs_zscore_cosine" else 1.0
        signal_scale_init = math.log(math.expm1(signal_scale))
        self.signal_log_scale = nn.Parameter(torch.full((self.k_factors,), signal_scale_init))
        self.signal_bias = nn.Parameter(torch.zeros(self.k_factors))

        frozen_embeddings = concept_embeddings.float()
        if not self.atomic_families:
            frozen_embeddings = F.normalize(frozen_embeddings, dim=-1)
        if concept_embeddings_trainable:
            self.concept_embeddings = nn.Parameter(frozen_embeddings.contiguous())
        else:
            self.register_buffer("concept_embeddings", frozen_embeddings.contiguous())
        self._register_anchor_buffer("proxy_anchor_pos", proxy_anchor_pos)
        self._register_anchor_buffer("proxy_anchor_neg", proxy_anchor_neg)

    def _register_anchor_buffer(self, name: str, value: torch.Tensor | None) -> None:
        if value is None:
            self.register_buffer(name, None)
            return
        if value.ndim != 2 or value.shape[-1] != self.d_lang:
            raise ValueError(f"{name} must have shape (S, {self.d_lang}), got {tuple(value.shape)}")
        self.register_buffer(name, F.normalize(value.float(), dim=-1).contiguous())

    def _prediction_projection(self, h: torch.Tensor) -> torch.Tensor:
        if not self.use_semantic_adapter:
            return F.normalize(h, dim=-1)
        if self.use_semantic_adapter and self.detach_adapter_for_pred:
            z = F.linear(h, self.semantic_adapter.weight.detach(), self.semantic_adapter.bias)
        else:
            z = self.semantic_adapter(h)
        return F.normalize(z, dim=-1)

    def _semantic_loss(self, h_cal: torch.Tensor, proxy: torch.Tensor | None) -> torch.Tensor:
        if (
            proxy is None
            or not self.use_semantic_adapter
            or self.proxy_anchor_pos is None
            or self.proxy_anchor_neg is None
        ):
            return _zero_like_scalar(h_cal)
        if proxy.ndim != 2 or proxy.shape[1] != self.proxy_anchor_pos.shape[0]:
            raise ValueError(
                f"proxy must have shape (N, {self.proxy_anchor_pos.shape[0]}), got {tuple(proxy.shape)}"
            )
        proxy = proxy.to(device=h_cal.device, dtype=h_cal.dtype).clamp(0.0, 1.0)
        target = proxy @ self.proxy_anchor_pos + (1.0 - proxy) @ self.proxy_anchor_neg
        target = F.normalize(target, dim=-1)
        return (1.0 - (h_cal * target).sum(dim=-1)).mean()

    def forward(self, x: torch.Tensor, proxy: torch.Tensor | None = None) -> LEXICONOutput:
        h_temp = self.temporal_enc(x)
        h, market_state = self.xs_enc(h_temp)

        h_pred = self._prediction_projection(h)
        if self.use_semantic_adapter:
            h_cal = F.normalize(self.semantic_adapter(h.detach()), dim=-1)
        else:
            h_cal = F.normalize(h.detach(), dim=-1)
        sem_loss = self._semantic_loss(h_cal, proxy)

        if self.atomic_families:
            states = family_states(
                x[:, -1, :],
                self.atomic_families,
                self.state_tail_fraction,
            )
            ground_target, ground_valid = compose_atomic_targets(
                states,
                self.concept_embeddings,
                self.atomic_families,
                included_splits=("ground",),
            )
            if self.grounding_mode == "family_contrastive":
                ground_loss = _family_state_contrastive_loss(
                    h_pred,
                    states,
                    self.concept_embeddings,
                    self.atomic_families,
                )
            elif ground_valid.any():
                ground_loss = 1.0 - (h_pred[ground_valid] * ground_target[ground_valid]).sum(dim=-1).mean()
            else:
                ground_loss = _zero_like_scalar(h_pred)
        else:
            ground_target = h_pred.new_empty((h_pred.shape[0], 0))
            ground_valid = torch.zeros(h_pred.shape[0], device=h_pred.device, dtype=torch.bool)
            ground_loss = _zero_like_scalar(h_pred)

        factors, q_m_given_k, ot_plan, mu = self.codebook(self.concept_embeddings)
        if self.exposure_source == "anchor":
            # Anchor-level z-scored exposures composed linearly by the recipe q;
            # everything downstream is linear in u, so the named score decomposes
            # exactly per anchor (see concept_contributions below).
            u = h_pred @ F.normalize(self.concept_embeddings, dim=-1).t()
            u = (u - u.mean(dim=0, keepdim=True)) / u.std(dim=0, unbiased=False, keepdim=True).clamp(min=self.exposure_eps)
            beta_base = u @ q_m_given_k.t()
        else:
            u = None
            beta_base = h_pred @ factors.t()
        if self.exposure_type == "cs_zscore_cosine":
            beta_scale = beta_base.std(dim=0, unbiased=False, keepdim=True)
            beta = (beta_base - beta_base.mean(dim=0, keepdim=True)) / beta_scale.clamp(min=self.exposure_eps)
            k_mult = 1.0 / beta_scale.clamp(min=self.exposure_eps).squeeze(0)
        else:
            beta = F.softplus(self.exposure_log_scale).unsqueeze(0) * beta_base + self.exposure_bias.unsqueeze(0)
            k_mult = F.softplus(self.exposure_log_scale)

        if self.factor_signal_source == "cls_linear":
            # Signed factor-indexed return from a two-layer MLP. The output
            # remains unconstrained: no normalization, cosine, or softplus.
            factor_signal = self.cls_payoff_head(market_state)
        elif self.factor_signal_source == "cls":
            # The cross-sectional [CLS] token is the shared market state. Project
            # and normalize it in the same language space as the factor codewords,
            # then use their cosine alignment as the time-varying factor return.
            market_pred = self._prediction_projection(market_state)
            factor_signal = factors @ market_pred
        else:
            # Legacy path: each codeword builds its own stock-attention aggregate.
            logits = factors @ h_pred.t()
            attn = F.softmax(logits / max(self.attn_tau, 1e-6), dim=-1)
            market_k = attn @ h_pred
            factor_signal = (factors * market_k).sum(dim=-1)
        if self.factor_signal_source != "cls_linear":
            factor_signal = F.softplus(self.signal_log_scale) * factor_signal + self.signal_bias

        # The unset default reproduces each legacy source; an explicit boolean
        # directly controls whether the OT marginal participates in the score.
        factor_mass = mu if self.use_ot_mass_in_score else torch.ones_like(mu)
        aggregation_scale = (
            1.0 / math.sqrt(self.k_factors)
            if self.score_aggregation == "sqrt_k"
            else 1.0
        )
        factor_weight = aggregation_scale * factor_mass * factor_signal
        factor_contrib = beta * factor_weight.unsqueeze(0)
        named_score = factor_contrib.sum(dim=-1)
        alpha, router_probs, router_loss = self.residual_moe(h)
        score = named_score + alpha
        if u is not None:
            # Exact per-anchor attribution: named = sum_m u_im * concept_gain_m.
            concept_gain = q_m_given_k.t() @ (factor_weight * k_mult)
            concept_contrib = u * concept_gain.unsqueeze(0)
        elif (
            self.exposure_type == "cs_zscore_cosine"
            and self.codebook.codebook_type in {"language_ot", "language_softmax", "softmax"}
        ):
            # For e_k = normalize(sum_m q_km b_m), expand the codeword cosine
            # exactly in the raw, non-unit atomic anchors. The factor
            # norm and the cross-sectional beta scale are both required:
            #   beta_ik = sum_m q_km (p_i-p_bar)^T b_m / (||r_k|| sigma_k).
            raw_factor_directions = q_m_given_k @ self.concept_embeddings
            raw_factor_norm = raw_factor_directions.norm(dim=-1).clamp(min=1e-12)
            centered_anchor_alignment = (
                h_pred - h_pred.mean(dim=0, keepdim=True)
            ) @ self.concept_embeddings.t()
            concept_gain = q_m_given_k.t() @ (
                factor_weight * k_mult / raw_factor_norm
            )
            concept_contrib = centered_anchor_alignment * concept_gain.unsqueeze(0)
        else:
            concept_contrib = factor_contrib @ q_m_given_k

        return LEXICONOutput(
            score=score,
            named_score=named_score,
            alpha=alpha,
            beta=beta,
            factor_signal=factor_signal,
            factor_contributions=factor_contrib,
            concept_contributions=concept_contrib,
            h=h,
            h_pred=h_pred,
            h_cal=h_cal,
            market_state=market_state,
            factor_directions=factors,
            q_m_given_k=q_m_given_k,
            ot_plan=ot_plan,
            mu=mu,
            router_probs=router_probs,
            sem_loss=sem_loss,
            ground_loss=ground_loss,
            residual_loss=alpha.pow(2).mean(),
            router_loss=router_loss,
            ground_target=ground_target,
            ground_valid=ground_valid,
        )
