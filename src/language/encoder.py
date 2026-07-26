"""Sentence encoder fitting for Stage 1."""
from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from src.language.concepts import AtomicAnchor, AtomicFamily

__all__ = [
    "AtomicLoRAConfig",
    "AtomicTextBank",
    "EncodedTextBank",
    "build_encoder_bank",
    "set_global_seed",
]


@dataclass(frozen=True)
class AtomicLoRAConfig:
    seed: int = 42
    epochs: int = 5
    batch_size: int = 64
    learning_rate: float = 2.5e-4
    rank: int = 4
    alpha: int = 8
    dropout: float = 0.05
    pair_margin: float = 0.35
    order_margin: float = 0.05
    pair_weight: float = 1.0
    order_weight: float = 1.0
    distill_weight: float = 0.2
    structure_weight: float = 0.1

    def manifest(self) -> dict[str, Any]:
        return {
            "seed": self.seed,
            "epochs": self.epochs,
            "batch_size": self.batch_size,
            "learning_rate": self.learning_rate,
            "rank": self.rank,
            "alpha": self.alpha,
            "dropout": self.dropout,
            "pair_margin": self.pair_margin,
            "order_margin": self.order_margin,
            "weights": {
                "pair": self.pair_weight,
                "order": self.order_weight,
                "distill": self.distill_weight,
                "structure": self.structure_weight,
            },
        }


@dataclass(frozen=True)
class AtomicTextBank:
    canonical: tuple[str, ...]
    training_view: tuple[str, ...]
    heldout_paraphrase: tuple[str, ...]

    @classmethod
    def from_anchors(cls, anchors: Sequence[AtomicAnchor]) -> "AtomicTextBank":
        return cls(
            canonical=tuple(anchor.sentence for anchor in anchors),
            training_view=tuple(anchor.training_sentence for anchor in anchors),
            heldout_paraphrase=tuple(anchor.paraphrase for anchor in anchors),
        )

    def fit_views(self) -> list[str]:
        return [*self.canonical, *self.training_view]

    def all_views(self) -> list[str]:
        return [*self.fit_views(), *self.heldout_paraphrase]


@dataclass(frozen=True)
class EncodedTextBank:
    canonical: torch.Tensor
    training_view: torch.Tensor
    heldout_paraphrase: torch.Tensor
    training_report: dict[str, Any]
    lora_state_dict: dict[str, torch.Tensor]

    def fit_views(self) -> torch.Tensor:
        return torch.cat((self.canonical, self.training_view), dim=0)

    def all_views(self) -> torch.Tensor:
        return torch.cat((self.fit_views(), self.heldout_paraphrase), dim=0)


def set_global_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _load_encoder(model_name: str, device: str) -> Any:
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:
        raise ImportError("sentence-transformers is required for Stage 1") from exc
    return SentenceTransformer(model_name, device=device)


@torch.no_grad()
def _encode_eval(encoder: Any, texts: list[str], batch_size: int) -> torch.Tensor:
    was_training = encoder.training
    encoder.eval()
    embeddings = encoder.encode(
        texts,
        batch_size=batch_size,
        convert_to_tensor=True,
        normalize_embeddings=False,
        show_progress_bar=True,
    )
    if was_training:
        encoder.train()
    return embeddings.float().cpu()


def _encode_train(
    encoder: Any,
    texts: list[str],
    batch_size: int,
    device: str,
) -> torch.Tensor:
    from sentence_transformers.util import batch_to_device

    chunks = []
    for start in range(0, len(texts), batch_size):
        features = encoder.tokenize(texts[start:start + batch_size])
        features = batch_to_device(features, torch.device(device))
        chunks.append(encoder(features)["sentence_embedding"])
    return F.normalize(torch.cat(chunks, dim=0), dim=-1)


def _install_lora(encoder: Any, config: AtomicLoRAConfig) -> None:
    try:
        from peft import LoraConfig, get_peft_model
    except ImportError as exc:
        raise ImportError("peft is required for the Stage 1 LoRA appendix") from exc

    transformer = encoder._first_module()
    for parameter in transformer.auto_model.parameters():
        parameter.requires_grad = False
    lora_config = LoraConfig(
        r=config.rank,
        lora_alpha=config.alpha,
        lora_dropout=config.dropout,
        bias="none",
        target_modules=["query", "value"],
    )
    transformer.auto_model = get_peft_model(transformer.auto_model, lora_config)


def _train_atomic_lora(
    encoder: Any,
    text_bank: AtomicTextBank,
    families: Sequence[AtomicFamily],
    config: AtomicLoRAConfig,
    device: str,
) -> tuple[dict[str, float | int], dict[str, torch.Tensor]]:
    """Tune LoRA on the two in-sample wording views, never on paraphrases."""

    set_global_seed(config.seed)
    fit_texts = text_bank.fit_views()
    base_views = _encode_eval(encoder, fit_texts, batch_size=config.batch_size)
    count = len(text_bank.canonical)
    base_centroids = F.normalize(
        (base_views[:count] + base_views[count:]) * 0.5,
        dim=-1,
    ).to(device)
    _install_lora(encoder, config)
    encoder.train()
    optimizer = torch.optim.AdamW(
        [parameter for parameter in encoder.parameters() if parameter.requires_grad],
        lr=config.learning_rate,
        weight_decay=0.01,
    )

    last_metrics: dict[str, float | int] = {}
    for epoch in range(config.epochs):
        optimizer.zero_grad(set_to_none=True)
        encoded = _encode_train(encoder, fit_texts, config.batch_size, device)
        views = torch.stack([encoded[:count], encoded[count:]], dim=1)
        centroids = F.normalize(views.mean(dim=1), dim=-1)
        view_loss = 1.0 - (views * centroids.unsqueeze(1)).sum(dim=-1).mean()
        distill_loss = 1.0 - (centroids * base_centroids).sum(dim=-1).mean()

        grouped = centroids.view(len(families), 3, -1)
        low, neutral, high = grouped[:, 0], grouped[:, 1], grouped[:, 2]
        opposite_loss = F.relu((low * high).sum(dim=-1) - config.pair_margin).mean()
        axis = F.normalize(high - low, dim=-1)
        state_scores = (grouped * axis.unsqueeze(1)).sum(dim=-1)
        ordering_loss = (
            F.relu(config.order_margin - (state_scores[:, 1] - state_scores[:, 0])).mean()
            + F.relu(config.order_margin - (state_scores[:, 2] - state_scores[:, 1])).mean()
        )
        structure_loss = F.mse_loss(centroids @ centroids.t(), base_centroids @ base_centroids.t())
        loss = (
            view_loss
            + config.pair_weight * opposite_loss
            + config.order_weight * ordering_loss
            + config.distill_weight * distill_loss
            + config.structure_weight * structure_loss
        )
        loss.backward()
        optimizer.step()
        last_metrics = {
            "epoch": epoch + 1,
            "loss": float(loss.detach()),
            "view_loss": float(view_loss.detach()),
            "opposite_loss": float(opposite_loss.detach()),
            "ordering_loss": float(ordering_loss.detach()),
            "distill_loss": float(distill_loss.detach()),
            "structure_loss": float(structure_loss.detach()),
        }
        print(
            "atomic_lora "
            + " ".join(
                f"{key}={value}" if key == "epoch" else f"{key}={value:.6f}"
                for key, value in last_metrics.items()
            )
        )

    state_dict = {
        name: parameter.detach().cpu()
        for name, parameter in encoder.named_parameters()
        if parameter.requires_grad
    }
    return last_metrics, state_dict


def build_encoder_bank(
    text_bank: AtomicTextBank,
    families: Sequence[AtomicFamily],
    model_name: str,
    device: str,
    encoder_mode: str,
    lora: AtomicLoRAConfig,
) -> EncodedTextBank:
    """Fit the configured encoder and encode all aligned text views."""

    encoder = _load_encoder(model_name, device)
    training_report: dict[str, Any] = {"mode": encoder_mode}
    lora_state_dict: dict[str, torch.Tensor] = {}
    if encoder_mode == "lora":
        final_metrics, lora_state_dict = _train_atomic_lora(
            encoder, text_bank, families, lora, device
        )
        training_report.update({**lora.manifest(), "final_train_metrics": final_metrics})

    encoded = _encode_eval(encoder, text_bank.all_views(), lora.batch_size)
    count = len(text_bank.canonical)
    return EncodedTextBank(
        canonical=encoded[:count],
        training_view=encoded[count:2 * count],
        heldout_paraphrase=encoded[2 * count:],
        training_report=training_report,
        lora_state_dict=lora_state_dict,
    )
