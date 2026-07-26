"""LEXICON Stage 2 trainer (R&R grounded main spec v4).

The trainer owns date-wise batch construction and the Stage 2 objective:

    L = L_pred + lambda_ground L_ground + lambda_res L_res + lambda_route L_route

Naming and diversity losses are intentionally absent from the main objective.
The proxy / lambda_sem terms below belong to the legacy semantic-adapter path
kept for the "original reviewed LEXICON" baseline (spec section 12); the main
specification fixes lambda_sem=0, which zeroes that branch.
"""
from __future__ import annotations

import math

import numpy as np
import pytorch_lightning as pl
import torch
import torch.nn.functional as F

from utils import calc_ic

from src.eval.faithfulness import load_proxy_returns
from src.eval.inference import run_inference_with_outputs as export_inference_outputs
from src.eval.portfolio import load_realized_returns
from src.eval.rnr_diagnostics import rnr_diagnostics
from src.losses.pred import prediction_loss
from src.trainer.build_lexicon import build_lexicon_from_config


ALPHA158_ROC5 = 13
ALPHA158_ROC20 = 15
ALPHA158_STD20 = 25
ALPHA158_BETA20 = 30
ALPHA158_RSQR20 = 35
ALPHA158_VMA20 = 130

PROXY_SPECS = (
    ("momentum", ALPHA158_ROC20, +1.0),
    ("reversal", ALPHA158_ROC5, -1.0),
    ("volatility", ALPHA158_STD20, +1.0),
    ("market_beta", ALPHA158_BETA20, +1.0),
    ("liquidity", ALPHA158_VMA20, +1.0),
    ("trend_strength", ALPHA158_RSQR20, +1.0),
)

def _percentile_rank(x: torch.Tensor) -> torch.Tensor:
    x = torch.nan_to_num(x.float(), nan=0.0, posinf=0.0, neginf=0.0)
    if x.numel() <= 1:
        return torch.zeros_like(x)
    order = torch.argsort(x, stable=True)
    ranks = torch.empty_like(order, dtype=x.dtype)
    ranks[order] = torch.arange(x.numel(), device=x.device, dtype=x.dtype)
    return ranks / float(x.numel() - 1)


def _center(x: torch.Tensor) -> torch.Tensor:
    return x - x.mean()


def _cross_sectional_normalized_mse(
    pred: torch.Tensor,
    target: torch.Tensor,
    min_std: float = 1e-6,
) -> torch.Tensor:
    """MSE after exact cross-sectional standardization.

    The raw standard deviations are validated before division. In
    particular, this intentionally does not clamp the denominator or add an
    epsilon, because either would let a near-constant prediction silently pass
    through as a valid normalized cross-section.
    """
    if pred.shape != target.shape:
        raise ValueError(
            f"normalized_mse requires matching shapes, got {tuple(pred.shape)} "
            f"and {tuple(target.shape)}."
        )
    if min_std <= 0.0 or not math.isfinite(float(min_std)):
        raise ValueError(f"min_std must be finite and positive, got {min_std!r}.")

    pred_centered = _center(pred)
    target_centered = _center(target)
    pred_std = pred_centered.float().pow(2).mean().sqrt()
    target_std = target_centered.float().pow(2).mean().sqrt()

    pred_std_value = float(pred_std.detach())
    if not math.isfinite(pred_std_value) or pred_std_value < min_std:
        raise RuntimeError(
            "normalized_mse received a degenerate prediction cross-section: "
            f"std={pred_std_value:.8g}, required std >= {min_std:.8g}."
        )
    target_std_value = float(target_std.detach())
    if not math.isfinite(target_std_value) or target_std_value < min_std:
        raise RuntimeError(
            "normalized_mse received a degenerate target cross-section: "
            f"std={target_std_value:.8g}, required std >= {min_std:.8g}."
        )

    pred_normalized = pred_centered.float() / pred_std
    target_normalized = target_centered.float() / target_std
    return F.mse_loss(pred_normalized, target_normalized)


def _safe_float(value) -> float:
    value = float(value)
    return value if math.isfinite(value) else 0.0


class LEXICONTrainer(pl.LightningModule):
    def __init__(self, cfg, T_max: int = 1000, test_loader=None):
        super().__init__()
        self.save_hyperparameters(ignore=["test_loader"])
        self.cfg = cfg
        self.T_max = T_max
        self.test_loader = test_loader
        self.use_wandb = bool(cfg.train.get("use_wandb", True))

        eval_cfg = cfg.get("eval", {})
        self.proxy_returns = load_proxy_returns(eval_cfg.get("proxy_returns_path"))
        self.proxy_lag = int(eval_cfg.get("proxy_lag", -1))
        self.realized_returns = load_realized_returns(
            eval_cfg.get("realized_returns_path"),
            value_col=str(eval_cfg.get("realized_return_col", "return")),
        )
        self.open_cost = float(eval_cfg.get("open_cost", 0.0005))
        self.close_cost = float(eval_cfg.get("close_cost", 0.0015))

        built = build_lexicon_from_config(cfg)
        self.model = built.model
        self.concept_names = built.concept_names
        self.concept_proxy_keys = built.concept_proxy_keys
        self.concept_polarities = built.concept_polarities

        train_cfg = cfg.train
        loss_cfg = cfg.get("loss", {})
        self.lam_pred = float(loss_cfg.get("lambda_pred", train_cfg.get("lam_pred", 1.0)))
        self.lambda_sem_target = float(loss_cfg.get("lambda_sem", 0.02))
        self.lambda_ground = float(loss_cfg.get("lambda_ground", 0.0))
        self.lambda_res = float(loss_cfg.get("lambda_res", 0.0005))
        self.lambda_route = float(loss_cfg.get("lambda_route", 0.001))
        self.sem_warmup_start = int(loss_cfg.get("lambda_sem_warmup_start", 3))
        self.sem_warmup_end = int(loss_cfg.get("lambda_sem_warmup_end", 10))
        self.pred_loss_mode = str(loss_cfg.get("pred_loss", train_cfg.get("pred_loss", "mse"))).lower()
        self.pred_std_min = float(loss_cfg.get("pred_std_min", 1e-6))
        self.rank_margin = float(loss_cfg.get("rank_margin", train_cfg.get("rank_margin", 0.0)))
        self.lam_rank = float(loss_cfg.get("lam_rank", train_cfg.get("lam_rank", 1.0)))
        self.lam_mse = float(loss_cfg.get("lam_mse", train_cfg.get("lam_mse", 0.3)))
        self.test_eval_interval = int(train_cfg.get("test_eval_interval", 0))
        self.log_rnr_diagnostics = bool(train_cfg.get("log_rnr_diagnostics", False))
        if self.lambda_sem_target > 0.0 and not self.model.use_semantic_adapter:
            raise ValueError("loss.lambda_sem > 0 requires model.use_semantic_adapter=true.")
        if self.lambda_ground > 0.0 and not self.model.atomic_families:
            raise ValueError(
                "loss.lambda_ground > 0 requires a Stage 1 atomic artifact with family metadata."
            )

        self._input_dim = int(cfg.model.input_dim)
        self._target_horizon = int(getattr(cfg.model, "target_horizon", 4))
        self._expected_horizons = int(cfg.data.pred_horizon)
        self._data_shape_checked = False
        self._val_ics: list[torch.Tensor] = []
        self._val_rics: list[torch.Tensor] = []
        self._val_mu: list[torch.Tensor] = []

    # --------------------------------------------------------- data parsing
    def _build_proxy(self, feature: torch.Tensor) -> torch.Tensor:
        last = feature[:, -1, :]
        proxies = []
        for _, idx, sign in PROXY_SPECS:
            raw = last[:, idx] * float(sign)
            proxies.append(_percentile_rank(raw))
        return torch.stack(proxies, dim=-1)

    def _get_data(self, batch):
        batch = batch.squeeze(0).float()
        if not self._data_shape_checked:
            total = batch.shape[-1]
            expected = self._input_dim + self._expected_horizons
            assert total == expected, (
                f"Batch column count {total} != input_dim ({self._input_dim}) + "
                f"pred_horizon ({self._expected_horizons}) = {expected}."
            )
            self._data_shape_checked = True
        feature = batch[:, :, : self._input_dim]
        future_returns = batch[:, -1, self._input_dim:]
        target_return = future_returns[:, self._target_horizon]
        proxy = self._build_proxy(feature)
        return feature, target_return, proxy

    def forward(self, x, proxy=None):
        return self.model(x, proxy=proxy)

    # --------------------------------------------------------- loss
    def _lambda_sem(self) -> float:
        epoch = int(getattr(self, "current_epoch", 0))
        if epoch < self.sem_warmup_start:
            return 0.0
        if epoch >= self.sem_warmup_end:
            return self.lambda_sem_target
        span = max(self.sem_warmup_end - self.sem_warmup_start + 1, 1)
        return self.lambda_sem_target * float(epoch - self.sem_warmup_start + 1) / float(span)

    def _prediction_loss(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        if self.pred_loss_mode == "normalized_mse":
            return _cross_sectional_normalized_mse(
                pred,
                target,
                min_std=self.pred_std_min,
            )
        pred = _center(pred)
        target = _center(target)
        if self.pred_loss_mode == "mse":
            return F.mse_loss(pred, target)
        return prediction_loss(
            pred,
            target,
            mode=self.pred_loss_mode,
            rank_margin=self.rank_margin,
            lam_rank=self.lam_rank,
            lam_mse=self.lam_mse,
        )

    def _compute_loss(self, out, y):
        L_pred = self._prediction_loss(out.score, y)
        lambda_sem = self._lambda_sem()
        L = (
            self.lam_pred * L_pred
            + lambda_sem * out.sem_loss
            + self.lambda_ground * out.ground_loss
            + self.lambda_res * out.residual_loss
            + self.lambda_route * out.router_loss
        )
        parts = {
            "pred": L_pred,
            "pred_std": out.score.detach().float().std(unbiased=False),
            "sem": out.sem_loss,
            "sem_weight": torch.tensor(lambda_sem, device=out.score.device, dtype=out.score.dtype),
            "ground": out.ground_loss,
            "ground_weight": torch.tensor(
                self.lambda_ground, device=out.score.device, dtype=out.score.dtype
            ),
            "residual": out.residual_loss,
            "router": out.router_loss,
        }
        return L, parts

    @staticmethod
    def _distribution_diagnostics(values: torch.Tensor) -> dict[str, torch.Tensor]:
        K = int(values.numel())
        u = values.float().clamp(min=1e-12)
        u = u / u.sum()
        H = -(u * u.log()).sum()
        log_unif = math.log(1.0 / K)
        kl = (u * (u.log() - log_unif)).sum()
        return {"H_norm": H / math.log(K), "KL_to_uniform": kl, "N_eff": H.exp()}

    # --------------------------------------------------------- train/val
    def training_step(self, batch, batch_idx):
        x, y, proxy = self._get_data(batch)
        out = self(x, proxy)
        L, parts = self._compute_loss(out, y)
        self.log("train/loss", L, prog_bar=True)
        for k, v in parts.items():
            self.log(f"train/{k}", v)
        self.log("train/alpha_abs_mean", out.alpha.abs().mean())
        self.log("train/named_abs_mean", out.named_score.abs().mean())
        self.log("train/factor_signal_abs_mean", out.factor_signal.abs().mean())
        if out.ground_valid.numel():
            self.log("train/ground_valid_share", out.ground_valid.float().mean())
        for k, v in self._distribution_diagnostics(out.mu).items():
            self.log(f"train/mu_{k}", v)
        if self.log_rnr_diagnostics and batch_idx == 0:
            for k, v in rnr_diagnostics(out, self.model.concept_embeddings, self.concept_proxy_keys).items():
                self.log(f"train/diag_{k}", v)
        return L

    def on_validation_epoch_start(self):
        self._val_ics = []
        self._val_rics = []
        self._val_mu = []

    def validation_step(self, batch, batch_idx):
        x, y, proxy = self._get_data(batch)
        out = self(x, proxy)
        L, parts = self._compute_loss(out, y)

        pred_np = out.score.detach().cpu().numpy().ravel()
        label_np = y.detach().cpu().numpy().ravel()
        ic, ric = calc_ic(pred_np, label_np)
        self._val_ics.append(torch.tensor(_safe_float(ic)))
        self._val_rics.append(torch.tensor(_safe_float(ric)))
        self._val_mu.append(out.mu.detach().cpu())

        self.log("val/loss", L, prog_bar=True)
        self.log("val_loss", L)
        self.log("val/pred", parts["pred"], prog_bar=True, on_step=False, on_epoch=True)
        for k, v in parts.items():
            if k == "pred":
                continue
            self.log(f"val/{k}", v, on_step=False, on_epoch=True)
        if self.log_rnr_diagnostics and batch_idx == 0:
            for k, v in rnr_diagnostics(out, self.model.concept_embeddings, self.concept_proxy_keys).items():
                self.log(f"val/diag_{k}", v)
        return L

    def on_validation_epoch_end(self):
        ic = torch.stack([x.float() for x in self._val_ics]).mean() if self._val_ics else torch.tensor(0.0)
        ric = torch.stack([x.float() for x in self._val_rics]).mean() if self._val_rics else torch.tensor(0.0)
        self.log("val/ic", ic)
        self.log("val/ric", ric, prog_bar=True)

        if self._val_mu:
            mean_mu = torch.stack(self._val_mu, dim=0).mean(dim=0)
            for k, v in self._distribution_diagnostics(mean_mu).items():
                self.log(f"val/mu_{k}", v)

        if self._should_run_test_epoch():
            test_metrics = self._run_test_epoch()
            self.log("test/ic", test_metrics["ic"])
            self.log("test/icir", test_metrics["icir"])
            self.log("test/ric", test_metrics["ric"], prog_bar=True)
            self.log("test/ricir", test_metrics["ricir"])

    def _should_run_test_epoch(self) -> bool:
        if (
            self.test_eval_interval <= 0
            or self.test_loader is None
            or getattr(self.trainer, "sanity_checking", False)
        ):
            return False
        epoch = int(getattr(self, "current_epoch", 0))
        max_epochs = int(getattr(self.trainer, "max_epochs", 0) or 0)
        is_last_epoch = max_epochs > 0 and epoch >= max_epochs - 1
        return is_last_epoch or (epoch + 1) % self.test_eval_interval == 0

    # --------------------------------------------------------- test/inference
    def _run_test_epoch(self) -> dict:
        was_training = self.model.training
        self.model.eval()
        ics, rics = [], []
        with torch.no_grad():
            for batch in self.test_loader:
                x, y, proxy = self._get_data(batch)
                x = x.to(self.device); y = y.to(self.device); proxy = proxy.to(self.device)
                out = self(x, proxy)
                ic, ric = calc_ic(out.score.detach().cpu().numpy().ravel(), y.detach().cpu().numpy().ravel())
                ics.append(_safe_float(ic)); rics.append(_safe_float(ric))
        if was_training:
            self.model.train()
        if not ics:
            return {k: torch.tensor(0.0) for k in ("ic", "icir", "ric", "ricir")}
        ic_mean, ric_mean = float(np.mean(ics)), float(np.mean(rics))
        ic_std, ric_std = float(np.std(ics)), float(np.std(rics))
        return {
            "ic": torch.tensor(ic_mean),
            "icir": torch.tensor(ic_mean / ic_std if ic_std > 0 else 0.0),
            "ric": torch.tensor(ric_mean),
            "ricir": torch.tensor(ric_mean / ric_std if ric_std > 0 else 0.0),
        }

    def run_inference_with_outputs(self, data_loader):
        return export_inference_outputs(self, data_loader)

    # --------------------------------------------------------- optimizer
    def configure_optimizers(self):
        weight_decay = float(getattr(self.cfg.train, "weight_decay", 1e-4))
        optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=float(self.cfg.train.learning_rate),
            weight_decay=weight_decay,
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=self.T_max)
        return [optimizer], [{"scheduler": scheduler, "interval": "step"}]
