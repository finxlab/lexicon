"""Inference-time tables, metrics, and explanation artifacts for LEXICON."""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd
import torch

from utils import Cal_IC_IR, calc_ic

from src.eval.faithfulness import name_proxy_consistency
from src.eval.portfolio import attach_realized_returns, long_short_metrics
from src.eval.rnr_diagnostics import rnr_diagnostics


def _safe_float(value) -> float:
    value = float(value)
    return value if math.isfinite(value) else 0.0


def _metric_from_df(df: pd.DataFrame, score_col: str) -> dict[str, float]:
    clean = df.dropna(subset=[score_col, "label"])
    if clean.empty:
        return {"ic": 0.0, "icir": 0.0, "ric": 0.0, "ricir": 0.0}
    if isinstance(clean.index, pd.MultiIndex) and "datetime" in clean.index.names:
        raw = Cal_IC_IR(clean, column1="label", column2=score_col)
        return {
            "ic": _safe_float(raw.get("IC", 0.0)),
            "icir": _safe_float(raw.get("ICIR", 0.0)),
            "ric": _safe_float(raw.get("RankIC", 0.0)),
            "ricir": _safe_float(raw.get("RankICIR", 0.0)),
        }
    ic, ric = calc_ic(clean[score_col].to_numpy(), clean["label"].to_numpy())
    return {"ic": _safe_float(ic), "icir": 0.0, "ric": _safe_float(ric), "ricir": 0.0}


def _empty_rows() -> dict[str, list]:
    return {
        "score": [],
        "label": [],
        "alpha": [],
        "named_score": [],
        "residual_share": [],
        "top_factor_idx": [],
        "top_factor_contribution": [],
        "top_concept_idx": [],
        "top_concept_name": [],
        "top_concept_contribution": [],
    }


def _empty_contribution_values() -> dict[str, list[float]]:
    return {
        "contribution_top1_abs_share": [],
        "contribution_top3_abs_share": [],
        "contribution_top5_abs_share": [],
    }


def _empty_factor_stats() -> dict[str, Any]:
    return {"sum": None, "abs_sum": None, "sq_sum": None, "count": 0}


def _sorted_loader_index(data_loader):
    index = data_loader.dataset.get_index()
    try:
        return index.sortlevel(0)[0]
    except Exception:
        return index


def _cat(values: list[np.ndarray]) -> np.ndarray:
    if not values:
        return np.array([])
    return np.concatenate(values, axis=0).squeeze()


def _date_for_batch(index, start: int, n_rows: int):
    batch_index = index[start: start + n_rows]
    if isinstance(batch_index, pd.MultiIndex) and "datetime" in batch_index.names:
        return pd.to_datetime(batch_index.get_level_values("datetime")[0])
    if hasattr(batch_index, "__len__") and len(batch_index) > 0:
        return pd.to_datetime(batch_index[0])
    return pd.to_datetime(start + n_rows)


def _append_prediction_rows(module, rows: dict, out, y: torch.Tensor) -> int:
    score = out.score.detach().cpu().numpy().ravel()
    label = y.detach().cpu().numpy().ravel()
    alpha = out.alpha.detach().cpu().numpy().ravel()
    named = out.named_score.detach().cpu().numpy().ravel()
    residual_share = (
        out.alpha.detach().abs()
        / (out.alpha.detach().abs() + out.named_score.detach().abs()).clamp(min=1e-12)
    ).cpu().numpy().ravel()

    rows["score"].append(score)
    rows["label"].append(label)
    rows["alpha"].append(alpha)
    rows["named_score"].append(named)
    rows["residual_share"].append(residual_share)

    factor_contrib = out.factor_contributions.detach().cpu()
    factor_idx = factor_contrib.abs().argmax(dim=1)
    rows["top_factor_idx"].append(factor_idx.numpy().ravel())
    rows["top_factor_contribution"].append(
        factor_contrib.gather(1, factor_idx.unsqueeze(1)).squeeze(1).numpy().ravel()
    )

    concept_contrib = out.concept_contributions.detach().cpu()
    concept_idx = concept_contrib.abs().argmax(dim=1)
    concept_idx_np = concept_idx.numpy().ravel()
    rows["top_concept_idx"].append(concept_idx_np)
    rows["top_concept_name"].extend([module.concept_names[int(i)] for i in concept_idx_np])
    rows["top_concept_contribution"].append(
        concept_contrib.gather(1, concept_idx.unsqueeze(1)).squeeze(1).numpy().ravel()
    )
    return len(score)


def _append_diagnostics(module, diag_values: dict, contribution_values: dict, out) -> None:
    for key, value in rnr_diagnostics(out, module.model.concept_embeddings, module.concept_proxy_keys).items():
        diag_values.setdefault(f"diag_{key}", []).append(float(value.detach().cpu()))

    contrib_abs = out.factor_contributions.detach().abs()
    denom = contrib_abs.sum(dim=1).clamp(min=1e-12)
    for k in (1, 3, 5):
        kk = min(k, contrib_abs.shape[1])
        top_share = contrib_abs.topk(kk, dim=1).values.sum(dim=1) / denom
        contribution_values[f"contribution_top{k}_abs_share"].append(float(top_share.mean().cpu()))


def _update_factor_stats(stats: dict, out) -> None:
    contrib = out.factor_contributions.detach().cpu()
    sums = {
        "sum": contrib.sum(dim=0),
        "abs_sum": contrib.abs().sum(dim=0),
        "sq_sum": contrib.pow(2).sum(dim=0),
    }
    for key, value in sums.items():
        stats[key] = value if stats[key] is None else stats[key] + value
    stats["count"] += contrib.shape[0]


def _factor_name_artifacts(module, out) -> tuple[pd.DataFrame, dict, dict]:
    q = out.q_m_given_k.detach().cpu()
    top_concept = q.argmax(dim=1).tolist()
    top_mass = q.topk(min(5, q.shape[1]), dim=1).values.sum(dim=1)

    proxy_keys = {
        f"factor_{k}": module.concept_proxy_keys[int(idx)] if module.concept_proxy_keys is not None else None
        for k, idx in enumerate(top_concept)
    }
    polarities = {
        f"factor_{k}": int(module.concept_polarities[int(idx)]) if module.concept_polarities is not None else 1
        for k, idx in enumerate(top_concept)
    }
    table = pd.DataFrame({
        "factor": [f"factor_{k}" for k in range(len(top_concept))],
        "top_concept_idx": top_concept,
        "top_concept_name": [module.concept_names[int(i)] for i in top_concept],
        "proxy_key": [proxy_keys[f"factor_{k}"] for k in range(len(top_concept))],
        "polarity": [polarities[f"factor_{k}"] for k in range(len(top_concept))],
        "mu": out.mu.detach().cpu().numpy(),
        "name_confidence": q.max(dim=1).values.numpy(),
        "top5_concept_mass": top_mass.numpy(),
    })
    return table, proxy_keys, polarities


def _prediction_frame(rows: dict, index) -> pd.DataFrame:
    arrays = {
        key: _cat(values)
        for key, values in rows.items()
        if key != "top_concept_name"
    }
    n = len(arrays["score"])
    if len(index) != n:
        index = pd.RangeIndex(n)
    return pd.DataFrame({
        "score": pd.Series(arrays["score"], index=index),
        "label": pd.Series(arrays["label"], index=index),
        "alpha": pd.Series(arrays["alpha"], index=index),
        "named_score": pd.Series(arrays["named_score"], index=index),
        "residual_share": pd.Series(arrays["residual_share"], index=index),
        "top_factor_idx": pd.Series(arrays["top_factor_idx"], index=index),
        "top_factor_contribution": pd.Series(arrays["top_factor_contribution"], index=index),
        "top_concept_idx": pd.Series(arrays["top_concept_idx"], index=index),
        "top_concept_name": pd.Series(rows["top_concept_name"], index=index),
        "top_concept_contribution": pd.Series(arrays["top_concept_contribution"], index=index),
    })


def _add_explanation_metrics(df: pd.DataFrame, metrics: dict) -> None:
    if isinstance(df.index, pd.MultiIndex) and "instrument" in df.index.names:
        ordered = df.sort_index()
        turnover = (
            ordered.groupby(level="instrument")["top_concept_name"]
            .apply(lambda s: s.ne(s.shift()).iloc[1:].mean() if len(s) > 1 else np.nan)
        )
        metrics["top_explanation_turnover"] = float(turnover.mean()) if turnover.notna().any() else 0.0
        metrics["top_explanation_unique"] = float(df["top_concept_name"].nunique())
        return
    metrics["top_explanation_turnover"] = 0.0
    metrics["top_explanation_unique"] = float(df["top_concept_name"].nunique()) if "top_concept_name" in df else 0.0


def _inference_metrics(module, df: pd.DataFrame, diag_values: dict, contribution_values: dict) -> tuple[pd.DataFrame, dict]:
    metrics = _metric_from_df(df, "score")
    residual_off = _metric_from_df(pd.DataFrame({"score": df["named_score"], "label": df["label"]}, index=df.index), "score")
    residual_only = _metric_from_df(pd.DataFrame({"score": df["alpha"], "label": df["label"]}, index=df.index), "score")
    metrics.update({
        "residual_off_ric": residual_off["ric"],
        "residual_off_ricir": residual_off["ricir"],
        "residual_only_ric": residual_only["ric"],
        "residual_only_ricir": residual_only["ricir"],
        "residual_share_mean": float(df["residual_share"].mean()) if not df.empty else 0.0,
    })
    for key, values in diag_values.items():
        metrics[key] = float(np.nanmean(values)) if values else 0.0
    for key, values in contribution_values.items():
        metrics[key] = float(np.nanmean(values)) if values else 0.0
    _add_explanation_metrics(df, metrics)

    df = attach_realized_returns(df, module.realized_returns)
    metrics.update(
        long_short_metrics(
            df.dropna(subset=["score", "label"]),
            score_col="score",
            label_col="label",
            open_cost=module.open_cost,
            close_cost=module.close_cost,
            metric_prefix="ls_label",
        )
    )
    if "realized_return" in df.columns and df["realized_return"].notna().any():
        metrics.update(
            long_short_metrics(
                df.dropna(subset=["score", "realized_return"]),
                score_col="score",
                label_col="realized_return",
                open_cost=module.open_cost,
                close_cost=module.close_cost,
                metric_prefix="ls_realized",
            )
        )
    return df, metrics


def _factor_signal_frame(rows: list[np.ndarray], dates: list) -> pd.DataFrame:
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(
        rows,
        index=pd.DatetimeIndex(dates, name="datetime"),
        columns=[f"factor_{i}" for i in range(len(rows[0]))],
    )


def _factor_contribution_summary(stats: dict) -> pd.DataFrame:
    if stats["sum"] is None or stats["count"] <= 0:
        return pd.DataFrame()
    mean = stats["sum"] / float(stats["count"])
    abs_mean = stats["abs_sum"] / float(stats["count"])
    var = stats["sq_sum"] / float(stats["count"]) - mean.pow(2)
    return pd.DataFrame({
        "factor": [f"factor_{i}" for i in range(len(mean))],
        "contribution_mean": mean.numpy(),
        "contribution_abs_mean": abs_mean.numpy(),
        "contribution_std": var.clamp(min=0.0).sqrt().numpy(),
    })


@torch.no_grad()
def run_inference_with_outputs(module, data_loader):
    """Run model inference and attach the paper-facing LEXICON artifacts."""
    was_training = module.model.training
    module.model.eval()

    rows = _empty_rows()
    diag_values: dict[str, list[float]] = {}
    contribution_values = _empty_contribution_values()
    factor_stats = _empty_factor_stats()
    factor_signal_rows: list[np.ndarray] = []
    factor_signal_dates = []
    factor_name_table = pd.DataFrame()
    factor_proxy_keys: dict[str, str | None] = {}
    factor_polarities: dict[str, int] = {}

    index = _sorted_loader_index(data_loader)
    cursor = 0
    try:
        for batch in data_loader:
            x, y, proxy = module._get_data(batch)
            x = x.to(module.device); y = y.to(module.device); proxy = proxy.to(module.device)
            out = module(x, proxy)

            n_rows = _append_prediction_rows(module, rows, out, y)
            _append_diagnostics(module, diag_values, contribution_values, out)
            _update_factor_stats(factor_stats, out)
            factor_signal_rows.append(out.factor_signal.detach().cpu().numpy().ravel())
            factor_signal_dates.append(_date_for_batch(index, cursor, n_rows))
            factor_name_table, factor_proxy_keys, factor_polarities = _factor_name_artifacts(module, out)
            cursor += n_rows
    finally:
        if was_training:
            module.model.train()

    df = _prediction_frame(rows, index)
    df, metrics = _inference_metrics(module, df, diag_values, contribution_values)

    factor_signal_df = _factor_signal_frame(factor_signal_rows, factor_signal_dates)
    if not factor_signal_df.empty:
        metrics.update(
            name_proxy_consistency(
                factor_signal_df,
                factor_proxy_keys,
                module.proxy_returns,
                proxy_lag=module.proxy_lag,
                factor_polarities=factor_polarities,
            )
        )

    module._last_factor_name_table = factor_name_table
    module._last_factor_signal_df = factor_signal_df
    module._last_factor_contribution_summary = _factor_contribution_summary(factor_stats)
    return df, metrics
