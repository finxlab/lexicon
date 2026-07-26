"""Portfolio-style metrics computed from saved prediction/label frames."""
from __future__ import annotations

import numpy as np
import pandas as pd


def _max_drawdown(cumulative: pd.Series) -> float:
    if cumulative.empty:
        return 0.0
    return float((cumulative - cumulative.cummax()).min())


def _return_metrics(x: pd.Series, prefix: str) -> dict[str, float]:
    x = x.dropna()
    if x.empty:
        return {
            f"{prefix}_ann_return": 0.0,
            f"{prefix}_ann_vol": 0.0,
            f"{prefix}_sharpe": 0.0,
            f"{prefix}_mdd": 0.0,
            f"{prefix}_win_rate": 0.0,
        }
    ann_return = float(x.mean() * 252)
    ann_vol = float(x.std() * np.sqrt(252))
    return {
        f"{prefix}_ann_return": ann_return,
        f"{prefix}_ann_vol": ann_vol,
        f"{prefix}_sharpe": ann_return / ann_vol if ann_vol > 0 else 0.0,
        f"{prefix}_mdd": _max_drawdown(x.cumsum()),
        f"{prefix}_win_rate": float((x > 0).mean()),
    }


def long_short_metrics(
    pred_label: pd.DataFrame,
    score_col: str = "score",
    label_col: str = "label",
    quantiles: int = 10,
    open_cost: float = 0.0005,
    close_cost: float = 0.0015,
    metric_prefix: str = "ls",
) -> dict[str, float]:
    """Compute top-minus-bottom quantile metrics with turnover cost.

    The `label` column is whatever the training pipeline stores. In the current
    Qlib setup this is the rank-normalized forward label, so these metrics are
    experiment diagnostics, not a replacement for a realized-return backtest.
    """
    if pred_label.empty or score_col not in pred_label or label_col not in pred_label:
        return {}
    if not isinstance(pred_label.index, pd.MultiIndex) or "datetime" not in pred_label.index.names:
        return {}

    df = pred_label[[score_col, label_col]].dropna().copy()
    dates = df.index.get_level_values("datetime").unique().sort_values()
    if len(dates) == 0:
        return {}

    gross, net, long_turnover, short_turnover = [], [], [], []
    prev_long: set | None = None
    prev_short: set | None = None
    one_way = open_cost + close_cost

    for dt in dates:
        day = df.xs(dt, level="datetime").sort_values(score_col, ascending=False)
        n = len(day)
        bucket = n // quantiles
        if bucket < 1:
            continue
        long_idx = set(day.index[:bucket])
        short_idx = set(day.index[-bucket:])
        long_ret = float(day.loc[list(long_idx), label_col].mean())
        short_ret = float(day.loc[list(short_idx), label_col].mean())
        gross_ret = long_ret - short_ret

        if prev_long is None or prev_short is None:
            to_long = 1.0
            to_short = 1.0
        else:
            to_long = 1.0 - len(long_idx & prev_long) / max(len(long_idx), 1)
            to_short = 1.0 - len(short_idx & prev_short) / max(len(short_idx), 1)
        cost = (to_long + to_short) * one_way

        gross.append(gross_ret)
        net.append(gross_ret - cost)
        long_turnover.append(to_long)
        short_turnover.append(to_short)
        prev_long, prev_short = long_idx, short_idx

    gross_s = pd.Series(gross, dtype=float)
    net_s = pd.Series(net, dtype=float)
    metrics = {}
    metrics.update(_return_metrics(gross_s, f"{metric_prefix}_gross"))
    metrics.update(_return_metrics(net_s, f"{metric_prefix}_net"))
    metrics[f"{metric_prefix}_turnover_long"] = float(np.mean(long_turnover)) if long_turnover else 0.0
    metrics[f"{metric_prefix}_turnover_short"] = float(np.mean(short_turnover)) if short_turnover else 0.0
    metrics[f"{metric_prefix}_cost_open"] = float(open_cost)
    metrics[f"{metric_prefix}_cost_close"] = float(close_cost)
    return metrics


def load_realized_returns(path: str | None, value_col: str = "return") -> pd.Series | None:
    if not path:
        return None
    data = pd.read_pickle(path) if str(path).endswith((".pkl", ".pickle")) else pd.read_csv(path)
    if isinstance(data, pd.Series):
        out = data
    elif isinstance(data.index, pd.MultiIndex) and value_col in data.columns:
        out = data[value_col]
    elif {"datetime", "instrument", value_col} <= set(data.columns):
        data = data.copy()
        data["datetime"] = pd.to_datetime(data["datetime"])
        out = data.set_index(["datetime", "instrument"])[value_col]
    else:
        raise ValueError(
            "Realized return file must be a Series, a MultiIndex DataFrame with "
            f"{value_col!r}, or columns datetime/instrument/{value_col}."
        )
    if isinstance(out.index, pd.MultiIndex) and "datetime" in out.index.names:
        level = out.index.names.index("datetime")
        dates = pd.to_datetime(out.index.get_level_values(level))
        arrays = [
            dates if i == level else out.index.get_level_values(i)
            for i in range(out.index.nlevels)
        ]
        out.index = pd.MultiIndex.from_arrays(arrays, names=out.index.names)
    return out.sort_index().rename("realized_return")


def attach_realized_returns(pred_label: pd.DataFrame, realized: pd.Series | None) -> pd.DataFrame:
    if realized is None or pred_label.empty:
        return pred_label
    if not isinstance(pred_label.index, pd.MultiIndex):
        return pred_label
    out = pred_label.join(realized, how="left")
    return out
