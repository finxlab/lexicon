"""Faithfulness metrics for named factor signals."""
from __future__ import annotations

import numpy as np
import pandas as pd


def load_proxy_returns(path: str | None) -> pd.DataFrame | None:
    if not path:
        return None
    p = pd.read_pickle(path) if str(path).endswith((".pkl", ".pickle")) else pd.read_csv(path, index_col=0)
    if not isinstance(p.index, pd.DatetimeIndex):
        p.index = pd.to_datetime(p.index)
    return p.sort_index()


def name_proxy_consistency(
    factor_signals: pd.DataFrame,
    factor_proxy_keys: dict[str, str | None],
    proxy_returns: pd.DataFrame | None,
    proxy_lag: int = -1,
    factor_polarities: dict[str, int] | None = None,
) -> dict[str, float]:
    """Correlate each named factor signal at t with its proxy return at t+1.

    `proxy_lag=-1` means proxy returns are shifted backward so the row at date t
    contains the next available proxy return.

    `factor_polarities` maps factor column -> {-1, +1}, the sign linking the
    factor's top concept to its proxy quantity. A factor named after the LOW
    side of a proxy (e.g. momentum_lagger vs the UMD return) is faithful when
    its signal correlates NEGATIVELY with the proxy, so the raw correlation is
    multiplied by the polarity before aggregation.
    """
    if proxy_returns is None or factor_signals.empty:
        return {}
    proxy = proxy_returns.copy()
    if proxy_lag:
        proxy = proxy.shift(proxy_lag)
    aligned = factor_signals.join(proxy, how="inner")
    if aligned.empty:
        return {
            "proxy_supported_factors": 0.0,
            "proxy_coverage_rate": 0.0,
            "name_proxy_corr_mean": 0.0,
            "name_proxy_corr_median": 0.0,
            "name_proxy_corr_frac_positive": 0.0,
        }

    corrs = []
    supported = 0
    for factor_col, proxy_key in factor_proxy_keys.items():
        if not proxy_key or proxy_key not in aligned.columns or factor_col not in aligned.columns:
            continue
        pair = aligned[[factor_col, proxy_key]].dropna()
        if len(pair) < 3:
            continue
        corr = pair[factor_col].corr(pair[proxy_key], method="spearman")
        if pd.notna(corr):
            sign = int((factor_polarities or {}).get(factor_col, 1) or 1)
            corrs.append(float(corr) * sign)
            supported += 1

    n_factors = max(len(factor_proxy_keys), 1)
    if not corrs:
        return {
            "proxy_supported_factors": float(supported),
            "proxy_coverage_rate": float(supported / n_factors),
            "name_proxy_corr_mean": 0.0,
            "name_proxy_corr_median": 0.0,
            "name_proxy_corr_frac_positive": 0.0,
        }
    arr = np.asarray(corrs, dtype=float)
    return {
        "proxy_supported_factors": float(supported),
        "proxy_coverage_rate": float(supported / n_factors),
        "name_proxy_corr_mean": float(np.nanmean(arr)),
        "name_proxy_corr_median": float(np.nanmedian(arr)),
        "name_proxy_corr_frac_positive": float(np.mean(arr > 0)),
    }
