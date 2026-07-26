"""Mechanism + semantic validation suites (LEXICON_design.md §9, §10)."""
from .faithfulness import load_proxy_returns, name_proxy_consistency
from .inference import run_inference_with_outputs
from .portfolio import attach_realized_returns, load_realized_returns, long_short_metrics
from .rnr_diagnostics import rnr_diagnostics

__all__ = [
    "run_inference_with_outputs",
    "load_proxy_returns",
    "load_realized_returns",
    "long_short_metrics",
    "attach_realized_returns",
    "name_proxy_consistency",
    "rnr_diagnostics",
]
