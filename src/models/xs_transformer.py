"""Cross-section transformer with BERT-style [CLS] aggregation.

For a date with N stocks, the input is `(N, d_model)`. A learnable [CLS]
token is prepended, and the resulting `(1+N, d_model)` sequence is passed
through a pre-norm self-attention stack (RMSNorm → MHA → RMSNorm → GELU FFN
with residual at both sub-layers).

The CLS slot is read out as the market-state vector m_t; the remaining N
slots are returned as per-stock representations h. There is no separate
pooling layer — pooling is `z[0]`.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class RMSNorm(nn.Module):
    def __init__(self, d_model: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d_model))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = x.pow(2).mean(dim=-1, keepdim=True).clamp(min=self.eps).sqrt()
        return (x / rms) * self.weight


class CrossSectionBlock(nn.Module):
    """One pre-norm transformer block: RMSNorm → MHA → RMSNorm → GELU FFN."""

    def __init__(
        self,
        d_model: int,
        n_heads: int = 4,
        ffn_hidden: int | None = None,
        dropout: float = 0.1,
    ):
        super().__init__()
        ffn_hidden = ffn_hidden or 4 * d_model
        self.attn_norm = RMSNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.attn_drop = nn.Dropout(dropout)

        self.ffn_norm = RMSNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, ffn_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ffn_hidden, d_model),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (L, d_model). Add a batch axis for MHA's (B, T, d) interface.
        h = self.attn_norm(x).unsqueeze(0)                                 # (1, L, d)
        a, _ = self.attn(h, h, h, need_weights=False)
        x = x + self.attn_drop(a.squeeze(0))

        h = self.ffn_norm(x)
        x = x + self.ffn(h)
        return x


class CrossSectionStack(nn.Module):
    """[CLS] + N stocks → self-attention stack → (per-stock h, market state m_t).

    The [CLS] token is a single learnable parameter prepended to the per-stock
    sequence. After `layers` blocks of self-attention + FFN with residuals,
    the [CLS] slot is returned as m_t and the remaining N slots as h.

    Forward
    -------
    x : (N, d_model)
    Returns
    -------
    h   : (N, d_model)   — per-stock representations (post final RMSNorm)
    m_t : (d_model,)     — market-state vector (CLS slot, post final RMSNorm)
    """

    def __init__(
        self,
        d_model: int,
        layers: int = 1,
        n_heads: int = 4,
        ffn_hidden: int | None = None,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.cls_token = nn.Parameter(torch.randn(1, d_model) * 0.02)
        self.blocks = nn.ModuleList([
            CrossSectionBlock(
                d_model=d_model, n_heads=n_heads,
                ffn_hidden=ffn_hidden, dropout=dropout,
            )
            for _ in range(layers)
        ])
        self.final_norm = RMSNorm(d_model)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # x: (N, d_model) → (1+N, d_model)
        z = torch.cat([self.cls_token, x], dim=0)
        for block in self.blocks:
            z = block(z)
        z = self.final_norm(z)
        m_t = z[0]                                                          # (d_model,)
        h = z[1:]                                                           # (N, d_model)
        return h, m_t
