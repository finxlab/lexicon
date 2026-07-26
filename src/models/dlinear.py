"""PRISM-VQ-aligned DLinear temporal encoder.

PRISM-VQ applies DLinear on each input feature's time axis before mixing
features. LEXICON keeps that ordering and only adds a final projection to the
fixed-dimensional per-stock latent required by the cross-sectional encoder.

Pipeline:
    x: (N, T, C)                                            raw Alpha158
      → RevIN (optional; disabled by default)
      → SeriesDecomp on the original C channels             trend + seasonal
      → two channel-wise Linears: T → pred_len
      → sum                                                 (N, pred_len, C)
      → Linear(C → d_model) + GELU                          feature mixing
      → Linear(pred_len·d_model → d_code)                   stock latent

The temporal linears use DLinear's mean-forecast initialization. This makes
the initial block an explicit temporal average rather than a random flattening
of time and feature dimensions.

Input:  (N_stocks, seq_len, input_dim)
Output: (N_stocks, d_code)
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .revin import RevIN


class SeriesDecomp(nn.Module):
    """Symmetric moving-average decomposition: x = trend + seasonal."""

    def __init__(self, kernel_size: int):
        super().__init__()
        if kernel_size < 1:
            raise ValueError(f"kernel_size must be >= 1, got {kernel_size}")
        self.kernel_size = kernel_size
        self.avg_pool = nn.AvgPool1d(kernel_size=kernel_size, stride=1, padding=0)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # x: (B, L, D)
        x_t = x.transpose(-1, -2)                                      # (B, D, L)
        pad_left = (self.kernel_size - 1) // 2
        pad_right = self.kernel_size - 1 - pad_left
        x_padded = F.pad(x_t, (pad_left, pad_right), mode="replicate")
        trend = self.avg_pool(x_padded).transpose(-1, -2)              # (B, L, D)
        seasonal = x - trend
        return trend, seasonal


class DLinearTemporalEncoder(nn.Module):
    def __init__(
        self,
        input_dim: int,
        seq_len: int,
        d_code: int,
        kernel_size: int = 5,
        use_revin: bool = False,
        d_model: int | None = None,
        pred_len: int | None = None,
        individual: bool = False,
    ):
        super().__init__()
        self.input_dim = input_dim
        self.seq_len = seq_len
        self.d_code = d_code
        self.d_model = d_model or d_code
        self.pred_len = seq_len if pred_len is None else int(pred_len)
        self.individual = bool(individual)
        if self.pred_len < 1:
            raise ValueError(f"pred_len must be >= 1, got {self.pred_len}")

        self.input_norm = RevIN(num_features=input_dim) if use_revin else nn.Identity()
        self.decomp = SeriesDecomp(kernel_size=kernel_size)

        if self.individual:
            self.linear_seasonal = nn.ModuleList(
                nn.Linear(seq_len, self.pred_len) for _ in range(input_dim)
            )
            self.linear_trend = nn.ModuleList(
                nn.Linear(seq_len, self.pred_len) for _ in range(input_dim)
            )
        else:
            self.linear_seasonal = nn.Linear(seq_len, self.pred_len)
            self.linear_trend = nn.Linear(seq_len, self.pred_len)
        self._init_temporal_linears()

        self.input_proj = nn.Linear(input_dim, self.d_model)
        self.input_activation = nn.GELU()
        self.latent_proj = nn.Linear(self.pred_len * self.d_model, d_code)

    def _init_temporal_linears(self) -> None:
        seasonal = (
            self.linear_seasonal
            if isinstance(self.linear_seasonal, nn.ModuleList)
            else (self.linear_seasonal,)
        )
        trend = (
            self.linear_trend
            if isinstance(self.linear_trend, nn.ModuleList)
            else (self.linear_trend,)
        )
        for layer in (*seasonal, *trend):
            nn.init.constant_(layer.weight, 1.0 / self.seq_len)
            nn.init.zeros_(layer.bias)

    def _project_time(
        self,
        x: torch.Tensor,
        layers: nn.Linear | nn.ModuleList,
    ) -> torch.Tensor:
        # x: (N, C, T) -> (N, C, pred_len)
        if isinstance(layers, nn.ModuleList):
            return torch.stack(
                [layer(x[:, index, :]) for index, layer in enumerate(layers)],
                dim=1,
            )
        return layers(x)

    def _dlinear_sequence(self, x: torch.Tensor) -> torch.Tensor:
        # Decompose before feature projection, as in PRISM-VQ / DLinear.
        trend, seasonal = self.decomp(x)
        seasonal = self._project_time(seasonal.transpose(1, 2), self.linear_seasonal)
        trend = self._project_time(trend.transpose(1, 2), self.linear_trend)
        return (seasonal + trend).transpose(1, 2)  # (N, pred_len, C)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (N, seq_len, input_dim)
        if x.ndim != 3 or x.shape[1:] != (self.seq_len, self.input_dim):
            raise ValueError(
                "Expected input shape (N, seq_len, input_dim) with "
                f"(seq_len, input_dim)=({self.seq_len}, {self.input_dim}), "
                f"got {tuple(x.shape)}"
            )
        if isinstance(self.input_norm, RevIN):
            x = self.input_norm(x, mode="norm")
        x = self._dlinear_sequence(x)                                  # (N, P, C)
        x = self.input_activation(self.input_proj(x))                   # (N, P, d_model)
        return self.latent_proj(x.flatten(start_dim=-2))                # (N, d_code)
