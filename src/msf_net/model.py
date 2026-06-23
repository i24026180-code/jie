from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import Tensor, nn
import torch.nn.functional as F


class CausalConv1d(nn.Conv1d):
    """One-dimensional convolution with left-only causal padding."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.left_padding = self.dilation[0] * (self.kernel_size[0] - 1)

    def forward(self, x: Tensor) -> Tensor:
        return super().forward(F.pad(x, (self.left_padding, 0)))


class TemporalBlock(nn.Module):
    def __init__(self, channels: int, kernel_size: int, dilation: int, dropout: float) -> None:
        super().__init__()
        self.net = nn.Sequential(
            CausalConv1d(channels, channels, kernel_size, dilation=dilation),
            nn.GELU(),
            nn.Dropout(dropout),
            CausalConv1d(channels, channels, kernel_size, dilation=dilation),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.norm = nn.LayerNorm(channels)

    def forward(self, x: Tensor) -> Tensor:
        residual = x
        y = self.net(x)
        y = y + residual
        return self.norm(y.transpose(1, 2)).transpose(1, 2)


class SparseTemporalAttention(nn.Module):
    def __init__(self, d_model: int, keep_fraction: float = 0.25) -> None:
        super().__init__()
        if not 0.0 < keep_fraction <= 1.0:
            raise ValueError("keep_fraction must be in (0, 1].")
        self.keep_fraction = keep_fraction
        self.query = nn.Linear(d_model, d_model)
        self.key = nn.Linear(d_model, d_model)
        self.value = nn.Linear(d_model, d_model)
        self.scale = d_model ** -0.5

    def forward(self, x: Tensor) -> Tensor:
        # Query only the final time step; keys/values use the full history.
        q = self.query(x[:, -1:, :])
        k = self.key(x)
        v = self.value(x)
        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        keep = max(1, int(round(x.size(1) * self.keep_fraction)))
        top_values, top_indices = torch.topk(scores, k=keep, dim=-1)
        sparse_scores = torch.full_like(scores, float("-inf"))
        sparse_scores.scatter_(-1, top_indices, top_values)
        weights = torch.softmax(sparse_scores, dim=-1)
        return torch.matmul(weights, v).squeeze(1)


class DemandEncoder(nn.Module):
    def __init__(
        self,
        input_dim: int,
        d_model: int,
        dilations: Sequence[int],
        kernel_size: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.input_projection = nn.Linear(input_dim, d_model)
        self.blocks = nn.ModuleList(
            TemporalBlock(d_model, kernel_size, dilation, dropout)
            for dilation in dilations
        )
        self.attention = SparseTemporalAttention(d_model)

    def forward(self, x: Tensor) -> Tensor:
        x = self.input_projection(x).transpose(1, 2)
        for block in self.blocks:
            x = block(x)
        return self.attention(x.transpose(1, 2))


class WeatherEncoder(nn.Module):
    def __init__(
        self,
        input_dim: int,
        d_model: int,
        layers: int,
        heads: int,
        dropout: float,
        max_length: int = 512,
    ) -> None:
        super().__init__()
        self.input_projection = nn.Linear(input_dim, d_model)
        self.position = nn.Parameter(torch.zeros(1, max_length, d_model))
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=heads,
            dim_feedforward=4 * d_model,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=layers)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x: Tensor) -> Tensor:
        if x.size(1) > self.position.size(1):
            raise ValueError("Input window exceeds positional-embedding capacity.")
        x = self.input_projection(x) + self.position[:, : x.size(1)]
        return self.norm(self.encoder(x).mean(dim=1))


class PromotionEncoder(nn.Module):
    def __init__(self, input_dim: int, hidden: int, d_model: int, dropout: float) -> None:
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden,
            num_layers=2,
            dropout=dropout,
            batch_first=True,
        )
        self.projection = nn.Linear(hidden, d_model)

    def forward(self, x: Tensor) -> Tensor:
        _, (hidden, _) = self.lstm(x)
        return self.projection(hidden[-1])


class AdaptiveSeasonalGate(nn.Module):
    def __init__(self, seasonal_dim: int, d_model: int) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(seasonal_dim, d_model),
            nn.GELU(),
            nn.Linear(d_model, 3),
        )

    def forward(self, seasonal_context: Tensor) -> Tensor:
        return torch.softmax(self.network(seasonal_context), dim=-1)


class CrossPathFusion(nn.Module):
    def __init__(self, d_model: int, heads: int, dropout: float) -> None:
        super().__init__()
        self.attention = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=heads,
            dropout=dropout,
            batch_first=True,
        )
        self.norm1 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, 4 * d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(4 * d_model, d_model),
        )
        self.norm2 = nn.LayerNorm(d_model)

    def forward(self, tokens: Tensor) -> Tensor:
        attended, _ = self.attention(tokens, tokens, tokens, need_weights=False)
        tokens = self.norm1(tokens + attended)
        tokens = self.norm2(tokens + self.ffn(tokens))
        return tokens.mean(dim=1)


class MSFNet(nn.Module):
    """Multi-source fusion network with calibrated quantiles and a decision head."""

    def __init__(
        self,
        demand_dim: int,
        weather_dim: int,
        promo_dim: int,
        seasonal_dim: int,
        horizon: int,
        quantiles: Sequence[float],
        d_model: int = 128,
        tcn_dilations: Sequence[int] = (1, 2, 4, 8, 16, 32),
        tcn_kernel_size: int = 3,
        weather_layers: int = 2,
        attention_heads: int = 4,
        promo_hidden: int = 64,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if d_model % attention_heads != 0:
            raise ValueError("d_model must be divisible by attention_heads.")
        self.quantiles = tuple(float(q) for q in quantiles)
        self.horizon = int(horizon)
        self.demand_encoder = DemandEncoder(
            demand_dim, d_model, tcn_dilations, tcn_kernel_size, dropout
        )
        self.weather_encoder = WeatherEncoder(
            weather_dim, d_model, weather_layers, attention_heads, dropout
        )
        self.promotion_encoder = PromotionEncoder(
            promo_dim, promo_hidden, d_model, dropout
        )
        self.gate = AdaptiveSeasonalGate(seasonal_dim, d_model)
        self.fusion = CrossPathFusion(d_model, attention_heads, dropout)
        self.quantile_heads = nn.ModuleDict(
            {
                self.quantile_key(q): nn.Linear(d_model, self.horizon)
                for q in self.quantiles
            }
        )
        self.decision_head = nn.Linear(d_model, self.horizon)

    @staticmethod
    def quantile_key(q: float) -> str:
        return f"q_{int(round(q * 100)):02d}"

    def forward(
        self,
        demand_path: Tensor,
        weather_path: Tensor,
        promotion_path: Tensor,
        seasonal_context: Tensor,
        enforce_monotonic: bool = False,
    ) -> dict[str, Tensor]:
        a = self.demand_encoder(demand_path)
        b = self.weather_encoder(weather_path)
        c = self.promotion_encoder(promotion_path)
        gate_weights = self.gate(seasonal_context)
        tokens = torch.stack([a, b, c], dim=1) * gate_weights.unsqueeze(-1)
        fused = self.fusion(tokens)
        outputs = {key: head(fused) for key, head in self.quantile_heads.items()}
        if enforce_monotonic:
            ordered_keys = [self.quantile_key(q) for q in sorted(self.quantiles)]
            stacked = torch.stack([outputs[key] for key in ordered_keys], dim=-1)
            stacked, _ = torch.sort(stacked, dim=-1)
            for index, key in enumerate(ordered_keys):
                outputs[key] = stacked[..., index]
        outputs["decision"] = self.decision_head(fused)
        outputs["gate_weights"] = gate_weights
        return outputs
