from __future__ import annotations

from collections.abc import Mapping, Sequence

import torch
from torch import Tensor, nn


def pinball_loss(prediction: Tensor, target: Tensor, quantile: float) -> Tensor:
    if not 0.0 < quantile < 1.0:
        raise ValueError("quantile must lie in (0, 1).")
    error = target - prediction
    return torch.maximum(quantile * error, (quantile - 1.0) * error)


def newsvendor_critical_fractile(overage_cost: float, underage_cost: float) -> float:
    if overage_cost <= 0.0 or underage_cost <= 0.0:
        raise ValueError("Costs must be positive.")
    return underage_cost / (overage_cost + underage_cost)


class JointForecastDecisionLoss(nn.Module):
    """Keep quantile calibration separate from the cost-optimal decision output."""

    def __init__(
        self,
        quantiles: Sequence[float],
        overage_cost: float,
        underage_cost: float,
        probabilistic_weight: float = 1.0,
        decision_weight: float = 1.0,
    ) -> None:
        super().__init__()
        self.quantiles = tuple(float(q) for q in quantiles)
        self.decision_quantile = newsvendor_critical_fractile(
            overage_cost, underage_cost
        )
        self.probabilistic_weight = float(probabilistic_weight)
        self.decision_weight = float(decision_weight)

    @staticmethod
    def key(q: float) -> str:
        return f"q_{int(round(q * 100)):02d}"

    def forward(self, outputs: Mapping[str, Tensor], target: Tensor) -> dict[str, Tensor]:
        quantile_terms = [
            pinball_loss(outputs[self.key(q)], target, q).mean()
            for q in self.quantiles
        ]
        probabilistic = torch.stack(quantile_terms).mean()
        decision = pinball_loss(
            outputs["decision"], target, self.decision_quantile
        ).mean()
        total = (
            self.probabilistic_weight * probabilistic
            + self.decision_weight * decision
        )
        return {
            "total": total,
            "probabilistic": probabilistic,
            "decision": decision,
        }
