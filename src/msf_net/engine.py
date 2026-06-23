from __future__ import annotations

from collections import defaultdict

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from .losses import JointForecastDecisionLoss
from .metrics import (
    crossing_rate,
    mae,
    mean_interval_width,
    pcm,
    picp,
    rmse,
    smape,
    winkler_score,
)


def move_batch(batch: dict[str, torch.Tensor], device: torch.device) -> dict[str, torch.Tensor]:
    return {key: value.to(device) for key, value in batch.items()}


def train_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: JointForecastDecisionLoss,
    device: torch.device,
    gradient_clip: float,
) -> dict[str, float]:
    model.train()
    totals: defaultdict[str, float] = defaultdict(float)
    samples = 0
    for batch in loader:
        batch = move_batch(batch, device)
        optimizer.zero_grad(set_to_none=True)
        outputs = model(
            batch["demand_path"],
            batch["weather_path"],
            batch["promotion_path"],
            batch["seasonal_context"],
        )
        losses = criterion(outputs, batch["target"])
        losses["total"].backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), gradient_clip)
        optimizer.step()
        size = batch["target"].size(0)
        samples += size
        for key, value in losses.items():
            totals[key] += float(value.detach().cpu()) * size
    return {key: value / max(samples, 1) for key, value in totals.items()}


@torch.no_grad()
def evaluate_loader(
    model: nn.Module,
    loader: DataLoader,
    criterion: JointForecastDecisionLoss,
    device: torch.device,
    target_mean: float,
    target_std: float,
    overage_cost: float,
    underage_cost: float,
) -> dict[str, float]:
    model.eval()
    outputs_all: defaultdict[str, list[np.ndarray]] = defaultdict(list)
    targets: list[np.ndarray] = []
    loss_totals: defaultdict[str, float] = defaultdict(float)
    samples = 0
    for batch in loader:
        batch = move_batch(batch, device)
        outputs = model(
            batch["demand_path"],
            batch["weather_path"],
            batch["promotion_path"],
            batch["seasonal_context"],
            enforce_monotonic=False,
        )
        losses = criterion(outputs, batch["target"])
        size = batch["target"].size(0)
        samples += size
        for key, value in losses.items():
            loss_totals[key] += float(value.cpu()) * size
        targets.append(batch["target"].cpu().numpy())
        for key, value in outputs.items():
            if key != "gate_weights":
                outputs_all[key].append(value.cpu().numpy())

    y = np.concatenate(targets, axis=0) * target_std + target_mean
    preds = {
        key: np.concatenate(values, axis=0) * target_std + target_mean
        for key, values in outputs_all.items()
    }
    q10 = preds["q_10"]
    q50 = preds["q_50"]
    q90 = preds["q_90"]
    decision = preds["decision"]
    lower = np.minimum(q10, q90)
    upper = np.maximum(q10, q90)

    metrics = {
        **{f"loss_{k}": v / max(samples, 1) for k, v in loss_totals.items()},
        "mae_q50": mae(y, q50),
        "rmse_q50": rmse(y, q50),
        "smape_q50": smape(y, q50),
        "pcm_decision": pcm(y, decision, overage_cost, underage_cost),
        "picp_80": picp(y, lower, upper),
        "mean_interval_width_80": mean_interval_width(lower, upper),
        "winkler_80": winkler_score(y, lower, upper, alpha=0.20),
        "crossing_rate_raw": crossing_rate(q10, q90),
        "n_forecasts": float(y.size),
    }
    return metrics
