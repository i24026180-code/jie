from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch import Tensor
from torch.utils.data import Dataset

from .features import (
    PATH_A_COLUMNS,
    PATH_B_COLUMNS,
    PATH_C_COLUMNS,
    SEASONAL_COLUMNS,
    engineer_features,
)


@dataclass
class ScalerState:
    feature_mean: dict[str, float]
    feature_std: dict[str, float]
    target_mean: float
    target_std: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "feature_mean": self.feature_mean,
            "feature_std": self.feature_std,
            "target_mean": self.target_mean,
            "target_std": self.target_std,
        }

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "ScalerState":
        return cls(
            feature_mean={k: float(v) for k, v in value["feature_mean"].items()},
            feature_std={k: float(v) for k, v in value["feature_std"].items()},
            target_mean=float(value["target_mean"]),
            target_std=float(value["target_std"]),
        )


@dataclass
class DataBundle:
    train: "WindowDataset"
    validation: "WindowDataset"
    test: "WindowDataset"
    scaler: ScalerState
    split_dates: dict[str, str]
    cost_ratio: float


class WindowDataset(Dataset):
    def __init__(
        self,
        records: list[dict[str, np.ndarray]],
    ) -> None:
        self.records = records

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> dict[str, Tensor]:
        row = self.records[index]
        return {
            key: torch.as_tensor(value, dtype=torch.float32)
            for key, value in row.items()
            if key != "sku_id"
        }


def _date_splits(
    dates: pd.Series,
    train_fraction: float,
    validation_fraction: float,
) -> dict[str, pd.Timestamp]:
    unique = pd.DatetimeIndex(sorted(pd.to_datetime(dates).unique()))
    if len(unique) < 100:
        raise ValueError("At least 100 daily dates are required.")
    train_end_index = max(0, int(len(unique) * train_fraction) - 1)
    validation_end_index = max(
        train_end_index + 1,
        int(len(unique) * (train_fraction + validation_fraction)) - 1,
    )
    validation_end_index = min(validation_end_index, len(unique) - 2)
    return {
        "train_end": unique[train_end_index],
        "validation_start": unique[train_end_index + 1],
        "validation_end": unique[validation_end_index],
        "test_start": unique[validation_end_index + 1],
        "test_end": unique[-1],
    }


def _fit_scaler(frame: pd.DataFrame, train_end: pd.Timestamp) -> ScalerState:
    columns = PATH_A_COLUMNS + PATH_B_COLUMNS + PATH_C_COLUMNS + SEASONAL_COLUMNS
    train = frame.loc[frame["date"] <= train_end]
    means = train[columns].mean()
    stds = train[columns].std(ddof=0).replace(0.0, 1.0).fillna(1.0)
    target_mean = float(train["demand"].mean())
    target_std = float(train["demand"].std(ddof=0))
    if not np.isfinite(target_std) or target_std <= 0:
        target_std = 1.0
    return ScalerState(
        feature_mean={k: float(v) for k, v in means.items()},
        feature_std={k: float(v) for k, v in stds.items()},
        target_mean=target_mean,
        target_std=target_std,
    )


def _apply_scaler(frame: pd.DataFrame, scaler: ScalerState) -> pd.DataFrame:
    output = frame.copy()
    for column, mean in scaler.feature_mean.items():
        output[column] = (output[column].astype(float) - mean) / scaler.feature_std[column]
    output["target_scaled"] = (
        output["demand"].astype(float) - scaler.target_mean
    ) / scaler.target_std
    return output


def estimate_cost_ratio(frame: pd.DataFrame, train_end: pd.Timestamp) -> float:
    train = frame.loc[frame["date"] <= train_end].copy()
    margin = train["retail_price"].astype(float) - train["wholesale_price"].astype(float)
    valid = (train["wholesale_price"] > 0) & (margin > 1e-6)
    if not valid.any():
        return 1.0
    ratios = train.loc[valid, "wholesale_price"].astype(float) / margin.loc[valid]
    ratios = ratios.replace([np.inf, -np.inf], np.nan).dropna()
    if ratios.empty:
        return 1.0
    return float(ratios.clip(0.1, 10.0).median())


def _make_records(
    frame: pd.DataFrame,
    window: int,
    horizon: int,
    split_dates: dict[str, pd.Timestamp],
) -> dict[str, list[dict[str, np.ndarray]]]:
    records: dict[str, list[dict[str, np.ndarray]]] = {
        "train": [], "validation": [], "test": []
    }
    for sku_id, group in frame.groupby("sku_id", sort=False):
        g = group.sort_values("date").reset_index(drop=True)
        dates = pd.to_datetime(g["date"]).to_numpy()
        a = g[PATH_A_COLUMNS].to_numpy(dtype=np.float32)
        b = g[PATH_B_COLUMNS].to_numpy(dtype=np.float32)
        c = g[PATH_C_COLUMNS].to_numpy(dtype=np.float32)
        seasonal = g[SEASONAL_COLUMNS].to_numpy(dtype=np.float32)
        target = g["target_scaled"].to_numpy(dtype=np.float32)

        for end in range(window - 1, len(g) - horizon):
            target_start = pd.Timestamp(dates[end + 1])
            target_end = pd.Timestamp(dates[end + horizon])
            split: str | None = None
            if target_end <= split_dates["train_end"]:
                split = "train"
            elif (
                target_start >= split_dates["validation_start"]
                and target_end <= split_dates["validation_end"]
            ):
                split = "validation"
            elif (
                target_start >= split_dates["test_start"]
                and target_end <= split_dates["test_end"]
            ):
                split = "test"
            if split is None:
                continue
            start = end - window + 1
            records[split].append(
                {
                    "demand_path": a[start : end + 1],
                    "weather_path": b[start : end + 1],
                    "promotion_path": c[start : end + 1],
                    "seasonal_context": seasonal[end],
                    "target": target[end + 1 : end + 1 + horizon],
                    "sku_id": np.asarray(str(sku_id)),
                }
            )
    return records


def load_data_bundle(
    path: str | Path,
    window: int,
    horizon: int,
    train_fraction: float,
    validation_fraction: float,
    scaler_state: dict[str, Any] | None = None,
    split_date_state: dict[str, str] | None = None,
    max_windows_per_split: int | None = None,
) -> DataBundle:
    frame = pd.read_csv(path)
    engineered = engineer_features(frame)
    engineered["date"] = pd.to_datetime(engineered["date"])
    if split_date_state is None:
        split_dates = _date_splits(
            engineered["date"], train_fraction, validation_fraction
        )
    else:
        split_dates = {k: pd.Timestamp(v) for k, v in split_date_state.items()}
    scaler = (
        _fit_scaler(engineered, split_dates["train_end"])
        if scaler_state is None
        else ScalerState.from_dict(scaler_state)
    )
    scaled = _apply_scaler(engineered, scaler)
    cost_ratio = estimate_cost_ratio(engineered, split_dates["train_end"])
    records = _make_records(scaled, window, horizon, split_dates)
    if max_windows_per_split is not None:
        limit = int(max_windows_per_split)
        if limit <= 0:
            raise ValueError("max_windows_per_split must be positive.")
        records = {key: values[:limit] for key, values in records.items()}
    for split, values in records.items():
        if not values:
            raise ValueError(f"No windows were generated for split: {split}")
    return DataBundle(
        train=WindowDataset(records["train"]),
        validation=WindowDataset(records["validation"]),
        test=WindowDataset(records["test"]),
        scaler=scaler,
        split_dates={k: str(v.date()) for k, v in split_dates.items()},
        cost_ratio=cost_ratio,
    )
