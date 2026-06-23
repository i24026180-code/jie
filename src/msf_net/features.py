from __future__ import annotations

import numpy as np
import pandas as pd


PATH_A_COLUMNS = [
    "demand_lag_1", "demand_lag_7", "demand_lag_14", "demand_lag_21",
    "demand_roll_mean_7", "demand_roll_std_7",
    "demand_roll_mean_14", "demand_roll_std_14",
    "discount_flag", "discount_frequency_7",
    "dow_sin", "dow_cos", "month_sin",
]

PATH_B_COLUMNS = [
    "temperature_max_c", "temperature_min_c", "precipitation_mm",
    "sunshine_duration_h", "et0_mm", "frost_flag",
    "heavy_rain_flag", "heat_stress_flag",
]

PATH_C_COLUMNS = [
    "promo_intensity", "promo_intensity_lag_7",
    "iso_week_normalized", "high_demand_season",
]

SEASONAL_COLUMNS = [
    *[f"week_sin_{k}" for k in range(1, 8)],
    *[f"week_cos_{k}" for k in range(1, 8)],
    "high_demand_season", "demand_cv_7",
]

REQUIRED_RAW_COLUMNS = [
    "date", "sku_id", "demand", "retail_price", "wholesale_price",
    "discount_flag", "promo_intensity", *PATH_B_COLUMNS,
]


def validate_input_frame(frame: pd.DataFrame) -> None:
    missing = sorted(set(REQUIRED_RAW_COLUMNS) - set(frame.columns))
    if missing:
        raise ValueError(f"Missing required columns: {missing}")


def engineer_features(frame: pd.DataFrame) -> pd.DataFrame:
    validate_input_frame(frame)
    output: list[pd.DataFrame] = []
    base = frame.copy()
    base["date"] = pd.to_datetime(base["date"])
    base["sku_id"] = base["sku_id"].astype(str)
    base = base.sort_values(["sku_id", "date"])

    for _, group in base.groupby("sku_id", sort=False):
        g = group.copy().sort_values("date")
        demand = g["demand"].astype(float)
        discount = g["discount_flag"].astype(float)
        promo = g["promo_intensity"].astype(float)

        for lag in (1, 7, 14, 21):
            g[f"demand_lag_{lag}"] = demand.shift(lag)
        for window in (7, 14):
            shifted = demand.shift(1)
            g[f"demand_roll_mean_{window}"] = shifted.rolling(window).mean()
            g[f"demand_roll_std_{window}"] = shifted.rolling(window).std(ddof=0)

        g["discount_frequency_7"] = discount.shift(1).rolling(7).mean()
        g["promo_intensity_lag_7"] = promo.shift(7)
        dow = g["date"].dt.dayofweek.to_numpy()
        month = g["date"].dt.month.to_numpy()
        iso_week = g["date"].dt.isocalendar().week.astype(int).to_numpy()
        g["dow_sin"] = np.sin(2.0 * np.pi * dow / 7.0)
        g["dow_cos"] = np.cos(2.0 * np.pi * dow / 7.0)
        g["month_sin"] = np.sin(2.0 * np.pi * (month - 1) / 12.0)
        g["iso_week_normalized"] = (iso_week - 1) / 52.0
        g["high_demand_season"] = np.isin(month, [11, 12, 1, 2, 3]).astype(float)

        rolling_mean = demand.shift(1).rolling(7).mean()
        rolling_std = demand.shift(1).rolling(7).std(ddof=0)
        g["demand_cv_7"] = rolling_std / rolling_mean.abs().clip(lower=1e-6)
        for harmonic in range(1, 8):
            angle = 2.0 * np.pi * harmonic * iso_week / 52.0
            g[f"week_sin_{harmonic}"] = np.sin(angle)
            g[f"week_cos_{harmonic}"] = np.cos(angle)
        output.append(g)

    result = pd.concat(output, ignore_index=True)
    required_engineered = PATH_A_COLUMNS + PATH_B_COLUMNS + PATH_C_COLUMNS + SEASONAL_COLUMNS
    result = result.replace([np.inf, -np.inf], np.nan)
    result = result.dropna(subset=required_engineered + ["demand"])
    return result.reset_index(drop=True)
