from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def generate(output: Path, seed: int = 20260623) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2020-07-01", "2023-06-30", freq="D")
    day = np.arange(len(dates))
    annual = np.sin(2.0 * np.pi * day / 365.25)
    weekly = np.sin(2.0 * np.pi * day / 7.0)
    common_noise = rng.normal(0.0, 1.0, len(dates))

    temperature_max = 25.0 + 10.0 * annual + rng.normal(0, 2.0, len(dates))
    temperature_min = 15.0 + 9.0 * annual + rng.normal(0, 1.8, len(dates))
    precipitation = np.maximum(0.0, rng.gamma(1.2, 4.0, len(dates)) - 2.0)
    sunshine = np.clip(7.0 + 2.5 * annual - 0.12 * precipitation + rng.normal(0, 1.0, len(dates)), 0, 13)
    et0 = np.clip(3.0 + 1.5 * annual + 0.05 * temperature_max + rng.normal(0, 0.3, len(dates)), 0, None)
    frost = (temperature_min < 0.0).astype(int)
    heavy_rain = (precipitation > 20.0).astype(int)
    heat = (temperature_max > 35.0).astype(int)

    frames = []
    for sku_index in range(12):
        sku_id = f"DEMO_{sku_index + 1:02d}"
        base = 55.0 + 8.0 * sku_index
        phase = sku_index * 0.37
        seasonal = 14.0 * np.sin(2.0 * np.pi * day / 365.25 + phase)
        weekly_effect = (3.0 + 0.2 * sku_index) * weekly
        promo_flag = rng.random(len(dates)) < (0.07 + 0.005 * sku_index)
        promo_intensity = promo_flag * rng.uniform(0.15, 0.65, len(dates))
        supply_effect = -7.0 * frost - 5.0 * heavy_rain - 4.0 * heat
        demand = (
            base + seasonal + weekly_effect + 28.0 * promo_intensity
            + supply_effect + 2.0 * common_noise + rng.normal(0, 7.0, len(dates))
        )
        zero_probability = 0.04 + 0.01 * (sku_index % 4)
        demand[rng.random(len(dates)) < zero_probability] *= rng.uniform(0.0, 0.08)
        demand = np.maximum(0.0, demand)
        wholesale = np.maximum(0.8, 2.2 + 0.13 * sku_index + 0.04 * temperature_max + rng.normal(0, 0.15, len(dates)))
        margin = np.maximum(0.7, 1.8 + 0.08 * sku_index + rng.normal(0, 0.10, len(dates)))
        retail = wholesale + margin
        discount_flag = promo_flag.astype(int)
        retail = retail * (1.0 - 0.12 * promo_intensity)

        frames.append(pd.DataFrame({
            "date": dates.strftime("%Y-%m-%d"),
            "sku_id": sku_id,
            "demand": np.round(demand, 4),
            "retail_price": np.round(retail, 4),
            "wholesale_price": np.round(wholesale, 4),
            "discount_flag": discount_flag,
            "promo_intensity": np.round(promo_intensity, 4),
            "temperature_max_c": np.round(temperature_max, 4),
            "temperature_min_c": np.round(temperature_min, 4),
            "precipitation_mm": np.round(precipitation, 4),
            "sunshine_duration_h": np.round(sunshine, 4),
            "et0_mm": np.round(et0, 4),
            "frost_flag": frost,
            "heavy_rain_flag": heavy_rain,
            "heat_stress_flag": heat,
        }))
    result = pd.concat(frames, ignore_index=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output, index=False)
    return result


if __name__ == "__main__":
    destination = Path("data/demo/demo_multisource_daily.csv")
    frame = generate(destination)
    print(f"wrote {len(frame):,} rows to {destination}")
