from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


ALIASES = {
    "date": ["销售日期", "日期", "date", "Date"],
    "sku_id": ["单品编码", "商品编码", "sku_id", "item_code"],
    "sku_name": ["单品名称", "商品名称", "sku_name", "item_name"],
    "category": ["分类名称", "品类名称", "category"],
    "quantity": ["销量(千克)", "销售数量", "quantity", "sales_quantity"],
    "retail_price": ["销售单价(元/千克)", "销售单价", "retail_price"],
    "wholesale_price": ["批发价格(元/千克)", "批发价格", "wholesale_price"],
    "discount": ["是否打折销售", "是否促销", "discount_flag", "discount"],
    "sale_type": ["销售类型", "sale_type"],
}


def read_csv_flexible(path: Path) -> pd.DataFrame:
    errors = []
    for encoding in ("utf-8-sig", "utf-8", "gb18030"):
        try:
            return pd.read_csv(path, encoding=encoding)
        except UnicodeDecodeError as exc:
            errors.append(str(exc))
    raise RuntimeError(f"Could not decode {path}: {errors[-1]}")


def find_column(frame: pd.DataFrame, semantic: str, required: bool = True) -> str | None:
    for candidate in ALIASES[semantic]:
        if candidate in frame.columns:
            return candidate
    if required:
        raise ValueError(
            f"Cannot identify '{semantic}'. Available columns: {list(frame.columns)}"
        )
    return None


def find_annex_files(directory: Path) -> tuple[Path, Path, Path, Path | None]:
    files = list(directory.rglob("*.csv"))
    by_name = {p.name.lower(): p for p in files}
    required = []
    for name in ("annex1.csv", "annex2.csv", "annex3.csv"):
        if name not in by_name:
            raise FileNotFoundError(f"Missing {name} under {directory}")
        required.append(by_name[name])
    return required[0], required[1], required[2], by_name.get("annex4.csv")


def parse_discount(series: pd.Series) -> pd.Series:
    positive = {"1", "yes", "true", "是", "打折销售", "促销"}
    return series.astype(str).str.strip().str.lower().isin(positive).astype(int)


def aggregate_weather(weather_file: Path, weights_file: Path) -> pd.DataFrame:
    weather = pd.read_csv(weather_file)
    weights = pd.read_csv(weights_file)
    weather = weather.merge(weights[["region", "weight"]], on="region", how="left")
    if weather["weight"].isna().any():
        missing = sorted(weather.loc[weather["weight"].isna(), "region"].unique())
        raise ValueError(f"No aggregation weight for regions: {missing}")
    weather["date"] = pd.to_datetime(weather["date"])
    continuous = [
        "temperature_max_c", "temperature_min_c", "precipitation_mm",
        "sunshine_duration_h", "et0_mm",
    ]
    for column in continuous:
        weather[column] = weather[column].astype(float) * weather["weight"]
    daily = weather.groupby("date", as_index=False)[continuous].sum()
    daily["frost_flag"] = (daily["temperature_min_c"] < 0.0).astype(int)
    daily["heavy_rain_flag"] = (daily["precipitation_mm"] > 20.0).astype(int)
    daily["heat_stress_flag"] = (daily["temperature_max_c"] > 35.0).astype(int)
    return daily


def preprocess(
    sales_dir: Path,
    weather_file: Path,
    weights_file: Path,
    output: Path,
    selected_skus_output: Path,
) -> pd.DataFrame:
    _annex1_path, annex2_path, annex3_path, _ = find_annex_files(sales_dir)
    transactions = read_csv_flexible(annex2_path)
    wholesale = read_csv_flexible(annex3_path)

    tx_date = find_column(transactions, "date")
    tx_sku = find_column(transactions, "sku_id")
    tx_quantity = find_column(transactions, "quantity")
    tx_retail = find_column(transactions, "retail_price")
    tx_discount = find_column(transactions, "discount")
    tx_type = find_column(transactions, "sale_type", required=False)

    tx = pd.DataFrame({
        "date": pd.to_datetime(transactions[tx_date]),
        "sku_id": transactions[tx_sku].astype(str),
        "quantity": pd.to_numeric(transactions[tx_quantity], errors="coerce"),
        "retail_price": pd.to_numeric(transactions[tx_retail], errors="coerce"),
        "discount_flag": parse_discount(transactions[tx_discount]),
    }).dropna(subset=["date", "sku_id", "quantity", "retail_price"])
    if tx_type is not None:
        sale_type = transactions.loc[tx.index, tx_type].astype(str)
        tx = tx.loc[~sale_type.str.contains("退货|return", case=False, regex=True)]
    tx = tx.loc[tx["quantity"] >= 0.0]
    tx["discounted_quantity"] = tx["quantity"] * tx["discount_flag"]
    tx["retail_value"] = tx["quantity"] * tx["retail_price"]

    daily = tx.groupby(["date", "sku_id"], as_index=False).agg(
        demand=("quantity", "sum"),
        discounted_quantity=("discounted_quantity", "sum"),
        retail_value=("retail_value", "sum"),
        discount_flag=("discount_flag", "max"),
    )
    daily["retail_price"] = daily["retail_value"] / daily["demand"].replace(0, np.nan)
    daily["promo_intensity"] = (
        daily["discounted_quantity"] / daily["demand"].replace(0, np.nan)
    ).fillna(0.0).clip(0.0, 1.0)
    daily = daily.drop(columns=["discounted_quantity", "retail_value"])

    ws_date = find_column(wholesale, "date")
    ws_sku = find_column(wholesale, "sku_id")
    ws_price = find_column(wholesale, "wholesale_price")
    ws = pd.DataFrame({
        "date": pd.to_datetime(wholesale[ws_date]),
        "sku_id": wholesale[ws_sku].astype(str),
        "wholesale_price": pd.to_numeric(wholesale[ws_price], errors="coerce"),
    }).dropna()
    ws = ws.groupby(["date", "sku_id"], as_index=False)["wholesale_price"].mean()
    daily = daily.merge(ws, on=["date", "sku_id"], how="left")

    # Build a complete daily calendar for every SKU.
    complete = []
    for sku_id, group in daily.groupby("sku_id"):
        dates = pd.date_range(group["date"].min(), group["date"].max(), freq="D")
        g = group.set_index("date").reindex(dates)
        g.index.name = "date"
        g["sku_id"] = str(sku_id)
        g["demand"] = g["demand"].fillna(0.0)
        g["discount_flag"] = g["discount_flag"].fillna(0).astype(int)
        g["promo_intensity"] = g["promo_intensity"].fillna(0.0)
        g["retail_price"] = g["retail_price"].ffill().bfill()
        g["wholesale_price"] = g["wholesale_price"].ffill().bfill()
        complete.append(g.reset_index())
    daily = pd.concat(complete, ignore_index=True)

    # Select SKUs using training-period statistics only.
    all_dates = pd.DatetimeIndex(sorted(daily["date"].unique()))
    train_end = all_dates[int(len(all_dates) * 0.70) - 1]
    train = daily.loc[daily["date"] <= train_end]
    stats = train.groupby("sku_id").agg(
        mean_demand=("demand", "mean"),
        std_demand=("demand", "std"),
        active_days=("demand", lambda x: int((x > 0).sum())),
        total_days=("demand", "size"),
    )
    stats["cv"] = stats["std_demand"] / stats["mean_demand"].abs().clip(lower=1e-6)
    stats["near_zero_ratio"] = train.groupby("sku_id")["demand"].apply(
        lambda x: float((x <= 0.05 * max(float(x.mean()), 1e-6)).mean())
    )
    stats["selected"] = (
        (stats["cv"] > 0.6)
        & (stats["near_zero_ratio"] > 0.15)
        & (stats["active_days"] >= 500)
    )
    selected = stats.loc[stats["selected"]].sort_values("cv", ascending=False).head(12)
    if selected.empty:
        selected = stats.sort_values(["cv", "active_days"], ascending=False).head(12)
        selected["selected"] = True
    selected_skus_output.parent.mkdir(parents=True, exist_ok=True)
    selected.reset_index().to_csv(selected_skus_output, index=False)
    daily = daily.loc[daily["sku_id"].isin(selected.index.astype(str))]

    weather = aggregate_weather(weather_file, weights_file)
    result = daily.merge(weather, on="date", how="inner")
    result = result.sort_values(["sku_id", "date"])
    output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output, index=False)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sales-dir", type=Path, required=True)
    parser.add_argument("--weather-file", type=Path, required=True)
    parser.add_argument("--weights-file", type=Path, default=Path("data/metadata/region_weights.csv"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--selected-skus-output", type=Path, default=Path("data/processed/selected_skus.csv"))
    args = parser.parse_args()
    result = preprocess(
        args.sales_dir,
        args.weather_file,
        args.weights_file,
        args.output,
        args.selected_skus_output,
    )
    print(f"wrote {len(result):,} rows to {args.output}")


if __name__ == "__main__":
    main()
