# MSF-Net Open-Source Package

A clean, runnable implementation of **MSF-Net** for multi-source, multi-horizon demand forecasting in perishable-food supply chains.

This repository deliberately separates:

- **probabilistic forecasts** (`q10`, `q50`, `q90`) trained with standard pinball loss; and
- a **cost-aware decision forecast** trained at the newsvendor critical fractile.

That separation preserves the statistical meaning of prediction intervals while allowing asymmetric spoilage and stockout costs.

## What is included

- MSF-Net model code: demand TCN, weather Transformer, promotion LSTM, seasonal gate, and cross-path attention;
- corrected probabilistic and cost-aware losses;
- data preprocessing, training, evaluation, and metric code;
- unit tests and GitHub Actions CI;
- a complete **synthetic 12-SKU demo dataset** covering 2020-07-01 to 2023-06-30;
- scripts to download the public Kaggle sales data and Open-Meteo weather data;
- a preprocessing script for the real dataset.

## What is not included

The original 53+ MB Kaggle data are not committed because they are licensed separately under **CC BY-NC-SA 4.0**. The included downloader retrieves them from the original source. The MIT software license does not cover third-party data.

## Quick start

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate

python -m pip install --upgrade pip
pip install -e .

# Runs on the included demo data.
msf-train --config configs/demo.yaml
```

The demo configuration intentionally caps each split at 512 windows and runs one epoch, so it is a pipeline smoke test rather than a scientific benchmark. The best checkpoint is written to `artifacts/`, and metrics are written to `results/`.

Evaluate an existing checkpoint:

```bash
msf-evaluate \
  --config configs/demo.yaml \
  --checkpoint artifacts/demo_best.pt
```

Run tests:

```bash
pip install -e ".[dev]"
pytest -q
```

## Use the real public data

### 1. Authenticate with Kaggle

Install/configure a Kaggle API token according to Kaggle's official instructions. Then run:

```bash
python scripts/download_real_data.py --sales --weather
```

This creates:

```text
data/raw/kaggle/
data/raw/weather/weather_regions.csv
```

### 2. Build the modelling table

```bash
python scripts/preprocess_real_data.py \
  --sales-dir data/raw/kaggle \
  --weather-file data/raw/weather/weather_regions.csv \
  --output data/processed/multisource_daily.csv
```

### 3. Train

```bash
msf-train --config configs/full.yaml
```

## Data contract

The modelling CSV is long-form, one row per `date × sku_id`, with these required columns:

```text
date, sku_id, demand, retail_price, wholesale_price,
discount_flag, promo_intensity,
temperature_max_c, temperature_min_c, precipitation_mm,
sunshine_duration_h, et0_mm,
frost_flag, heavy_rain_flag, heat_stress_flag
```

Feature engineering creates:

- Path A: 13 demand/time features;
- Path B: 8 weather features;
- Path C: 4 promotion/calendar features;
- seasonal context: 16 features.

See `DATA_CARD.md` for full definitions.

## Cost formulation

Let:

- `Co` = overage cost per unit, approximately procurement cost net of salvage;
- `Cu` = underage cost per unit, approximately lost gross margin.

The cost-optimal decision quantile is:

```text
q* = Cu / (Co + Cu)
```

The implementation estimates the ratio from training-period prices as:

```text
Co / Cu = wholesale_price / (retail_price - wholesale_price)
```

with numerical safeguards for non-positive margins. Users should replace this proxy when business-specific spoilage, salvage, or service costs are available.

## Reproducibility policy

- demo data are synthetic and reproducible from `scripts/generate_demo_data.py`;
- train/validation/test splits are chronological;
- scalers are fitted on training rows only;
- checkpoints store configuration, scaler state, split dates, and data checksum;
- probabilistic metrics use `q10/q90`; PCM uses the decision head;
- no manuscript PDF or unverifiable headline-result table is bundled.

## Repository layout

```text
MSF-Net-OpenSource/
├── configs/
├── data/
│   ├── demo/
│   ├── metadata/
│   ├── processed/
│   └── raw/
├── scripts/
├── src/msf_net/
├── tests/
├── DATA_CARD.md
├── DATA_LICENSES.md
├── LICENSE
└── pyproject.toml
```

## Licenses

- Code: MIT License.
- Included synthetic demo data: CC0-1.0.
- Kaggle supermarket sales source data: CC BY-NC-SA 4.0.
- Open-Meteo data: CC BY 4.0.

See `DATA_LICENSES.md`.
