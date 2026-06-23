# Data Card

## Included synthetic demo dataset

Path: `data/demo/demo_multisource_daily.csv`

- 12 synthetic SKUs;
- daily dates from 2020-07-01 through 2023-06-30;
- 13,140 rows;
- generated with a fixed random seed;
- contains weekly/annual seasonality, promotions, weather shocks, intermittent zeros, and price variation;
- designed only for testing the pipeline, not for scientific claims.

Regenerate it with:

```bash
python scripts/generate_demo_data.py
```

## Real sales source

Expected source files:

| File | Typical content |
|---|---|
| `annex1.csv` | item/category mapping |
| `annex2.csv` | transaction date/time, item, quantity, retail price, sale/return, discount |
| `annex3.csv` | daily item wholesale price |
| `annex4.csv` | item loss-rate metadata |

The preprocessing script recognizes common Chinese and English column aliases and fails with a clear error if required fields cannot be identified.

## Weather source

Four default locations are listed in `data/metadata/regions.csv`:

- Shouguang, Shandong;
- Kunming, Yunnan;
- Guangzhou, Guangdong;
- Wuhan, Hubei.

The repository uses equal aggregation weights by default because verified SKU-specific sourcing weights are not publicly available. Replace `data/metadata/region_weights.csv` with defensible supply weights for research use.

## Modelling columns

| Column | Meaning |
|---|---|
| `date` | calendar date |
| `sku_id` | item identifier |
| `demand` | realized daily sales quantity |
| `retail_price` | daily mean retail price |
| `wholesale_price` | daily procurement price |
| `discount_flag` | whether discounted sales occurred |
| `promo_intensity` | discounted quantity divided by total positive sales quantity |
| `temperature_max_c` | aggregated daily max temperature |
| `temperature_min_c` | aggregated daily min temperature |
| `precipitation_mm` | aggregated daily precipitation |
| `sunshine_duration_h` | aggregated sunshine duration |
| `et0_mm` | aggregated FAO reference evapotranspiration |
| `frost_flag` | any/weighted frost event indicator |
| `heavy_rain_flag` | heavy rainfall indicator |
| `heat_stress_flag` | heat-stress indicator |

## Engineered features

### Path A: 13 fields

1. demand lag 1;
2. demand lag 7;
3. demand lag 14;
4. demand lag 21;
5. 7-day rolling mean;
6. 7-day rolling standard deviation;
7. 14-day rolling mean;
8. 14-day rolling standard deviation;
9. discount flag;
10. 7-day discount frequency;
11. day-of-week sine;
12. day-of-week cosine;
13. month sine.

### Path B: 8 fields

Five continuous weather variables and three extreme-event flags.

### Path C: 4 fields

1. promotion intensity;
2. 7-day lagged promotion intensity;
3. normalized ISO week;
4. high-demand-season indicator (November through March by default).

### Seasonal context: 16 fields

Seven sine/cosine Fourier pairs of ISO week, a high-season flag, and a 7-day demand coefficient of variation.

## Known limitations

- realized sales can be censored by stockouts;
- zero sales can represent true zero demand, closure, or unavailability;
- weather aggregation is not a causal identification strategy;
- the default cost ratio is only a price-based proxy;
- public source data do not contain store inventory positions.
