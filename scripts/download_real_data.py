from __future__ import annotations

import argparse
import datetime as dt
import shutil
import zipfile
from pathlib import Path

import pandas as pd
import requests


DATASET_HANDLE = "yapwh1208/supermarket-sales-data"
ARCHIVE_API = "https://archive-api.open-meteo.com/v1/archive"
DAILY_VARIABLES = [
    "temperature_2m_max",
    "temperature_2m_min",
    "precipitation_sum",
    "sunshine_duration",
    "et0_fao_evapotranspiration",
]


def download_sales(output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    try:
        import kagglehub
    except ImportError as exc:
        raise RuntimeError("Install the package first: pip install -e .") from exc
    downloaded = Path(
        kagglehub.dataset_download(DATASET_HANDLE, output_dir=str(output_dir))
    )
    if downloaded.is_file() and zipfile.is_zipfile(downloaded):
        with zipfile.ZipFile(downloaded) as archive:
            archive.extractall(output_dir)
    elif downloaded.is_dir() and downloaded != output_dir:
        for source in downloaded.rglob("*"):
            if source.is_file():
                destination = output_dir / source.name
                if source.resolve() != destination.resolve():
                    shutil.copy2(source, destination)
    csv_files = sorted(output_dir.rglob("*.csv"))
    if len(csv_files) < 4:
        raise RuntimeError(
            "The Kaggle download completed but four annex CSV files were not found. "
            "Check authentication and the downloaded directory."
        )
    print(f"sales files: {[str(p) for p in csv_files]}")


def download_weather(
    regions_file: Path,
    output_file: Path,
    start_date: str,
    end_date: str,
) -> None:
    regions = pd.read_csv(regions_file)
    rows: list[pd.DataFrame] = []
    for region in regions.itertuples(index=False):
        params = {
            "latitude": float(region.latitude),
            "longitude": float(region.longitude),
            "start_date": start_date,
            "end_date": end_date,
            "daily": ",".join(DAILY_VARIABLES),
            "timezone": "Asia/Shanghai",
        }
        response = requests.get(ARCHIVE_API, params=params, timeout=120)
        response.raise_for_status()
        payload = response.json()
        daily = pd.DataFrame(payload["daily"])
        daily.insert(0, "region", str(region.region))
        # Open-Meteo sunshine duration is returned in seconds.
        daily["sunshine_duration"] = daily["sunshine_duration"] / 3600.0
        rows.append(daily)
    weather = pd.concat(rows, ignore_index=True)
    weather = weather.rename(columns={
        "time": "date",
        "temperature_2m_max": "temperature_max_c",
        "temperature_2m_min": "temperature_min_c",
        "precipitation_sum": "precipitation_mm",
        "sunshine_duration": "sunshine_duration_h",
        "et0_fao_evapotranspiration": "et0_mm",
    })
    output_file.parent.mkdir(parents=True, exist_ok=True)
    weather.to_csv(output_file, index=False)
    metadata = output_file.with_suffix(".metadata.txt")
    metadata.write_text(
        f"source={ARCHIVE_API}\n"
        f"retrieved_utc={dt.datetime.now(dt.timezone.utc).isoformat()}\n"
        f"start_date={start_date}\nend_date={end_date}\n"
        f"timezone=Asia/Shanghai\nvariables={','.join(DAILY_VARIABLES)}\n",
        encoding="utf-8",
    )
    print(f"weather file: {output_file}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sales", action="store_true")
    parser.add_argument("--weather", action="store_true")
    parser.add_argument("--start-date", default="2020-07-01")
    parser.add_argument("--end-date", default="2023-06-30")
    args = parser.parse_args()
    if not args.sales and not args.weather:
        parser.error("Select --sales, --weather, or both.")
    if args.sales:
        download_sales(Path("data/raw/kaggle"))
    if args.weather:
        download_weather(
            Path("data/metadata/regions.csv"),
            Path("data/raw/weather/weather_regions.csv"),
            args.start_date,
            args.end_date,
        )


if __name__ == "__main__":
    main()
