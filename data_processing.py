"""Data loading, cleaning, preprocessing and analytical helpers.

Source dataset: junaid008/pak_air_quality on Hugging Face (part of pakdata)
https://huggingface.co/datasets/junaid008/pak_air_quality

IMPORTANT DATA DISCLOSURE
-------------------------
Every pollutant value in this dataset is MODELLED output from the Copernicus
Atmosphere Monitoring Service (CAMS) global atmospheric composition forecast
(ECMWF), retrieved via the Open-Meteo Air Quality API. Weather fields are
ERA5 / ERA5-Land reanalysis via the Open-Meteo Historical Weather API.
These are NOT direct ground-monitor measurements.

Every cleaning decision is recorded in ``cleaning_report.json`` inside data/processed/.
The original CSV filename (``pak_air_quality.csv``) is preserved in data/original_dataset/.
"""

from __future__ import annotations

import json
import warnings
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent
ORIGINAL_DIR = PROJECT_ROOT / "data" / "original_dataset"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
PROCESSED_CSV = PROCESSED_DIR / "pak_air_quality_cleaned.csv"
REPORT_JSON = PROCESSED_DIR / "cleaning_report.json"

DATASET_URL = "https://huggingface.co/datasets/junaid008/pak_air_quality"
DATASET_CSV_URL = (
    "https://huggingface.co/datasets/junaid008/pak_air_quality/"
    "resolve/main/csv/pak_air_quality.csv"
)
ORIGINAL_CSV_NAME = "pak_air_quality.csv"

# Column names verified directly against csv/pak_air_quality.csv (12,450 x 25).
DATE_COLUMN = "date"
CITY_COLUMN = "city"
PROVINCE_COLUMN = "province"
LOCATION_COLUMNS = ["latitude_deg", "longitude_deg"]
CALENDAR_COLUMNS = ["year", "month", "day_of_year", "day_of_week"]

POLLUTANT_COLUMNS = [
    "pm2_5_ugm3", "pm2_5_max_ugm3", "pm10_ugm3", "no2_ugm3",
    "o3_ugm3", "so2_ugm3", "co_ugm3", "dust_ugm3",
]
# Six headline pollutants used for comparisons, correlations and descriptions
# (excludes pm2_5_max_ugm3 which is a daily extreme of pm2_5_ugm3, and dust/aod).
MAIN_POLLUTANTS = ["pm2_5_ugm3", "pm10_ugm3", "no2_ugm3", "o3_ugm3", "so2_ugm3", "co_ugm3"]
AEROSOL_COLUMNS = ["aod_550nm"]
WEATHER_COLUMNS = [
    "temp_max_c", "temp_min_c", "precip_mm", "wind_speed_max_kmh",
    "rel_humidity_mean_pct", "boundary_layer_height_mean_m",
    "wind_direction_dominant_deg",
]
NUMERIC_COLUMNS = POLLUTANT_COLUMNS + AEROSOL_COLUMNS + WEATHER_COLUMNS
REQUIRED_COLUMNS = (
    [DATE_COLUMN, CITY_COLUMN, PROVINCE_COLUMN]
    + LOCATION_COLUMNS
    + CALENDAR_COLUMNS
    + NUMERIC_COLUMNS
)

EXPECTED_CITIES = [
    "Lahore", "Karachi", "Islamabad", "Peshawar", "Faisalabad",
    "Multan", "Quetta", "Gujranwala", "Rawalpindi", "Hyderabad",
]
EXPECTED_ROWS = 12_450
EXPECTED_COLUMNS = 25

# Physical validity bounds, used ONLY to detect impossible modelled values;
# genuine high-smog days are never removed.
VALID_BOUNDS = {
    "pm2_5_ugm3": (0.0, 1000.0),
    "pm2_5_max_ugm3": (0.0, 1500.0),
    "pm10_ugm3": (0.0, 2000.0),
    "no2_ugm3": (0.0, 600.0),
    "o3_ugm3": (0.0, 600.0),
    "so2_ugm3": (0.0, 500.0),
    "co_ugm3": (0.0, 20000.0),
    "dust_ugm3": (0.0, 2000.0),
    "aod_550nm": (0.0, 6.0),
    "temp_max_c": (-30.0, 60.0),
    "temp_min_c": (-30.0, 55.0),
    "precip_mm": (0.0, 500.0),
    "wind_speed_max_kmh": (0.0, 150.0),
    "rel_humidity_mean_pct": (0.0, 100.0),
    "boundary_layer_height_mean_m": (0.0, 5000.0),
    "wind_direction_dominant_deg": (0.0, 360.0),
}

# Five PM2.5 bands: Good aligns with the Pakistan NEQS 24-hour PM2.5 limit of
# 35 ug/m3; higher bands are WHO/AQI-style EDA breakpoints merged into five
# slices so the mandatory pie chart stays readable (<= 5 categories).
POLLUTION_LABELS = [
    "Good (<=35)",
    "Moderate (35-75)",
    "Sensitive (75-115)",
    "Unhealthy (115-150)",
    "Hazardous (>150)",
]
POLLUTION_BINS = [-np.inf, 35.0, 75.0, 115.0, 150.0, np.inf]

# Pakistan seasonal cycle: Winter (Dec-Feb), Spring (Mar-May),
# Summer / Monsoon (Jun-Sep), Autumn / Post-Monsoon (Oct-Nov).
SEASON_ORDER = ["Winter", "Spring", "Summer (Monsoon)", "Autumn"]
SEASON_MAP = {
    1: "Winter", 2: "Winter", 3: "Spring", 4: "Spring", 5: "Spring",
    6: "Summer (Monsoon)", 7: "Summer (Monsoon)", 8: "Summer (Monsoon)",
    9: "Summer (Monsoon)", 10: "Autumn", 11: "Autumn", 12: "Winter",
}

SCHEMA_VERSION = "pakistan-cams-v1"

DATA_DISCLOSURE = (
    "MODELLED CAMS DATA — NOT GROUND MEASUREMENTS: pollutant values are Copernicus "
    "Atmosphere Monitoring Service (CAMS) global atmospheric composition forecasts "
    "(ECMWF) sampled at the nearest model grid cell (~40-45 km) via the Open-Meteo "
    "Air Quality API. Weather is ERA5 / ERA5-Land reanalysis (Copernicus C3S). "
    "No EPA Punjab, Pak-EPA, US consulate or PurpleAir station readings are included."
)

KNOWN_CAVEATS = [
    "CAMS global (~40-45 km) smooths out street-level hotspots and tends to underestimate extreme winter smog peaks over the Indo-Gangetic Plain; seasonal/day-to-day patterns are more reliable than absolute levels.",
    "Islamabad and Rawalpindi fall in the same CAMS grid cell, so their modelled pollutant series are identical on every day (weather differs slightly).",
    "40 daily rows (10 cities x 4 days, 2022-12-13 to 2022-12-16) have all 9 modelled pollutant/AOD columns missing due to a documented CAMS source outage; these are kept as NaN, not imputed.",
    "boundary_layer_height_mean_m has 1,830 missing values (2024-01-01 to 2024-07-01) where the source API returns null; kept as NaN.",
    "co_ugm3 may show a discontinuity around 2024-10-26 (possible change in the source CO resolution).",
]

# Consistent visualization palette (dark navy, teal-green accent, restrained neutrals).
THEME = {
    "navy": "#0B1F3A",
    "navy_mid": "#17385F",
    "accent": "#1F9D76",
    "teal": "#2A9D8F",
    "slate": "#5B6B7C",
    "light": "#E8EEF3",
    "amber": "#E9A23B",
    "coral": "#D96B5B",
    "plum": "#8D6B9B",
}
CATEGORY_COLORS = ["#1F9D76", "#5DA9C9", "#E9A23B", "#E07A5F", "#B24858"]


class DatasetNotFoundError(FileNotFoundError):
    """Raised when the original Pakistan CSV file is missing."""


def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Strip whitespace from the verified Hugging Face Pakistan column names."""
    return df.rename(columns={c: str(c).strip() for c in df.columns})


def discover_dataset_files(directory: Path = ORIGINAL_DIR) -> list[Path]:
    """Find the original Pakistan CSV file inside ``data/original_dataset``."""
    if not directory.exists():
        return []
    return sorted(
        p for p in directory.rglob("*.csv")
        if not p.name.startswith("~$") and "cleaned" not in p.name.lower()
    )


def validate_schema(df: pd.DataFrame, source_name: str = "") -> None:
    """Verify the real dataset actually contains the 25 expected Pakistan columns."""
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(
            f"Unexpected schema in {source_name or 'dataset'}: missing columns {missing}. "
            f"Found: {list(df.columns)}"
        )


def load_original_files(paths: list[Path] | None = None) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """Load and verify the original Pakistan CSV file, recording provenance."""
    files = list(paths) if paths else discover_dataset_files()
    if not files:
        raise DatasetNotFoundError(
            "No original Pakistan CSV file found in data/original_dataset/.\n"
            f"Download {ORIGINAL_CSV_NAME} from {DATASET_URL} (csv/pak_air_quality.csv) "
            "and place it in data/original_dataset/, or upload it in the dashboard sidebar."
        )

    frames = []
    file_info = []
    for path in files:
        raw = pd.read_csv(path, low_memory=False)
        raw = normalize_columns(raw)
        validate_schema(raw, path.name)
        file_info.append(
            {"filename": path.name, "rows": int(len(raw)), "columns": int(raw.shape[1])}
        )
        raw["source_file"] = path.name
        frames.append(raw)

    combined = pd.concat(frames, ignore_index=True)
    return combined, file_info


def categorize_pm25(values: pd.Series) -> pd.Series:
    """Assign a 5-level PM2.5 category from modelled daily mean (ug/m^3)."""
    return pd.cut(
        values,
        bins=POLLUTION_BINS,
        labels=POLLUTION_LABELS,
        right=True,
        ordered=False,
    ).astype("object")


def _season_from_month(month: pd.Series) -> pd.Series:
    """Pakistan season assignment from calendar month."""
    return month.map(SEASON_MAP).astype("object")


def _flag_iqr_outliers(df: pd.DataFrame, column: str) -> pd.Series:
    """Flag (never delete) values outside Q1 - 1.5*IQR .. Q3 + 1.5*IQR per city."""
    flag = pd.Series(False, index=df.index)
    for _, idx in df.groupby(CITY_COLUMN, sort=False).groups.items():
        vals = df.loc[idx, column]
        q1, q3 = vals.quantile(0.25), vals.quantile(0.75)
        iqr = q3 - q1
        if pd.isna(iqr) or iqr == 0:
            continue
        flag.loc[idx] = (vals < q1 - 1.5 * iqr) | (vals > q3 + 1.5 * iqr)
    return flag


def clean_dataset(raw: pd.DataFrame, file_info: list[dict[str, Any]] | None = None) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Validate, clean and enrich the Pakistan dataset.

    Decisions (all quantified in the returned report):
      1. Validate the 25 original columns before any analysis.
      2. Parse ``date`` into ``DateTime``; drop rows with unparseable dates.
      3. Record raw missing cells per row BEFORE any treatment (``raw_missing_cells``).
      4. Coerce numerics; set physically impossible values to NaN.
      5. Remove exact duplicate rows and conflicting (city, date) keys.
      6. Do NOT impute: preserve the documented CAMS outage (40 rows x 9 pollutant
         columns) and boundary-layer-height nulls (1,830 cells) as NaN.
      7. Normalise city / province text.
      8. Derive Year, Month, Day, DayOfWeek, Is_Weekend, Season, YearMonth,
         Pollution Category and mean daily temperature.
      9. Flag city-wise 1.5xIQR outliers without deleting valid extreme smog days.
    """
    report: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "source_url": DATASET_URL,
        "source_csv_url": DATASET_CSV_URL,
        "data_disclosure": DATA_DISCLOSURE,
        "known_caveats": KNOWN_CAVEATS,
        "files_loaded": file_info or [],
        "raw_rows": int(len(raw)),
        "raw_columns": [c for c in raw.columns if c != "source_file"],
        "raw_dtypes": {c: str(t) for c, t in raw.dtypes.items() if c != "source_file"},
        "expected_cities": EXPECTED_CITIES,
        "expected_rows": EXPECTED_ROWS,
        "expected_columns": EXPECTED_COLUMNS,
    }
    df = normalize_columns(raw.copy())
    validate_schema(df)
    report["raw_missing_by_column"] = {
        c: int(df[c].isna().sum()) for c in df.columns if c != "source_file"
    }
    report["raw_missing_total"] = int(df[NUMERIC_COLUMNS].isna().sum().sum())

    # 1. Proper datetime from the original local Pakistan calendar day.
    df["DateTime"] = pd.to_datetime(df[DATE_COLUMN], errors="coerce")
    invalid_dt = int(df["DateTime"].isna().sum())
    df = df.loc[df["DateTime"].notna()].copy()
    report["invalid_datetime_rows_dropped"] = invalid_dt

    # 2. Preserve raw missing count per row for honest KPI reporting.
    df["raw_missing_cells"] = df[NUMERIC_COLUMNS].isna().sum(axis=1).astype("int8")

    # 3. Numeric coercion and physical bounds.
    invalid_values = {}
    for col in NUMERIC_COLUMNS:
        df[col] = pd.to_numeric(df[col], errors="coerce")
        low, high = VALID_BOUNDS[col]
        bad = (df[col] < low) | (df[col] > high)
        invalid_values[col] = int(bad.sum())
        df.loc[bad, col] = np.nan
    report["physically_invalid_values_set_to_nan"] = invalid_values
    report["physically_invalid_total"] = int(sum(invalid_values.values()))

    # 4. Duplicate handling (exact + conflicting city-date keys).
    before = len(df)
    df = df.drop_duplicates(subset=[c for c in df.columns if c != "source_file"], keep="first")
    exact_duplicates = before - len(df)
    before = len(df)
    df = (
        df.sort_values([CITY_COLUMN, "DateTime", "raw_missing_cells"], kind="mergesort")
        .drop_duplicates(subset=[CITY_COLUMN, "DateTime"], keep="first")
        .copy()
    )
    key_duplicates = before - len(df)
    report["exact_duplicate_rows_removed"] = int(exact_duplicates)
    report["conflicting_city_date_rows_removed"] = int(key_duplicates)

    # 5. No imputation — source gaps remain NaN (no fabricated readings).
    report["imputed_cells_total"] = 0
    report["remaining_missing_total"] = int(df[NUMERIC_COLUMNS].isna().sum().sum())
    report["remaining_missing_by_column"] = {
        c: int(df[c].isna().sum()) for c in NUMERIC_COLUMNS if df[c].isna().any()
    }
    report["rows_with_missing_pollutants"] = int(df[POLLUTANT_COLUMNS].isna().any(axis=1).sum())

    # 6. Clean categorical text.
    for col in [CITY_COLUMN, PROVINCE_COLUMN]:
        df[col] = df[col].astype(str).str.strip().str.replace(r"\s+", " ", regex=True)

    # 7. Derived analytical columns.
    df["Date"] = df["DateTime"].dt.normalize()
    df["Year"] = df["DateTime"].dt.year.astype("int16")
    df["Month"] = df["DateTime"].dt.month.astype("int8")
    df["Day"] = df["DateTime"].dt.day.astype("int8")
    df["DayOfWeek"] = df["DateTime"].dt.day_name()
    df["Is_Weekend"] = df["DateTime"].dt.dayofweek >= 5
    df["Season"] = _season_from_month(df["Month"])
    df["YearMonth"] = df["DateTime"].dt.strftime("%Y-%m")
    df["Temp_Mean_C"] = df[["temp_max_c", "temp_min_c"]].mean(axis=1)
    df["Pollution Category"] = categorize_pm25(df["pm2_5_ugm3"])

    # 8. IQR outlier flags (per city; valid extreme smog days preserved).
    df["pm2_5_outlier"] = _flag_iqr_outliers(df, "pm2_5_ugm3")
    df["pm10_outlier"] = _flag_iqr_outliers(df, "pm10_ugm3")
    report["pm25_iqr_outlier_rows"] = int(df["pm2_5_outlier"].sum())
    report["pm10_iqr_outlier_rows"] = int(df["pm10_outlier"].sum())

    report["clean_rows"] = int(len(df))
    report["clean_columns"] = int(df.shape[1])
    report["cities"] = sorted(df[CITY_COLUMN].unique().tolist())
    report["city_count"] = len(report["cities"])
    report["city_rows"] = {k: int(v) for k, v in df[CITY_COLUMN].value_counts().items()}
    report["provinces"] = sorted(df[PROVINCE_COLUMN].unique().tolist())
    report["date_min"] = str(df["DateTime"].min())
    report["date_max"] = str(df["DateTime"].max())
    report["clean_dtypes"] = {c: str(t) for c, t in df.dtypes.items()}
    report["clean_missing_by_column"] = {
        c: int(df[c].isna().sum()) for c in NUMERIC_COLUMNS
    }
    return df, report


def load_cleaned_dataset(force_rebuild: bool = False) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load the cached cleaned CSV or rebuild it from the original Pakistan CSV."""
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    if not force_rebuild and PROCESSED_CSV.exists() and REPORT_JSON.exists():
        try:
            cached = pd.read_csv(PROCESSED_CSV, low_memory=False)
            with REPORT_JSON.open("r", encoding="utf-8") as fh:
                report = json.load(fh)
            if cached.get("schema_version", pd.Series(dtype=str)).iloc[0] == SCHEMA_VERSION:
                cached["DateTime"] = pd.to_datetime(cached["DateTime"])
                cached["Date"] = pd.to_datetime(cached["Date"])
                for flag_col in ["pm2_5_outlier", "pm10_outlier", "Is_Weekend"]:
                    cached[flag_col] = cached[flag_col].astype(bool)
                return cached, report
        except (OSError, ValueError, KeyError, pd.errors.ParserError) as exc:
            warnings.warn(f"Cached processed dataset unreadable ({exc}); rebuilding.", stacklevel=2)

    raw, file_info = load_original_files()
    clean, report = clean_dataset(raw, file_info)
    clean["schema_version"] = SCHEMA_VERSION
    clean.to_csv(PROCESSED_CSV, index=False)
    with REPORT_JSON.open("w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2, default=str)
    return clean, report


def extract_zip_to_original_dir(zip_path: Path | str) -> list[Path]:
    """Extract CSV(s) from an uploaded ZIP, keeping their original filenames."""
    ORIGINAL_DIR.mkdir(parents=True, exist_ok=True)
    extracted = []
    with zipfile.ZipFile(zip_path) as zf:
        for member in zf.infolist():
            if member.is_dir() or not member.filename.lower().endswith(".csv"):
                continue
            target = ORIGINAL_DIR / Path(member.filename).name
            with zf.open(member) as src, target.open("wb") as dst:
                dst.write(src.read())
            extracted.append(target)
    return extracted


def download_original_csv(destination: Path | str | None = None) -> Path:
    """Attempt to download the original Pakistan CSV from the Hugging Face Hub."""
    import urllib.request

    dest = Path(destination) if destination else ORIGINAL_DIR / ORIGINAL_CSV_NAME
    dest.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(DATASET_CSV_URL, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=180) as response, dest.open("wb") as fh:
        while chunk := response.read(1024 * 256):
            fh.write(chunk)
    return dest


def calculate_kpis(df: pd.DataFrame) -> dict[str, Any]:
    """Compute the six headline KPIs from the single common filtered DataFrame."""
    return {
        "total_records": int(len(df)),
        "cities": int(df[CITY_COLUMN].nunique()) if CITY_COLUMN in df else 0,
        "avg_pm25": float(df["pm2_5_ugm3"].mean()) if len(df) and df["pm2_5_ugm3"].notna().any() else 0.0,
        "avg_pm10": float(df["pm10_ugm3"].mean()) if len(df) and df["pm10_ugm3"].notna().any() else 0.0,
        "max_pm25": float(df["pm2_5_ugm3"].max()) if len(df) and df["pm2_5_ugm3"].notna().any() else 0.0,
        "missing_values": int(df["raw_missing_cells"].sum()) if "raw_missing_cells" in df else 0,
    }


def compute_insights(df: pd.DataFrame, full_report: dict[str, Any] | None = None) -> list[dict[str, str]]:
    """Generate data-driven findings from the (filtered) DataFrame; nothing is hardcoded."""
    if df.empty:
        return [{"title": "No matching records", "value": "—", "detail": "Relax the active filters to generate insights."}]

    insights: list[dict[str, str]] = []
    city_means = df.groupby(CITY_COLUMN)["pm2_5_ugm3"].mean().dropna().sort_values(ascending=False)
    if len(city_means) >= 2:
        top = city_means.index[0]
        top_max = df.loc[df[CITY_COLUMN] == top, "pm2_5_ugm3"].max()
        insights.append({
            "title": "Highest modelled PM2.5 city (daily mean)",
            "value": f"{top} — {city_means.iloc[0]:.1f} µg/m³",
            "detail": f"Across {len(city_means)} Pakistani cities in the current selection; peak daily mean {top_max:.1f} µg/m³ (CAMS model, not a station reading).",
        })
        insights.append({
            "title": "Lowest modelled PM2.5 city (daily mean)",
            "value": f"{city_means.index[-1]} — {city_means.iloc[-1]:.1f} µg/m³",
            "detail": f"{city_means.iloc[0] - city_means.iloc[-1]:.1f} µg/m³ lower than {top}; Islamabad and Rawalpindi share a CAMS grid cell.",
        })

    pollutant_means = df[MAIN_POLLUTANTS].mean().dropna().sort_values(ascending=False)
    if not pollutant_means.empty:
        insights.append({
            "title": "Mean modelled particulate & gaseous levels",
            "value": f"PM10 {df['pm10_ugm3'].mean():.1f} · PM2.5 {df['pm2_5_ugm3'].mean():.1f} µg/m³",
            "detail": (
                f"CO averages {df['co_ugm3'].mean():.0f} µg/m³ ({df['co_ugm3'].mean() / 1000:.2f} mg/m³), "
                f"NO2 {df['no2_ugm3'].mean():.1f}, O3 {df['o3_ugm3'].mean():.1f} and "
                f"SO2 {df['so2_ugm3'].mean():.1f} µg/m³ in the filtered selection. "
                "Unlike particulate mass, gaseous mixing ratios are not directly comparable by µg/m³ rank."
            ),
        })

    corr = df[MAIN_POLLUTANTS].corr()
    pairs = []
    cols = list(corr.columns)
    for i, a in enumerate(cols):
        for b in cols[i + 1:]:
            val = corr.loc[a, b]
            if pd.notna(val):
                pairs.append((abs(val), val, a, b))
    if pairs:
        _, val, a, b = max(pairs, key=lambda x: x[0])
        insights.append({
            "title": "Strongest modelled pollutant correlation",
            "value": f"{a} ↔ {b}: r = {val:+.3f}",
            "detail": "Pearson correlation across the six headline modelled pollutants in the current selection.",
        })

    cross = df[MAIN_POLLUTANTS + WEATHER_COLUMNS].corr()
    weather_pairs = []
    for a in MAIN_POLLUTANTS:
        for b in WEATHER_COLUMNS:
            if a in cross.index and b in cross.columns:
                val = cross.loc[a, b]
                if pd.notna(val):
                    weather_pairs.append((abs(val), val, a, b))
    if weather_pairs:
        _, val, a, b = max(weather_pairs, key=lambda x: x[0])
        insights.append({
            "title": "Strongest pollutant–weather relationship",
            "value": f"{a} ↔ {b}: r = {val:+.3f}",
            "detail": "Pearson correlation between modelled pollutants and ERA5 / ERA5-Land reanalysis weather (filtered data).",
        })

    seasonal = df.groupby("Season")["pm2_5_ugm3"].mean().reindex(
        [s for s in SEASON_ORDER if s in df["Season"].unique()]
    ).dropna()
    if len(seasonal) >= 2:
        insights.append({
            "title": "Pakistan seasonal smog pattern",
            "value": f"Peak: {seasonal.idxmax()} ({seasonal.max():.1f} µg/m³)",
            "detail": f"Lowest: {seasonal.idxmin()} ({seasonal.min():.1f} µg/m³) — a {seasonal.max() - seasonal.min():.1f} µg/m³ swing across the winter-smog / summer-monsoon cycle.",
        })

    monthly = df.groupby("Month")["pm2_5_ugm3"].mean().dropna()
    if len(monthly) >= 2:
        month_name = pd.Timestamp(year=2024, month=int(monthly.idxmax()), day=1).month_name()
        quiet_name = pd.Timestamp(year=2024, month=int(monthly.idxmin()), day=1).month_name()
        insights.append({
            "title": "Peak smog month",
            "value": f"{month_name} ({monthly.max():.1f} µg/m³)",
            "detail": f"Cleanest month: {quiet_name} ({monthly.min():.1f} µg/m³), averaged across all days and cities in the selection.",
        })

    yearly = df.groupby("Year")["pm2_5_ugm3"].mean().dropna()
    months_per_year = df.groupby("Year")["Month"].nunique()
    complete_years = [y for y in yearly.index if months_per_year.get(y, 0) == 12]
    if len(complete_years) >= 2:
        first, last = complete_years[0], complete_years[-1]
        change = ((yearly.loc[last] - yearly.loc[first]) / yearly.loc[first] * 100) if yearly.loc[first] else 0.0
        direction = "increase" if change >= 0 else "decrease"
        insights.append({
            "title": "Long-run trend (complete years only)",
            "value": f"{first} → {last}: {yearly.loc[first]:.1f} → {yearly.loc[last]:.1f} µg/m³",
            "detail": f"{abs(change):.1f}% {direction} in annual mean modelled PM2.5 between complete calendar years; partial boundary years excluded.",
        })

    cats = df["Pollution Category"].dropna().value_counts()
    if not cats.empty:
        share = cats.iloc[0] / cats.sum() * 100
        insights.append({
            "title": "Dominant pollution category",
            "value": f"{cats.index[0]} ({share:.1f}%)",
            "detail": f"{int(cats.iloc[0]):,} of {int(cats.sum()):,} classified daily city observations (Pakistan NEQS 35 µg/m³ Good threshold + EDA bands).",
        })

    dust_means = df.groupby(CITY_COLUMN)["dust_ugm3"].mean().dropna().sort_values(ascending=False)
    if not dust_means.empty:
        insights.append({
            "title": "Mineral dust burden (CAMS)",
            "value": f"{dust_means.index[0]} — {dust_means.iloc[0]:.1f} µg/m³",
            "detail": f"Highest mean mineral-dust concentration; overall dust mean {df['dust_ugm3'].mean():.1f} µg/m³ and AOD 550 nm mean {df['aod_550nm'].mean():.3f}.",
        })

    if "pm2_5_outlier" in df:
        n_out = int(df["pm2_5_outlier"].sum())
        insights.append({
            "title": "Statistical outliers retained",
            "value": f"{n_out:,} records ({n_out / len(df) * 100:.1f}%)",
            "detail": "Flagged by city-wise 1.5×IQR rule; retained because severe winter smog episodes are genuine observations.",
        })

    if full_report:
        insights.append({
            "title": "Data quality & provenance",
            "value": f"{full_report.get('raw_missing_total', 0):,} raw missing cells preserved",
            "detail": (
                f"{full_report.get('exact_duplicate_rows_removed', 0):,} exact duplicates + "
                f"{full_report.get('conflicting_city_date_rows_removed', 0):,} conflicting city-date rows removed; "
                "no values imputed. CAMS modelled data, not ground-monitor measurements."
            ),
        })
    return insights
