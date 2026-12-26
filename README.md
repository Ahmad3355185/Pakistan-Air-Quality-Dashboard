# Pakistan Air Quality & Environmental Analytics Dashboard

An interactive individual EDA project built with **Pandas, NumPy, Matplotlib, Seaborn and Streamlit** on the real Hugging Face dataset [`junaid008/pak_air_quality`](https://huggingface.co/datasets/junaid008/pak_air_quality). The dashboard turns **12,450 daily records** across **10 Pakistani cities** (25 original columns) into a clean, filterable environmental analytics platform with all 10 required chart types, six interconnected filters, KPI cards, a data explorer and dynamically computed insights.

> **IMPORTANT DATA DISCLOSURE — MODELLED DATA, NOT GROUND MEASUREMENTS:** Every pollutant value is the output of the **Copernicus Atmosphere Monitoring Service (CAMS) global atmospheric composition forecast model** (ECMWF), sampled at the nearest model grid cell (~40–45 km) to each city via the Open-Meteo Air Quality API. Weather fields are **ERA5 / ERA5-Land reanalysis** via the Open-Meteo Historical Weather API. **No ground-station readings** (EPA Punjab, Pak-EPA, US consulate, PurpleAir, etc.) are included. CAMS global smooths local hotspots and tends to underestimate extreme winter smog peaks over the Indo-Gangetic Plain; seasonal and spatial patterns are more reliable than exact concentrations.

---

## 1. Project Overview & Objectives

Air quality across Pakistan varies strongly by city, season and meteorology — with severe winter smog in the Punjab belt and a cleaner summer monsoon. This dashboard helps a viewer answer:

- How do modelled PM2.5, PM10 and gaseous/dust concentrations differ across the 10 Pakistani cities (Lahore, Karachi, Islamabad, Peshawar, Faisalabad, Multan, Quetta, Gujranwala, Rawalpindi, Hyderabad)?
- What do PM2.5 and pollutant distributions look like, and what share of days fall in each pollution band?
- How has modelled pollution changed from day → week → month → year and across Pakistan's seasons?
- How strongly are modelled pollutants correlated with each other and with ERA5/ERA5-Land weather (temperature, rain, wind speed, humidity, boundary layer height)?
- Which observations are statistical outliers, and are they genuine modelled smog episodes?
- What are the data-driven headline findings for any user-selected subset of the data?

Every KPI, chart, table, CSV export and insight is driven by **one common filtered DataFrame**, so all six filters update the entire dashboard simultaneously.

---

## 2. Dataset Source, License & Attribution

| Item | Detail |
|---|---|
| Official source | [Hugging Face — junaid008/pak_air_quality](https://huggingface.co/datasets/junaid008/pak_air_quality) (part of the `pakdata` collection) |
| Direct CSV | `https://huggingface.co/datasets/junaid008/pak_air_quality/resolve/main/csv/pak_air_quality.csv` |
| License | **Creative Commons Attribution 4.0 International (CC BY 4.0)** — free for academic and commercial use with attribution |
| Original file | `pak_air_quality.csv`, kept with **original filename unchanged** in `data/original_dataset/` |
| Size | **12,450 daily rows** (10 cities × 1,245 days), **25 original columns**, 2022-08-05 → 2025-12-31 |
| Cities | Lahore, Karachi, Islamabad, Peshawar, Faisalabad, Multan, Quetta, Gujranwala, Rawalpindi, Hyderabad |
| Provinces / territories | Punjab, Sindh, Khyber Pakhtunkhwa, Balochistan, Islamabad Capital Territory |
| Original columns | `date, city, province, latitude_deg, longitude_deg, year, month, day_of_year, day_of_week, pm2_5_ugm3, pm2_5_max_ugm3, pm10_ugm3, no2_ugm3, o3_ugm3, so2_ugm3, co_ugm3, dust_ugm3, aod_550nm, temp_max_c, temp_min_c, precip_mm, wind_speed_max_kmh, rel_humidity_mean_pct, boundary_layer_height_mean_m, wind_direction_dominant_deg` |

**Units & interpretation:** All pollutant columns (including CO) are in µg/m³; divide CO by 1000 for mg/m³. `aod_550nm` is aerosol optical depth at 550 nm (unitless). Temperatures are °C, precipitation mm, wind speed km/h, relative humidity %, boundary layer height m, wind direction degrees. `pm2_5_ugm3` is the daily mean target; `pm2_5_max_ugm3` is the daily peak.

**Data providers & attribution:** Copernicus Atmosphere Monitoring Service (CAMS) / ECMWF — global atmospheric composition forecasts; Copernicus Climate Change Service (C3S) — ERA5 / ERA5-Land reanalysis; Open-Meteo Air Quality & Historical Weather APIs; GeoNames city coordinates; dataset packaging by `pakdata` (all CC BY 4.0).

### Documented caveats (also shown in the dashboard)
1. **Modelled, not measured:** CAMS global ~40–45 km grid resolution smooths out street-level hotspots and underestimates extreme smog peaks (max daily mean PM2.5 here = 288.03 µg/m³ in Faisalabad on 2024-12-22).
2. **40 rows** (10 cities × 4 days, 2022-12-13 → 2022-12-16) have all 9 pollutant/AOD columns empty due to a documented CAMS source outage; **preserved as NaN, not imputed**.
3. **1,830 cells** of `boundary_layer_height_mean_m` (2024-01-01 → 2024-07-01) are null where the source API returns null; **preserved as NaN**.
4. **Islamabad and Rawalpindi** fall in the same CAMS grid cell, so their modelled pollutant values are identical on every day (weather differs slightly).
5. `co_ugm3` may show a source-resolution discontinuity around 2024-10-26.

### Manual download (if automatic download is unavailable)
1. Open the [Hugging Face dataset page](https://huggingface.co/datasets/junaid008/pak_air_quality), go to **Files and versions → csv → pak_air_quality.csv** (or use the [direct CSV link](https://huggingface.co/datasets/junaid008/pak_air_quality/resolve/main/csv/pak_air_quality.csv)).
2. Save it **with its original filename** into `data/original_dataset/`.
3. Run the dashboard (it validates, cleans and caches the CSV). Alternatively, use the CSV/ZIP uploader shown by the app when the file is missing.

---

## 3. Technologies Used

| Role | Library |
|---|---|
| Core language | Python 3.x |
| Data loading, cleaning, aggregation | **Pandas** |
| Numerical operations | **NumPy** |
| Core visualization | **Matplotlib** |
| Statistical visualization | **Seaborn** |
| Interactive frontend | **Streamlit** |
| Exploratory analysis | **Jupyter Notebook** |

No alternative charting library is used: every visualization is rendered with Matplotlib and/or Seaborn.

---

## 4. Installation & Running

Exact terminal commands (Windows PowerShell shown; macOS/Linux notes included):

```bash
# 1. Create and activate a virtual environment
python -m venv .venv
.venv\Scripts\activate
# macOS/Linux:  source .venv/bin/activate

# 2. Install dependencies
pip install --upgrade pip
pip install -r requirements.txt

# 3. Run the interactive dashboard
streamlit run app.py
```

Streamlit opens at `http://localhost:8501`.

To explore or re-run the EDA notebook:

```bash
jupyter notebook notebooks/analysis.ipynb
```

To force a full rebuild of the cleaned cache, delete `data/processed/pak_air_quality_cleaned.csv` and restart the app (or call `data_processing.load_cleaned_dataset(force_rebuild=True)`).

---

## 5. Project Folder Structure

```
Air_Quality_Dashboard/
│
├── data/
│   ├── original_dataset/           # Original Pakistan CSV — filename unchanged
│   │   └── pak_air_quality.csv
│   └── processed/                  # Auto-generated cache + cleaning report
│       ├── pak_air_quality_cleaned.csv
│       └── cleaning_report.json
│
├── docs/
│   └── screenshots/                # Chart PNGs rendered from the actual data
│
├── notebooks/
│   └── analysis.ipynb              # Complete 10-section EDA notebook (executed)
│
├── .streamlit/config.toml          # Theme configuration
├── app.py                          # Main Streamlit application (6 sections + KPIs)
├── charts.py                       # All 10 mandatory Matplotlib / Seaborn charts + extras
├── filters.py                      # All 6 interconnected filters + shared filtering
├── data_processing.py              # Loading, cleaning, derived columns, insights
├── requirements.txt
├── README.md
└── .gitignore
```

### Packaging for submission
From the parent folder, zip the whole `Air_Quality_Dashboard` directory (including `data/original_dataset/`):

```bash
Compress-Archive -Path Air_Quality_Dashboard -DestinationPath Air_Quality_Dashboard.zip -Force
# macOS/Linux: zip -r Air_Quality_Dashboard.zip Air_Quality_Dashboard
```

---

## 6. Data Cleaning & Preprocessing Decisions

Implemented in `data_processing.py`; every count is recorded in `data/processed/cleaning_report.json` and displayed in the dashboard's **Home / Overview** section.

1. **Schema validation** against the 25 real columns before any analysis (fails loudly with the found column list if a different file is supplied).
2. **Datetime parsing** — `date` → `DateTime`; drop unparseable dates (0 here).
3. **Raw missing cell audit** — store `raw_missing_cells` per row *before* treatment so the "Missing Values" KPI reports real data-quality issues after cleaning.
4. **Invalid values** — coerce all 16 numeric columns; set physically impossible values to `NaN` using documented physical bounds (0 here).
5. **Duplicates** — remove exact duplicate rows and conflicting duplicate `(city, date)` keys (0 here).
6. **No imputation** — CAMS outage gaps (40 rows × 9 columns) and ERA5 boundary-layer-height nulls (1,830 cells) remain `NaN`; **2,190 raw missing cells total**, zero fabricated readings.
7. **Categorical text** — strip/normalise `city` and `province`.
8. **Derived columns** — `Date`, `Year`, `Month`, `Day`, `DayOfWeek`, `Is_Weekend`, `Season`, `YearMonth`, `Temp_Mean_C`, `Pollution Category`.
9. **Outliers** — city-wise 1.5×IQR flags (`pm2_5_outlier`, `pm10_outlier`); **never delete** valid extreme smog episodes (564 PM2.5 + 420 PM10 flagged rows retained).

**Pollution categories** (5 slices to respect the ≤5-slice pie guideline): `Good (≤35)` aligns with the **Pakistan NEQS 24-hour PM2.5 standard**; `Moderate (35–75)`, `Sensitive (75–115)`, `Unhealthy (115–150)` and `Hazardous (>150)` are WHO/AQI-style EDA breakpoints in µg/m³.

**Pakistan seasons:** Winter (Dec–Feb), Spring (Mar–May), Summer / Monsoon (Jun–Sep), Autumn / Post-Monsoon (Oct–Nov).

---

## 7. The 10 Mandatory Charts

Chart roles follow *How to Choose the Right Data Visualization* (Mike Yi / Chartio): match the analytical role (change over time, part-to-whole, distribution, group comparison, relationship) and the data types to the encoding.

| # | Chart | Function in `charts.py` | Analytical purpose |
|---|---|---|---|
| 1 | **Pie Chart** | `pie_pollution_categories` | Part-to-whole composition of the five modelled PM2.5 pollution categories |
| 2 | **Histogram** | `histogram_pm25` | Frequency distribution of PM2.5 (or selectable pollutant) with mean & median markers |
| 3 | **Line Chart** | `line_pollution_trend` | Daily / weekly / monthly / yearly trend of up to 5 pollutants |
| 4 | **Bar Chart** | `bar_city_means` | Horizontal ranking of mean modelled pollution across the 10 Pakistani cities |
| 5 | **Scatter Plot** | `scatter_pm25_pm10` | PM2.5 vs PM10 relationship coloured by category, with Pearson r |
| 6 | **Box Plot** | `box_city_distribution` | Median, IQR and statistical outliers by Pakistani city |
| 7 | **Heatmap** | `heatmap_correlation` | Pearson correlation matrix of modelled pollutants, dust, AOD and ERA5 weather |
| 8 | **Area Chart** | `area_cumulative_trend` | Cumulative modelled pollution exposure index over time |
| 9 | **Count Plot** | `countplot_categorical` | Frequency of cities, pollution categories, provinces or seasons |
| 10 | **Violin Plot** | `violin_pm25_by_city` | PM2.5 (or selectable pollutant) density and quartiles by city |

**Supporting views:** monthly seasonal cycle line chart, yearly grouped bar chart, seasonal box plot, CO/SO2/NO2/dust small multiples, weather–pollution scatter with linear trend, and weather × pollutant correlation heatmap.

Every chart has a descriptive title, labelled axes (or an explicit legend + counts for the pie), a legend where useful, consistent navy/white/green colours, readable fonts, and no overlapping elements. All 12,450 rows are plotted directly (no sampling needed at this size).

---

## 8. Interactive Filters (All Linked)

All controls live in the sidebar and feed `filters.apply_filters()` to produce **one common filtered DataFrame**:

1. **Date / Time Range Filter** — `st.date_input` bounded by the dataset's real min/max dates.
2. **Category Filter** — multiselect for one or more modelled PM2.5 pollution categories.
3. **Multi-Select Filter** — choose any combination of the 10 Pakistani cities.
4. **Numerical Range Slider** — choose a variable (PM2.5, PM10, PM2.5 max, CO, SO2, NO2, O3, dust, max temp, humidity) and drag a min–max range.
5. **Search / Text Filter** — keyword search across city, province, category, season, day of week, YearMonth, date and numeric values (e.g. `Lahore`, `Winter`, `150`).
6. **Reset / Clear Filters Button** — restores every control to its default in one click.

Filters combine conjunctively (AND). Active filter chips and the six KPI cards update immediately alongside every chart, the Data Explorer table, CSV download (`pak_air_quality_filtered.csv`) and the Insights section.

---

## 9. Main Analytical Findings

All findings are computed automatically in `data_processing.compute_insights()` from the active filtered DataFrame — nothing is hardcoded. On the full cleaned dataset (modelled CAMS values, not ground measurements):

<!-- FINDINGS_START -->
**Verified on the full cleaned dataset:** 12,450 daily records across 10 Pakistani cities, 2022-08-05 → 2025-12-31.

| Finding | Value | Detail |
|---|---|---|
| Highest modelled PM2.5 city (daily mean) | Faisalabad — 74.0 µg/m³ | Across 10 Pakistani cities in the current selection; peak daily mean 288.0 µg/m³ (CAMS model, not a station reading). |
| Lowest modelled PM2.5 city (daily mean) | Quetta — 18.0 µg/m³ | 56.0 µg/m³ lower than Faisalabad; Islamabad and Rawalpindi share a CAMS grid cell. |
| Mean modelled particulate & gaseous levels | PM10 75.2 · PM2.5 46.6 µg/m³ | CO averages 840 µg/m³ (0.84 mg/m³), NO2 28.7, O3 81.2 and SO2 12.1 µg/m³; gaseous mixing ratios are not comparable by µg/m³ rank. |
| Strongest modelled pollutant correlation | no2_ugm3 ↔ co_ugm3: r = +0.856 | Pearson correlation across the six headline modelled pollutants in the current selection (PM2.5 ↔ PM10 r ≈ +0.829). |
| Strongest pollutant–weather relationship | co_ugm3 ↔ boundary_layer_height_mean_m: r = −0.561 | Pearson correlation between modelled pollutants and ERA5 / ERA5-Land reanalysis weather (filtered data). |
| Pakistan seasonal smog pattern | Peak: Winter (68.9 µg/m³) | Lowest: Spring (30.9 µg/m³) — a 38.0 µg/m³ swing across the winter-smog / summer-monsoon cycle. |
| Peak smog month | January (80.9 µg/m³) | Cleanest month: April (27.5 µg/m³), averaged across all days and cities in the selection. |
| Long-run trend (complete years only) | 2023 → 2025: 43.3 → 48.3 µg/m³ | 11.6% increase in annual mean modelled PM2.5 between complete calendar years; partial boundary years excluded. |
| Dominant pollution category | Good (<=35) (45.6%) | 5,655 of 12,410 classified daily city observations (Pakistan NEQS 35 µg/m³ Good threshold + EDA bands). |
| Mineral dust burden (CAMS) | Quetta — 82.6 µg/m³ | Highest mean mineral-dust concentration; overall dust mean 37.8 µg/m³ and AOD 550 nm mean 0.463. |
| Statistical outliers retained | 564 records (4.5%) | Flagged by city-wise 1.5×IQR rule; retained because severe winter smog episodes are genuine modelled observations. |
| Data quality & provenance | 2,190 raw missing cells preserved | 0 exact duplicates + 0 conflicting city-date rows removed; no values imputed. CAMS modelled data, not ground-monitor measurements. |

Seasonal mean PM2.5 and city rankings, plus all other figures, can be reproduced interactively by changing any sidebar filter.
<!-- FINDINGS_END -->

---

## 10. Screenshots

<!-- SCREENSHOTS_START -->
_Captured directly from the Matplotlib / Seaborn chart functions on the real Pakistan dataset._

### Pollution category composition (Pie Chart)

![Pollution category composition (Pie Chart)](docs/screenshots/01_pie.png)

### PM2.5 frequency distribution (Histogram)

![PM2.5 frequency distribution (Histogram)](docs/screenshots/02_histogram.png)

### Monthly modelled pollution trend (Line Chart)

![Monthly modelled pollution trend (Line Chart)](docs/screenshots/03_line.png)

### City-wise mean PM2.5 (Bar Chart)

![City-wise mean PM2.5 (Bar Chart)](docs/screenshots/04_bar.png)

### PM2.5 vs PM10 relationship (Scatter Plot)

![PM2.5 vs PM10 relationship (Scatter Plot)](docs/screenshots/05_scatter.png)

### PM2.5 distribution and outliers by city (Box Plot)

![PM2.5 distribution and outliers by city (Box Plot)](docs/screenshots/06_box.png)

### Pollutant & weather correlation matrix (Heatmap)

![Pollutant & weather correlation matrix (Heatmap)](docs/screenshots/07_heatmap.png)

### Cumulative PM2.5 trend (Area Chart)

![Cumulative PM2.5 trend (Area Chart)](docs/screenshots/08_area.png)

### Daily record frequency by city (Count Plot)

![Daily record frequency by city (Count Plot)](docs/screenshots/09_countplot.png)

### PM2.5 density by city (Violin Plot)

![PM2.5 density by city (Violin Plot)](docs/screenshots/10_violin.png)

To capture your own screenshots of the full Streamlit interface, use **⋮ → Capture** in the top-right of the app (`Win + Shift + S` on Windows) and save into `docs/screenshots/`.
<!-- SCREENSHOTS_END -->

---

## 11. Evaluation Rubric Alignment

| Criterion | Marks | Where addressed |
|---|---:|---|
| Dataset selection & source documentation | 10 | Real Hugging Face `junaid008/pak_air_quality` (12,450 × 25), original CSV, link, CC BY 4.0, CAMS modelled-data disclosure & attribution |
| Data cleaning & preprocessing (Pandas) | 15 | `data_processing.py`, `cleaning_report.json`, notebook §3; no imputation of documented source gaps |
| Variety & correctness of charts | 25 | All 10 mandatory chart types + 6 supporting views |
| Chart quality (titles, labels, colours) | 10 | Unified navy/white/green theme, titles, axes, legends, city-wise comparisons |
| Filter functionality (interactive & linked) | 20 | `filters.py`, one common filtered DataFrame, 6 filters + reset |
| Dashboard design & professionalism | 10 | Sidebar navigation, KPI cards, grouped chart cards, disclosure banner, responsive CSS, CSV export |
| Code quality & project structure | 5 | Modular files, functions, caching, graceful missing-data handling |
| README & documentation | 5 | This document + executed `analysis.ipynb` |
| **Total** | **100** | |
