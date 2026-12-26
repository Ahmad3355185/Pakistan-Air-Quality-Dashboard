"""Pakistan Air Quality & Environmental Analytics Dashboard.

Run with:
    streamlit run app.py

All KPIs, charts, the data table, exports and insights are driven by ONE common
filtered DataFrame produced by ``filters.apply_filters``.

DATA DISCLOSURE: All pollutant values are modelled CAMS global atmospheric
composition forecasts (ECMWF / Copernicus) via Open-Meteo — NOT ground-station
measurements. Weather is ERA5 / ERA5-Land reanalysis.
"""

from __future__ import annotations

import io
import zipfile
from pathlib import Path

import pandas as pd
import streamlit as st

import charts
import data_processing as dp
import filters as flt

st.set_page_config(
    page_title="Pakistan Air Quality & Environmental Analytics",
    page_icon="🌬️",
    layout="wide",
    initial_sidebar_state="expanded",
)

SECTIONS = [
    "Home / Overview",
    "Pollution Analysis",
    "Time Series Analysis",
    "Statistical Analysis",
    "Data Explorer",
    "Insights & Findings",
]

CUSTOM_CSS = """
<style>
  @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
  html, body, [class*="css"] { font-family: 'Inter', 'Segoe UI', sans-serif; }
  .stApp { background: #F4F7FA; }
  [data-testid="stSidebar"] { background: linear-gradient(180deg, #0B1F3A 0%, #112C4F 100%); }
  [data-testid="stSidebar"] label,
  [data-testid="stSidebar"] [data-testid="stText"],
  [data-testid="stSidebar"] .stMarkdown p,
  [data-testid="stSidebar"] [data-testid="stRadio"] div[data-testid="stMarkdownContainer"] p {
      color: #E8EEF3 !important;
  }
  [data-testid="stSidebar"] [data-baseweb="select"] > div,
  [data-testid="stSidebar"] [data-baseweb="input"] > div,
  [data-testid="stSidebar"] [data-baseweb="textarea"] {
      background-color: #FFFFFF !important;
      border: 1px solid #C9D6E2 !important;
      border-radius: 8px !important;
  }
  [data-testid="stSidebar"] [data-baseweb="select"] *,
  [data-testid="stSidebar"] [data-baseweb="input"] *,
  [data-testid="stSidebar"] [data-baseweb="tag"] {
      color: #0B1F3A !important;
  }
  [data-testid="stSidebar"] [data-baseweb="tag"] {
      background-color: #DFF3EB !important;
  }
  [data-testid="stSidebar"] button[kind="secondary"] {
      background-color: #1F9D76 !important;
      color: #FFFFFF !important;
      border: none !important;
      font-weight: 600 !important;
      border-radius: 8px !important;
  }
  .brand-title {
      color: #FFFFFF; font-size: 19px; font-weight: 700;
      letter-spacing: 0.6px; margin: 0 0 2px 0;
  }
  .brand-sub { color: #8FD3BC; font-size: 11px; letter-spacing: 1.6px; font-weight: 600; }
  .sidebar-section-title {
      color: #8FD3BC; font-size: 11px; font-weight: 700; letter-spacing: 1.4px;
      margin: 22px 0 10px 0; border-top: 1px solid #26456C; padding-top: 14px;
  }
  .sidebar-footer {
      color: #A5B9CE; font-size: 10.5px; line-height: 1.5;
      border-top: 1px solid #26456C; margin-top: 22px; padding-top: 12px;
  }
  .page-title {
      color: #0B1F3A; font-size: 27px; font-weight: 700; margin: 0 0 4px 0;
  }
  .page-subtitle { color: #5B6B7C; font-size: 13.5px; margin: 0 0 14px 0; }
  .disclosure-banner {
      background: #FFF8EA; border: 1px solid #F0D49C; border-left: 4px solid #E9A23B;
      border-radius: 10px; padding: 10px 14px; margin: 0 0 14px 0;
      color: #5A3E10; font-size: 12px; line-height: 1.5;
  }
  .disclosure-banner b { color: #8A4B00; }
  .section-header {
      color: #0B1F3A; font-size: 18px; font-weight: 700;
      border-left: 4px solid #1F9D76; padding-left: 12px;
      margin: 22px 0 14px 0;
  }
  .kpi-grid {
      display: grid; grid-template-columns: repeat(auto-fit, minmax(162px, 1fr));
      gap: 12px; margin: 12px 0 18px 0;
  }
  .kpi-card {
      background: #FFFFFF; border: 1px solid #E1E9F0; border-radius: 12px;
      padding: 15px 16px 13px 16px;
      box-shadow: 0 2px 6px rgba(11, 31, 58, 0.045);
      border-top: 3px solid #1F9D76;
  }
  .kpi-label { color: #5B6B7C; font-size: 10.5px; font-weight: 600; letter-spacing: 0.8px; text-transform: uppercase; }
  .kpi-value { color: #0B1F3A; font-size: 25px; font-weight: 700; margin: 6px 0 3px 0; line-height: 1.15; }
  .kpi-foot { color: #7A8A9A; font-size: 10.5px; }
  .chip-row { display: flex; flex-wrap: wrap; gap: 7px; margin: 8px 0 12px 0; }
  .chip {
      background: #E6F4EE; color: #145F49; border: 1px solid #BFE4D5;
      border-radius: 999px; padding: 4px 11px; font-size: 11px; font-weight: 600;
  }
  .chart-badge {
      color: #1F9D76; font-size: 10.5px; font-weight: 700; letter-spacing: 1px;
      text-transform: uppercase; margin-bottom: 2px;
  }
  .insight-card {
      background: #FFFFFF; border: 1px solid #E1E9F0; border-left: 4px solid #1F9D76;
      border-radius: 10px; padding: 13px 16px; margin-bottom: 10px;
      box-shadow: 0 2px 5px rgba(11, 31, 58, 0.035);
  }
  .insight-title { color: #5B6B7C; font-size: 11px; font-weight: 700; letter-spacing: 0.6px; text-transform: uppercase; }
  .insight-value { color: #0B1F3A; font-size: 16px; font-weight: 700; margin: 4px 0; }
  .insight-detail { color: #5B6B7C; font-size: 12px; line-height: 1.45; }
  .info-box {
      background: #FFFFFF; border: 1px solid #E1E9F0; border-radius: 12px;
      padding: 16px 18px; margin-bottom: 14px;
  }
  .block-container { padding-top: 1.4rem; padding-bottom: 2.5rem; max-width: 1500px; }
  div[data-testid="stVerticalBlockBorderWrapper"] > div {
      background: #FFFFFF; border: 1px solid #E1E9F0; border-radius: 12px;
      padding: 12px 16px 8px 16px;
      box-shadow: 0 2px 6px rgba(11, 31, 58, 0.035);
  }
  @media (max-width: 900px) {
      .page-title { font-size: 22px; }
      .kpi-value { font-size: 21px; }
  }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


@st.cache_data(show_spinner="Loading and cleaning the Pakistan air quality dataset…")
def load_dataset():
    return dp.load_cleaned_dataset()


def render_manual_download_help(error: Exception) -> None:
    st.error("Original Pakistan dataset CSV was not found in `data/original_dataset/`.")
    st.markdown(
        f"""
        **Manual download instructions**
        1. Visit the Hugging Face dataset page: [{dp.DATASET_URL}]({dp.DATASET_URL})
        2. Open **Files and versions → csv → pak_air_quality.csv** and download it
           ([direct CSV link]({dp.DATASET_CSV_URL})).
        3. Place the file **with its original filename** inside
           `data/original_dataset/` in this project folder.
        4. Reload this page. Alternatively, upload the CSV (or a ZIP containing it) below.

        Error detail: `{error}`
        """
    )
    uploaded = st.file_uploader(
        "Upload the original pak_air_quality.csv (or a ZIP containing it)",
        type=["zip", "csv"],
        accept_multiple_files=True,
    )
    if uploaded and st.button("Save uploaded files & reload"):
        dp.ORIGINAL_DIR.mkdir(parents=True, exist_ok=True)
        for item in uploaded:
            if item.name.lower().endswith(".zip"):
                with zipfile.ZipFile(io.BytesIO(item.getvalue())) as zf:
                    for member in zf.infolist():
                        if member.is_dir() or not member.filename.lower().endswith(".csv"):
                            continue
                        (dp.ORIGINAL_DIR / Path(member.filename).name).write_bytes(zf.read(member))
            else:
                (dp.ORIGINAL_DIR / Path(item.name).name).write_bytes(item.getvalue())
        st.cache_data.clear()
        st.rerun()


def card(title: str, badge: str = "") -> None:
    if badge:
        st.markdown(f'<div class="chart-badge">{badge}</div>', unsafe_allow_html=True)
    st.markdown(f"**{title}**")


def kpi_cards(df: pd.DataFrame) -> None:
    k = dp.calculate_kpis(df)
    cards = [
        ("Total Records", f"{k['total_records']:,}", "Filtered daily city records", "#1F9D76"),
        ("Pakistani Cities", f"{k['cities']}", "Active cities in selection", "#17385F"),
        ("Average PM2.5", f"{k['avg_pm25']:.1f}", "µg/m³ · modelled CAMS mean", "#2A9D8F"),
        ("Average PM10", f"{k['avg_pm10']:.1f}", "µg/m³ · modelled CAMS mean", "#E9A23B"),
        ("Maximum PM2.5", f"{k['max_pm25']:.0f}", "µg/m³ · peak modelled daily mean", "#D96B5B"),
        ("Missing Values", f"{k['missing_values']:,}", "Raw modelled/weather cells", "#5B6B7C"),
    ]
    html = '<div class="kpi-grid">'
    for label, value, foot, accent in cards:
        html += (
            f'<div class="kpi-card" style="border-top-color:{accent}">'
            f'<div class="kpi-label">{label}</div>'
            f'<div class="kpi-value">{value}</div>'
            f'<div class="kpi-foot">{foot}</div></div>'
        )
    html += "</div>"
    st.markdown(html, unsafe_allow_html=True)


def show_chart(fig, caption: str | None = None) -> None:
    charts.show_chart(fig, caption)


# --------------------------------------------------------------------------- #
# Data load (graceful failure + manual instructions)
# --------------------------------------------------------------------------- #
try:
    full_df, report = load_dataset()
except (dp.DatasetNotFoundError, ValueError, OSError, pd.errors.ParserError) as exc:
    st.markdown('<div class="page-title">Pakistan Air Quality &amp; Environmental Analytics</div>', unsafe_allow_html=True)
    render_manual_download_help(exc)
    st.stop()

# --------------------------------------------------------------------------- #
# Sidebar: brand, navigation, all 6 interconnected filters
# --------------------------------------------------------------------------- #
with st.sidebar:
    st.markdown('<div class="brand-sub">ENVIRONMENTAL ANALYTICS</div>', unsafe_allow_html=True)
    st.markdown('<div class="brand-title">Pakistan Air Quality</div>', unsafe_allow_html=True)
    st.markdown('<div style="color:#A5B9CE;font-size:11px;">10 Cities · Daily · 2022–2025</div>', unsafe_allow_html=True)
    st.markdown('<div class="sidebar-section-title">NAVIGATION</div>', unsafe_allow_html=True)
    section = st.radio("Section", SECTIONS, label_visibility="collapsed")
    state = flt.render_sidebar_filters(full_df)
    st.markdown(
        '<div class="sidebar-footer">'
        'Source: Hugging Face · junaid008/pak_air_quality<br>'
        'CAMS global modelled air quality + ERA5 weather<br>'
        f'{report["city_count"]} cities · daily · {report["date_min"][:4]}–{report["date_max"][:4]}'
        '</div>',
        unsafe_allow_html=True,
    )

# ONE common filtered DataFrame for every chart, KPI, table and insight.
df = flt.apply_filters(full_df, state)

# --------------------------------------------------------------------------- #
# Page header, data disclosure, KPI cards (always visible)
# --------------------------------------------------------------------------- #
st.markdown('<div class="page-title">Pakistan Air Quality &amp; Environmental Analytics Dashboard</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="page-subtitle">Interactive exploratory analysis of modelled air quality and reanalysis weather '
    'across 10 Pakistani cities (Lahore, Karachi, Islamabad, Peshawar, Faisalabad, Multan, Quetta, '
    'Gujranwala, Rawalpindi, Hyderabad) from 2022-08-05 to 2025-12-31.</div>',
    unsafe_allow_html=True,
)
st.markdown(
    '<div class="disclosure-banner">'
    '<b>Data disclosure — modelled, not measured:</b> Pollutant concentrations are CAMS global atmospheric '
    'composition forecasts (Copernicus / ECMWF, ~40–45 km grid) retrieved via Open-Meteo, '
    '<b>not direct ground-monitor readings</b> (EPA Punjab, Pak-EPA, US consulate, PurpleAir). '
    'Weather is ERA5 / ERA5-Land reanalysis. Absolute smog peaks may be underestimated; '
    'seasonal and spatial patterns are more reliable than exact concentrations.'
    '</div>',
    unsafe_allow_html=True,
)
chips = '<div class="chip-row">' + "".join(f'<span class="chip">{c}</span>' for c in flt.active_filter_chips(state, len(full_df), len(df))) + "</div>"
st.markdown(chips, unsafe_allow_html=True)
kpi_cards(df)
if df.empty:
    st.warning("No records match the current filter combination. Adjust or reset the filters to see charts and insights.")

# --------------------------------------------------------------------------- #
# A. HOME / OVERVIEW
# --------------------------------------------------------------------------- #
if section == "Home / Overview":
    st.markdown('<div class="section-header">A · Project &amp; Dataset Overview</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="info-box">'
        '<b>Objective.</b> Explore modelled PM2.5, PM10, gaseous pollutants and mineral dust across '
        '10 Pakistani cities, uncover the winter-smog / summer-monsoon seasonal cycle, quantify '
        'pollutant–weather relationships, examine IQR outliers and surface data-driven findings.<br><br>'
        f'<b>Dataset.</b> <i>Pakistan daily air quality (modelled, CAMS global) + weather</i> from '
        f'<a href="{dp.DATASET_URL}">junaid008/pak_air_quality</a> (CC BY 4.0). '
        f'{report["raw_rows"]:,} daily rows x {len(report["raw_columns"])} columns covering '
        f'{report["city_count"]} cities ({", ".join(dp.EXPECTED_CITIES)}) from '
        f'{report["date_min"][:10]} to {report["date_max"][:10]}. '
        'Every KPI, chart, table, CSV export and insight responds simultaneously to the sidebar filters.'
        '</div>',
        unsafe_allow_html=True,
    )

    c1, c2 = st.columns(2, gap="medium")
    with c1:
        st.markdown("**Dataset Coverage & Cleaning Summary**")
        summary_rows = [
            ("Original records", f"{report['raw_rows']:,}"),
            ("Cleaned records", f"{report['clean_rows']:,}"),
            ("Pakistani cities", f"{report['city_count']}"),
            ("Provinces / territories", f"{len(report['provinces'])}"),
            ("Date coverage", f"{report['date_min'][:10]} → {report['date_max'][:10]}"),
            ("Original columns", f"{len(report['raw_columns'])}"),
            ("Raw missing modelled/weather cells", f"{report['raw_missing_total']:,}"),
            ("Rows with CAMS outage (all pollutants missing)", f"{report['rows_with_missing_pollutants']:,}"),
            ("Exact duplicate rows removed", f"{report['exact_duplicate_rows_removed']:,}"),
            ("Conflicting city-date rows removed", f"{report['conflicting_city_date_rows_removed']:,}"),
            ("Invalid values set to NaN", f"{report['physically_invalid_total']:,}"),
            ("Cells imputed (none — gaps preserved)", f"{report['imputed_cells_total']:,}"),
            ("IQR-flagged PM2.5 outliers (retained)", f"{report['pm25_iqr_outlier_rows']:,}"),
        ]
        st.dataframe(pd.DataFrame(summary_rows, columns=["Metric", "Value"]), hide_index=True, width="stretch")
    with c2:
        st.markdown("**Missing Values in Raw Data (by column)**")
        miss = pd.DataFrame(
            [(k, v, f"{v / report['raw_rows'] * 100:.1f}%") for k, v in report["raw_missing_by_column"].items() if v > 0],
            columns=["Column", "Missing cells", "Share"],
        ).sort_values("Missing cells", ascending=False)
        st.dataframe(miss, hide_index=True, width="stretch")
        st.caption(
            "Cleaning policy: impossible values are set to NaN; the documented CAMS outage "
            "(2022-12-13 to 2022-12-16, 40 rows x 9 pollutant/AOD columns) and ERA5 boundary-layer-height "
            "nulls (1,830 cells) are preserved as NaN — no values are fabricated. Valid extreme smog days "
            "are never deleted; they are flagged with a city-wise 1.5xIQR rule for outlier analysis."
        )

    st.markdown("**Daily Records per Pakistani City**")
    city_counts = pd.DataFrame(
        sorted(report["city_rows"].items(), key=lambda x: -x[1]), columns=["City", "Daily records"]
    )
    st.dataframe(city_counts, hide_index=True, width="stretch")

    st.markdown('<div class="section-header">Quick Look — Core Charts</div>', unsafe_allow_html=True)
    with st.container(border=True):
        card("Proportional distribution of modelled pollution categories", "01 · PIE CHART")
        show_chart(charts.pie_pollution_categories(df))
    with st.container(border=True):
        card("Frequency distribution of modelled particulate concentrations", "02 · HISTOGRAM")
        show_chart(charts.histogram_pm25(df))
    with st.container(border=True):
        card("Aggregated modelled pollution trend over time", "03 · LINE CHART")
        show_chart(charts.line_pollution_trend(df, granularity="Monthly"))

# --------------------------------------------------------------------------- #
# B. POLLUTION ANALYSIS
# --------------------------------------------------------------------------- #
elif section == "Pollution Analysis":
    st.markdown('<div class="section-header">B · Pollution Composition &amp; City Comparisons</div>', unsafe_allow_html=True)

    with st.container(border=True):
        card("Proportional distribution of modelled PM2.5 pollution categories", "01 · PIE CHART")
        show_chart(charts.pie_pollution_categories(df))
    with st.container(border=True):
        card("Frequency of pollution categories and city coverage", "09 · COUNT PLOT")
        count_dim = st.selectbox("Count by", ["city", "Pollution Category", "province", "Season"], key="count_dim")
        show_chart(charts.countplot_categorical(df, count_dim))

    col1, col2 = st.columns([1, 1], gap="medium")
    with col1:
        with st.container(border=True):
            metric_hist = st.selectbox(
                "Histogram variable",
                ["pm2_5_ugm3", "pm10_ugm3", "pm2_5_max_ugm3", "dust_ugm3", "aod_550nm"],
                key="hist_metric",
            )
            card(f"Frequency distribution of {charts.DISPLAY_NAMES.get(metric_hist, metric_hist)}", "02 · HISTOGRAM")
            show_chart(charts.histogram_pm25(df, metric_hist))
    with col2:
        with st.container(border=True):
            card("Relationship between fine and coarse particulate matter", "05 · SCATTER PLOT")
            show_chart(charts.scatter_pm25_pm10(df))

    with st.container(border=True):
        card("CO, SO₂, NO₂ and mineral dust mean modelled concentrations by city (small multiples)", "GROUPED SMALL MULTIPLES")
        show_chart(charts.bar_multipollutant_cities(df))
        st.markdown("**Descriptive statistics — pollutants & weather (filtered data)**")
        st.dataframe(df[dp.NUMERIC_COLUMNS].describe().T.round(2), width="stretch")

    st.markdown('<div class="section-header">City-Wise Particulate Comparisons</div>', unsafe_allow_html=True)
    metric_city = st.selectbox(
        "Comparison metric",
        ["pm2_5_ugm3", "pm10_ugm3", "o3_ugm3", "no2_ugm3", "dust_ugm3", "boundary_layer_height_mean_m"],
        key="city_metric",
    )
    with st.container(border=True):
        card(f"Average {charts.DISPLAY_NAMES.get(metric_city, metric_city)} across 10 Pakistani cities", "04 · BAR CHART")
        show_chart(charts.bar_city_means(df, metric_city))
    with st.container(border=True):
        card(f"{charts.DISPLAY_NAMES.get(metric_city, metric_city)} spread, median and outliers by city", "06 · BOX PLOT")
        show_chart(charts.box_city_distribution(df, metric_city))
    with st.container(border=True):
        card(f"{charts.DISPLAY_NAMES.get(metric_city, metric_city)} probability density by city", "10 · VIOLIN PLOT")
        show_chart(charts.violin_pm25_by_city(df, metric_city))

# --------------------------------------------------------------------------- #
# C. TIME SERIES ANALYSIS
# --------------------------------------------------------------------------- #
elif section == "Time Series Analysis":
    st.markdown('<div class="section-header">C · Temporal Dynamics (Daily → Yearly)</div>', unsafe_allow_html=True)
    tcol1, tcol2 = st.columns([1, 1.5], gap="medium")
    with tcol1:
        granularity = st.selectbox("Aggregation frequency", ["Daily", "Weekly", "Monthly", "Yearly"], key="ts_gran")
    with tcol2:
        trend_metrics = st.multiselect(
            "Series to compare (≤5 recommended)",
            dp.MAIN_POLLUTANTS,
            default=["pm2_5_ugm3"],
            max_selections=5,
            key="ts_metrics",
        )

    with st.container(border=True):
        card(f"{granularity} mean modelled concentration trend", "03 · LINE CHART")
        show_chart(charts.line_pollution_trend(df, granularity=granularity, metrics=trend_metrics or ["pm2_5_ugm3"]))

    with st.container(border=True):
        card("Average annual seasonal cycle (winter smog vs summer monsoon)", "LINE CHART · MONTHLY PROFILE")
        show_chart(charts.line_monthly_seasonality(df))

    c1, c2 = st.columns(2, gap="medium")
    with c1:
        with st.container(border=True):
            card("Yearly mean modelled pollutant comparison", "GROUPED BAR CHART")
            show_chart(charts.bar_yearly_pollutants(df))
    with c2:
        with st.container(border=True):
            card("Seasonal distribution comparison across Pakistan seasons", "BOX PLOT · SEASONS")
            show_chart(charts.box_seasonal_comparison(df))

    cum_col1, cum_col2 = st.columns([1, 1.5], gap="medium")
    with cum_col1:
        cum_metric = st.selectbox("Cumulative metric", ["pm2_5_ugm3", "pm10_ugm3", "o3_ugm3"], key="cum_metric")
        cum_gran = st.selectbox("Cumulative bucket", ["Daily", "Weekly", "Monthly"], key="cum_gran")
    with cum_col2:
        with st.container(border=True):
            card(f"Cumulative {charts.DISPLAY_NAMES.get(cum_metric, cum_metric)} exposure over time", "08 · AREA CHART")
            show_chart(
                charts.area_cumulative_trend(df, cum_metric, cum_gran),
                "Cumulative sum of aggregated modelled concentration totals — an accumulated exposure index (not a measured dose).",
            )

# --------------------------------------------------------------------------- #
# D. STATISTICAL ANALYSIS
# --------------------------------------------------------------------------- #
elif section == "Statistical Analysis":
    st.markdown('<div class="section-header">D · Correlations, Distributions &amp; Outliers</div>', unsafe_allow_html=True)

    with st.container(border=True):
        card("Pearson correlation matrix of modelled pollutants & ERA5 weather", "07 · HEATMAP")
        show_chart(charts.heatmap_correlation(df))

    s1, s2 = st.columns([1.4, 1], gap="medium")
    with s1:
        with st.container(border=True):
            card("Descriptive statistics (filtered subset)", "PANDAS SUMMARY")
            stat_cols = st.multiselect(
                "Variables", dp.NUMERIC_COLUMNS,
                default=dp.MAIN_POLLUTANTS, key="stat_cols",
            )
            if stat_cols:
                st.dataframe(df[stat_cols].describe().T.round(3), width="stretch")
            st.caption("Skewness and excess kurtosis add distribution-shape detail beyond mean / quartiles.")
            if stat_cols:
                st.dataframe(
                    pd.DataFrame({
                        "skewness": df[stat_cols].skew(),
                        "kurtosis": df[stat_cols].kurt(),
                    }).round(3),
                    width="stretch",
                )
    with s2:
        with st.container(border=True):
            card("IQR outlier counts by city (1.5 × IQR, retained)", "OUTLIER ANALYSIS")
            if "pm2_5_outlier" in df:
                out_tbl = (
                    df.groupby("city")
                    .agg(PM25_outliers=("pm2_5_outlier", "sum"),
                         PM25_max=("pm2_5_ugm3", "max"),
                         PM25_q3=("pm2_5_ugm3", lambda s: s.quantile(0.75)))
                    .sort_values("PM25_outliers", ascending=False)
                    .round(1)
                )
                st.dataframe(out_tbl, width="stretch")
                st.caption("Every outlier is retained: severe winter smog episodes are genuine modelled observations, not data errors to delete.")

    with st.container(border=True):
        card("Box plot comparison highlighting statistical outliers", "06 · BOX PLOT")
        show_chart(charts.box_city_distribution(df, "pm2_5_ugm3"))

    st.markdown('<div class="section-header">Modelled Pollutants vs Reanalysis Weather</div>', unsafe_allow_html=True)
    w1, w2 = st.columns([1, 1.3], gap="medium")
    with w1:
        weather_x = st.selectbox(
            "Weather variable",
            ["temp_max_c", "temp_min_c", "boundary_layer_height_mean_m",
             "wind_speed_max_kmh", "rel_humidity_mean_pct", "precip_mm"],
            key="weather_x",
        )
        with st.container(border=True):
            card(f"{charts.DISPLAY_NAMES.get(weather_x, weather_x)} relationship with PM2.5", "SCATTER PLOT + TREND")
            show_chart(charts.scatter_weather_relationship(df, weather_x, "pm2_5_ugm3"))
    with w2:
        with st.container(border=True):
            card("Weather × modelled pollutant correlation matrix", "HEATMAP")
            show_chart(charts.heatmap_weather_correlations(df))

# --------------------------------------------------------------------------- #
# E. DATA EXPLORER
# --------------------------------------------------------------------------- #
elif section == "Data Explorer":
    st.markdown('<div class="section-header">E · Interactive Data Explorer</div>', unsafe_allow_html=True)
    st.markdown(
        f"Showing <b>{len(df):,}</b> filtered records out of <b>{len(full_df):,}</b> cleaned records. "
        "Use the sidebar search, date range, category, city and numerical range filters to narrow rows, "
        "then download the exact filtered subset as CSV."
    )
    default_cols = [
        "Date", "city", "province", "pm2_5_ugm3", "pm10_ugm3", "no2_ugm3", "o3_ugm3",
        "so2_ugm3", "co_ugm3", "dust_ugm3", "aod_550nm", "temp_max_c", "temp_min_c",
        "precip_mm", "wind_speed_max_kmh", "rel_humidity_mean_pct",
        "boundary_layer_height_mean_m", "Pollution Category", "Season",
    ]
    chosen = st.multiselect("Columns to display", list(df.columns), default=[c for c in default_cols if c in df.columns])
    st.dataframe(
        df[chosen].reset_index(drop=True) if chosen else df.reset_index(drop=True),
        width="stretch", height=480,
    )
    dcol1, dcol2 = st.columns([1, 1], gap="medium")
    with dcol1:
        csv_data = df.to_csv(index=False).encode("utf-8")
        st.download_button(
            "Download Filtered Data as CSV",
            data=csv_data,
            file_name="pak_air_quality_filtered.csv",
            mime="text/csv",
            width="stretch",
            disabled=df.empty,
        )
    with dcol2:
        st.markdown("**Filtered missing-value summary (raw observations)**")
        miss_filtered = pd.DataFrame({
            "Column": dp.NUMERIC_COLUMNS,
            "Missing": [int(df[c].isna().sum()) for c in dp.NUMERIC_COLUMNS],
        })
        st.dataframe(miss_filtered, hide_index=True, width="stretch")

# --------------------------------------------------------------------------- #
# F. INSIGHTS AND FINDINGS
# --------------------------------------------------------------------------- #
elif section == "Insights & Findings":
    st.markdown('<div class="section-header">F · Automatically Computed Findings</div>', unsafe_allow_html=True)
    st.markdown(
        "Every finding below is calculated directly from the active filtered DataFrame — no values are hardcoded. "
        "Changing any sidebar filter recomputes these insights alongside every chart and KPI. "
        "All pollutant figures are modelled CAMS values, not ground-station measurements."
    )
    insights = dp.compute_insights(df, report)
    i1, i2 = st.columns(2, gap="medium")
    for idx, item in enumerate(insights):
        with (i1 if idx % 2 == 0 else i2):
            st.markdown(
                '<div class="insight-card">'
                f'<div class="insight-title">{item["title"]}</div>'
                f'<div class="insight-value">{item["value"]}</div>'
                f'<div class="insight-detail">{item["detail"]}</div>'
                '</div>',
                unsafe_allow_html=True,
            )
    with st.expander("Methodology, data caveats & attribution"):
        st.markdown(
            "- **Data provenance & disclosure.** Pollutants are daily means of CAMS global atmospheric "
            "composition forecasts (ECMWF / Copernicus, ~40–45 km resolution) sampled at the nearest "
            "grid cell for each city via the Open-Meteo Air Quality API; weather is ERA5 / ERA5-Land "
            "reanalysis via the Open-Meteo Historical Weather API. **No ground monitoring stations are "
            "involved**, so absolute concentrations (particularly extreme smog peaks over the "
            "Indo-Gangetic Plain) may be underestimated.\n"
            "- **Pakistan cities.** Lahore, Karachi, Islamabad, Peshawar, Faisalabad, Multan, Quetta, "
            "Gujranwala, Rawalpindi and Hyderabad (Sindh), daily 2022-08-05 → 2025-12-31, "
            "1,245 days per city = 12,450 records × 25 original columns.\n"
            "- **Pollution categories.** Good (≤35 µg/m³) aligns with the Pakistan NEQS 24-hour PM2.5 "
            "limit; Moderate (35–75), Sensitive (75–115), Unhealthy (115–150) and Hazardous (>150) are "
            "WHO/AQI-style EDA bands, merged into five readable slices for the pie chart.\n"
            "- **Pakistan seasons.** Winter (Dec–Feb), Spring (Mar–May), Summer / Monsoon (Jun–Sep), "
            "Autumn / Post-Monsoon (Oct–Nov).\n"
            "- **Cleaning.** Schema validated against the 25 real columns; invalid dates dropped "
            "(0 here); exact and city-date duplicates removed (0 here); physically impossible values "
            "set to NaN (0 here). Documented source gaps are **not imputed**: 40 daily rows × 9 CAMS "
            "columns (2022-12-13 to 2022-12-16 outage) and 1,830 boundary-layer-height cells "
            "(2024-01-01 to 2024-07-01) remain NaN, for 2,190 raw missing cells total.\n"
            "- **Outliers.** Detected with a city-wise 1.5×IQR rule and retained so genuine modelled "
            "smog episodes are not discarded.\n"
            "- **Known caveats.** Islamabad and Rawalpindi share a CAMS grid cell (identical modelled "
            "pollutants); CO may have a source-resolution discontinuity around 2024-10-26; correlations "
            "are Pearson coefficients on filtered records; trends use time-based resampling.\n"
            "- **Attribution.** CAMS / ECMWF & Copernicus C3S (ERA5, ERA5-Land), GeoNames coordinates, "
            "Open-Meteo (CC BY 4.0), packaged by pakdata (CC BY 4.0)."
        )

st.markdown(
    '<div style="color:#7A8A9A;font-size:11px;margin-top:24px;border-top:1px solid #DCE5ED;padding-top:10px;">'
    'Pakistan Air Quality &amp; Environmental Analytics Dashboard · '
    'Data: junaid008/pak_air_quality (CAMS global modelled air quality + ERA5 weather, CC BY 4.0) · '
    'Built with Pandas, NumPy, Matplotlib, Seaborn &amp; Streamlit'
    '</div>',
    unsafe_allow_html=True,
)
