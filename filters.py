"""Interactive, interconnected dashboard filters.

All filters are applied through ``apply_filters`` to produce ONE common filtered
DataFrame that drives every KPI, chart, table and insight on the dashboard.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date

import pandas as pd
import streamlit as st

from data_processing import (
    CITY_COLUMN,
    NUMERIC_COLUMNS,
    POLLUTION_LABELS,
    PROVINCE_COLUMN,
)

SLIDER_METRICS = [
    "pm2_5_ugm3", "pm10_ugm3", "pm2_5_max_ugm3", "co_ugm3", "so2_ugm3",
    "no2_ugm3", "o3_ugm3", "dust_ugm3", "temp_max_c", "rel_humidity_mean_pct",
]
SEARCH_TEXT_COLUMNS = [
    CITY_COLUMN, PROVINCE_COLUMN, "Pollution Category",
    "Season", "YearMonth", "DayOfWeek",
]


@dataclass
class FilterState:
    date_start: date
    date_end: date
    categories: list[str] = field(default_factory=list)
    cities: list[str] = field(default_factory=list)
    metric: str = "pm2_5_ugm3"
    metric_min: float = 0.0
    metric_max: float = 0.0
    search_text: str = ""


def _key(name: str, version: int) -> str:
    return f"pak_aq_{name}_v{version}"


def render_sidebar_filters(df: pd.DataFrame) -> FilterState:
    """Render all six required filter controls in the sidebar; return their state."""
    version = st.session_state.get("pak_aq_filter_version", 0)

    st.markdown(
        '<div class="sidebar-section-title">DASHBOARD FILTERS</div>',
        unsafe_allow_html=True,
    )
    if st.button(
        "Reset / Clear All Filters",
        key=_key("reset", version),
        width="stretch",
        help="Restore every filter to its default value",
    ):
        st.session_state["pak_aq_filter_version"] = version + 1
        st.rerun()

    min_date = df["Date"].min().date()
    max_date = df["Date"].max().date()
    cities = sorted(df[CITY_COLUMN].dropna().unique().tolist())
    categories = [c for c in POLLUTION_LABELS if c in set(df["Pollution Category"].dropna())]

    date_value = st.date_input(
        "Date / Time Range",
        value=(min_date, max_date),
        min_value=min_date,
        max_value=max_date,
        key=_key("date", version),
        help="Restrict all charts, KPIs and insights to this date window",
    )
    if isinstance(date_value, (list, tuple)) and len(date_value) == 2:
        start_date, end_date = date_value
    else:
        start_date, end_date = min_date, max_date
    if start_date > end_date:
        start_date, end_date = end_date, start_date

    category_selection = st.multiselect(
        "Category Filter — Pollution Level",
        options=categories,
        default=categories,
        key=_key("category", version),
        help="Select one or more modelled PM2.5 pollution categories",
    )

    city_selection = st.multiselect(
        "Multi-Select Filter — Pakistani Cities",
        options=cities,
        default=cities,
        key=_key("cities", version),
        help="Pick any combination of the 10 Pakistani cities",
    )

    metric = st.selectbox(
        "Numerical Range — Variable",
        options=SLIDER_METRICS,
        index=0,
        key=_key("metric", version),
    )
    series = df[metric].dropna()
    low = float(series.min()) if len(series) else 0.0
    high = float(series.max()) if len(series) else 1.0
    if high <= low:
        high = low + 1.0
    step = 1.0 if (high - low) > 20 else 0.1
    numeric_range = st.slider(
        f"Numerical Range — {metric}",
        min_value=low,
        max_value=high,
        value=(low, high),
        step=step,
        format="%.1f",
        key=_key("range", version),
        help="Filter daily city records whose selected variable falls within this range",
    )

    search_text = st.text_input(
        "Search / Text Filter",
        value="",
        placeholder="City, province, season, date or value (e.g. Lahore)",
        key=_key("search", version),
        help="Keyword search across city, province, category, season, date and numeric values",
    )

    return FilterState(
        date_start=start_date,
        date_end=end_date,
        categories=category_selection,
        cities=city_selection,
        metric=metric,
        metric_min=float(numeric_range[0]),
        metric_max=float(numeric_range[1]),
        search_text=search_text,
    )


def apply_filters(df: pd.DataFrame, state: FilterState) -> pd.DataFrame:
    """Apply all filters conjunctively to produce the shared filtered DataFrame."""
    out = df.loc[
        (df["Date"] >= pd.Timestamp(state.date_start))
        & (df["Date"] <= pd.Timestamp(state.date_end))
    ]

    available_categories = [
        c for c in POLLUTION_LABELS if c in out["Pollution Category"].dropna().unique()
    ]
    # Only narrow by category when a subset is selected; selecting all categories
    # keeps uncategorized (missing PM2.5) rows so default KPIs equal the full dataset.
    if state.categories and len(state.categories) < len(available_categories):
        out = out.loc[out["Pollution Category"].isin(state.categories)]
    elif not state.categories:
        return out.iloc[0:0]

    if state.cities:
        out = out.loc[out[CITY_COLUMN].isin(state.cities)]
    else:
        return out.iloc[0:0]

    if state.metric in out.columns:
        series = out[state.metric].dropna()
        low, high = (float(series.min()), float(series.max())) if len(series) else (0.0, 0.0)
        # Skip when the slider spans the entire observed range so NaN rows remain
        # visible under default filters (KPIs then equal the full dataset).
        if not (state.metric_min <= low and state.metric_max >= high):
            out = out.loc[out[state.metric].between(state.metric_min, state.metric_max, inclusive="both")]

    query = state.search_text.strip().lower()
    if query:
        mask = pd.Series(False, index=out.index)
        for col in SEARCH_TEXT_COLUMNS:
            if col in out.columns:
                mask |= out[col].astype(str).str.lower().str.contains(query, regex=False, na=False)
        if "DateTime" in out.columns:
            mask |= out["DateTime"].dt.strftime("%Y-%m-%d").str.contains(query, regex=False, na=False)
        # Allow searching an actual modelled value (e.g. "150" for PM2.5 ~ 150).
        try:
            numeric_query = float(query)
            tolerance = max(0.5, abs(numeric_query) * 0.005)
            for col in NUMERIC_COLUMNS:
                if col in out.columns:
                    mask |= (out[col] - numeric_query).abs().le(tolerance).fillna(False)
        except ValueError:
            pass
        out = out.loc[mask]

    return out


def active_filter_chips(state: FilterState, total_rows: int, filtered_rows: int) -> list[str]:
    """Human-readable summary badges describing the active filter state."""
    chips = [
        f"Dates: {state.date_start} → {state.date_end}",
        f"Categories: {len(state.categories)}/5",
        f"Cities: {len(state.cities)}/10",
        f"{state.metric}: {state.metric_min:.1f} – {state.metric_max:.1f}",
    ]
    if state.search_text.strip():
        chips.append(f'Search: "{state.search_text.strip()}"')
    chips.append(f"Records: {filtered_rows:,} / {total_rows:,}")
    return chips
