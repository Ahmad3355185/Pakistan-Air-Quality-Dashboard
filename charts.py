"""Matplotlib & Seaborn chart library for the Pakistan Air Quality Dashboard.

Every function takes the single common filtered DataFrame and returns a
Matplotlib ``Figure`` with a descriptive title, labelled axes, consistent
navy / white / green styling, legends where useful, and readable typography.
All pollutant readings are modelled CAMS global forecasts (not station
measurements); this is disclosed on the dashboard and in the README.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import matplotlib.dates as mdates
import numpy as np
import pandas as pd
import seaborn as sns

from data_processing import (
    CATEGORY_COLORS,
    CITY_COLUMN,
    MAIN_POLLUTANTS,
    POLLUTANT_COLUMNS,
    POLLUTION_LABELS,
    PROVINCE_COLUMN,
    SEASON_ORDER,
    THEME,
    WEATHER_COLUMNS,
)

# --------------------------------------------------------------------------- #
# Consistent visual theme
# --------------------------------------------------------------------------- #
sns.set_theme(style="whitegrid", font="DejaVu Sans")
plt.rcParams.update({
    "figure.facecolor": "#FFFFFF",
    "axes.facecolor": "#FFFFFF",
    "axes.edgecolor": "#D5DEE6",
    "axes.grid": True,
    "grid.color": "#E8EEF3",
    "grid.linewidth": 0.7,
    "grid.alpha": 1.0,
    "text.color": THEME["navy"],
    "axes.labelcolor": THEME["navy_mid"],
    "xtick.color": THEME["slate"],
    "ytick.color": THEME["slate"],
    "axes.titlesize": 13,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.5,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 9,
    "legend.frameon": False,
    "figure.dpi": 110,
    "savefig.dpi": 110,
})

DISPLAY_NAMES = {
    "pm2_5_ugm3": "PM2.5",
    "pm2_5_max_ugm3": "PM2.5 (daily max)",
    "pm10_ugm3": "PM10",
    "no2_ugm3": "NO2",
    "o3_ugm3": "O3",
    "so2_ugm3": "SO2",
    "co_ugm3": "CO",
    "dust_ugm3": "Mineral Dust",
    "aod_550nm": "AOD 550 nm",
    "temp_max_c": "Max Temperature",
    "temp_min_c": "Min Temperature",
    "Temp_Mean_C": "Mean Temperature",
    "precip_mm": "Precipitation",
    "wind_speed_max_kmh": "Max Wind Speed",
    "rel_humidity_mean_pct": "Mean Relative Humidity",
    "boundary_layer_height_mean_m": "Boundary Layer Height",
    "wind_direction_dominant_deg": "Dominant Wind Direction",
}
UNITS = {
    **{c: "µg/m³" for c in POLLUTANT_COLUMNS},
    "aod_550nm": "index",
    "temp_max_c": "°C", "temp_min_c": "°C", "Temp_Mean_C": "°C",
    "precip_mm": "mm", "wind_speed_max_kmh": "km/h",
    "rel_humidity_mean_pct": "%", "boundary_layer_height_mean_m": "m",
    "wind_direction_dominant_deg": "degrees",
}
CORR_COLUMNS = MAIN_POLLUTANTS + WEATHER_COLUMNS + ["dust_ugm3", "aod_550nm"]
FREQ_MAP = {"Daily": "D", "Weekly": "W", "Monthly": "MS", "Yearly": "YS"}
COUNT_COLUMNS = [CITY_COLUMN, PROVINCE_COLUMN, "Pollution Category", "Season", "Year", "DayOfWeek"]
# The full Pakistan dataset has 12,450 rows, so no sampling is needed; caps
# remain as a safeguard if a user uploads a larger compatible file.
SCATTER_SAMPLE = 20_000
GROUP_SAMPLE = 5_000


def _label(metric: str) -> str:
    name = DISPLAY_NAMES.get(metric, metric)
    unit = UNITS.get(metric)
    return f"{name} ({unit})" if unit else name


def _new_fig(figsize: tuple[float, float] = (10.5, 4.8)):
    fig, ax = plt.subplots(figsize=figsize)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    return fig, ax


def _empty_fig(message: str = "No records match the active filters."):
    fig, ax = _new_fig((8, 3.2))
    ax.axis("off")
    ax.text(
        0.5, 0.5, message,
        ha="center", va="center", fontsize=12, color=THEME["slate"],
        bbox={"boxstyle": "round,pad=0.6", "facecolor": "#F4F7FA", "edgecolor": "#D5DEE6"},
    )
    fig.tight_layout()
    return fig


def _finish(fig, ax, title: str, xlabel: str | None = None, ylabel: str | None = None,
            legend: bool = False, legend_loc: str = "best") -> plt.Figure:
    ax.set_title(title, color=THEME["navy"], pad=12, loc="left")
    if xlabel is not None:
        ax.set_xlabel(xlabel, color=THEME["navy_mid"], labelpad=8)
    if ylabel is not None:
        ax.set_ylabel(ylabel, color=THEME["navy_mid"], labelpad=8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(axis="both", length=3, color="#D5DEE6")
    if legend and ax.get_legend_handles_labels()[0]:
        leg = ax.legend(loc=legend_loc, frameon=True, facecolor="white",
                        edgecolor="#D5DEE6", borderpad=0.6)
        for text in leg.get_texts():
            text.set_color(THEME["navy_mid"])
    fig.tight_layout()
    return fig


def _sample(df: pd.DataFrame, n: int, seed: int = 42) -> pd.DataFrame:
    return df if len(df) <= n else df.sample(n=n, random_state=seed)


def _sample_per_group(df: pd.DataFrame, group: str, n: int, seed: int = 42) -> pd.DataFrame:
    if len(df) <= n * max(1, df[group].nunique()):
        return df
    parts = [
        part if len(part) <= n else part.sample(n=n, random_state=seed)
        for _, part in df.groupby(group, observed=True)
    ]
    return pd.concat(parts, ignore_index=True)


def _resample_mean(df: pd.DataFrame, freq: str, metrics: list[str]) -> pd.DataFrame:
    tmp = df[["DateTime"] + metrics].dropna(subset=["DateTime"]).set_index("DateTime")
    return tmp[metrics].resample(freq).mean().dropna(how="all")


# --------------------------------------------------------------------------- #
# 1. PIE CHART — part-to-whole pollution category composition
# --------------------------------------------------------------------------- #
def pie_pollution_categories(df: pd.DataFrame) -> plt.Figure:
    counts = df["Pollution Category"].value_counts()
    order = [c for c in POLLUTION_LABELS if c in counts.index]
    if not order:
        return _empty_fig()
    values = counts.reindex(order)
    colors = [CATEGORY_COLORS[POLLUTION_LABELS.index(c)] for c in order]

    fig, ax = _new_fig((9.5, 4.9))
    wedges, _, autotexts = ax.pie(
        values,
        colors=colors,
        startangle=140,
        autopct=lambda pct: f"{pct:.1f}%" if pct >= 3 else "",
        pctdistance=0.74,
        wedgeprops={"edgecolor": "white", "linewidth": 1.6},
        textprops={"color": "white", "fontsize": 9, "fontweight": "bold"},
    )
    for t in autotexts:
        t.set_color("white")

    legend_labels = [
        f"{cat}: {int(values[cat]):,} ({values[cat] / values.sum() * 100:.1f}%)"
        for cat in order
    ]
    ax.legend(
        wedges, legend_labels,
        title="Modelled PM2.5 Pollution Category",
        loc="center left", bbox_to_anchor=(1.02, 0.5),
        frameon=False, title_fontsize=10, fontsize=9.5,
    )
    ax.set_title(
        f"1 · PIE CHART — Pollution Category Composition ({len(df):,} records)",
        color=THEME["navy"], pad=14, loc="left", fontsize=12.5, fontweight="bold",
    )
    ax.text(
        0, -1.28,
        "Share of daily city records by modelled CAMS PM2.5 (Pakistan NEQS 35 µg/m³ Good band)",
        ha="center", va="center", fontsize=9.5, color=THEME["slate"],
    )
    ax.set_aspect("equal")
    fig.subplots_adjust(left=0.02, right=0.68, top=0.88, bottom=0.12)
    return fig


# --------------------------------------------------------------------------- #
# 2. HISTOGRAM — PM2.5 / pollutant frequency distribution
# --------------------------------------------------------------------------- #
def histogram_pm25(df: pd.DataFrame, metric: str = "pm2_5_ugm3") -> plt.Figure:
    data = df[metric].dropna()
    if data.empty:
        return _empty_fig()
    fig, ax = _new_fig()
    ax.hist(data, bins=55, color=THEME["accent"], edgecolor="white", linewidth=0.5,
            alpha=0.9, label=f"{DISPLAY_NAMES.get(metric, metric)} frequency")
    mean, median = float(data.mean()), float(data.median())
    ax.axvline(median, color=THEME["navy"], linestyle="--", linewidth=1.8, label=f"Median: {median:.1f}")
    ax.axvline(mean, color=THEME["amber"], linestyle="-", linewidth=1.8, label=f"Mean: {mean:.1f}")
    return _finish(
        fig, ax,
        f"2 · HISTOGRAM — {DISPLAY_NAMES.get(metric, metric)} Frequency Distribution",
        _label(metric),
        "Number of Daily City Observations",
        legend=True,
    )


# --------------------------------------------------------------------------- #
# 3. LINE CHART — pollution trend over time
# --------------------------------------------------------------------------- #
def line_pollution_trend(df: pd.DataFrame, granularity: str = "Monthly",
                         metrics: list[str] | None = None) -> plt.Figure:
    metrics = metrics or ["pm2_5_ugm3"]
    freq = FREQ_MAP.get(granularity, "MS")
    grouped = _resample_mean(df, freq, metrics)
    if grouped.empty:
        return _empty_fig()
    fig, ax = _new_fig()
    colors = [THEME["navy"], THEME["accent"], THEME["amber"], THEME["coral"], THEME["plum"]]
    for i, col in enumerate(metrics):
        ax.plot(grouped.index, grouped[col], linewidth=1.8,
                color=colors[i % len(colors)], label=DISPLAY_NAMES.get(col, col))
    ax.xaxis.set_major_locator(mdates.AutoDateLocator(minticks=5, maxticks=10))
    ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(ax.xaxis.get_major_locator()))
    return _finish(
        fig, ax,
        f"3 · LINE CHART — {granularity} Modelled Pollution Trend "
        f"({', '.join(DISPLAY_NAMES.get(m, m) for m in metrics)})",
        "Date", f"Mean Concentration ({'µg/m³' if all(m in POLLUTANT_COLUMNS for m in metrics) else 'value'})",
        legend=len(metrics) > 1,
    )


def line_monthly_seasonality(df: pd.DataFrame, metric: str = "pm2_5_ugm3") -> plt.Figure:
    """Average annual cycle across calendar months (winter smog vs monsoon)."""
    monthly = df.groupby("Month")[metric].mean().dropna()
    if monthly.empty:
        return _empty_fig()
    fig, ax = _new_fig((10.5, 4.2))
    month_labels = [pd.Timestamp(year=2024, month=int(m), day=1).month_name()[:3] for m in monthly.index]
    ax.axvspan(10.5, 12.5, color="#FCE9E4", alpha=0.7, label="Winter smog / post-monsoon")
    ax.axvspan(5.5, 8.5, color="#E6F4EE", alpha=0.7, label="Summer monsoon")
    ax.plot(month_labels, monthly.values, color=THEME["navy"], marker="o", markersize=5,
            linewidth=2.0, label=f"Mean {DISPLAY_NAMES.get(metric, metric)}")
    ax.fill_between(month_labels, monthly.values, color=THEME["accent"], alpha=0.18)
    return _finish(
        fig, ax,
        f"Annual Seasonal Cycle — Mean {DISPLAY_NAMES.get(metric, metric)} by Month",
        "Calendar Month", f"Mean {DISPLAY_NAMES.get(metric, metric)} ({UNITS.get(metric, '')})",
        legend=True, legend_loc="upper left",
    )


# --------------------------------------------------------------------------- #
# 4. BAR CHART — city-wise average pollution comparison
# --------------------------------------------------------------------------- #
def bar_city_means(df: pd.DataFrame, metric: str = "pm2_5_ugm3") -> plt.Figure:
    means = df.groupby(CITY_COLUMN)[metric].mean().dropna().sort_values(ascending=False)
    if means.empty:
        return _empty_fig()
    fig, ax = _new_fig((10.5, 5.6))
    colors = [THEME["navy"] if i == 0 else THEME["accent"] for i in range(len(means))]
    bars = ax.barh(means.index[::-1], means.values[::-1], color=colors[::-1],
                   height=0.68, edgecolor="white")
    ax.bar_label(bars, fmt="%.1f", padding=4, fontsize=8.5, color=THEME["navy_mid"])
    ax.set_xlim(0, float(means.max()) * 1.16)
    ax.grid(axis="y", visible=False)
    ax.legend(
        [plt.Rectangle((0, 0), 1, 1, color=THEME["navy"]),
         plt.Rectangle((0, 0), 1, 1, color=THEME["accent"])],
        ["Highest mean", "Other cities"],
        loc="lower right", frameon=True, facecolor="white", edgecolor="#D5DEE6",
    )
    return _finish(
        fig, ax,
        f"4 · BAR CHART — Average {DISPLAY_NAMES.get(metric, metric)} Across Pakistani Cities",
        _label(metric), "Pakistani City",
    )


def bar_yearly_pollutants(df: pd.DataFrame) -> plt.Figure:
    metrics = ["pm2_5_ugm3", "pm10_ugm3", "so2_ugm3", "no2_ugm3", "o3_ugm3"]
    yearly = df.groupby("Year")[metrics].mean().dropna()
    if yearly.empty:
        return _empty_fig()
    fig, ax = _new_fig((10.5, 4.8))
    x = np.arange(len(yearly.index))
    width = 0.15
    colors = [THEME["navy"], THEME["accent"], THEME["teal"], THEME["amber"], THEME["coral"]]
    for i, col in enumerate(metrics):
        ax.bar(x + (i - 2) * width, yearly[col], width=width, color=colors[i],
               label=DISPLAY_NAMES[col], edgecolor="white")
    ax.set_xticks(x)
    ax.set_xticklabels([str(y) for y in yearly.index])
    return _finish(
        fig, ax,
        f"Yearly Mean Modelled Pollutant Concentrations ({yearly.index.min()}–{yearly.index.max()})",
        "Year", "Mean Concentration (µg/m³)", legend=True,
    )


def bar_multipollutant_cities(df: pd.DataFrame) -> plt.Figure:
    """Small multiples (2x2) for CO, SO2, NO2 and dust averages by city."""
    metrics = ["co_ugm3", "so2_ugm3", "no2_ugm3", "dust_ugm3"]
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.8))
    fig.patch.set_facecolor("white")
    for ax, metric in zip(axes.flat, metrics):
        means = df.groupby(CITY_COLUMN)[metric].mean().dropna().sort_values(ascending=False)
        ax.set_facecolor("white")
        if means.empty:
            ax.axis("off")
            continue
        ax.barh(means.index[::-1], means.values[::-1], color=THEME["accent"],
                height=0.7, edgecolor="white")
        ax.set_title(f"Mean {DISPLAY_NAMES[metric]} ({UNITS[metric]})",
                     color=THEME["navy"], fontsize=11, fontweight="bold", loc="left")
        ax.set_xlabel(_label(metric), fontsize=9, color=THEME["navy_mid"])
        ax.grid(axis="y", visible=False)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.set_xlim(0, float(means.max()) * 1.12)
    axes[0, 0].set_ylabel("Pakistani City", fontsize=9.5, color=THEME["navy_mid"])
    axes[1, 0].set_ylabel("Pakistani City", fontsize=9.5, color=THEME["navy_mid"])
    fig.suptitle("CO, SO₂, NO₂ & Mineral Dust — Mean Modelled Concentration by City (Small Multiples)",
                 fontsize=13, fontweight="bold", color=THEME["navy"], x=0.03, ha="left", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.965])
    return fig


# --------------------------------------------------------------------------- #
# 5. SCATTER PLOT — PM2.5 vs PM10 relationship
# --------------------------------------------------------------------------- #
def scatter_pm25_pm10(df: pd.DataFrame, x: str = "pm2_5_ugm3", y: str = "pm10_ugm3") -> plt.Figure:
    subset = df[[x, y, "Pollution Category"]].dropna()
    if subset.empty:
        return _empty_fig()
    sample = _sample(subset, SCATTER_SAMPLE)
    fig, ax = _new_fig((10.5, 5.2))
    order = [c for c in POLLUTION_LABELS if c in sample["Pollution Category"].unique()]
    for cat in order:
        part = sample.loc[sample["Pollution Category"] == cat]
        ax.scatter(part[x], part[y], s=10, alpha=0.42, edgecolors="none",
                   color=CATEGORY_COLORS[POLLUTION_LABELS.index(cat)], label=cat)
    r = float(subset[x].corr(subset[y])) if len(subset) > 2 else float("nan")
    ax.text(
        0.98, 0.94,
        f"Pearson r = {r:.3f}\nPlotted: {len(sample):,} of {len(subset):,} records",
        transform=ax.transAxes, ha="right", va="top", fontsize=9,
        color=THEME["navy"],
        bbox={"boxstyle": "round,pad=0.45", "facecolor": "white", "edgecolor": "#D5DEE6", "alpha": 0.95},
    )
    return _finish(
        fig, ax,
        f"5 · SCATTER PLOT — {DISPLAY_NAMES.get(x, x)} vs {DISPLAY_NAMES.get(y, y)} Relationship",
        _label(x), _label(y), legend=True, legend_loc="upper left",
    )


def scatter_weather_relationship(df: pd.DataFrame, x: str = "temp_max_c",
                                 y: str = "pm2_5_ugm3") -> plt.Figure:
    subset = df[[x, y]].dropna()
    if len(subset) < 3:
        return _empty_fig()
    sample = _sample(subset, SCATTER_SAMPLE)
    fig, ax = _new_fig((10.5, 4.8))
    ax.scatter(sample[x], sample[y], s=10, alpha=0.38, color=THEME["accent"],
               edgecolors="none", label="Daily city observations")
    slope, intercept = np.polyfit(sample[x].to_numpy(), sample[y].to_numpy(), 1)
    xs = np.linspace(float(sample[x].min()), float(sample[x].max()), 100)
    ax.plot(xs, slope * xs + intercept, color=THEME["navy"], linewidth=2.0, label="Linear trend")
    r = float(subset[x].corr(subset[y]))
    ax.text(
        0.98, 0.94, f"r = {r:+.3f}\n{len(sample):,} daily city points",
        transform=ax.transAxes, ha="right", va="top", fontsize=9, color=THEME["navy"],
        bbox={"boxstyle": "round,pad=0.45", "facecolor": "white", "edgecolor": "#D5DEE6", "alpha": 0.95},
    )
    return _finish(
        fig, ax,
        f"Weather–Pollution Relationship — {DISPLAY_NAMES.get(x, x)} vs {DISPLAY_NAMES.get(y, y)}",
        _label(x), _label(y), legend=True, legend_loc="upper left",
    )


# --------------------------------------------------------------------------- #
# 6. BOX PLOT — spread, median and outliers across cities
# --------------------------------------------------------------------------- #
def box_city_distribution(df: pd.DataFrame, metric: str = "pm2_5_ugm3") -> plt.Figure:
    subset = _sample_per_group(df[[CITY_COLUMN, metric]].dropna(), CITY_COLUMN, GROUP_SAMPLE)
    if subset.empty:
        return _empty_fig()
    order = subset.groupby(CITY_COLUMN)[metric].median().sort_values(ascending=False).index.tolist()
    fig, ax = _new_fig((10.5, 5.6))
    sns.boxplot(
        data=subset, x=metric, y=CITY_COLUMN, order=order,
        color=THEME["accent"], orient="h", width=0.62, fliersize=1.6, linewidth=0.8,
        boxprops={"alpha": 0.82},
        flierprops={"marker": "o", "markerfacecolor": THEME["coral"],
                    "markeredgecolor": THEME["coral"], "alpha": 0.28},
        medianprops={"color": THEME["navy"], "linewidth": 1.6},
        whiskerprops={"color": THEME["slate"]},
        capprops={"color": THEME["slate"]},
        ax=ax,
    )
    ax.grid(axis="y", visible=False)
    n_out = int(df["pm2_5_outlier"].sum()) if metric == "pm2_5_ugm3" and "pm2_5_outlier" in df else 0
    return _finish(
        fig, ax,
        f"6 · BOX PLOT — {DISPLAY_NAMES.get(metric, metric)} Distribution & Outliers by City"
        + (f" ({n_out:,} IQR-flagged PM2.5 records)" if n_out else ""),
        _label(metric), "Pakistani City",
    )


def box_seasonal_comparison(df: pd.DataFrame, metric: str = "pm2_5_ugm3") -> plt.Figure:
    subset = df[df["Season"].isin(SEASON_ORDER)][["Season", metric]].dropna()
    if subset.empty:
        return _empty_fig()
    fig, ax = _new_fig((10.5, 4.8))
    sns.boxplot(
        data=subset, x="Season", y=metric,
        order=[s for s in SEASON_ORDER if s in subset["Season"].unique()],
        color=THEME["accent"], width=0.55, linewidth=1.0,
        boxprops={"alpha": 0.82},
        flierprops={"marker": "o", "markerfacecolor": THEME["coral"],
                    "markeredgecolor": THEME["coral"], "alpha": 0.18, "markersize": 2},
        medianprops={"color": THEME["navy"], "linewidth": 1.8},
        ax=ax,
    )
    return _finish(
        fig, ax,
        f"Seasonal Comparison — {DISPLAY_NAMES.get(metric, metric)} Across Pakistan Seasons",
        "Pakistan Season", _label(metric),
    )


# --------------------------------------------------------------------------- #
# 7. HEATMAP — correlation matrix of numerical variables
# --------------------------------------------------------------------------- #
def _theme_diverging_cmap():
    return mcolors.LinearSegmentedColormap.from_list(
        "navy_green", [THEME["navy"], "#DCE7ED", "#F7FAF9", "#8FD3BC", THEME["accent"]]
    )


def heatmap_correlation(df: pd.DataFrame) -> plt.Figure:
    cols = [c for c in CORR_COLUMNS if c in df.columns]
    corr = df[cols].corr()
    if corr.empty:
        return _empty_fig()
    corr.index = [DISPLAY_NAMES.get(c, c) for c in corr.index]
    corr.columns = [DISPLAY_NAMES.get(c, c) for c in corr.columns]
    fig, ax = _new_fig((11.5, 9.0))
    sns.heatmap(
        corr, annot=True, fmt=".2f", cmap=_theme_diverging_cmap(),
        vmin=-1, vmax=1, center=0,
        linewidths=0.6, linecolor="white",
        cbar_kws={"label": "Pearson correlation (r)", "shrink": 0.82},
        annot_kws={"size": 7.5, "color": THEME["navy"]},
        ax=ax,
    )
    ax.set_title("7 · HEATMAP — Correlation Matrix of Modelled Pollutants & Weather",
                 color=THEME["navy"], pad=12, loc="left", fontsize=12.5, fontweight="bold")
    ax.set_xlabel("Numerical Variable", color=THEME["navy_mid"], labelpad=8)
    ax.set_ylabel("Numerical Variable", color=THEME["navy_mid"], labelpad=8)
    ax.tick_params(axis="x", rotation=38, labelsize=8.5)
    ax.tick_params(axis="y", rotation=0, labelsize=8.5)
    fig.tight_layout()
    return fig


def heatmap_weather_correlations(df: pd.DataFrame) -> plt.Figure:
    weather = [c for c in WEATHER_COLUMNS if c in df.columns]
    pollutants = [c for c in MAIN_POLLUTANTS if c in df.columns]
    corr = df[weather + pollutants].corr().loc[weather, pollutants]
    if corr.empty:
        return _empty_fig()
    corr.index = [DISPLAY_NAMES.get(c, c) for c in corr.index]
    corr.columns = [DISPLAY_NAMES.get(c, c) for c in corr.columns]
    fig, ax = _new_fig((10.5, 5.2))
    sns.heatmap(
        corr, annot=True, fmt=".2f", cmap=_theme_diverging_cmap(),
        vmin=-1, vmax=1, center=0, linewidths=0.6, linecolor="white",
        cbar_kws={"label": "Pearson r", "shrink": 0.85},
        annot_kws={"size": 8.5, "color": THEME["navy"]}, ax=ax,
    )
    ax.set_title("ERA5 Weather vs Modelled Pollutants — Pearson Correlation Matrix",
                 color=THEME["navy"], pad=12, loc="left", fontsize=12, fontweight="bold")
    ax.set_xlabel("Modelled Pollutant", color=THEME["navy_mid"], labelpad=8)
    ax.set_ylabel("ERA5 / ERA5-Land Weather Variable", color=THEME["navy_mid"], labelpad=8)
    ax.tick_params(axis="x", rotation=35, labelsize=8.5)
    ax.tick_params(axis="y", rotation=0, labelsize=8.5)
    fig.tight_layout()
    return fig


# --------------------------------------------------------------------------- #
# 8. AREA CHART — cumulative pollution trend over time
# --------------------------------------------------------------------------- #
def area_cumulative_trend(df: pd.DataFrame, metric: str = "pm2_5_ugm3",
                          granularity: str = "Monthly") -> plt.Figure:
    freq = FREQ_MAP.get(granularity, "MS")
    totals = df[["DateTime", metric]].dropna().set_index("DateTime")[metric].resample(freq).sum()
    if totals.empty:
        return _empty_fig()
    cumulative = totals.cumsum()
    fig, ax = _new_fig((10.5, 4.7))
    ax.fill_between(cumulative.index, cumulative.values, color=THEME["accent"],
                    alpha=0.28, label="Cumulative total")
    ax.plot(cumulative.index, cumulative.values, color=THEME["navy"],
            linewidth=1.7, label="Cumulative curve")
    ax.xaxis.set_major_locator(mdates.AutoDateLocator(minticks=5, maxticks=10))
    ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(ax.xaxis.get_major_locator()))
    return _finish(
        fig, ax,
        f"8 · AREA CHART — Cumulative {DISPLAY_NAMES.get(metric, metric)} Trend ({granularity} totals)",
        "Date", f"Cumulative {DISPLAY_NAMES.get(metric, metric)} ({UNITS.get(metric, '')}·day)",
        legend=True, legend_loc="upper left",
    )


# --------------------------------------------------------------------------- #
# 9. COUNT PLOT — frequency of categorical values
# --------------------------------------------------------------------------- #
def countplot_categorical(df: pd.DataFrame, column: str = CITY_COLUMN) -> plt.Figure:
    if column not in COUNT_COLUMNS or column not in df.columns:
        column = CITY_COLUMN
    counts = df[column].dropna().value_counts()
    if counts.empty:
        return _empty_fig()
    order = counts.head(12).index[::-1].tolist()
    data = df.loc[df[column].isin(order)]
    fig, ax = _new_fig((10.5, 5.6 if len(order) > 6 else 4.4))
    sns.countplot(data=data, y=column, order=order, color=THEME["accent"],
                  edgecolor="white", linewidth=0.5, ax=ax)
    for container in ax.containers:
        ax.bar_label(container, fmt="%d", padding=4, fontsize=8.5, color=THEME["navy_mid"])
    ax.set_xlim(0, float(counts.max()) * 1.13)
    ax.grid(axis="y", visible=False)
    return _finish(
        fig, ax,
        f"9 · COUNT PLOT — Frequency of {column.replace('_', ' ').title()}",
        "Number of Daily City Observations", column.replace("_", " ").title(),
    )


# --------------------------------------------------------------------------- #
# 10. VIOLIN PLOT — PM2.5 density across cities
# --------------------------------------------------------------------------- #
def violin_pm25_by_city(df: pd.DataFrame, metric: str = "pm2_5_ugm3") -> plt.Figure:
    subset = _sample_per_group(df[[CITY_COLUMN, metric]].dropna(), CITY_COLUMN, GROUP_SAMPLE)
    if subset.empty:
        return _empty_fig()
    order = subset.groupby(CITY_COLUMN)[metric].median().sort_values(ascending=False).index.tolist()
    fig, ax = _new_fig((10.5, 5.6))
    sns.violinplot(
        data=subset, x=metric, y=CITY_COLUMN, order=order,
        color=THEME["accent"], inner="quartile", cut=0, linewidth=1.0,
        orient="h", ax=ax,
    )
    for body in ax.collections:
        if hasattr(body, "set_alpha"):
            body.set_alpha(0.62)
    ax.grid(axis="y", visible=False)
    return _finish(
        fig, ax,
        f"10 · VIOLIN PLOT — {DISPLAY_NAMES.get(metric, metric)} Density & Quartiles by City",
        _label(metric), "Pakistani City",
    )


def show_chart(fig: plt.Figure, caption: str | None = None) -> None:
    """Render a Matplotlib figure inside Streamlit and release its memory."""
    import streamlit as st

    st.pyplot(fig, width="stretch")
    plt.close(fig)
    if caption:
        st.caption(caption)
