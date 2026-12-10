
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

from matplotlib.colors import LinearSegmentedColormap, to_rgb

# Chart tokens (light surface)
SURFACE = "#ffffff"
TEXT = "#191919"
TEXT_MUTED = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"

# Categorical slots in fixed order: blue, orange, aqua
CATEGORICAL = ["#257de0", "#f47230", "#00b894"]

# Single-series colour
SINGLE = "#257de0"

# Ordinal ramp for the five age bands (light --> dark = young --> old)
AGE_BAND_ORDER = ["0-12m", "13-24m", "25-36m", "37-48m", "48m+"]
AGE_BAND_RAMP = ["#84b9f3", "#519ced", "#257de0", "#1b64be", "#0f4a96"]

# Sequential ramp for the heatmap (single hue, light --> dark = low --> high)
SEQUENTIAL = LinearSegmentedColormap.from_list(
    "rv_blue",
    ["#cce3fd", "#519ced", "#1b64be", "#0e3d7e"]
)

# Pick the readable text colour for a cell
def _text_on(
    background: tuple
) -> str:

    """
    Choose the text colour with the higher contrast on a background colour.

    Description:
        Compares the WCAG contrast ratio of the dark and light text tokens
        against the background and returns the better one, so heatmap values
        stay readable on both light and dark cells.

    Args:
        background (tuple) : RGB(A) colour of the cell, floats in [0, 1].

    Returns:
        str: Hex colour, either TEXT or SURFACE.
    """

    def luminance(rgb: tuple) -> float:
        linear = [c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4 for c in rgb[:3]]
        return 0.2126 * linear[0] + 0.7152 * linear[1] + 0.0722 * linear[2]

    lum_bg = luminance(background)
    contrast_dark = (lum_bg + 0.05) / (luminance(to_rgb(TEXT)) + 0.05)
    contrast_light = (luminance(to_rgb(SURFACE)) + 0.05) / (lum_bg + 0.05)

    return TEXT if contrast_dark >= contrast_light else SURFACE

# Style one axis with recessive chrome
def _style_axis(
    ax: plt.Axes,
    title: str,
    xlabel: str,
    ylabel: str,
    grid_axis: str = "y"
) -> None:

    """
    Apply the shared chart style to one axis.

    Description:
        Hairline solid grid on the value axis only, no top/right spines,
        muted axis ink, and a left-aligned title. Keeps every panel in the
        EDA figure visually consistent.

    Args:
        ax (plt.Axes)   : Axis to style.
        title (str)     : Panel title.
        xlabel (str)    : X-axis label.
        ylabel (str)    : Y-axis label.
        grid_axis (str) : Axis that carries the grid, "x" or "y".

    Returns:
        None
    """

    ax.set_facecolor(SURFACE)
    ax.set_title(title, loc = "left", fontsize = 11, color = TEXT, fontweight = "bold")
    ax.set_xlabel(xlabel, fontsize = 9, color = TEXT_MUTED)
    ax.set_ylabel(ylabel, fontsize = 9, color = TEXT_MUTED)
    ax.tick_params(axis = "both", labelsize = 8, colors = TEXT_MUTED, length = 3)
    ax.grid(axis = grid_axis, color = GRID, linewidth = 0.8, linestyle = "-")
    ax.set_axisbelow(True)

    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)
    for side in ["left", "bottom"]:
        ax.spines[side].set_color(AXIS)

# Panel 1: RVR distribution
def _plot_rvr_distribution(
    ax: plt.Axes,
    df: pd.DataFrame
) -> None:

    """
    Draw the RVR histogram with its median marked.

    Description:
        Shows the shape of the Stage 1 / Stage 2 target. A single series, so
        one colour and no legend; the median is labelled directly.

    Args:
        ax (plt.Axes)     : Target axis.
        df (pd.DataFrame) : Cleaned data with column "rvr".

    Returns:
        None
    """

    ax.hist(df["rvr"], bins = 40, color = SINGLE, edgecolor = SURFACE, linewidth = 0.8)
    median = df["rvr"].median()
    ax.axvline(median, color = TEXT, linewidth = 1.2)
    ax.annotate(
        f"Median {median:.2f}",
        xy = (median, ax.get_ylim()[1]),
        xytext = (-5, -12),
        ha = "right",
        textcoords = "offset points",
        fontsize = 8,
        color = TEXT
    )
    _style_axis(ax, "RVR distribution", "RVR (sold price / car price)", "Contracts")

# Panel 2: Median RVR curve by fuel
def _plot_rvr_by_age_fuel(
    ax: plt.Axes,
    df: pd.DataFrame,
    bin_months: int = 6,
    min_count: int = 30
) -> None:

    """
    Draw median RVR against age, one line per fuel type.

    Description:
        Ages are grouped in bins of bin_months and the median RVR is taken per
        bin. Bins with fewer than min_count contracts are dropped so thin cells
        do not draw noisy points. Fuel types are coloured in fixed slot order
        by descending volume and identified by a legend.

    Args:
        ax (plt.Axes)      : Target axis.
        df (pd.DataFrame)  : Cleaned data with "rvr", "age_months", "fuel".
        bin_months (int)   : Width of each age bin in months.
        min_count (int)    : Minimum contracts for a bin to be plotted.

    Returns:
        None
    """

    data = df.assign(age_bin = (df["age_months"] // bin_months) * bin_months + bin_months / 2)
    fuels = data["fuel"].value_counts().index[:len(CATEGORICAL)]

    for fuel, color in zip(fuels, CATEGORICAL):
        stats = (
            data[data["fuel"] == fuel]
            .groupby("age_bin")["rvr"]
            .agg(["median", "size"])
            .query("size >= @min_count")
        )
        ax.plot(
            stats.index,
            stats["median"],
            color = color,
            linewidth = 2,
            marker = "o",
            markersize = 4,
            markeredgecolor = SURFACE,
            label = fuel
        )

    ax.legend(frameon = False, fontsize = 8, labelcolor = TEXT)
    _style_axis(ax, "Median RVR by age and fuel", "Age (months)", "Median RVR")

# Panel 3: RVR by age band
def _plot_rvr_by_age_band(
    ax: plt.Axes,
    df: pd.DataFrame
) -> None:

    """
    Draw RVR box plots for each age band.

    Description:
        Age bands are ordinal, so they use the light-to-dark blue ramp. The
        band names sit on the x-axis, so no legend is needed.

    Args:
        ax (plt.Axes)     : Target axis.
        df (pd.DataFrame) : Cleaned data with "rvr" and "age_band".

    Returns:
        None
    """

    groups = [df.loc[df["age_band"] == band, "rvr"].to_numpy() for band in AGE_BAND_ORDER]
    box = ax.boxplot(
        groups,
        tick_labels = AGE_BAND_ORDER,
        patch_artist = True,
        showfliers = False,
        widths = 0.6,
        medianprops = {"color": TEXT, "linewidth": 1.4},
        whiskerprops = {"color": AXIS},
        capprops = {"color": AXIS}
    )

    for patch, color in zip(box["boxes"], AGE_BAND_RAMP):
        patch.set_facecolor(color)
        patch.set_edgecolor(SURFACE)

    _style_axis(ax, "RVR by age band", "Age band", "RVR")

# Panel 4: Volume by segment
def _plot_segment_volume(
    ax: plt.Axes,
    df: pd.DataFrame
) -> None:

    """
    Draw the number of contracts in each segment.

    Description:
        Horizontal bars sorted by volume, one colour. Counts are labelled at
        the bar end because the segment sizes are the point of the panel:
        thin segments (e.g. pickup_CNG) will rely on partial pooling in Stage 1.

    Args:
        ax (plt.Axes)     : Target axis.
        df (pd.DataFrame) : Cleaned data with "segment".

    Returns:
        None
    """

    counts = df["segment"].value_counts().sort_values()
    ax.barh(counts.index, counts.to_numpy(), color = SINGLE, height = 0.65)

    for y, value in enumerate(counts.to_numpy()):
        ax.annotate(
            f"{value:,}",
            xy = (value, y),
            xytext = (4, 0),
            textcoords = "offset points",
            va = "center",
            fontsize = 8,
            color = TEXT
        )

    ax.set_xlim(0, counts.max() * 1.15)
    _style_axis(ax, "Contracts by segment", "Contracts", "", grid_axis = "x")

# Panel 5: Heatmap of median RVR
def _plot_segment_age_heatmap(
    ax: plt.Axes,
    df: pd.DataFrame,
    min_count: int = 30
) -> None:

    """
    Draw median RVR for each segment and age band as a heatmap.

    Description:
        Cells with fewer than min_count contracts are left blank rather than
        shown as unreliable medians. A colour bar carries the scale.

    Args:
        ax (plt.Axes)      : Target axis.
        df (pd.DataFrame)  : Cleaned data with "segment", "age_band", "rvr".
        min_count (int)    : Minimum contracts for a cell to be coloured.

    Returns:
        None
    """

    grouped = df.groupby(["segment", "age_band"], observed = True)["rvr"]
    median = grouped.median().unstack().reindex(columns = AGE_BAND_ORDER)
    size = grouped.size().unstack().reindex(columns = AGE_BAND_ORDER)
    median = median.where(size >= min_count)
    median = median.loc[df["segment"].value_counts().index]

    image = ax.imshow(median.to_numpy(), cmap = SEQUENTIAL, aspect = "auto", vmin = 0.2, vmax = 0.9)
    ax.set_xticks(range(len(median.columns)), labels = median.columns)
    ax.set_yticks(range(len(median.index)), labels = median.index)

    for row in range(median.shape[0]):
        for col in range(median.shape[1]):
            value = median.iat[row, col]
            if pd.notna(value):
                ax.text(
                    col, row, f"{value:.2f}",
                    ha = "center", va = "center", fontsize = 7.5,
                    color = _text_on(SEQUENTIAL((value - 0.2) / 0.7))
                )

    colorbar = plt.colorbar(image, ax = ax, fraction = 0.046, pad = 0.03)
    colorbar.ax.tick_params(labelsize = 8, colors = TEXT_MUTED, length = 2)
    colorbar.outline.set_visible(False)
    colorbar.set_label("Median RVR", fontsize = 8, color = TEXT_MUTED)

    _style_axis(ax, "Median RVR by segment and age band", "Age band", "", grid_axis = "y")
    ax.grid(False)
    for side in ["left", "bottom"]:
        ax.spines[side].set_visible(False)

# Panel 6: Monthly volume
def _plot_monthly_volume(
    ax: plt.Axes,
    df: pd.DataFrame
) -> None:

    """
    Draw the number of contracts sold in each calendar month.

    Description:
        Shows the sample window and any gaps in time, which matter because
        Stage 1 is trained and tested with a time-based cutoff.

    Args:
        ax (plt.Axes)     : Target axis.
        df (pd.DataFrame) : Cleaned data with "sold_date".

    Returns:
        None
    """

    monthly = df.groupby(df["sold_date"].dt.to_period("M")).size()
    ax.plot(monthly.index.to_timestamp(), monthly.to_numpy(), color = SINGLE, linewidth = 2)
    ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth = [1, 7]))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    _style_axis(ax, "Contracts sold per month", "Sold month", "Contracts")

# Main EDA figure
def plot_eda(
    df: pd.DataFrame,
    save_path: str | None = None
) -> plt.Figure:

    """
    Draw the six-panel EDA figure for the cleaned used-car data.

    Description:
        Panels: RVR distribution, median RVR by age and fuel, RVR by age
        band, contracts by segment, median RVR heatmap by segment and age
        band, and monthly sold volume. Each panel answers one modelling
        question for Stage 1 (curve shape, segment pooling, time split).

    Args:
        df (pd.DataFrame)      : Cleaned data from clean_and_engineer().
        save_path (str | None) : Optional PNG path; the figure is not saved when None.

    Returns:
        plt.Figure: The assembled figure.
    """

    fig, axes = plt.subplots(2, 3, figsize = (17, 9), facecolor = SURFACE)
    axes = axes.ravel()

    _plot_rvr_distribution(axes[0], df)
    _plot_rvr_by_age_fuel(axes[1], df)
    _plot_rvr_by_age_band(axes[2], df)
    _plot_segment_volume(axes[3], df)
    _plot_segment_age_heatmap(axes[4], df)
    _plot_monthly_volume(axes[5], df)

    fig.suptitle(
        "Used car residual value: exploratory analysis",
        x = 0.01, ha = "left", fontsize = 14, fontweight = "bold", color = TEXT
    )
    fig.tight_layout(rect = (0, 0, 1, 0.96))

    if save_path is not None:
        fig.savefig(save_path, dpi = 150, facecolor = SURFACE, bbox_inches = "tight")

    return fig

# Stage 1 curves by segment
def plot_weibull_curves(
    bayes_result: dict,
    df: pd.DataFrame | None = None,
    t_max: int = 84,
    n_cols: int = 4,
    bin_months: int = 6,
    min_count: int = 20,
    save_path: str | None = None
) -> plt.Figure:

    """
    Draw the Stage 1 posterior Weibull curve for every segment.

    Description:
        One small panel per segment on a shared 0-1 RVR axis. The line is the
        posterior mean curve and the band is the 80% posterior interval of the
        curve (parameter uncertainty only, not the spread of individual cars).
        When df is given, observed median RVR per age bin is overlaid so the
        fit and any extrapolation beyond the observed ages can be judged by eye.

    Args:
        bayes_result (dict)    : Output of fit_hierarchical_weibull().
        df (pd.DataFrame|None) : Data with "segment", "age_months", "rvr" for the overlay.
        t_max (int)            : Maximum age in months on the x-axis.
        n_cols (int)           : Number of panel columns.
        bin_months (int)       : Width of the age bins for observed medians.
        min_count (int)        : Minimum contracts for an observed bin to be drawn.
        save_path (str | None) : Optional PNG path; not saved when None.

    Returns:
        plt.Figure: The assembled figure.
    """

    from src.stage1_hierachical_model import get_curve_params

    seg_names = bayes_result["seg_names"]
    n_seg = len(seg_names)
    lam, k, r0 = get_curve_params(bayes_result)

    t = np.linspace(0, t_max, 200)
    n_rows = int(np.ceil(n_seg / n_cols))
    fig, axes = plt.subplots(
        n_rows, n_cols, figsize = (4.2 * n_cols, 3.4 * n_rows),
        sharex = True, sharey = True, facecolor = SURFACE
    )
    axes = np.atleast_1d(axes).ravel()

    for i, name in enumerate(seg_names):
        ax = axes[i]
        curves = r0[:, i][None, :] * np.exp(-((t[:, None] / lam[:, i][None, :]) ** k[:, i][None, :]))
        ax.fill_between(
            t, np.percentile(curves, 10, axis = 1), np.percentile(curves, 90, axis = 1),
            color = CATEGORICAL[0], alpha = 0.25, linewidth = 0, label = "Curve 80% interval"
        )
        ax.plot(t, curves.mean(axis = 1), color = CATEGORICAL[0], linewidth = 2, label = "Posterior mean curve")

        n_obs = 0
        if df is not None:
            sub = df[df["segment"] == name]
            n_obs = len(sub)
            binned = (
                sub.assign(age_bin = (sub["age_months"] // bin_months) * bin_months + bin_months / 2)
                .groupby("age_bin")["rvr"]
                .agg(["median", "size"])
                .query("size >= @min_count")
            )
            ax.plot(
                binned.index, binned["median"], linestyle = "none", marker = "o", markersize = 5,
                color = CATEGORICAL[1], markeredgecolor = SURFACE, label = "Observed median"
            )

        ax.set_ylim(0, 1.02)
        ax.set_xlim(0, t_max)
        title = f"{name} (n={n_obs:,})" if df is not None else name
        _style_axis(ax, title, "Age (months)", "RVR")

    for ax in axes[n_seg:]:
        ax.set_visible(False)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc = "upper right", frameon = False, fontsize = 9, ncol = len(labels))
    fig.suptitle(
        "Stage 1 hierarchical Weibull: RVR curve by segment",
        x = 0.01, ha = "left", fontsize = 14, fontweight = "bold", color = TEXT
    )
    fig.tight_layout(rect = (0, 0, 1, 0.95))

    if save_path is not None:
        fig.savefig(save_path, dpi = 150, facecolor = SURFACE, bbox_inches = "tight")

    return fig

# Grade colours: ordinal ramp, dark = strongest collateral
GRADE_COLORS = {"A": "#0f4a96", "B": "#1b64be", "C": "#519ced", "D": "#84b9f3"}

# Test-period fit by age
def plot_test_fit(
    df: pd.DataFrame,
    bin_months: int = 6,
    min_count: int = 30,
    save_path: str | None = None
) -> plt.Figure:

    """
    Compare observed RVR with Stage 1 and two-stage predictions by age.

    Description:
        Per age bin: median observed RVR, median Stage 1 curve, median
        two-stage p50, and the median p10-p90 band. Shows whether Stage 2
        closes the gap left by the curve and whether the band is wide enough.

    Args:
        df (pd.DataFrame)      : Output of add_rvr_quantiles() with "rvr" and "age_months".
        bin_months (int)       : Width of age bins in months (Default: 6).
        min_count (int)        : Minimum contracts for a bin to be drawn (Default: 30).
        save_path (str | None) : Optional PNG path; not saved when None.

    Returns:
        plt.Figure: The figure.
    """

    data = df.assign(age_bin = (df["age_months"] // bin_months) * bin_months + bin_months / 2)
    stats = (
        data.groupby("age_bin")
        .agg(
            n = ("rvr", "size"),
            observed = ("rvr", "median"),
            stage1 = ("theoretical_rvr", "median"),
            p50 = ("rvr_q50", "median"),
            p10 = ("rvr_q10", "median"),
            p90 = ("rvr_q90", "median")
        )
        .query("n >= @min_count")
    )

    fig, ax = plt.subplots(figsize = (9, 5), facecolor = SURFACE)
    ax.fill_between(stats.index, stats["p10"], stats["p90"], color = CATEGORICAL[0], alpha = 0.18, linewidth = 0, label = "Two-stage p10-p90")
    ax.plot(stats.index, stats["p50"], color = CATEGORICAL[0], linewidth = 2, label = "Two-stage p50")
    ax.plot(stats.index, stats["stage1"], color = CATEGORICAL[2], linewidth = 2, label = "Stage 1 curve")
    ax.plot(stats.index, stats["observed"], linestyle = "none", marker = "o", markersize = 6, color = CATEGORICAL[1], markeredgecolor = SURFACE, label = "Observed median")

    ax.legend(frameon = False, fontsize = 9, labelcolor = TEXT)
    _style_axis(ax, "Test period: observed vs predicted RVR by age (medians)", "Age (months)", "RVR")
    fig.tight_layout()

    if save_path is not None:
        fig.savefig(save_path, dpi = 150, facecolor = SURFACE, bbox_inches = "tight")

    return fig

# Single vehicle schedule
def plot_vehicle_schedule(
    schedule: pd.DataFrame,
    title: str,
    save_path: str | None = None
) -> plt.Figure:

    """
    Draw the projected price and RVR schedule of one vehicle.

    Description:
        Left: price p50 with the p10-p90 band and the original car price as a
        reference line. Right: RVR p50 with band and the Stage 1 curve.

    Args:
        schedule (pd.DataFrame) : Output of predict_rvr_paths() for one contract.
        title (str)             : Figure title.
        save_path (str | None)  : Optional PNG path; not saved when None.

    Returns:
        plt.Figure: The figure.
    """

    fig, axes = plt.subplots(1, 2, figsize = (14, 4.8), facecolor = SURFACE)
    car_price = float(schedule["car_price"].iloc[0])

    ax = axes[0]
    ax.fill_between(schedule["year"], schedule["price_q10"] / 1e3, schedule["price_q90"] / 1e3, color = CATEGORICAL[0], alpha = 0.18, linewidth = 0, label = "p10-p90")
    ax.plot(schedule["year"], schedule["price_q50"] / 1e3, color = CATEGORICAL[0], linewidth = 2, marker = "o", markersize = 5, markeredgecolor = SURFACE, label = "p50")
    ax.axhline(car_price / 1e3, color = AXIS, linewidth = 1)
    ax.annotate(f"Car price {car_price / 1e3:,.0f}k", xy = (schedule["year"].min(), car_price / 1e3), xytext = (0, -12), textcoords = "offset points", fontsize = 8, color = TEXT_MUTED)
    ax.set_ylim(0, car_price / 1e3 * 1.08)
    ax.legend(frameon = False, fontsize = 9, labelcolor = TEXT, loc = "lower left")
    _style_axis(ax, "Projected price", "Years since contract", "Price (THB thousand)")

    ax = axes[1]
    ax.fill_between(schedule["year"], schedule["rvr_q10"], schedule["rvr_q90"], color = CATEGORICAL[0], alpha = 0.18, linewidth = 0, label = "p10-p90")
    ax.plot(schedule["year"], schedule["rvr_q50"], color = CATEGORICAL[0], linewidth = 2, marker = "o", markersize = 5, markeredgecolor = SURFACE, label = "p50")
    ax.plot(schedule["year"], schedule["theoretical_rvr"], color = CATEGORICAL[2], linewidth = 2, label = "Stage 1 curve")
    ax.set_ylim(0, 1)
    ax.legend(frameon = False, fontsize = 9, labelcolor = TEXT, loc = "lower left")
    _style_axis(ax, "Projected RVR", "Years since contract", "RVR")

    fig.suptitle(title, x = 0.01, ha = "left", fontsize = 13, fontweight = "bold", color = TEXT)
    fig.tight_layout(rect = (0, 0, 1, 0.93))

    if save_path is not None:
        fig.savefig(save_path, dpi = 150, facecolor = SURFACE, bbox_inches = "tight")

    return fig

# Portfolio collateral and grades
def plot_portfolio(
    collateral: pd.DataFrame,
    graded: pd.DataFrame,
    save_path: str | None = None
) -> plt.Figure:

    """
    Draw portfolio collateral value, LTV path and collateral grade mix.

    Description:
        Panel 1: total collateral (p50) with the p10-p90 band.
        Panel 2: LTV on the origination financed amount, base (p50) and
        stress (p10), with LTV = 1 as reference.
        Panel 3: number of contracts per grade, labelled with counts and shares.

    Args:
        collateral (pd.DataFrame) : Output of summarize_collateral().
        graded (pd.DataFrame)     : Output of assign_collateral_grade().
        save_path (str | None)    : Optional PNG path; not saved when None.

    Returns:
        plt.Figure: The figure.
    """

    fig, axes = plt.subplots(1, 3, figsize = (17, 4.8), facecolor = SURFACE)

    ax = axes[0]
    ax.fill_between(collateral["year"], collateral["collateral_stress"] / 1e9, collateral["collateral_upside"] / 1e9, color = CATEGORICAL[0], alpha = 0.18, linewidth = 0, label = "p10-p90")
    ax.plot(collateral["year"], collateral["collateral_base"] / 1e9, color = CATEGORICAL[0], linewidth = 2, marker = "o", markersize = 5, markeredgecolor = SURFACE, label = "p50")
    ax.set_ylim(bottom = 0)
    ax.legend(frameon = False, fontsize = 9, labelcolor = TEXT)
    _style_axis(ax, "Portfolio collateral value", "Years since contract", "THB billion")

    ax = axes[1]
    ax.plot(collateral["year"], collateral["ltv_base"], color = CATEGORICAL[0], linewidth = 2, marker = "o", markersize = 5, markeredgecolor = SURFACE, label = "Base (p50)")
    ax.plot(collateral["year"], collateral["ltv_stress"], color = CATEGORICAL[1], linewidth = 2, marker = "o", markersize = 5, markeredgecolor = SURFACE, label = "Stress (p10)")
    ax.axhline(1.0, color = AXIS, linewidth = 1)
    ax.legend(frameon = False, fontsize = 9, labelcolor = TEXT)
    _style_axis(ax, "LTV on financed amount (no amortisation)", "Years since contract", "LTV")

    ax = axes[2]
    counts = graded["grade"].value_counts().reindex(["A", "B", "C", "D"]).fillna(0).astype(int)
    ax.bar(counts.index, counts.to_numpy(), color = [GRADE_COLORS[g] for g in counts.index], width = 0.65)
    for x, value in enumerate(counts.to_numpy()):
        ax.annotate(f"{value:,} ({value / counts.sum():.0%})", xy = (x, value), xytext = (0, 3), textcoords = "offset points", ha = "center", fontsize = 8, color = TEXT)
    ax.set_ylim(0, counts.max() * 1.15)
    _style_axis(ax, "Collateral grade at 36 months", "Grade (p10 RVR)", "Contracts")

    fig.tight_layout()

    if save_path is not None:
        fig.savefig(save_path, dpi = 150, facecolor = SURFACE, bbox_inches = "tight")

    return fig

# SHAP importance for location and scale
def plot_shap_importance(
    importance: pd.DataFrame,
    top_n: int = 12,
    save_path: str | None = None
) -> plt.Figure:

    """
    Draw mean |SHAP| per feature for the NGBoost location and scale.

    Description:
        Left: features that move the predicted RVR (loc, RVR units).
        Right: features that widen or narrow the p10-p90 band (log scale).
        Each panel is sorted on its own parameter.

    Args:
        importance (pd.DataFrame) : Output of shap_importance().
        top_n (int)               : Features shown per panel (Default: 12).
        save_path (str | None)    : Optional PNG path; not saved when None.

    Returns:
        plt.Figure: The figure.
    """

    fig, axes = plt.subplots(1, 2, figsize = (15, 5.5), facecolor = SURFACE)
    panels = [
        ("loc_mean_abs", "Location: shift of predicted RVR", "Mean |SHAP| (RVR)", CATEGORICAL[0], "{:.4f}"),
        ("scale_mean_abs", "Scale: width of the p10-p90 band", "Mean |SHAP| (log std)", CATEGORICAL[1], "{:.3f}")
    ]

    for ax, (col, title, xlabel, color, fmt) in zip(axes, panels):
        data = importance.nlargest(top_n, col).iloc[::-1]
        ax.barh(data["feature"], data[col], color = color, height = 0.65)
        for y, value in enumerate(data[col]):
            ax.annotate(fmt.format(value), xy = (value, y), xytext = (4, 0), textcoords = "offset points", va = "center", fontsize = 8, color = TEXT)
        ax.set_xlim(0, data[col].max() * 1.18)
        _style_axis(ax, title, xlabel, "", grid_axis = "x")

    fig.tight_layout()

    if save_path is not None:
        fig.savefig(save_path, dpi = 150, facecolor = SURFACE, bbox_inches = "tight")

    return fig

# SHAP dependence for numeric features
def plot_shap_dependence(
    shap_values: pd.DataFrame,
    df: pd.DataFrame,
    features: list,
    clip_quantile: float = 0.99,
    save_path: str | None = None
) -> plt.Figure:

    """
    Draw feature value against SHAP value for numeric features.

    Description:
        One panel per feature on a shared y-axis, so effect sizes compare
        directly. Feature values above clip_quantile are hidden to keep the
        x-axis readable (e.g. km_per_month has extreme values from very short
        contracts). A horizontal line marks zero effect.

    Args:
        shap_values (pd.DataFrame) : SHAP values for one parameter.
        df (pd.DataFrame)          : Explained rows with original feature values.
        features (list)            : Numeric features to plot.
        clip_quantile (float)      : Upper quantile of x shown (Default: 0.99).
        save_path (str | None)     : Optional PNG path; not saved when None.

    Returns:
        plt.Figure: The figure.
    """

    fig, axes = plt.subplots(1, len(features), figsize = (4.3 * len(features), 4.2), sharey = True, facecolor = SURFACE)
    axes = np.atleast_1d(axes)

    for ax, feature in zip(axes, features):
        x = df[feature].astype(float)
        keep = x <= x.quantile(clip_quantile)
        ax.scatter(x[keep], shap_values.loc[keep, feature], s = 6, alpha = 0.25, color = CATEGORICAL[0], linewidths = 0)
        ax.axhline(0, color = AXIS, linewidth = 1)
        _style_axis(ax, feature, feature, "SHAP (RVR)" if ax is axes[0] else "")

    fig.suptitle("SHAP dependence: effect on predicted RVR", x = 0.01, ha = "left", fontsize = 13, fontweight = "bold", color = TEXT)
    fig.tight_layout(rect = (0, 0, 1, 0.92))

    if save_path is not None:
        fig.savefig(save_path, dpi = 150, facecolor = SURFACE, bbox_inches = "tight")

    return fig

# SHAP by category level
def plot_shap_categorical(
    category_table: pd.DataFrame,
    features: list,
    save_path: str | None = None
) -> plt.Figure:

    """
    Draw the mean SHAP value of each level of categorical features.

    Description:
        One panel per feature on a shared x-axis. Bars right of zero raise the
        predicted RVR, bars left of zero lower it; the value is labelled at
        the bar end and the level size n is in the tick label.

    Args:
        category_table (pd.DataFrame) : Output of shap_by_category().
        features (list)               : Features to plot.
        save_path (str | None)        : Optional PNG path; not saved when None.

    Returns:
        plt.Figure: The figure.
    """

    heights = [max(len(category_table[category_table["feature"] == f]), 2) for f in features]
    fig, axes = plt.subplots(
        len(features), 1, figsize = (9, 0.42 * sum(heights) + 1.2 * len(features)),
        sharex = True, gridspec_kw = {"height_ratios": heights}, facecolor = SURFACE
    )
    axes = np.atleast_1d(axes)
    limit = category_table[category_table["feature"].isin(features)]["mean_shap"].abs().max() * 1.35

    for ax, feature in zip(axes, features):
        data = category_table[category_table["feature"] == feature].sort_values("mean_shap")
        labels = [f"{level} (n={n:,})" for level, n in zip(data["level"], data["n"])]
        ax.barh(labels, data["mean_shap"], color = CATEGORICAL[0], height = 0.6)
        ax.axvline(0, color = AXIS, linewidth = 1)
        for y, value in enumerate(data["mean_shap"]):
            ax.annotate(f"{value:+.3f}", xy = (value, y), xytext = (4 if value >= 0 else -4, 0), textcoords = "offset points", ha = "left" if value >= 0 else "right", va = "center", fontsize = 8, color = TEXT)
        ax.set_xlim(-limit, limit)
        _style_axis(ax, feature, "Mean SHAP (RVR)" if ax is axes[-1] else "", "", grid_axis = "x")

    fig.tight_layout()

    if save_path is not None:
        fig.savefig(save_path, dpi = 150, facecolor = SURFACE, bbox_inches = "tight")

    return fig

# Single contract waterfall
def plot_contract_waterfall(
    table: pd.DataFrame,
    title: str,
    save_path: str | None = None
) -> plt.Figure:

    """
    Draw the walk from the Stage 1 curve to the final p50 RVR for one contract.

    Description:
        The first bar is the Stage 1 curve value from zero; each following bar
        starts where the previous one ended. Contributions that raise RVR and
        those that lower it use two colours, identified by the legend; the
        signed value is labelled on every bar. The last bar is the final p50.

    Args:
        table (pd.DataFrame)   : Output of explain_contract().
        title (str)            : Figure title.
        save_path (str | None) : Optional PNG path; not saved when None.

    Returns:
        plt.Figure: The figure.
    """

    labels = [c if v == "" else f"{c} = {v}" for c, v in zip(table["component"], table["value"])]
    final = table["cumulative"].iloc[-1]
    stage2 = table.iloc[1:]
    start = table["cumulative"].shift(1).fillna(0).iloc[1:]

    fig, ax = plt.subplots(figsize = (10, 0.5 * len(table) + 1.8), facecolor = SURFACE)
    y_pos = np.arange(len(table) + 1)[::-1]

    ax.barh(y_pos[0], table["contribution"].iloc[0], color = AXIS, height = 0.6)
    ax.annotate(f"{table['contribution'].iloc[0]:.3f}", xy = (table["contribution"].iloc[0], y_pos[0]), xytext = (4, 0), textcoords = "offset points", va = "center", fontsize = 8, color = TEXT)

    for i, (value, left) in enumerate(zip(stage2["contribution"], start), start = 1):
        color = CATEGORICAL[0] if value >= 0 else CATEGORICAL[1]
        ax.barh(y_pos[i], value, left = left, color = color, height = 0.6)
        edge = max(left, left + value)
        ax.annotate(f"{value:+.4f}", xy = (edge, y_pos[i]), xytext = (4, 0), textcoords = "offset points", va = "center", fontsize = 8, color = TEXT)

    ax.barh(y_pos[-1], final, color = TEXT_MUTED, height = 0.6)
    ax.annotate(f"{final:.3f}", xy = (final, y_pos[-1]), xytext = (4, 0), textcoords = "offset points", va = "center", fontsize = 8, color = TEXT)

    ax.set_yticks(y_pos, labels = labels + ["Final p50 RVR"])
    lo = min(table["cumulative"].min(), table["contribution"].iloc[0]) 
    ax.set_xlim(max(0, lo - 0.08), table["cumulative"].max() + 0.06)

    handles = [
        plt.Rectangle((0, 0), 1, 1, color = CATEGORICAL[0]),
        plt.Rectangle((0, 0), 1, 1, color = CATEGORICAL[1])
    ]
    ax.legend(handles, ["Raises RVR", "Lowers RVR"], frameon = False, fontsize = 9, loc = "lower right")
    _style_axis(ax, title, "RVR", "", grid_axis = "x")
    fig.tight_layout()

    if save_path is not None:
        fig.savefig(save_path, dpi = 150, facecolor = SURFACE, bbox_inches = "tight")

    return fig

# RV at maturity for new contracts
def plot_rv_at_term(
    maturity: pd.DataFrame,
    save_path: str | None = None
) -> plt.Figure:

    """
    Draw the projected RV at maturity of each new contract as a range.

    Description:
        One row per contract: a line from p10 to p90 RVR at the contract's
        term with a dot at p50. The tick label carries the contract id, model,
        type and term; the p50 value and grade are labelled at the right.

    Args:
        maturity (pd.DataFrame) : "maturity" output of score_new_contracts().
        save_path (str | None)  : Optional PNG path; not saved when None.

    Returns:
        plt.Figure: The figure.
    """

    data = maturity.iloc[::-1].reset_index(drop = True)
    labels = [
        f"{r.contract_id}  {r.car_model} ({r.used_type}, {int(r.term_months)}m)"
        for r in data.itertuples()
    ]

    fig, ax = plt.subplots(figsize = (10, 0.55 * len(data) + 1.6), facecolor = SURFACE)
    y = np.arange(len(data))

    ax.hlines(y, data["rvr_q10_at_term"], data["rvr_q90_at_term"], color = CATEGORICAL[0], linewidth = 3, alpha = 0.35, label = "p10-p90")
    ax.plot(data["rvr_q50_at_term"], y, linestyle = "none", marker = "o", markersize = 8, color = CATEGORICAL[0], markeredgecolor = SURFACE, label = "p50")

    for i, row in data.iterrows():
        ax.annotate(
            f"{row['rvr_q50_at_term']:.2f}  grade {row['grade']}",
            xy = (row["rvr_q90_at_term"], i), xytext = (6, 0), textcoords = "offset points",
            va = "center", fontsize = 8, color = TEXT
        )

    ax.set_yticks(y, labels = labels)
    ax.set_xlim(0, 1)
    ax.legend(frameon = False, fontsize = 9, loc = "lower left")
    _style_axis(ax, "Projected RVR at contract maturity", "RVR (share of car price)", "", grid_axis = "x")
    fig.tight_layout()

    if save_path is not None:
        fig.savefig(save_path, dpi = 150, facecolor = SURFACE, bbox_inches = "tight")

    return fig

# Backtest metric by level with 95% interval
def plot_backtest_dots(
    backtest: pd.DataFrame,
    dimensions: list,
    metric: str,
    save_path: str | None = None
) -> plt.Figure:

    """
    Draw bias or coverage for every level of several dimensions, with 95% intervals.

    Description:
        One panel per dimension on a shared x-axis. Each level is a dot with
        its 95% interval; the overall value is a vertical line. For bias the
        reference is zero and the flag threshold is shaded; for coverage the
        target 0.80 and the minimum 0.70 are marked. Level sizes are in the
        tick labels.

    Args:
        backtest (pd.DataFrame) : Output of run_backtest().
        dimensions (list)       : Dimensions to draw, one panel each.
        metric (str)            : "bias" or "coverage_80".
        save_path (str | None)  : Optional PNG path; not saved when None.

    Returns:
        plt.Figure: The figure.
    """

    from src.backtest import BIAS_THRESHOLD, COVERAGE_MIN

    low_col, high_col = ("bias_ci_low", "bias_ci_high") if metric == "bias" else ("coverage_ci_low", "coverage_ci_high")
    overall = backtest.loc[backtest["dimension"] == "overall", metric].iloc[0]
    heights = [max((backtest["dimension"] == d).sum(), 2) for d in dimensions]

    fig, axes = plt.subplots(
        len(dimensions), 1, figsize = (10, 0.38 * sum(heights) + 1.1 * len(dimensions)),
        sharex = True, gridspec_kw = {"height_ratios": heights}, facecolor = SURFACE
    )
    axes = np.atleast_1d(axes)

    for ax, dim in zip(axes, dimensions):
        data = backtest[backtest["dimension"] == dim].sort_values(metric).reset_index(drop = True)
        y = np.arange(len(data))

        if metric == "bias":
            ax.axvspan(-BIAS_THRESHOLD, BIAS_THRESHOLD, color = GRID, alpha = 0.6, linewidth = 0)
            ax.axvline(0, color = AXIS, linewidth = 1)
        else:
            ax.axvline(0.80, color = AXIS, linewidth = 1)
            ax.axvline(COVERAGE_MIN, color = AXIS, linewidth = 1)

        ax.axvline(overall, color = CATEGORICAL[1], linewidth = 1.5)
        ax.hlines(y, data[low_col], data[high_col], color = CATEGORICAL[0], linewidth = 2, alpha = 0.45)
        ax.plot(data[metric], y, linestyle = "none", marker = "o", markersize = 7, color = CATEGORICAL[0], markeredgecolor = SURFACE)
        ax.set_yticks(y, labels = [f"{lv} (n={n:,})" for lv, n in zip(data["level"], data["n"])])
        _style_axis(ax, dim, "", "", grid_axis = "x")

    handles = [
        plt.Line2D([], [], color = CATEGORICAL[0], marker = "o", linestyle = "-", linewidth = 2, markersize = 7),
        plt.Line2D([], [], color = CATEGORICAL[1], linewidth = 1.5)
    ]
    if metric == "bias":
        handles.append(plt.Rectangle((0, 0), 1, 1, color = GRID))
        labels = ["Level (95% interval)", "Overall", f"Within ±{BIAS_THRESHOLD}"]
        xlabel, title = "Bias = actual - p50 (negative: model over-predicts)", "Backtest: bias by level"
    else:
        handles.append(plt.Line2D([], [], color = AXIS, linewidth = 1))
        labels = ["Level (95% interval)", "Overall", f"Target 0.80 / minimum {COVERAGE_MIN}"]
        xlabel, title = "Share of actual RVR inside p10-p90", "Backtest: interval coverage by level"

    axes[-1].set_xlabel(xlabel, fontsize = 9, color = TEXT_MUTED)
    fig.legend(handles, labels, loc = "upper right", frameon = False, fontsize = 9, ncol = 3)
    fig.suptitle(title, x = 0.01, ha = "left", fontsize = 13, fontweight = "bold", color = TEXT)
    fig.tight_layout(rect = (0, 0, 1, 0.96))

    if save_path is not None:
        fig.savefig(save_path, dpi = 150, facecolor = SURFACE, bbox_inches = "tight")

    return fig

# Backtest over time
def plot_backtest_over_time(
    backtest: pd.DataFrame,
    time_dimension: str = "sold_month",
    save_path: str | None = None
) -> plt.Figure:

    """
    Draw monthly bias and coverage on the test period, with 95% intervals.

    Description:
        Two panels, one measure each (no dual axis). Left: bias with its 95%
        interval, zero line and the bias threshold band. Right: coverage with
        its 95% interval, target 0.80 and minimum line.

    Args:
        backtest (pd.DataFrame) : Output of run_backtest() including time_dimension.
        time_dimension (str)    : Dimension holding the month (Default: "sold_month").
        save_path (str | None)  : Optional PNG path; not saved when None.

    Returns:
        plt.Figure: The figure.
    """

    from src.backtest import BIAS_THRESHOLD, COVERAGE_MIN

    data = backtest[backtest["dimension"] == time_dimension].sort_values("level")
    x = np.arange(len(data))
    fig, axes = plt.subplots(1, 2, figsize = (15, 4.8), facecolor = SURFACE)

    ax = axes[0]
    ax.axhspan(-BIAS_THRESHOLD, BIAS_THRESHOLD, color = GRID, alpha = 0.6, linewidth = 0)
    ax.axhline(0, color = AXIS, linewidth = 1)
    ax.fill_between(x, data["bias_ci_low"], data["bias_ci_high"], color = CATEGORICAL[0], alpha = 0.2, linewidth = 0)
    ax.plot(x, data["bias"], color = CATEGORICAL[0], linewidth = 2, marker = "o", markersize = 6, markeredgecolor = SURFACE)
    for xi, value in zip(x, data["bias"]):
        ax.annotate(f"{value:+.3f}", xy = (xi, value), xytext = (0, -14), textcoords = "offset points", ha = "center", fontsize = 8, color = TEXT)
    ax.set_xticks(x, labels = data["level"])
    _style_axis(ax, "Bias by sold month (actual - p50)", "Sold month", "Bias (RVR)")

    ax = axes[1]
    ax.axhline(0.80, color = AXIS, linewidth = 1)
    ax.axhline(COVERAGE_MIN, color = AXIS, linewidth = 1)
    ax.fill_between(x, data["coverage_ci_low"], data["coverage_ci_high"], color = CATEGORICAL[0], alpha = 0.2, linewidth = 0)
    ax.plot(x, data["coverage_80"], color = CATEGORICAL[0], linewidth = 2, marker = "o", markersize = 6, markeredgecolor = SURFACE)
    for xi, value in zip(x, data["coverage_80"]):
        ax.annotate(f"{value:.0%}", xy = (xi, value), xytext = (0, 8), textcoords = "offset points", ha = "center", fontsize = 8, color = TEXT)
    ax.annotate("Target 0.80", xy = (x[-1], 0.80), xytext = (4, 2), textcoords = "offset points", fontsize = 8, color = TEXT_MUTED)
    ax.annotate(f"Minimum {COVERAGE_MIN}", xy = (x[-1], COVERAGE_MIN), xytext = (4, 2), textcoords = "offset points", fontsize = 8, color = TEXT_MUTED)
    ax.set_xticks(x, labels = data["level"])
    ax.set_ylim(0, 1.02)
    _style_axis(ax, "p10-p90 coverage by sold month", "Sold month", "Coverage")

    fig.tight_layout()

    if save_path is not None:
        fig.savefig(save_path, dpi = 150, facecolor = SURFACE, bbox_inches = "tight")

    return fig

# Collateral under market scenarios
def plot_collateral_scenarios(
    collateral: pd.DataFrame,
    save_path: str | None = None
) -> plt.Figure:

    """
    Draw portfolio collateral (p50) and LTV by horizon for each market scenario.

    Description:
        Two panels, one measure each. Scenarios keep fixed colour slots in
        the order they appear, identified by the legend. LTV is on the
        origination financed amount (no amortisation), with LTV = 1 marked.

    Args:
        collateral (pd.DataFrame) : summarize_collateral() output stacked with a "scenario" column.
        save_path (str | None)    : Optional PNG path; not saved when None.

    Returns:
        plt.Figure: The figure.
    """

    fig, axes = plt.subplots(1, 2, figsize = (15, 4.8), facecolor = SURFACE)
    scenarios = list(dict.fromkeys(collateral["scenario"]))

    for name, color in zip(scenarios, CATEGORICAL):
        data = collateral[collateral["scenario"] == name]
        axes[0].plot(data["year"], data["collateral_base"] / 1e9, color = color, linewidth = 2, marker = "o", markersize = 5, markeredgecolor = SURFACE, label = name)
        axes[1].plot(data["year"], data["ltv_base"], color = color, linewidth = 2, marker = "o", markersize = 5, markeredgecolor = SURFACE, label = name)

    axes[0].set_ylim(bottom = 0)
    axes[0].legend(frameon = False, fontsize = 9, labelcolor = TEXT)
    _style_axis(axes[0], "Portfolio collateral (p50) by market scenario", "Years since contract", "THB billion")

    axes[1].axhline(1.0, color = AXIS, linewidth = 1)
    axes[1].legend(frameon = False, fontsize = 9, labelcolor = TEXT)
    _style_axis(axes[1], "LTV (p50) by market scenario", "Years since contract", "LTV on financed amount")

    fig.tight_layout()

    if save_path is not None:
        fig.savefig(save_path, dpi = 150, facecolor = SURFACE, bbox_inches = "tight")

    return fig
