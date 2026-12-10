
import numpy as np
import pandas as pd

# Backtesting thresholds
MAE_THRESHOLD = 0.05 #Flag if MAE of p50 exceeds 5% RVR
BIAS_THRESHOLD = 0.03 #Flag if |mean error| exceeds 3% RVR
COVERAGE_MIN = 0.70 #Flag if p10-p90 coverage falls below 70% (target 80%)
MIN_OBS = 30 #Levels with fewer rows are not reported
Z_95 = 1.959964

# Metrics for one group
def _group_metrics(
    grp: pd.DataFrame
) -> dict:

    """
    Compute backtesting metrics for one group of test rows.

    Description:
        Error = actual - predicted, so a negative bias means the model
        over-predicts RVR. The 95% interval of the bias uses the normal
        approximation; the 95% interval of coverage uses the Wilson score
        interval, which stays inside [0, 1] for small groups.

    Args:
        grp (pd.DataFrame) : Rows with rvr, theoretical_rvr, rvr_q10, rvr_q50, rvr_q90.

    Returns:
        dict: Metric name to value.
    """

    actual = grp["rvr"].to_numpy()
    error = actual - grp["rvr_q50"].to_numpy()
    n = len(grp)

    bias = error.mean()
    bias_se = error.std(ddof = 1) / np.sqrt(n) if n > 1 else np.nan

    inside = (actual >= grp["rvr_q10"].to_numpy()) & (actual <= grp["rvr_q90"].to_numpy())
    cov = inside.mean()
    centre = (cov + Z_95 ** 2 / (2 * n)) / (1 + Z_95 ** 2 / n)
    half = Z_95 * np.sqrt(cov * (1 - cov) / n + Z_95 ** 2 / (4 * n ** 2)) / (1 + Z_95 ** 2 / n)

    mae = np.abs(error).mean()
    mae_stage1 = np.abs(actual - grp["theoretical_rvr"].to_numpy()).mean()

    return {
        "n": n,
        "mae": mae,
        "mae_stage1": mae_stage1,
        "stage2_gain": 1 - mae / mae_stage1,
        "bias": bias,
        "bias_ci_low": bias - Z_95 * bias_se,
        "bias_ci_high": bias + Z_95 * bias_se,
        "within_5pct": (np.abs(error) <= 0.05).mean(),
        "coverage_80": cov,
        "coverage_ci_low": centre - half,
        "coverage_ci_high": centre + half,
        "interval_width": (grp["rvr_q90"] - grp["rvr_q10"]).mean()
    }

# Backtest across dimensions
def run_backtest(
    df: pd.DataFrame,
    dimensions: list,
    min_obs: int = MIN_OBS
) -> pd.DataFrame:

    """
    Backtest the two-stage model on the test set, overall and by dimension.

    Description:
        For the whole test set and for every level of every dimension,
        computes point accuracy (MAE, Stage 1 MAE, gain from Stage 2, share
        within 5%), bias with a 95% interval, p10-p90 coverage with a 95%
        interval, and interval width. Three flags are raised:
        - flag_mae      : MAE > MAE_THRESHOLD,
        - flag_bias     : |bias| > BIAS_THRESHOLD and the bias interval excludes 0,
        - flag_coverage : coverage < COVERAGE_MIN.
        Levels with fewer than min_obs rows are left out.

    Args:
        df (pd.DataFrame)  : Test predictions from Notebook 03.
        dimensions (list)  : Columns to slice by, e.g. ["segment", "used_type"].
        min_obs (int)      : Minimum rows per level (Default: MIN_OBS).

    Returns:
        pd.DataFrame: One row per (dimension, level), the first row being
            dimension "overall", with the metrics and flags above and
            "n_flags", the number of flags raised.
    """

    records = [{"dimension": "overall", "level": "All", **_group_metrics(df)}]

    for dim in dimensions:
        for level, grp in df.groupby(dim, observed = True):
            if len(grp) >= min_obs:
                records.append({"dimension": dim, "level": str(level), **_group_metrics(grp)})

    table = pd.DataFrame(records)
    table["flag_mae"] = table["mae"] > MAE_THRESHOLD
    table["flag_bias"] = (table["bias"].abs() > BIAS_THRESHOLD) & (
        (table["bias_ci_low"] > 0) | (table["bias_ci_high"] < 0)
    )
    table["flag_coverage"] = table["coverage_80"] < COVERAGE_MIN
    table["n_flags"] = table[["flag_mae", "flag_bias", "flag_coverage"]].sum(axis = 1)

    return table

# Flag report
def build_flag_report(
    backtest: pd.DataFrame
) -> pd.DataFrame:

    """
    List flagged levels with the finding and the follow-up action.

    Description:
        Bias points to the curve level (Stage 1) or to a market-wide shift,
        coverage points to the Stage 2 scale, and MAE alone points to
        missing Stage 2 information. Sorted by number of flags, then MAE.

    Args:
        backtest (pd.DataFrame) : Output of run_backtest().

    Returns:
        pd.DataFrame: Flagged rows with columns
            {"dimension", "level", "n", "mae", "bias", "coverage_80", "finding", "action"}
    """

    def describe(row: pd.Series) -> pd.Series:
        findings, actions = [], []
        if row["flag_bias"]:
            direction = "over-predicts" if row["bias"] < 0 else "under-predicts"
            findings.append(f"{direction} RVR by {abs(row['bias']):.3f}")
            actions.append("check Stage 1 curve level / market adjustment")
        if row["flag_coverage"]:
            findings.append(f"p10-p90 covers {row['coverage_80']:.0%} (target 80%)")
            actions.append("widen interval (Stage 2 scale)")
        if row["flag_mae"]:
            findings.append(f"MAE {row['mae']:.3f}")
            if not row["flag_bias"]:
                actions.append("review Stage 2 features for this group")
        return pd.Series({"finding": "; ".join(findings), "action": "; ".join(actions)})

    flagged = backtest[backtest["n_flags"] > 0].copy()
    flagged = pd.concat([flagged, flagged.apply(describe, axis = 1)], axis = 1)

    return (
        flagged.sort_values(["n_flags", "mae"], ascending = False)
        [["dimension", "level", "n", "mae", "bias", "coverage_80", "finding", "action"]]
        .reset_index(drop = True)
    )

# Market overlay calibration
def calibrate_market_overlay(
    df: pd.DataFrame,
    scenarios: dict,
    time_col: str = "sold_month"
) -> pd.DataFrame:

    """
    Calibrate market-wide stress factors from backtest periods.

    Description:
        For each scenario, the factor is the mean of actual / p50 RVR minus 1
        over the contracts sold in the scenario's months, i.e. the average
        proportional gap between realised prices and the model in that
        market. Coverage of the p10-p90 band in those months is reported
        before and after scaling the band by (1 + factor), as a check that
        the factor brings the band back around the outcomes.

    Args:
        df (pd.DataFrame) : Test predictions with rvr, rvr_q10/q50/q90 and time_col.
        scenarios (dict)  : Scenario name to list of months, e.g.
                            {"covid_peak": ["2020-04"]}. A scenario with an
                            empty list is the base case with factor 0.
        time_col (str)    : Month column (Default: "sold_month").

    Returns:
        pd.DataFrame: One row per scenario with columns
            {"scenario", "months", "n", "factor", "coverage_before", "coverage_after"}
    """

    records = []

    for name, months in scenarios.items():
        if not months:
            records.append({"scenario": name, "months": "", "n": 0, "factor": 0.0, "coverage_before": np.nan, "coverage_after": np.nan})
            continue

        grp = df[df[time_col].isin(months)]
        actual = grp["rvr"].to_numpy()
        factor = float((actual / grp["rvr_q50"].to_numpy()).mean() - 1)

        def coverage(scale: float) -> float:
            return float(((actual >= grp["rvr_q10"].to_numpy() * scale) & (actual <= grp["rvr_q90"].to_numpy() * scale)).mean())

        records.append({
            "scenario": name,
            "months": ", ".join(months),
            "n": len(grp),
            "factor": factor,
            "coverage_before": coverage(1.0),
            "coverage_after": coverage(1 + factor)
        })

    return pd.DataFrame(records)
