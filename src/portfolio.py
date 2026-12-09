
import numpy as np
import pandas as pd

from ngboost import NGBRegressor

from src.stage1_hierachical_model import get_curve_params
from src.stage2_ngboost_model import add_rvr_quantiles

# Time grids for projected schedules
TIME_GRIDS = {
    "yearly": np.arange(12, 85, 12),
    "quarterly": np.arange(3, 85, 3),
    "monthly": np.arange(1, 85)
}

# Collateral grade cut-offs on p10 RVR (lower bound of each grade)
GRADE_BINS = [-np.inf, 0.35, 0.50, 0.65, np.inf]
GRADE_LABELS = ["D", "C", "B", "A"]

# Horizon feature frame
def build_horizon_frame(
    df_portfolio: pd.DataFrame,
    bayes_result: dict,
    t_arr: np.ndarray,
    n_posterior: int = 200,
    seed: int = 42
) -> pd.DataFrame:

    """
    Project every contract to every horizon with Stage 1 features in one pass.

    Description:
        Builds an (n_contracts x n_horizons) frame without Python loops.
        Stage 1 is evaluated as a numpy cube of shape
        (n_posterior, n_contracts, n_horizons) using
        RVR(t) = r0 * exp(-(t / lambda)^k) and summarised over the posterior
        draws. Features that change with the horizon are recomputed:
        age_months = t, age_band, and model_age = year of (contract_date + t)
        minus model_year. All other features keep the contract's values.
        Rows are ordered contract by contract, horizon fastest.

    Args:
        df_portfolio (pd.DataFrame) : One row per contract.
        bayes_result (dict)         : Output of fit_hierarchical_weibull().
        t_arr (np.ndarray)          : Horizons in months since contract date.
        n_posterior (int)           : Posterior draws used (Default: 200).
        seed (int)                  : Seed for the draw subsample (Default: 42).

    Returns:
        pd.DataFrame: n_contracts x n_horizons rows with column "contract_id"
            (the input index) plus the Stage 1 feature columns.
    """

    t_arr = np.asarray(t_arr, dtype = float)
    n_contract = len(df_portfolio)
    n_t = len(t_arr)

    # Segment codes; unseen segments fall back to the first segment
    seg_codes = pd.Categorical(df_portfolio["segment"], categories = bayes_result["seg_names"]).codes
    seg_codes = np.where(seg_codes < 0, 0, seg_codes)

    # Posterior subsample (n_posterior, n_seg)
    lam, k, r0 = get_curve_params(bayes_result)
    rng = np.random.default_rng(seed)
    draws = rng.choice(lam.shape[0], size = min(n_posterior, lam.shape[0]), replace = False)
    lam_c = lam[draws][:, seg_codes, None] #(n_posterior, n_contract, 1)
    k_c = k[draws][:, seg_codes, None]
    r0_c = r0[draws][:, seg_codes, None]

    # Stage 1 cube (n_posterior, n_contract, n_t)
    cube = r0_c * np.exp(-((t_arr[None, None, :] / lam_c) ** k_c))
    p10 = np.percentile(cube, 10, axis = 0)
    p90 = np.percentile(cube, 90, axis = 0)

    # Tile contracts across horizons
    frame = df_portfolio.loc[df_portfolio.index.repeat(n_t)].copy()
    frame.insert(0, "contract_id", df_portfolio.index.repeat(n_t))
    frame = frame.reset_index(drop = True)

    frame["age_months"] = np.tile(t_arr, n_contract)
    frame["age_band"] = pd.cut(
        frame["age_months"],
        bins = [0, 12, 24, 36, 48, np.inf],
        labels = ["0-12m", "13-24m", "25-36m", "37-48m", "48m+"],
        include_lowest = True
    )

    # Model age at the horizon date
    contract_month = frame["contract_date"].dt.year * 12 + frame["contract_date"].dt.month - 1
    frame["model_age"] = ((contract_month + frame["age_months"]) // 12).astype(int) - frame["model_year"]

    frame["theoretical_rvr"] = cube.mean(axis = 0).ravel()
    frame["theoretical_rvr_std"] = cube.std(axis = 0).ravel()
    frame["theoretical_rvr_p10"] = p10.ravel()
    frame["theoretical_rvr_p90"] = p90.ravel()
    frame["curve_uncertainty"] = (p90 - p10).ravel()

    return frame

# RVR and price paths
def predict_rvr_paths(
    df_portfolio: pd.DataFrame,
    bayes_result: dict,
    model: NGBRegressor,
    encoders: dict,
    t_arr: np.ndarray,
    n_posterior: int = 200
) -> pd.DataFrame:

    """
    Predict p10 / p50 / p90 RVR and price for every contract and horizon.

    Description:
        build_horizon_frame() for Stage 1, then one Stage 2 pred_dist() call
        on the whole projected frame. Works for a single contract (a vehicle
        schedule) and for the full portfolio alike.

    Args:
        df_portfolio (pd.DataFrame) : One row per contract.
        bayes_result (dict)         : Output of fit_hierarchical_weibull().
        model (NGBRegressor)        : Fitted Stage 2 model.
        encoders (dict)             : Output of build_encoder().
        t_arr (np.ndarray)          : Horizons in months since contract date.
        n_posterior (int)           : Posterior draws for Stage 1 (Default: 200).

    Returns:
        pd.DataFrame: Projected frame with rvr_q10/q50/q90, price_q10/q50/q90,
            year (= age_months / 12) and depreciation_pct (= 1 - p50 RVR, in %).
    """

    frame = build_horizon_frame(df_portfolio, bayes_result, t_arr, n_posterior)
    frame = add_rvr_quantiles(frame, model, encoders)
    frame["year"] = (frame["age_months"] / 12).round(2)
    frame["depreciation_pct"] = ((1 - frame["rvr_q50"]) * 100).round(1)

    return frame

# Portfolio collateral
def summarize_collateral(
    paths: pd.DataFrame
) -> pd.DataFrame:

    """
    Aggregate projected collateral value and LTV by horizon.

    Description:
        Collateral at each horizon is the sum of projected prices (stress =
        p10, base = p50, upside = p90). The financed amount is
        car_price x (1 - down_percent) at origination. Amortisation is not in
        the data, so LTV = financed amount / collateral is an upper bound of
        the true LTV, increasingly so at longer horizons.

    Args:
        paths (pd.DataFrame) : Output of predict_rvr_paths() for the portfolio.

    Returns:
        pd.DataFrame: One row per horizon with columns
            {"age_months", "year", "collateral_stress", "collateral_base",
             "collateral_upside", "financed_amount", "ltv_base", "ltv_stress"}
    """

    paths = paths.assign(financed_amount = paths["car_price"] * (1 - paths["down_percent"]))

    summary = (
        paths
        .groupby("age_months")
        .agg(
            collateral_stress = ("price_q10", "sum"),
            collateral_base = ("price_q50", "sum"),
            collateral_upside = ("price_q90", "sum"),
            financed_amount = ("financed_amount", "sum")
        )
        .reset_index()
    )

    summary.insert(1, "year", summary["age_months"] / 12)
    summary["ltv_base"] = summary["financed_amount"] / summary["collateral_base"]
    summary["ltv_stress"] = summary["financed_amount"] / summary["collateral_stress"]

    return summary

# Collateral grading
def assign_collateral_grade(
    df_portfolio: pd.DataFrame,
    bayes_result: dict,
    model: NGBRegressor,
    encoders: dict,
    target_age_months: int = 36,
    n_posterior: int = 200
) -> pd.DataFrame:

    """
    Grade every contract's collateral A-D on its stress RVR at one horizon.

    Description:
        Projects all contracts to target_age_months in one batch and grades on
        the p10 RVR: A >= 0.65, B >= 0.50, C >= 0.35, D < 0.35. The haircut is
        1 - p10 RVR, i.e. the share of the original car price that may not be
        recovered under stress.

    Args:
        df_portfolio (pd.DataFrame) : One row per contract.
        bayes_result (dict)         : Output of fit_hierarchical_weibull().
        model (NGBRegressor)        : Fitted Stage 2 model.
        encoders (dict)             : Output of build_encoder().
        target_age_months (int)     : Grading horizon in months (Default: 36).
        n_posterior (int)           : Posterior draws for Stage 1 (Default: 200).

    Returns:
        pd.DataFrame: Copy of df_portfolio with columns
            {"rvr_p10_t", "rvr_p50_t", "rvr_p90_t", "grade", "haircut_pct"}
    """

    paths = predict_rvr_paths(
        df_portfolio, bayes_result, model, encoders,
        t_arr = np.array([target_age_months]), n_posterior = n_posterior
    )

    graded = df_portfolio.copy()
    graded["rvr_p10_t"] = paths["rvr_q10"].to_numpy()
    graded["rvr_p50_t"] = paths["rvr_q50"].to_numpy()
    graded["rvr_p90_t"] = paths["rvr_q90"].to_numpy()
    graded["grade"] = pd.cut(graded["rvr_p10_t"], bins = GRADE_BINS, labels = GRADE_LABELS)
    graded["grade"] = graded["grade"].cat.reorder_categories(["A", "B", "C", "D"], ordered = True)
    graded["haircut_pct"] = ((1 - graded["rvr_p10_t"]) * 100).round(1)

    return graded
