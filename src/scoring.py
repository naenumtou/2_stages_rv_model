
import numpy as np
import pandas as pd

from src.data_eda import add_segment
from src.portfolio import predict_rvr_paths, assign_collateral_grade

# Fields a new contract must provide
INPUT_COLS = [
    "contract_id",
    "contract_date",
    "term_months",
    "car_model",
    "model_year",
    "car_price",
    "down_percent",
    "used_type",
    "condition",
    "color",
    "wheel",
    "transmission",
    "door",
    "engine",
    "fuel",
    "km_per_month"
]

# Categorical and numeric fields checked against the training data
CHECK_CATEGORICAL = ["car_model", "used_type", "condition", "color", "wheel", "transmission", "fuel"]
CHECK_NUMERIC = ["car_price", "down_percent", "door", "engine", "km_per_month"]

# Reference profile from training data
def build_input_profile(
    df_train: pd.DataFrame,
    bayes_result: dict,
    max_age_months: int = 84
) -> dict:

    """
    Record what the model has seen, to check new contracts against it.

    Description:
        Stores the categories of each checked categorical field, the 1st and
        99th percentiles of each checked numeric field, the Stage 1 segments,
        and the longest horizon supported by the data. New contracts outside
        this profile are flagged before scoring.

    Args:
        df_train (pd.DataFrame) : Training data used to fit the models.
        bayes_result (dict)     : Output of fit_hierarchical_weibull().
        max_age_months (int)    : Longest horizon allowed for scoring (Default: 84).

    Returns:
        dict: {
            "categories"     : dict - allowed levels per categorical field,
            "numeric_range"  : dict - (p01, p99) per numeric field,
            "segments"       : list - Stage 1 segments,
            "max_age_months" : int  - longest supported horizon,
            "train_period"   : tuple - first and last sold date in training
        }
    """

    return {
        "categories": {col: sorted(df_train[col].astype(str).unique()) for col in CHECK_CATEGORICAL},
        "numeric_range": {
            col: (float(df_train[col].quantile(0.01)), float(df_train[col].quantile(0.99)))
            for col in CHECK_NUMERIC
        },
        "segments": list(bayes_result["seg_names"]),
        "max_age_months": max_age_months,
        "train_period": (df_train["sold_date"].min(), df_train["sold_date"].max())
    }

# Input checks
def check_new_contracts(
    df_new: pd.DataFrame,
    profile: dict
) -> pd.DataFrame:

    """
    Check every new contract against the input profile before scoring.

    Description:
        Each issue is one row with a severity:
        - reject  : the contract cannot be scored (missing value, segment
                    without a Stage 1 curve, term beyond the supported horizon);
        - warning : the contract is scored but the input is outside what the
                    model has seen (unseen category, numeric value outside the
                    training 1st-99th percentile range).
        Missing columns stop scoring altogether and raise an error.

    Args:
        df_new (pd.DataFrame) : New contracts with INPUT_COLS.
        profile (dict)        : Output of build_input_profile().

    Returns:
        pd.DataFrame: Columns {"contract_id", "field", "value", "severity", "message"};
            empty when every contract passes.
    """

    missing_cols = [col for col in INPUT_COLS if col not in df_new.columns]
    if missing_cols:
        raise ValueError(f"New contracts are missing required columns: {missing_cols}")

    df = add_segment(df_new)
    issues = []

    def add(contract_id: object, field: str, value: object, severity: str, message: str) -> None:
        issues.append({"contract_id": contract_id, "field": field, "value": value, "severity": severity, "message": message})

    for _, row in df.iterrows():
        cid = row["contract_id"]

        for col in INPUT_COLS:
            if pd.isna(row[col]):
                add(cid, col, None, "reject", "Missing value")

        if row["segment"] not in profile["segments"]:
            add(cid, "segment", row["segment"], "reject", "No Stage 1 curve for this segment")

        if pd.notna(row["term_months"]) and row["term_months"] > profile["max_age_months"]:
            add(cid, "term_months", row["term_months"], "reject", f"Term beyond {profile['max_age_months']} months seen in data")

        for col in CHECK_CATEGORICAL:
            if pd.notna(row[col]) and str(row[col]) not in profile["categories"][col]:
                add(cid, col, row[col], "warning", "Category not seen in training; treated as unknown")

        for col in CHECK_NUMERIC:
            low, high = profile["numeric_range"][col]
            if pd.notna(row[col]) and not low <= row[col] <= high:
                add(cid, col, row[col], "warning", f"Outside training range [{low:,.2f}, {high:,.2f}]")

    return pd.DataFrame(issues, columns = ["contract_id", "field", "value", "severity", "message"])

# Score new contracts
def score_new_contracts(
    df_new: pd.DataFrame,
    profile: dict,
    bayes_result: dict,
    stage2: dict,
    schedule_months: np.ndarray = np.arange(12, 85, 12)
) -> dict:

    """
    Project residual value for new contracts that have no sale yet.

    Description:
        Runs the input checks, drops rejected contracts, then for the rest:
        - RV at maturity: p10 / p50 / p90 RVR and price at term_months;
        - schedule: p10 / p50 / p90 RVR and price at each horizon in
          schedule_months up to each contract's term;
        - collateral grade at the calibrated horizon with the fixed cut-offs
          (rvr_q10_grade_horizon keeps the p10 used, so the grade can be
          recomputed after a market overlay).
        Horizons are counted from contract_date, the same clock the model
        was trained on (age_months = contract date to sale date).

    Args:
        df_new (pd.DataFrame)       : New contracts with INPUT_COLS.
        profile (dict)              : Output of build_input_profile().
        bayes_result (dict)         : Stage 1 model.
        stage2 (dict)               : Stage 2 bundle with "model", "encoders", "grade_cutoffs".
        schedule_months (np.ndarray) : Horizons for the schedule (Default: 12 to 84 by 12).

    Returns:
        dict: {
            "checks"   : pd.DataFrame - output of check_new_contracts(),
            "maturity" : pd.DataFrame - one row per scored contract with RV at term and grade,
            "schedule" : pd.DataFrame - one row per contract and horizon
        }
    """

    checks = check_new_contracts(df_new, profile)
    rejected = set(checks.loc[checks["severity"] == "reject", "contract_id"])

    df = add_segment(df_new[~df_new["contract_id"].isin(rejected)]).set_index("contract_id")
    model, encoders = stage2["model"], stage2["encoders"]

    # RV at maturity: every contract at its own term
    maturity_paths = pd.concat(
        [
            predict_rvr_paths(group, bayes_result, model, encoders, t_arr = np.array([term]))
            for term, group in df.groupby("term_months")
        ]
    ).set_index("contract_id").loc[df.index]

    graded = assign_collateral_grade(df, bayes_result, model, encoders, stage2["grade_cutoffs"])

    maturity = df.reset_index()[["contract_id", "car_model", "segment", "used_type", "car_price", "down_percent", "term_months"]].copy()
    for col in ["rvr_q10", "rvr_q50", "rvr_q90", "price_q10", "price_q50", "price_q90"]:
        maturity[f"{col}_at_term"] = maturity_paths[col].to_numpy()
    maturity["financed_amount"] = maturity["car_price"] * (1 - maturity["down_percent"])
    maturity["rvr_q10_grade_horizon"] = graded["rvr_p10_t"].to_numpy()
    maturity["grade"] = graded["grade"].to_numpy()
    maturity["haircut_pct"] = graded["haircut_pct"].to_numpy()

    # Schedule up to each contract's term
    schedule = predict_rvr_paths(df, bayes_result, model, encoders, t_arr = schedule_months)
    schedule = schedule[schedule["age_months"] <= schedule["term_months"]].reset_index(drop = True)
    month_index = schedule["contract_date"].dt.year * 12 + schedule["contract_date"].dt.month - 1 + schedule["age_months"].astype(int)
    schedule["valuation_month"] = pd.to_datetime({"year": month_index // 12, "month": month_index % 12 + 1, "day": 1})

    return {
        "checks": checks,
        "maturity": maturity,
        "schedule": schedule
    }
