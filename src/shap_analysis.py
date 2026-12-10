
import numpy as np
import pandas as pd
import shap

from ngboost import NGBRegressor

from src.stage2_ngboost_model import FEATURE_COLS, HIGH_CARD_COLS, LOW_CARD_COLS, apply_encoding

# Distribution parameters explained by SHAP
PARAM_INDEX = {"loc": 0, "log_scale": 1}

# Exact SHAP for NGBoost
def compute_ngboost_shap(
    model: NGBRegressor,
    df: pd.DataFrame,
    encoders: dict
) -> dict:

    """
    Compute exact SHAP values for both NGBoost distribution parameters.

    Description:
        NGBoost fits one tree ensemble per distribution parameter, so
        TreeExplainer gives exact SHAP values for each (no sampling, unlike
        KernelExplainer):
        - loc       : the mean residual, i.e. the shift Stage 2 applies to the
                      Stage 1 curve (moves p50 and the whole band),
        - log_scale : the log standard deviation, i.e. how wide the p10-p90
                      band is for the contract.
        For each parameter, base value + sum of SHAP values equals the
        model's output for that row (additivity is checked).

    Args:
        model (NGBRegressor) : Fitted Stage 2 model.
        df (pd.DataFrame)    : Rows to explain, with FEATURE_COLS.
        encoders (dict)      : Output of build_encoder().

    Returns:
        dict: {
            "loc"       : pd.DataFrame - SHAP values for loc (rows x features),
            "log_scale" : pd.DataFrame - SHAP values for log scale,
            "base"      : dict         - base value per parameter,
            "max_additivity_error" : float - largest reconstruction error
        }
    """

    X = apply_encoding(df, encoders)
    params = model.pred_dist(X).params
    targets = {"loc": params["loc"], "log_scale": np.log(params["scale"])}

    result = {"base": {}}
    errors = []

    for name, index in PARAM_INDEX.items():
        explainer = shap.TreeExplainer(model, model_output = index)
        values = explainer.shap_values(X)
        base = float(np.ravel(explainer.expected_value)[0])

        result[name] = pd.DataFrame(values, columns = FEATURE_COLS, index = df.index)
        result["base"][name] = base
        errors.append(np.abs(values.sum(axis = 1) + base - targets[name]).max())

    result["max_additivity_error"] = float(max(errors))

    return result

# Global importance
def shap_importance(
    shap_result: dict
) -> pd.DataFrame:

    """
    Rank features by mean absolute SHAP for location and scale.

    Description:
        mean |SHAP| of loc is in RVR units: the average size of the shift a
        feature makes to the predicted RVR. mean |SHAP| of log_scale is in
        log units of the predictive standard deviation. The share columns
        give each feature's percentage of the total for that parameter.

    Args:
        shap_result (dict) : Output of compute_ngboost_shap().

    Returns:
        pd.DataFrame: One row per feature, sorted by loc importance, with columns
            {"feature", "loc_mean_abs", "loc_share", "scale_mean_abs", "scale_share"}
    """

    loc = shap_result["loc"].abs().mean()
    scale = shap_result["log_scale"].abs().mean()

    table = pd.DataFrame({
        "feature": loc.index,
        "loc_mean_abs": loc.to_numpy(),
        "loc_share": (loc / loc.sum()).to_numpy(),
        "scale_mean_abs": scale.to_numpy(),
        "scale_share": (scale / scale.sum()).to_numpy()
    })

    return table.sort_values("loc_mean_abs", ascending = False).reset_index(drop = True)

# Effect by category
def shap_by_category(
    shap_values: pd.DataFrame,
    df: pd.DataFrame,
    columns: list | None = None,
    min_count: int = 30
) -> pd.DataFrame:

    """
    Average SHAP value of each level of the categorical features.

    Description:
        Encoded categoricals (ordinal codes, LOO means) are not readable on a
        dependence plot, so the effect is reported per original level: the
        mean SHAP value of the rows with that level. Levels with fewer than
        min_count rows are dropped.

    Args:
        shap_values (pd.DataFrame) : SHAP values for one parameter (e.g. shap_result["loc"]).
        df (pd.DataFrame)          : The explained rows with original categorical values.
        columns (list | None)      : Categorical features to report; None = all (Default: None).
        min_count (int)            : Minimum rows per level (Default: 30).

    Returns:
        pd.DataFrame: Columns {"feature", "level", "n", "mean_shap"}, sorted
            by feature and mean_shap.
    """

    columns = columns or HIGH_CARD_COLS + LOW_CARD_COLS
    frames = []

    for col in columns:
        grouped = (
            pd.DataFrame({"level": df[col].astype(str), "shap": shap_values[col]})
            .groupby("level")["shap"]
            .agg(n = "size", mean_shap = "mean")
            .reset_index()
            .query("n >= @min_count")
        )
        grouped.insert(0, "feature", col)
        frames.append(grouped)

    return (
        pd.concat(frames, ignore_index = True)
        .sort_values(["feature", "mean_shap"], ascending = [True, False])
        .reset_index(drop = True)
    )

# Single contract explanation
def explain_contract(
    shap_result: dict,
    df: pd.DataFrame,
    row_label: object,
    top_n: int = 8
) -> pd.DataFrame:

    """
    Decompose one contract's p50 RVR from the Stage 1 curve to the final value.

    Description:
        p50 RVR = Stage 1 curve + Stage 2 loc, and Stage 2 loc = base value +
        sum of feature SHAP values. The top_n features by absolute SHAP are
        listed; the rest are grouped as "Other features". The cumulative
        column walks from the curve to the final p50, ready for a waterfall.
        Assumes p50 was not clipped at the [0.01, 1.0] bounds.

    Args:
        shap_result (dict) : Output of compute_ngboost_shap().
        df (pd.DataFrame)  : Explained rows with theoretical_rvr and rvr_q50.
        row_label (object) : Index label of the contract to explain.
        top_n (int)        : Number of individual features shown (Default: 8).

    Returns:
        pd.DataFrame: Columns {"component", "value", "contribution", "cumulative"}.
    """

    row = df.loc[row_label]
    contrib = shap_result["loc"].loc[row_label]
    order = contrib.abs().sort_values(ascending = False).index

    records = [
        {"component": "Stage 1 curve", "value": "", "contribution": row["theoretical_rvr"]},
        {"component": "Stage 2 base", "value": "", "contribution": shap_result["base"]["loc"]}
    ]

    for feature in order[:top_n]:
        records.append({"component": feature, "value": str(row[feature]), "contribution": contrib[feature]})

    records.append({"component": "Other features", "value": "", "contribution": contrib[order[top_n:]].sum()})

    table = pd.DataFrame(records)
    table["cumulative"] = table["contribution"].cumsum()

    return table
