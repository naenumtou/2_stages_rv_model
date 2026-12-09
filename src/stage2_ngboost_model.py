
import contextlib
import io
import numpy as np
import pandas as pd
import optuna

from category_encoders import LeaveOneOutEncoder
from ngboost import NGBRegressor
from ngboost.distns import Normal, Laplace
from ngboost.scores import LogScore
from sklearn.preprocessing import OrdinalEncoder
from sklearn.tree import DecisionTreeRegressor

optuna.logging.set_verbosity(optuna.logging.WARNING)

# Feature configuration
HIGH_CARD_COLS = ["car_model"]
LOW_CARD_COLS = ["used_type", "condition", "color", "wheel", "transmission", "fuel", "age_band"]

STAGE1_FEATURES = [
    "theoretical_rvr",
    "theoretical_rvr_std",
    "theoretical_rvr_p10",
    "theoretical_rvr_p90",
    "curve_uncertainty"
]

NUMERIC_FEATURES = [
    "age_months",
    "km_per_month",
    "model_age",
    "engine",
    "door",
    "down_percent"
]

FEATURE_COLS = STAGE1_FEATURES + NUMERIC_FEATURES + HIGH_CARD_COLS + LOW_CARD_COLS

# Candidate distributions for the residual (signed, so no LogNormal)
DIST_MAP = {"Normal": Normal, "Laplace": Laplace}

# Time-based validation split
def time_validation_split(
    df: pd.DataFrame,
    date_col: str = "sold_date",
    val_months: int = 6
) -> tuple:

    """
    Split training data into a fit set and a later validation set.

    Description:
        The last val_months of the training window become the validation set.
        It is used for distribution selection, Optuna tuning and early
        stopping, so the test period is never seen before final evaluation.

    Args:
        df (pd.DataFrame) : Training data from Notebook 02.
        date_col (str)    : Date column defining time order (Default: "sold_date").
        val_months (int)  : Length of the validation window in months (Default: 6).

    Returns:
        tuple: (df_fit, df_val) as pd.DataFrame.
    """

    cutoff = df[date_col].max().to_period("M").to_timestamp() - pd.DateOffset(months = val_months - 1)
    df_fit = df[df[date_col] < cutoff].copy()
    df_val = df[df[date_col] >= cutoff].copy()

    return df_fit, df_val

# Fit encoders
def build_encoder(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    loo_sigma: float = 0.01
) -> dict:

    """
    Fit Leave-One-Out and Ordinal encoders for the categorical features.

    Description:
        car_model is target-encoded with Leave-One-Out (each row's own target
        is excluded and Gaussian noise is added on the training set to limit
        leakage). Low-cardinality columns use OrdinalEncoder; categories not
        seen in training are encoded as -1 at inference.

    Args:
        X_train (pd.DataFrame) : Training features.
        y_train (pd.Series)    : Training target (rvr_residual).
        loo_sigma (float)      : Noise std added by LOO on training rows (Default: 0.01).

    Returns:
        dict: {
            "loo" : LeaveOneOutEncoder - fitted high-cardinality encoder,
            "ord" : OrdinalEncoder     - fitted low-cardinality encoder
        }
    """

    loo = LeaveOneOutEncoder(cols = HIGH_CARD_COLS, sigma = loo_sigma, random_state = 42)
    loo.fit(X_train[HIGH_CARD_COLS], y_train)

    ord_enc = OrdinalEncoder(handle_unknown = "use_encoded_value", unknown_value = -1)
    ord_enc.fit(X_train[LOW_CARD_COLS].astype(str))

    return {"loo": loo, "ord": ord_enc}

# Apply encoders
def apply_encoding(
    X: pd.DataFrame,
    encoders: dict,
    y: pd.Series | None = None
) -> np.ndarray:

    """
    Encode a feature DataFrame into a float matrix for NGBoost.

    Description:
        Pass y only for the rows the encoder was fitted on, so Leave-One-Out
        excludes each row's own target; validation, test and projected rows
        are encoded with the full category means.

    Args:
        X (pd.DataFrame)      : Features in FEATURE_COLS order.
        encoders (dict)       : Output of build_encoder().
        y (pd.Series | None)  : Target for training rows; None otherwise (Default: None).

    Returns:
        np.ndarray: Float matrix of shape (n_rows, n_features).
    """

    X = X[FEATURE_COLS].copy()

    if y is not None:
        X[HIGH_CARD_COLS] = encoders["loo"].transform(X[HIGH_CARD_COLS], y)
    else:
        X[HIGH_CARD_COLS] = encoders["loo"].transform(X[HIGH_CARD_COLS])

    X[LOW_CARD_COLS] = encoders["ord"].transform(X[LOW_CARD_COLS].astype(str))

    return X.astype(float).to_numpy()

# Build one NGBoost model
def _make_ngboost(
    dist_name: str,
    params: dict,
    n_estimators: int,
    early_stopping_rounds: int | None = 30
) -> NGBRegressor:

    """
    Construct an NGBRegressor from a parameter dict.

    Description:
        Shared by distribution selection, tuning and the final fit so all
        three use the same base learner and scoring rule (LogScore).

    Args:
        dist_name (str)                    : Key of DIST_MAP.
        params (dict)                      : max_depth, min_samples_leaf, learning_rate,
                                             minibatch_frac, col_sample.
        n_estimators (int)                 : Maximum boosting rounds.
        early_stopping_rounds (int | None) : Patience on the validation loss (Default: 30).

    Returns:
        NGBRegressor: Unfitted model.
    """

    base = DecisionTreeRegressor(
        max_depth = params["max_depth"],
        min_samples_leaf = params["min_samples_leaf"],
        random_state = 42
    )

    return NGBRegressor(
        Dist = DIST_MAP[dist_name],
        Score = LogScore,
        Base = base,
        n_estimators = n_estimators,
        learning_rate = params["learning_rate"],
        minibatch_frac = params["minibatch_frac"],
        col_sample = params["col_sample"],
        early_stopping_rounds = early_stopping_rounds,
        verbose = False,
        random_state = 42
    )

# Fit quietly
def _fit_quiet(
    model: NGBRegressor,
    X: np.ndarray,
    y: np.ndarray,
    X_val: np.ndarray | None = None,
    y_val: np.ndarray | None = None
) -> NGBRegressor:

    """
    Fit an NGBoost model without its console messages.

    Description:
        NGBoost prints a line on every fit that uses a validation set; the
        message is discarded so notebook output stays readable.

    Args:
        model (NGBRegressor)      : Unfitted model.
        X (np.ndarray)            : Training features.
        y (np.ndarray)            : Training target.
        X_val (np.ndarray | None) : Validation features for early stopping (Default: None).
        y_val (np.ndarray | None) : Validation target (Default: None).

    Returns:
        NGBRegressor: Fitted model.
    """

    with contextlib.redirect_stdout(io.StringIO()):
        if X_val is None:
            return model.fit(X, y)
        return model.fit(X, y, X_val = X_val, Y_val = y_val)

# Validation negative log-likelihood
def _val_nll(
    model: NGBRegressor,
    X_val: np.ndarray,
    y_val: np.ndarray
) -> float:

    """
    Mean negative log-likelihood of the validation target.

    Description:
        The proper scoring rule that NGBoost optimises (LogScore); it rewards
        both an accurate centre and a well-calibrated spread.

    Args:
        model (NGBRegressor) : Fitted model.
        X_val (np.ndarray)   : Encoded validation features.
        y_val (np.ndarray)   : Validation residuals.

    Returns:
        float: Mean NLL (lower is better).
    """

    return float(-model.pred_dist(X_val).logpdf(y_val).mean())

# Distribution selection
def select_distribution(
    X_fit: np.ndarray,
    y_fit: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray
) -> pd.DataFrame:

    """
    Compare candidate distributions on validation NLL with common settings.

    Description:
        Fits one NGBoost per distribution in DIST_MAP with identical default
        hyperparameters and early stopping, and ranks them by validation NLL.
        The best distribution is then tuned with Optuna.

    Args:
        X_fit (np.ndarray) : Encoded fit-set features.
        y_fit (np.ndarray) : Fit-set residuals.
        X_val (np.ndarray) : Encoded validation features.
        y_val (np.ndarray) : Validation residuals.

    Returns:
        pd.DataFrame: One row per distribution with columns
            {"dist", "val_nll", "val_mae", "best_iteration"}, best first.
    """

    default = {
        "max_depth": 4,
        "min_samples_leaf": 30,
        "learning_rate": 0.03,
        "minibatch_frac": 0.8,
        "col_sample": 0.8
    }
    records = []

    for name in DIST_MAP:
        model = _fit_quiet(_make_ngboost(name, default, n_estimators = 600), X_fit, y_fit, X_val, y_val)
        records.append({
            "dist": name,
            "val_nll": _val_nll(model, X_val, y_val),
            "val_mae": float(np.abs(model.predict(X_val) - y_val).mean()),
            "best_iteration": int(model.best_val_loss_itr or model.n_estimators)
        })

    return pd.DataFrame(records).sort_values("val_nll").reset_index(drop = True)

# Optuna tuning
def tune_ngboost(
    X_fit: np.ndarray,
    y_fit: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    dist_name: str,
    n_trials: int = 30,
    seed: int = 42
) -> dict:

    """
    Tune NGBoost hyperparameters with Optuna on validation NLL.

    Description:
        Each trial fits on the fit set with early stopping on the validation
        set. The objective is validation NLL, consistent with the LogScore
        used in training. The best number of boosting rounds is recorded so
        the final model can be refitted on all training data without a
        validation set.

    Args:
        X_fit (np.ndarray) : Encoded fit-set features.
        y_fit (np.ndarray) : Fit-set residuals.
        X_val (np.ndarray) : Encoded validation features.
        y_val (np.ndarray) : Validation residuals.
        dist_name (str)    : Distribution chosen by select_distribution().
        n_trials (int)     : Number of Optuna trials (Default: 30).
        seed (int)         : Sampler seed (Default: 42).

    Returns:
        dict: {
            "params"       : dict  - best hyperparameters,
            "n_estimators" : int   - best boosting rounds,
            "val_nll"      : float - best validation NLL,
            "trials"       : pd.DataFrame - all trials
        }
    """

    def objective(trial: optuna.Trial) -> float:
        params = {
            "max_depth": trial.suggest_int("max_depth", 2, 6),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 10, 100),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.1, log = True),
            "minibatch_frac": trial.suggest_float("minibatch_frac", 0.5, 1.0),
            "col_sample": trial.suggest_float("col_sample", 0.5, 1.0)
        }
        model = _fit_quiet(_make_ngboost(dist_name, params, n_estimators = 800), X_fit, y_fit, X_val, y_val)
        trial.set_user_attr("n_estimators", int(model.best_val_loss_itr or model.n_estimators) + 1)
        return _val_nll(model, X_val, y_val)

    study = optuna.create_study(direction = "minimize", sampler = optuna.samplers.TPESampler(seed = seed))
    study.optimize(objective, n_trials = n_trials)

    return {
        "params": study.best_params,
        "n_estimators": study.best_trial.user_attrs["n_estimators"],
        "val_nll": float(study.best_value),
        "trials": study.trials_dataframe()
    }

# Final model
def train_ngboost(
    X_train: np.ndarray,
    y_train: np.ndarray,
    tuning: dict,
    dist_name: str
) -> NGBRegressor:

    """
    Refit NGBoost on all training data with the tuned settings.

    Description:
        Uses the best hyperparameters and the early-stopped number of rounds
        from tune_ngboost(). No validation set is used here, so the test
        period stays fully out of sample.

    Args:
        X_train (np.ndarray) : Encoded features of the full training set.
        y_train (np.ndarray) : Residuals of the full training set.
        tuning (dict)        : Output of tune_ngboost().
        dist_name (str)      : Distribution name.

    Returns:
        NGBRegressor: Fitted model.
    """

    model = _make_ngboost(
        dist_name,
        tuning["params"],
        n_estimators = tuning["n_estimators"],
        early_stopping_rounds = None
    )

    return _fit_quiet(model, X_train, y_train)

# Quantile prediction
def predict_quantiles(
    model: NGBRegressor,
    X: np.ndarray,
    quantiles: tuple = (0.1, 0.5, 0.9)
) -> np.ndarray:

    """
    Predict residual quantiles from the NGBoost distribution.

    Description:
        One pred_dist() call for the whole matrix, then the inverse CDF of the
        fitted distribution at each quantile level. Quantiles of one
        parametric distribution are monotone by construction; a running
        maximum across levels is kept as a cheap vectorised guard against
        numerical ties.

    Args:
        model (NGBRegressor) : Fitted NGBoost model.
        X (np.ndarray)       : Encoded features, shape (n_rows, n_features).
        quantiles (tuple)    : Quantile levels in increasing order (Default: (0.1, 0.5, 0.9)).

    Returns:
        np.ndarray: Residual quantiles, shape (n_rows, len(quantiles)).
    """

    dist = model.pred_dist(X).dist
    raw = np.column_stack([dist.ppf(q) for q in quantiles])

    return np.maximum.accumulate(raw, axis = 1)

# Add RVR and price quantiles
def add_rvr_quantiles(
    df: pd.DataFrame,
    model: NGBRegressor,
    encoders: dict
) -> pd.DataFrame:

    """
    Combine Stage 1 and Stage 2 into p10 / p50 / p90 RVR and price.

    Description:
        RVR quantile = theoretical_rvr (Stage 1) + residual quantile (Stage 2),
        clipped to [0.01, 1.0]. Price quantile = car_price x RVR quantile.

    Args:
        df (pd.DataFrame)    : Rows with FEATURE_COLS, theoretical_rvr and car_price.
        model (NGBRegressor) : Fitted Stage 2 model.
        encoders (dict)      : Output of build_encoder().

    Returns:
        pd.DataFrame: Copy of df with rvr_q10/q50/q90 and price_q10/q50/q90.
    """

    df = df.copy()
    residual_q = predict_quantiles(model, apply_encoding(df, encoders))

    for i, label in enumerate(["q10", "q50", "q90"]):
        df[f"rvr_{label}"] = (df["theoretical_rvr"].to_numpy() + residual_q[:, i]).clip(0.01, 1.0)
        df[f"price_{label}"] = (df["car_price"] * df[f"rvr_{label}"]).round(0)

    return df

# Evaluation
def evaluate_predictions(
    df: pd.DataFrame,
    quantiles: tuple = (0.1, 0.5, 0.9)
) -> pd.DataFrame:

    """
    Evaluate Stage 1 alone and the full two-stage model on the same rows.

    Description:
        Point accuracy (MAE, bias = actual - predicted, share within 3% and
        5% RVR) for the Stage 1 curve and the two-stage p50, plus interval
        quality for the two-stage model: empirical coverage of the p10-p90
        band (target 0.80), mean band width and pinball loss per quantile.

    Args:
        df (pd.DataFrame) : Output of add_rvr_quantiles() with column "rvr".
        quantiles (tuple) : Quantile levels evaluated (Default: (0.1, 0.5, 0.9)).

    Returns:
        pd.DataFrame: Metrics as rows, columns "stage1" and "two_stage".
    """

    actual = df["rvr"].to_numpy()
    rows = {}

    for name, pred in [("stage1", df["theoretical_rvr"].to_numpy()), ("two_stage", df["rvr_q50"].to_numpy())]:
        error = actual - pred
        rows[name] = {
            "mae": np.abs(error).mean(),
            "bias": error.mean(),
            "within_3pct": (np.abs(error) <= 0.03).mean(),
            "within_5pct": (np.abs(error) <= 0.05).mean()
        }

    p10 = df["rvr_q10"].to_numpy()
    p90 = df["rvr_q90"].to_numpy()
    rows["two_stage"]["coverage_80"] = ((actual >= p10) & (actual <= p90)).mean()
    rows["two_stage"]["interval_width"] = (p90 - p10).mean()

    for q in quantiles:
        pred = df[f"rvr_q{int(q * 100)}"].to_numpy()
        loss = np.where(actual >= pred, q * (actual - pred), (1 - q) * (pred - actual))
        rows["two_stage"][f"pinball_q{int(q * 100)}"] = loss.mean()

    return pd.DataFrame(rows)
