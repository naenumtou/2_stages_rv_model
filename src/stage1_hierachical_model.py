
import numpy as np
import pandas as pd
import pymc as pm
import pytensor.tensor as pt
import warnings

warnings.simplefilter(action = "ignore", category = pd.errors.PerformanceWarning)

# Segment indicators
def build_segment_indices(
    df: pd.DataFrame,
    segment_col: str,
    brand_col: str
) -> dict:

    """
    Build integer index arrays for hierarchical segment-brand structure.

    Description:
        Encodes segment and brand_tier columns to integer indices,
        and constructs a mapping from each segment to its parent brand.
        Required as inputs to PyMC hierarchical model.

    Args:
        df (pd.DataFrame) : Training DataFrame.
        segment_col (str)  : Column name for the segment variable.
        brand_col (str)    : Column name for the brand tier variable.

    Returns:
        dict: {
            "seg_idx"      : np.ndarray - integer segment index per row,
            "brand_idx"    : np.ndarray - integer brand index per row,
            "seg_names"    : list       - ordered list of segment names,
            "brand_names"  : list       - ordered list of brand names,
            "seg_to_brand" : np.ndarray - brand index for each segment,
            "n_seg"        : int        - number of unique segments,
            "n_brand"      : int        - number of unique brands
        }
    """

    segments = df[segment_col].astype("category")
    brands = df[brand_col].astype("category")

    seg_idx = segments.cat.codes.values
    brand_idx = brands.cat.codes.values
    seg_names = segments.cat.categories.tolist()
    brand_names = brands.cat.categories.tolist()

    seg_to_brand = (
        df.groupby(segment_col)[brand_col]
        .first()
        .astype("category")
        .cat.set_categories(brand_names)
        .cat.codes
        .values
    )

    return {
        "seg_idx": seg_idx,
        "brand_idx": brand_idx,
        "seg_names": seg_names,
        "brand_names": brand_names,
        "seg_to_brand": seg_to_brand,
        "n_seg": len(seg_names),
        "n_brand": len(brand_names)
    }

# Fitting Hierarchical Bayesian Weibull
def fit_hierarchical_weibull(
    df: pd.DataFrame,
    idx: dict,
    age_col: str = "age_months",
    rvr_col: str = "rvr",
    draws: int = 1000,
    tune: int = 1000,
    chains: int = 2,
    cores: int | None = None,
    target_accept: float = 0.99,
    init: str = "jitter+adapt_diag",
    estimate_r0: bool = True,
    random_seed: int = 42
) -> dict:

    """
    Fit Hierarchical Bayesian Weibull depreciation curve via PyMC.

    Description:
        Models RVR(t) = r0 * exp(-(t/lambda)^k) with:
        - r0 = initial retention at t = 0 (segment-level, logit scale, partial
          pooling). The data show RVR is about 0.65-0.7 for the youngest
          contracts, not 1.0; forcing r0 = 1 pushes k far below 1 (pickup_Diesel
          fitted on its own: k = 0.27, lambda = 217), which makes the two
          almost unidentifiable.
          Set estimate_r0 = False to recover r0 = 1 (RVR(t) = exp(-(t/lambda)^k)).
        - Brand-level hyperpriors for log(lambda) and log(k)
        - Segment-level parameters with partial pooling toward brand mean,
          written in non-centered form (mu + sigma * z) to avoid the funnel
          geometry that thin segments (e.g. pickup_CNG, 43 rows) create
        - Beta likelihood for bounded RVR in (0, 1)
        Partial pooling allows sparse segments to borrow strength from
        their parent brand tier, avoiding fallback to global defaults.
        The Beta likelihood is evaluated exactly on sufficient statistics per
        (segment, age) cell instead of per row, and row-level curve values are
        not stored in the trace, which keeps sampling fast and the trace small.

    Args:
        df (pd.DataFrame) : Training DataFrame.
        idx (dict)         : Output of build_segment_indices().
        age_col (str)      : Column name for age in months (Default: "age_months").
        rvr_col (str)      : Column name for RVR target (Default: "rvr").
        draws (int)        : Posterior draws per chain (Default: 1000).
        tune (int)         : Tuning steps per chain (Default: 1000).
        chains (int)       : Number of MCMC chains (Default: 2).
        cores (int | None) : Parallel chains; None lets PyMC decide (Default: None).
        target_accept (float) : NUTS target acceptance (Default: 0.99).
        init (str)         : NUTS initialisation (Default: "jitter+adapt_diag").
        estimate_r0 (bool) : Estimate the initial retention r0 per segment (Default: True).
        random_seed (int)  : Seed for reproducible sampling (Default: 42).

    Returns:
        dict: {
            "model"        : pm.Model - compiled PyMC model,
            "trace"        : az.InferenceData - posterior samples,
            "seg_names"    : list - segment name list,
            "brand_names"  : list - brand name list,
            "seg_to_brand" : np.ndarray - segment-to-brand mapping
        }
    """

    # Beta log-likelihood depends on the data only through n, sum(log y) and
    # sum(log(1 - y)) of the rows that share a (segment, age) cell, so the
    # likelihood is evaluated on cells (about 20x fewer than rows) exactly.
    cells = (
        pd.DataFrame({
            "seg": idx["seg_idx"],
            "age": df[age_col].values.astype(float),
            "log_y": np.log(df[rvr_col].values.clip(0.01, 0.99)),
            "log_1my": np.log(1 - df[rvr_col].values.clip(0.01, 0.99))
        })
        .groupby(["seg", "age"], as_index = False)
        .agg(n = ("age", "size"), s_log_y = ("log_y", "sum"), s_log_1my = ("log_1my", "sum"))
    )

    t = cells["age"].values
    cell_seg = cells["seg"].values
    n_cell = cells["n"].values.astype(float)
    s_log_y = cells["s_log_y"].values
    s_log_1my = cells["s_log_1my"].values

    with pm.Model() as model:

        # Brand-level hyperpriors for lambda (scale)
        mu_log_lam = pm.Normal(
            "mu_log_lam",
            mu = np.log(96),
            sigma = 0.7,
            shape = idx["n_brand"]
        )
        sigma_log_lam = pm.HalfNormal("sigma_log_lam", sigma = 0.3)

        # Brand-level hyperpriors for k (shape)
        mu_log_k = pm.Normal(
            "mu_log_k",
            mu = np.log(1.2),
            sigma = 0.3,
            shape = idx["n_brand"]
        )
        sigma_log_k = pm.HalfNormal("sigma_log_k", sigma = 0.2)

        # Segment-level parameters with partial pooling (non-centered)
        z_lam = pm.Normal("z_lam", mu = 0, sigma = 1, shape = idx["n_seg"])
        z_k = pm.Normal("z_k", mu = 0, sigma = 1, shape = idx["n_seg"])

        log_lam_seg = mu_log_lam[idx["seg_to_brand"]] + sigma_log_lam * z_lam
        log_k_seg = mu_log_k[idx["seg_to_brand"]] + sigma_log_k * z_k

        lam = pm.Deterministic("lam", pm.math.exp(log_lam_seg))
        k = pm.Deterministic("k",   pm.math.exp(log_k_seg))

        # Initial retention r0 (logit scale, non-centered partial pooling)
        if estimate_r0:
            mu_logit_r0 = pm.Normal(
                "mu_logit_r0",
                mu = np.log(0.7 / 0.3),
                sigma = 1.0,
                shape = idx["n_brand"]
            )
            sigma_logit_r0 = pm.HalfNormal("sigma_logit_r0", sigma = 0.5)
            z_r0 = pm.Normal("z_r0", mu = 0, sigma = 1, shape = idx["n_seg"])
            r0 = pm.Deterministic(
                "r0",
                pm.math.sigmoid(mu_logit_r0[idx["seg_to_brand"]] + sigma_logit_r0 * z_r0)
            )
        else:
            r0 = pm.math.ones(idx["n_seg"])

        # Weibull depreciation curve per (segment, age) cell
        theo_rvr = r0[cell_seg] * pm.math.exp(-((t / lam[cell_seg]) ** k[cell_seg]))

        # Beta likelihood on sufficient statistics (exact)
        kappa = pm.HalfNormal("kappa", sigma = 20)
        mu_obs = theo_rvr.clip(1e-6, 1 - 1e-6)
        alpha = mu_obs * kappa
        beta = (1 - mu_obs) * kappa

        pm.Potential(
            "rvr_loglik",
            pt.sum(
                n_cell * (pt.gammaln(kappa) - pt.gammaln(alpha) - pt.gammaln(beta))
                + (alpha - 1) * s_log_y
                + (beta - 1) * s_log_1my
            )
        )

        trace = pm.sample(
            draws = draws,
            tune = tune,
            chains = chains,
            cores = cores,
            target_accept = target_accept,
            init = init,
            random_seed = random_seed,
            progressbar = True
        )

    return {
        "model": model,
        "trace": trace,
        "seg_names": idx["seg_names"],
        "brand_names": idx["brand_names"],
        "seg_to_brand": idx["seg_to_brand"]
    }

# Posterior draws of curve parameters
def get_curve_params(
    bayes_result: dict
) -> tuple:

    """
    Return the posterior draws of lambda, k and r0 for every segment.

    Description:
        Flattens chains and draws into one axis. When the model was fitted
        without r0 (estimate_r0 = False) r0 is returned as ones, so every
        downstream function can use RVR(t) = r0 * exp(-(t/lambda)^k) alike.

    Args:
        bayes_result (dict) : Output of fit_hierarchical_weibull().

    Returns:
        tuple: (lam, k, r0), each np.ndarray of shape (n_draws, n_seg).
    """

    n_seg = len(bayes_result["seg_names"])
    posterior = bayes_result["trace"].posterior

    lam = posterior["lam"].values.reshape(-1, n_seg)
    k = posterior["k"].values.reshape(-1, n_seg)

    if "r0" in posterior:
        r0 = posterior["r0"].values.reshape(-1, n_seg)
    else:
        r0 = np.ones_like(lam)

    return lam, k, r0

# Compute posterior
def extract_posterior_features(
    df: pd.DataFrame,
    bayes_result: dict,
    segment_col: str = "segment",
    age_col: str = "age_months",
    rvr_col: str = "rvr",
    n_samples: int = 500
) -> pd.DataFrame:

    """
    Compute posterior mean, std, and credible interval of RVR(t) per row.

    Description:
        Samples n_samples draws from the posterior distributions of
        lambda and k per segment, vectorises Weibull computation over
        all draws and observations, then summarises into per-row features.
        The residual (actual - posterior mean) becomes the Stage 2 target.

    Args:
        df (pd.DataFrame)  : DataFrame (train or test).
        bayes_result (dict) : Output of fit_hierarchical_weibull().
        segment_col (str)   : Segment column name (Default: "segment").
        age_col (str)       : Age column name (Default: "age_months").
        rvr_col (str)       : RVR column name (Default: "rvr").
        n_samples (int)     : Posterior draws to sample (Default: 500).

    Returns:
        pd.DataFrame: Input df with additional columns:
            {
                "theoretical_rvr"     : float — posterior mean curve value,
                "theoretical_rvr_std" : float — posterior std (uncertainty),
                "theoretical_rvr_p10" : float — 10th percentile,
                "theoretical_rvr_p90" : float — 90th percentile,
                "curve_uncertainty"   : float — p90 - p10 width,
                "rvr_residual"        : float — actual_rvr - theoretical_rvr
            }
    """

    df = df.copy()
    trace = bayes_result["trace"]
    seg_names = bayes_result["seg_names"]

    seg_codes = (
        df[segment_col]
        .astype("category")
        .cat.set_categories(seg_names)
        .cat.codes
        .values
    )
    seg_codes = np.where(seg_codes < 0, 0, seg_codes) #Unknown segment --> fallback

    t = df[age_col].values.astype(float)

    lam_post, k_post, r0_post = get_curve_params(bayes_result)

    rng = np.random.default_rng(42)
    idx = rng.choice(lam_post.shape[0], n_samples, replace = False)
    lam_s = lam_post[idx] #(n_samples, n_seg)
    k_s = k_post[idx]
    r0_s = r0_post[idx]

    # Vectorised: (n_samples, n_obs)
    lam_obs = lam_s[:, seg_codes]
    k_obs = k_s[:, seg_codes]
    r0_obs = r0_s[:, seg_codes]
    rvr_samp = r0_obs * np.exp(-((t[None, :] / lam_obs) ** k_obs))

    df["theoretical_rvr"] = rvr_samp.mean(axis = 0)
    df["theoretical_rvr_std"] = rvr_samp.std(axis = 0)
    df["theoretical_rvr_p10"] = np.percentile(rvr_samp, 10, axis = 0)
    df["theoretical_rvr_p90"] = np.percentile(rvr_samp, 90, axis = 0)
    df["curve_uncertainty"] = df["theoretical_rvr_p90"] - df["theoretical_rvr_p10"]
    df["rvr_residual"] = df[rvr_col] - df["theoretical_rvr"]

    return df
# Convergence diagnostics
def check_convergence(
    bayes_result: dict
) -> dict:

    """
    Summarise MCMC convergence for the Stage 1 model.

    Description:
        Reports the worst R-hat, the smallest bulk and tail effective sample
        size, and the number of divergent transitions across all monitored
        parameters. Common thresholds: R-hat < 1.01, ESS > 400, no divergences.

    Args:
        bayes_result (dict) : Output of fit_hierarchical_weibull().

    Returns:
        dict: {
            "max_rhat"    : float - worst R-hat,
            "min_ess_bulk": float - smallest bulk ESS,
            "min_ess_tail": float - smallest tail ESS,
            "divergences" : int   - divergent transitions over all chains,
            "converged"   : bool  - True if all thresholds are met
        }
    """

    import arviz as az

    trace = bayes_result["trace"]
    var_names = ["lam", "k", "kappa", "mu_log_lam", "mu_log_k", "sigma_log_lam", "sigma_log_k"]
    if "r0" in trace.posterior:
        var_names += ["r0", "mu_logit_r0", "sigma_logit_r0"]
    table = az.summary(trace, var_names = var_names)

    max_rhat = float(table["r_hat"].max())
    min_ess_bulk = float(table["ess_bulk"].min())
    min_ess_tail = float(table["ess_tail"].min())
    divergences = int(trace.sample_stats["diverging"].sum())

    return {
        "max_rhat": round(max_rhat, 4),
        "min_ess_bulk": round(min_ess_bulk, 1),
        "min_ess_tail": round(min_ess_tail, 1),
        "divergences": divergences,
        "converged": bool(max_rhat < 1.01 and min_ess_bulk > 400 and divergences == 0)
    }

# Posterior parameter table
def summarize_posterior(
    bayes_result: dict,
    ages: tuple = (12, 36, 60)
) -> pd.DataFrame:

    """
    Tabulate posterior lambda, k and curve values for every segment.

    Description:
        For each segment returns the posterior mean and 90% interval of the
        Weibull scale (lambda) and shape (k), the posterior mean initial
        retention r0, plus the posterior mean RVR at the requested ages.
        A quick way to compare segments and to spot segments whose interval
        is wide because they rely on partial pooling.

    Args:
        bayes_result (dict) : Output of fit_hierarchical_weibull().
        ages (tuple)        : Ages in months at which to report the mean curve.

    Returns:
        pd.DataFrame: One row per segment with columns
            {
                "segment"              : str,
                "lam_mean", "lam_p05", "lam_p95" : float,
                "k_mean", "k_p05", "k_p95"       : float,
                "rvr_<age>m"           : float - posterior mean RVR at each age
            }
    """

    seg_names = bayes_result["seg_names"]
    lam, k, r0 = get_curve_params(bayes_result)

    table = pd.DataFrame({
        "segment": seg_names,
        "r0_mean": r0.mean(axis = 0),
        "lam_mean": lam.mean(axis = 0),
        "lam_p05": np.percentile(lam, 5, axis = 0),
        "lam_p95": np.percentile(lam, 95, axis = 0),
        "k_mean": k.mean(axis = 0),
        "k_p05": np.percentile(k, 5, axis = 0),
        "k_p95": np.percentile(k, 95, axis = 0)
    })

    for age in ages:
        table[f"rvr_{age}m"] = (r0 * np.exp(-((age / lam) ** k))).mean(axis = 0)

    return table

# Fit quality by segment
def evaluate_stage1_fit(
    df: pd.DataFrame,
    segment_col: str = "segment",
    rvr_col: str = "rvr",
    pred_col: str = "theoretical_rvr"
) -> pd.DataFrame:

    """
    Measure Stage 1 curve error by segment.

    Description:
        Compares the posterior-mean curve with the observed RVR. Bias is
        actual minus predicted, so a positive bias means the curve is too low.
        This is the error that Stage 2 is expected to reduce.

    Args:
        df (pd.DataFrame) : Output of extract_posterior_features().
        segment_col (str) : Segment column name (Default: "segment").
        rvr_col (str)     : Observed RVR column (Default: "rvr").
        pred_col (str)    : Stage 1 prediction column (Default: "theoretical_rvr").

    Returns:
        pd.DataFrame: One row per segment plus an "ALL" row with columns
            {"segment", "n", "mae", "rmse", "bias"}
    """

    error = (df[rvr_col] - df[pred_col]).rename("error")
    frame = pd.concat([df[segment_col], error], axis = 1)

    by_segment = frame.groupby(segment_col)["error"].agg(
        n = "size",
        mae = lambda x: x.abs().mean(),
        rmse = lambda x: np.sqrt((x ** 2).mean()),
        bias = "mean"
    ).reset_index().rename(columns = {segment_col: "segment"})

    total = pd.DataFrame([{
        "segment": "ALL",
        "n": len(frame),
        "mae": frame["error"].abs().mean(),
        "rmse": float(np.sqrt((frame["error"] ** 2).mean())),
        "bias": frame["error"].mean()
    }])

    return pd.concat([by_segment, total], ignore_index = True)
