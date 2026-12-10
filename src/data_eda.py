
import numpy as np
import pandas as pd
import warnings

from scipy.stats import shapiro, kstest, skew, kurtosis

warnings.simplefilter(action = "ignore", category = pd.errors.PerformanceWarning)

# Raw column names --> standard schema used by every downstream notebook
RAW_COLUMN_MAP = {
    "contractDate": "contract_date",
    "sellingDate": "sold_date",
    "newCarPrice": "car_price",
    "sellingPrice": "sold_price",
    "downPercent": "down_percent",
    "buildyear": "model_year",
    "groupColor": "color",
    "modelGroup": "car_model",
    "drive": "wheel",
    "gear": "transmission",
    "usedType": "used_type"
}

# Columns that must exist after renaming
REQUIRED_COLUMNS = [
    "contract_date", "sold_date", "car_price", "sold_price", "down_percent",
    "model_year", "color", "condition", "km", "car_model",
    "wheel", "transmission", "door", "engine", "fuel"
]

# Cleaning thresholds
RVR_MIN = 0.05
RVR_MAX = 1.05
MAX_AGE_MONTHS = 120

# Brand tier mapping by car model
LUXURY_MODELS = ["Camry", "Fortuner", "Lexus"]
PICKUP_MODELS = ["C-Cab", "B-Cab", "D-Cab"]

# Brand tier and segment
def add_segment(
    df: pd.DataFrame
) -> pd.DataFrame:

    """
    Add brand tier and Stage 1 segment from car model and fuel.

    Description:
        brand_tier is luxury for LUXURY_MODELS, pickup for PICKUP_MODELS and
        standard otherwise; segment = brand_tier + "_" + fuel. Shared by the
        cleaning pipeline and new-contract pricing so both use one rule.

    Args:
        df (pd.DataFrame) : Data with "car_model" and "fuel".

    Returns:
        pd.DataFrame: Copy of df with "brand_tier" and "segment".
    """

    df = df.copy()
    df["brand_tier"] = np.select(
        [df["car_model"].isin(LUXURY_MODELS), df["car_model"].isin(PICKUP_MODELS)],
        ["luxury", "pickup"],
        default = "standard"
    )
    df["segment"] = df["brand_tier"] + "_" + df["fuel"]

    return df

# Load raw data
def load_raw_data(
    path: str
) -> pd.DataFrame:

    """
    Load the raw used car CSV and rename columns to the standard schema.

    Description:
        Reads the raw transaction file, renames source columns using
        RAW_COLUMN_MAP (e.g. newCarPrice --> car_price), and checks that every
        column required by clean_and_engineer() is present. No rows are
        removed here; all filtering happens in clean_and_engineer().

    Args:
        path (str) : Path to the raw CSV file.

    Returns:
        pd.DataFrame: Raw data with standard snake_case column names.
    """

    df = pd.read_csv(path).rename(columns = RAW_COLUMN_MAP)

    missing = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns after renaming: {missing}")

    return df

# Months between two dates
def _months_between(
    start: pd.Series,
    end: pd.Series
) -> pd.Series:

    """
    Count completed calendar months between two date columns.

    Description:
        Month difference adjusted by one when the end day-of-month is earlier
        than the start day-of-month, so 2019-01-31 to 2019-02-28 is 0 months.
        Negative results are clipped to zero. Shared by clean_and_engineer()
        and summarize_cleaning() so both apply the identical definition.

    Args:
        start (pd.Series) : Start dates (datetime64).
        end (pd.Series)   : End dates (datetime64).

    Returns:
        pd.Series: Completed months, floored at zero.
    """

    months = (
        (end.dt.year - start.dt.year) * 12
        + (end.dt.month - start.dt.month)
        - (end.dt.day < start.dt.day).astype(int)
    )

    return months.clip(lower = 0)

# Cleaning log
def summarize_cleaning(
    df: pd.DataFrame
) -> pd.DataFrame:

    """
    Count the rows removed by each cleaning rule in clean_and_engineer().

    Description:
        Applies the same three rules, in the same order, as clean_and_engineer()
        and attributes each removed row to the first rule it breaks:
        (1) unparseable contract or sold date, (2) RVR outside
        [RVR_MIN, RVR_MAX], (3) age above MAX_AGE_MONTHS. Gives an audit trail
        of the sample before modelling.

    Args:
        df (pd.DataFrame) : Raw data from load_raw_data().

    Returns:
        pd.DataFrame: One row per step with columns
            {
                "rule"           : str - cleaning rule applied,
                "rows_removed"   : int - rows removed by this rule,
                "rows_remaining" : int - rows left after this rule
            }
    """

    contract_date = pd.to_datetime(df["contract_date"], errors = "coerce")
    sold_date = pd.to_datetime(df["sold_date"], errors = "coerce")
    rvr = df["sold_price"] / df["car_price"]
    age_months = _months_between(contract_date, sold_date)

    invalid_date = contract_date.isna() | sold_date.isna()
    invalid_rvr = ~invalid_date & ((rvr < RVR_MIN) | (rvr > RVR_MAX))
    invalid_age = ~invalid_date & ~invalid_rvr & (age_months > MAX_AGE_MONTHS)

    rules = [
        ("Invalid contract or sold date", invalid_date),
        (f"RVR outside [{RVR_MIN}, {RVR_MAX}]", invalid_rvr),
        (f"Age above {MAX_AGE_MONTHS} months", invalid_age)
    ]

    remaining = len(df)
    records = [{"rule": "Raw rows", "rows_removed": 0, "rows_remaining": remaining}]

    for rule, mask in rules:
        removed = int(mask.sum())
        remaining -= removed
        records.append({
            "rule": rule,
            "rows_removed": removed,
            "rows_remaining": remaining
        })

    return pd.DataFrame(records)

# Clean data
def clean_and_engineer(
    df: pd.DataFrame
) -> pd.DataFrame:

    """
    Clean raw car data and engineer features for RV Modelling.

    Description:
        Performs date parsing, RVR target construction, age calculation,
        imputation of missing values, outlier clipping, and segment
        construction. Produces the modelling-ready DataFrame.
        Rows with an unparseable contract or sold date (e.g. "1900-01-00")
        are dropped because age_months cannot be computed for them.

    Args:
        df (pd.DataFrame) : Raw DataFrame from load_raw_data().

    Returns:
        pd.DataFrame: Cleaned DataFrame with additional engineered columns:
            {
                "rvr"            : float  — sold_price / car_price,
                "age_months"     : int    — months from contract to sold date,
                "age_band"       : str    — 5 discrete age buckets,
                "km_per_month"   : float  — km / age_months,
                "sell_year"      : int    — year of sold_date,
                "sell_month"     : int    — month of sold_date,
                "model_age"      : int    — sold year minus model_year,
                "brand_tier"     : str    — luxury / standard / pickup,
                "segment"        : str    — brand_tier + "_" + fuel
            }
    """

    df = df.copy()

    # Parse dates and drop rows that cannot be parsed
    df["contract_date"] = pd.to_datetime(df["contract_date"], errors = "coerce")
    df["sold_date"] = pd.to_datetime(df["sold_date"], errors = "coerce")
    df = df.dropna(subset = ["contract_date", "sold_date"])

    # Target: Residual Value Ratio
    df["rvr"] = df["sold_price"] / df["car_price"]

    # Age in months
    df["age_months"] = _months_between(df["contract_date"], df["sold_date"])

    # Age band
    df["age_band"] = pd.cut(
        df["age_months"],
        bins = [0, 12, 24, 36, 48, np.inf],
        labels = ["0-12m", "13-24m", "25-36m", "37-48m", "48m+"],
        include_lowest = True
    )

    # km: clean and impute
    df["km"] = pd.to_numeric(df["km"], errors = "coerce")
    km_median = df.groupby("car_model")["km"].transform("median")
    df["km"] = df["km"].fillna(km_median).fillna(df["km"].median())

    # km per month
    df["km_per_month"] = (df["km"] / df["age_months"].clip(1)).round(1)

    # Sell date features
    df["sell_year"] = df["sold_date"].dt.year
    df["sell_month"] = df["sold_date"].dt.month

    # Model age
    df["model_age"] = df["sell_year"] - df["model_year"]

    # Missing color is kept as its own category
    df["color"] = df["color"].fillna("Unknown")

    # Brand tier and segment
    df = add_segment(df)

    # Clip extreme RVR (outlier: salvage or data error)
    df = df[(df["rvr"] >= RVR_MIN) & (df["rvr"] <= RVR_MAX)].copy()

    # Clip extreme age
    df = df[df["age_months"] <= MAX_AGE_MONTHS].copy()

    return df.reset_index(drop = True)

# EAD Summary
def print_data_summary(
    df: pd.DataFrame
) -> dict:

    """
    Print and return key data quality and distribution statistics.

    Description:
        Computes shape, null rates, RVR statistics, skewness, kurtosis,
        and Shapiro-Wilk normality test on RVR to guide Stage 2 dist choice.

    Args:
        df (pd.DataFrame) : Cleaned DataFrame.

    Returns:
        dict: {
            "n_rows"       : int   — number of rows after cleaning,
            "rvr_mean"     : float — mean RVR,
            "rvr_std"      : float — std of RVR,
            "skewness"     : float — skewness of RVR,
            "excess_kurt"  : float — excess kurtosis of RVR,
            "p_shapiro"    : float — Shapiro-Wilk p-value (sample),
            "recommended_dist" : str — suggested NGBoost distribution
        }
    """

    rvr = df["rvr"]
    sample = rvr.sample(min(500, len(rvr)), random_state = 42)
    _, p_sw = shapiro(sample)
    sk = float(skew(rvr))
    kt = float(kurtosis(rvr))

    if p_sw > 0.05:
        dist = "Normal"
    elif abs(sk) > 0.5 and sk > 0:
        dist = "LogNormal"
    elif abs(sk) > 0.5 and sk < 0:
        dist = "Laplace"
    elif kt > 3:
        dist = "Laplace"
    else:
        dist = "LogNormal"

    result = {
        "n_rows": int(len(df)),
        "rvr_mean": float(rvr.mean()),
        "rvr_std": float(rvr.std()),
        "skewness": round(sk, 4),
        "excess_kurt": round(kt, 4),
        "p_shapiro": round(p_sw, 4),
        "recommended_dist": dist
    }
    l = 30
    print("=" * 60)
    print("Data summary")
    print(f"{"Rows after cleaning":<{l}}: {result['n_rows']:,}")
    print(f"{"RVR Mean":<{l}}: {result['rvr_mean']:.4f}")
    print(f"{"RVR STD":<{l}}: {result['rvr_std']:.4f}")
    print(f"{"Skewness":<{l}}: {result['skewness']}")
    print(f"{"Excess kurtosis":<{l}}: {result['excess_kurt']}")
    print(f"{"Shapiro-Wilk":<{l}}: {result['p_shapiro']}")
    print(f"{"Recommended dist":<{l}}: {result['recommended_dist']}")
    print("=" * 60)

    return result
