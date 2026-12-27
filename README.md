# Used-Car Residual Value Model via Two-Stage Hierarchical Bayesian Weibull and NGBoost

![Python](https://img.shields.io/badge/Python-3.13%2B-blue?logo=python&style=for-the-badge)
![Pandas](https://img.shields.io/badge/pandas-Data%20Analysis-purple?logo=pandas&style=for-the-badge)
![NumPy](https://img.shields.io/badge/NumPy-Numerical-green?logo=numpy&style=for-the-badge)
![SciPy](https://img.shields.io/badge/SciPy-Scientific%20Computing-blue?logo=scipy&style=for-the-badge)
![PyMC](https://img.shields.io/badge/PyMC-Bayesian%20Modeling-1f5c99?style=for-the-badge)
![NGBoost](https://img.shields.io/badge/NGBoost-Probabilistic%20Boosting-orange?style=for-the-badge)
![scikit-learn](https://img.shields.io/badge/scikit--learn-Machine%20Learning-f7931e?logo=scikitlearn&logoColor=white&style=for-the-badge)
![Optuna](https://img.shields.io/badge/Optuna-Tuning-2f6db5?style=for-the-badge)
![SHAP](https://img.shields.io/badge/SHAP-Explainability-ff0055?style=for-the-badge)
![Matplotlib](https://img.shields.io/badge/Matplotlib-Visualization-blueviolet?style=for-the-badge&logo=Plotly&logoColor=white)
![MIT](https://img.shields.io/badge/License-MIT-green?style=for-the-badge)

This repository implements a **probabilistic Residual Value (RV) model** for used vehicles financed under hire-purchase contracts. The model estimates the **residual value ratio (RVR)**, the sale price as a share of the car price, at any horizon after the contract date, together with its **p10 / p50 / p90** range. It is designed for collateral valuation in credit risk: stress collateral for LGD, LTV monitoring, collateral grading and market stress scenarios. The approach separates the depreciation curve shared by a vehicle segment (Stage 1, Hierarchical Bayesian Weibull) from the contract-level deviation around that curve (Stage 2, NGBoost), so each stage explains what it can explain best.

## Overview
Residual value is hard to model with a single regression for three reasons. Depreciation is non-linear in time. Segments are uneven: some have thousands of sales, others fewer than fifty. And a credit use needs the stress value, not only the expected value, so the output must be a distribution.

The implementation emphasises:
- A depreciation curve per segment with partial pooling, so thin segments borrow strength from their brand tier
- A full predictive distribution per contract from one model, with quantiles that cannot cross
- Strict out-of-time validation: tuning on a validation window inside training, a single final evaluation on the test period
- Vectorised projection: the whole portfolio at every horizon in one Stage 1 broadcast and one NGBoost call
- Exact explainability for both the location and the width of the predicted distribution
- A market overlay calibrated from the backtest, applied outside the models as a stress scenario

```
Stage 1 - Hierarchical Bayesian Weibull (segment = brand_tier x fuel)
          RVR(t) = r0 x exp(-(t / lambda)^k), partial pooling by brand tier
                    |
                    v
          theoretical_rvr, curve uncertainty, rvr_residual = rvr - theoretical_rvr
                    |
                    v
Stage 2 - NGBoost on rvr_residual (vehicle and contract features)
          Normal(loc, scale) per contract -> residual p10 / p50 / p90
                    |
                    v
          RVR quantile   = theoretical_rvr + residual quantile
          Price quantile = car_price x RVR quantile
                    |
                    v
Uses    - Schedules, portfolio collateral and LTV, collateral grade A-D,
          market stress overlay, pricing of new contracts
```

## Project Structure
```
2_stages_rv_model/
├── data/
│   ├── raw/
│   │   └── usedcar_dataset.csv                   #Raw transactions (26,235 rows)
│   ├── new/
│   │   └── new_contracts.csv                     #Example new contracts to price
│   └── processed/
│       ├── car_data.parquet                      #Cleaned data (NB01)
│       ├── train_data.parquet                    #Train with Stage 1 features (NB02)
│       ├── test_data.parquet                     #Test with Stage 1 features (NB02)
│       ├── test_predictions.parquet              #Test p10 / p50 / p90 (NB03)
│       ├── portfolio_schedule.parquet            #Test portfolio by horizon (NB03)
│       ├── collateral_grade.parquet              #Grades at 36 months (NB03)
│       ├── shap_values_test.parquet              #SHAP for loc and scale (NB04)
│       ├── shap_importance.parquet
│       ├── backtest_results.parquet              #Metrics by dimension (NB05)
│       ├── backtest_flags.parquet
│       ├── market_overlay.parquet                #Stress factors (NB05)
│       ├── new_contracts_rv_at_term.parquet      #Priced new contracts (NB06)
│       ├── new_contracts_schedule.parquet
│       └── new_contracts_rv_scenarios.parquet
├── model/
│   ├── stage1_bayes_model.pkl                    #PyMC trace and segment map
│   └── stage2_ngboost_model.pkl                  #NGBoost, encoders, grade cut-offs
├── notebooks/
│   ├── 01_eda_data_preparation.ipynb
│   ├── 02_stage1_bayesian_weibull.ipynb
│   ├── 03_stage2_ngboost_portfolio.ipynb
│   ├── 04_shap_analysis.ipynb
│   ├── 05_backtesting_by_segment.ipynb
│   └── 06_new_contract_pricing.ipynb
├── src/
│   ├── data_eda.py                               #Loading, cleaning, segment rule
│   ├── stage1_hierachical_model.py               #Hierarchical Weibull and diagnostics
│   ├── stage2_ngboost_model.py                   #Encoding, selection, tuning, quantiles
│   ├── portfolio.py                              #Projection, collateral, grading, overlay
│   ├── shap_analysis.py
│   ├── backtest.py                               #Backtest metrics and overlay calibration
│   ├── pricing.py                                #Input checks and new-contract pricing
│   └── plot_function.py
├── images/                                       #Figures exported from notebooks
├── LICENSE
└── README.md
```

> Note: Run the notebooks in order 01 → 02 → 03 → 04 / 05 → 06. Notebook 06 reads the market overlay calibrated in Notebook 05.

## Project Details
### 1. Data Preparation
#### 1.1 Input Data
**Transactions:** 26,235 hire-purchase contracts, almost all Toyota vehicles, sold between September 2017 and July 2020. Each row holds the contract and sale dates, the car price at contract (`car_price`), the sale price (`sold_price`), the down payment share and the vehicle attributes: model, model year, new or used at contract, condition, colour, drive, transmission, doors, engine size, fuel and mileage at sale. Source columns are renamed to a standard schema on load (e.g. `newCarPrice` to `car_price`).

#### 1.2 Cleaning
**Cleaning Log:** each removed row is attributed to the first rule it breaks, so the counts add up to the final sample.

```
[Cleaning log]
Raw rows                          removed:  0    remaining: 26,235
Invalid contract or sold date     removed:  4    remaining: 26,231
RVR outside [0.05, 1.05]          removed:  7    remaining: 26,224
Age above 120 months              removed: 47    remaining: 26,177
```

#### 1.3 Feature Engineering
**Residual Value Ratio:** the target is the sale price relative to the car price at contract:

```math
\text{RVR} = \frac{\text{sold\_price}}{\text{car\_price}}
```

**Age:** `age_months` counts completed months from the contract date to the sale date, the holding period of the contract. It is the time axis of the depreciation curve and of every projection. The vehicle's own age is carried separately as `model_age` (sale year minus model year).

**Other Features:** `km_per_month` (mileage at sale divided by age), `age_band` (0-12, 13-24, 25-36, 37-48, 48+ months), `brand_tier` (luxury: Camry, Fortuner, Lexus; pickup: B-Cab, C-Cab, D-Cab; standard: all other models) and `segment` = `brand_tier` x `fuel`, which defines the Stage 1 curves.

```
[Data summary]
Rows after cleaning : 26,177
RVR mean            : 0.5472
RVR std             : 0.1295
Skewness            : -0.6989
Excess kurtosis     : 0.5636
```

#### 1.4 Exploratory Analysis
**EDA:** median RVR falls almost linearly with age, from about 0.67 to 0.34 over 80 months, and the youngest contracts already sit near 0.67 rather than 1.0. Volume is concentrated in `pickup_Diesel` and `standard_Benzene`; CNG and some Benzene segments are thin.

<p align="center">
<img width="1688" height="887" alt="Exploratory analysis of RVR" src="images/eda_overview.png" />
</p>

### 2. Stage 1: Hierarchical Bayesian Weibull
#### 2.1 Depreciation Curve
**Weibull Curve with Initial Retention:** the structural depreciation of a segment is modelled as a scaled Weibull survival function:

```math
\text{RVR}(t) = r_0 \cdot \exp\left(-\left(\frac{t}{\lambda}\right)^{k}\right)
```

where $t$ is `age_months`, $\lambda$ is the scale (how slowly value decays), $k$ is the shape (whether decay accelerates, $k > 1$, or slows, $k < 1$) and $r_0$ is the initial retention at $t = 0$.

> Note: Without $r_0$ the curve is forced to start at RVR = 1. The data start near 0.67, so the fit pushes $k$ far below 1 to bend the curve down immediately. Fitted on its own without $r_0$, `pickup_Diesel` gives $k$ = 0.27 and $\lambda$ = 217 months; the two parameters become almost unidentifiable and the sampler slows sharply. With $r_0$, $k$ falls in a plausible 0.7634 to 2.6474 range.

#### 2.2 Hierarchical Structure
**Partial Pooling:** segments are nested in three brand tiers. Each segment parameter is drawn around its brand-tier mean, in non-centred form to avoid the funnel geometry that thin segments create:

```math
\log \lambda_s = \mu^{\lambda}_{b[s]} + \sigma_{\lambda} \, z^{\lambda}_s, \qquad
\log k_s = \mu^{k}_{b[s]} + \sigma_{k} \, z^{k}_s, \qquad
\text{logit}\, r_{0,s} = \mu^{r}_{b[s]} + \sigma_{r} \, z^{r}_s, \qquad z \sim N(0, 1)
```

```math
\mu^{\lambda}_b \sim N(\log 96, 0.7^2), \quad
\mu^{k}_b \sim N(\log 1.2, 0.3^2), \quad
\mu^{r}_b \sim N(\text{logit}\, 0.7, 1), \quad
\sigma_{\lambda} \sim \text{HalfN}(0.3), \;
\sigma_{k} \sim \text{HalfN}(0.2), \;
\sigma_{r} \sim \text{HalfN}(0.5)
```

The pooling strength is learned from the data: a segment with 42 training rows (`pickup_CNG`) is pulled towards the pickup tier, while `pickup_Diesel` with 9,689 rows is largely determined by its own data.

#### 2.3 Beta Likelihood on Sufficient Statistics
**Likelihood:** RVR is bounded in (0, 1), so observations follow a Beta distribution centred on the curve with precision $\kappa$:

```math
\text{RVR}_i \sim \text{Beta}\left(\mu_i \kappa, \; (1 - \mu_i)\kappa\right), \qquad \mu_i = \text{RVR}_{s[i]}(t_i)
```

**Sufficient Statistics:** all rows in the same (segment, age) cell share $\mu$, so the Beta log-likelihood depends on the data only through the count $n_c$, $\sum \log y$ and $\sum \log(1 - y)$ of each cell. The likelihood is evaluated exactly on 553 cells instead of 18,781 rows, which makes sampling about 24 times faster with an identical posterior.

```math
\ell = \sum_{c} \Big[ n_c \big( \log\Gamma(\kappa) - \log\Gamma(\mu_c\kappa) - \log\Gamma((1-\mu_c)\kappa) \big) + (\mu_c\kappa - 1) \textstyle\sum_{i \in c} \log y_i + ((1-\mu_c)\kappa - 1) \textstyle\sum_{i \in c} \log(1 - y_i) \Big]
```

#### 2.4 Time-based Split and Convergence
**Split:** contracts sold before 2020-01-01 are used for training (18,781) and those sold from 2020-01-01 for testing (7,396). The test window covers January to July 2020 and therefore includes the COVID-19 lockdown months.

**Convergence:** NUTS with 4 chains x 2,000 draws after 1,500 tuning steps and a target acceptance of 0.99.

```
[MCMC diagnostics]
Max R-hat       : 1.0036   (threshold < 1.01)
Min ESS bulk    : 1,763.6  (threshold > 400)
Min ESS tail    : 1,710.9  (threshold > 400)
Divergences     : 0
```

#### 2.5 Posterior Curves
**Segment Parameters:** posterior means by segment, with the mean curve value at 36 months.

<div align="center">

| Segment | Train n | $r_0$ | $\lambda$ | $k$ | RVR at 36m |
|:---:|:---:|:---:|:---:|:---:|:---:|
| luxury_Benzene | 338 | 0.5655 | 96.6143 | 2.6474 | 0.5241 |
| luxury_Diesel | 351 | 0.8046 | 108.2601 | 1.3474 | 0.6379 |
| pickup_Benzene | 306 | 0.4123 | 148.8407 | 1.1212 | 0.3301 |
| pickup_CNG | 42 | 0.4316 | 166.8875 | 1.1702 | 0.3458 |
| pickup_Diesel | 9,689 | 0.6880 | 173.1922 | 0.9534 | 0.5495 |
| standard_Benzene | 7,838 | 0.6315 | 110.1203 | 1.5859 | 0.5327 |
| standard_CNG | 125 | 0.4496 | 106.5131 | 2.1785 | 0.4011 |
| standard_Diesel | 92 | 0.8853 | 102.6431 | 0.7634 | 0.5607 |

</div>

<p align="center">
<img width="1678" height="678" alt="Stage 1 posterior Weibull curves by segment" src="images/stage1_weibull_curves.png" />
</p>

#### 2.6 Stage 1 Fit and Features
**Curve Error:** bias is actual minus predicted. The curve is unbiased in training; in the test period it over-predicts in every segment, which Section 6 traces to the 2020 market shock.

<div align="center">

| Sample | n | MAE | RMSE | Bias |
|:---:|:---:|:---:|:---:|:---:|
| Train | 18,781 | 0.0712 | 0.0981 | 0.0017 |
| Test | 7,396 | 0.0755 | 0.1073 | -0.0443 |

</div>

**Features Passed to Stage 2:** for every contract, 500 posterior draws of the curve give `theoretical_rvr` (mean), `theoretical_rvr_std`, `theoretical_rvr_p10`, `theoretical_rvr_p90` and `curve_uncertainty` (p90 − p10). The Stage 2 target is `rvr_residual` = `rvr` − `theoretical_rvr`.

### 3. Stage 2: NGBoost on Residuals
#### 3.1 Target and Features
**Natural Gradient Boosting:** NGBoost, by Duan, Avati, Ding, Thai, Basu, Ng and Schuler, boosts the parameters of a probability distribution rather than a point estimate, using the natural gradient so that location and scale are updated on a comparable footing. Each contract gets its own residual distribution, so any quantile follows from one model and quantiles cannot cross.

**Features:**

```
Stage 1     : theoretical_rvr, theoretical_rvr_std, theoretical_rvr_p10,
              theoretical_rvr_p90, curve_uncertainty
Numeric     : age_months, km_per_month, model_age, engine, door, down_percent
Categorical : car_model                                     -> Leave-One-Out encoding
              used_type, condition, color, wheel,
              transmission, fuel, age_band                  -> Ordinal encoding
```

> Note: Calendar-time features (sale year and month) are deliberately excluded. Trees cannot extrapolate to a year they have never seen, so these features would silently treat 2020 as 2019. Market-level effects are handled by the overlay in Section 6.4.

#### 3.2 Time-based Validation
**Validation Window:** the last six months of the training window (sold 2019-07 to 2019-12, 5,482 contracts) are held out for distribution selection, tuning and early stopping; the fit set has 13,299 contracts (2017-09 to 2019-06). The test period is used only once, for the final evaluation. After tuning, the encoders and NGBoost are refitted on the full training set with the tuned number of rounds.

#### 3.3 Distribution Selection
**Candidates:** the residual is signed, so the candidates are Normal and Laplace. Both are fitted with identical settings and ranked by validation negative log-likelihood (NLL), the same proper scoring rule NGBoost optimises.

<div align="center">

| Distribution | Validation NLL | Validation MAE | Best iteration |
|:---:|:---:|:---:|:---:|
| **Normal** | **-1.2225** | 0.0556 | 42 |
| Laplace | -1.1699 | 0.0556 | 72 |

</div>

#### 3.4 Hyperparameter Tuning
**Optuna:** 30 TPE trials minimising validation NLL, with early stopping on the validation window.

```
[Best parameters]
Distribution      : Normal
Boosting rounds   : 158
max_depth         : 2
min_samples_leaf  : 55
learning_rate     : 0.0108
minibatch_frac    : 0.9547
col_sample        : 0.6294
Validation NLL    : -1.2514
```

#### 3.5 Test Performance
**Stage 1 vs Two-stage:** the two-stage p50 is compared with the Stage 1 curve alone on the same test contracts. Coverage is the share of actual RVR inside the p10-p90 band (target 80.00%).

<div align="center">

| Metric | Stage 1 | Two-stage |
|:---:|:---:|:---:|
| MAE | 0.0755 | **0.0640** |
| Bias | -0.0443 | -0.0420 |
| Within ±3% RVR | 30.67% | 32.15% |
| Within ±5% RVR | 47.62% | 49.04% |
| p10-p90 coverage | – | 75.85% |
| Interval width | – | 0.1912 |

</div>

Stage 2 lowers MAE by 15.19% but leaves the test bias almost unchanged: the bias is a market-wide shift that no vehicle feature can explain (Section 6). In training the coverage is 85.61% and the bias 0.0000.

<p align="center">
<img width="890" height="490" alt="Observed vs predicted RVR by age on the test period" src="images/stage2_test_fit.png" />
</p>

### 4. Schedules, Portfolio Collateral and Grading
#### 4.1 Vehicle Schedule
**Projection:** a contract is projected from its contract date to any horizon. The features that move with time are recomputed at each horizon (`age_months`, `age_band`, and `model_age` from the projected date); all other features keep the contract's values.

<p align="center">
<img width="1391" height="475" alt="Projected price and RVR schedule of one vehicle" src="images/vehicle_schedule.png" />
</p>

#### 4.2 Portfolio Projection
**Vectorised Inference:** Stage 1 is evaluated as one array of shape (posterior draws x contracts x horizons) and Stage 2 with a single `pred_dist` call on the stacked frame: 7,396 test contracts x 7 yearly horizons = 51,772 projections without a Python loop.

<div align="center">

| Year | Collateral p10 (THB bn) | Collateral p50 (THB bn) | Collateral p90 (THB bn) | LTV p50 | LTV p10 |
|:---:|:---:|:---:|:---:|:---:|:---:|
| 1 | 2.8595 | 3.3714 | 3.8833 | 1.4093 | 1.6615 |
| 2 | 2.6264 | 3.1397 | 3.6531 | 1.5133 | 1.8090 |
| 3 | 2.3900 | 2.9042 | 3.4184 | 1.6360 | 1.9879 |
| 4 | 2.1602 | 2.6720 | 3.1839 | 1.7781 | 2.1994 |
| 5 | 1.9326 | 2.4415 | 2.9507 | 1.9460 | 2.4585 |

</div>

> Note: LTV is the financed amount at origination, `car_price` x (1 − `down_percent`), divided by projected collateral. Repayment schedules are not in the data, so the balance is held at its starting value and the LTV is an upper bound that grows more conservative with the horizon.

#### 4.3 Collateral Grading
**Stress-based Grade:** each contract is graded on its p10 RVR at 36 months; the haircut is 1 − p10 RVR. Cut-offs are calibrated once on the **training** portfolio at percentiles that split it D 20% / C 30% / B 30% / A 20%, then fixed and applied unchanged to test and new contracts.

<div align="center">

| Grade | p10 RVR from | p10 RVR to | Train share | Test share | Test mean haircut |
|:---:|:---:|:---:|:---:|:---:|:---:|
| A | 0.4934 | – | 19.92% | 15.48% | 48.62% |
| B | 0.4795 | 0.4934 | 29.17% | 33.13% | 51.31% |
| C | 0.4164 | 0.4795 | 30.91% | 30.30% | 54.52% |
| D | – | 0.4164 | 20.00% | 21.09% | 68.21% |

</div>

> Note: Fixed cut-offs such as A ≥ 0.65 put no contract in grade A and 83% in grade C on this data, because the RVR at 36 months is around 0.55. Calibrating on the training distribution makes the grade rank contracts; fixing the cut-offs lets a change in portfolio mix, or a market overlay, move contracts between grades.

<p align="center">
<img width="1690" height="470" alt="Portfolio collateral, LTV and grade mix" src="images/portfolio_collateral.png" />
</p>

### 5. Explainability
#### 5.1 Exact SHAP for Location and Scale
**TreeExplainer per Parameter:** NGBoost fits one tree ensemble per distribution parameter, so SHAP values are computed exactly for both, on all 7,396 test contracts (maximum additivity error 3.6e-15):
- **loc**: the mean residual, i.e. how far Stage 2 shifts the Stage 1 curve, in RVR units;
- **log scale**: the log standard deviation, i.e. how wide the p10-p90 band is.

Stage 2 models what the curve leaves unexplained, so SHAP shows the drivers **beyond** age and segment.

#### 5.2 Global Importance

<div align="center">

| Feature | Share of loc importance | Share of scale importance |
|:---:|:---:|:---:|
| condition | 34.46% | 22.97% |
| used_type | 22.03% | 14.73% |
| km_per_month | 18.71% | 12.97% |
| car_model | 8.55% | 29.25% |
| model_age | 7.08% | 6.24% |
| color | 6.66% | 1.53% |
| Stage 1 features (5) | 0.27% | 6.02% |

</div>

**Direction of Effects:** Salvage condition lowers RVR by 0.198 on average and Poor by 0.032; a used car at contract lowers it by 0.068; mileage above about 9,000 km per month lowers it by up to 0.05; vehicles older than six to seven years lose a further 0.02 to 0.03. Stage 1 features and `age_months` carry almost no location effect, as expected, because the curve already accounts for age and segment. Car model matters more for the **width** of the band than for its level: resale prices of some models are simply more variable.

<p align="center">
<img width="1490" height="540" alt="SHAP importance for location and scale" src="images/shap_importance.png" />
</p>

<p align="center">
<img width="890" height="1562" alt="Mean SHAP by category level" src="images/shap_categorical.png" />
</p>

#### 5.3 Contract Decomposition
**Waterfall:** the p50 RVR of one contract decomposed from the Stage 1 curve to the final value. In this example a used Fortuner at 10 months starts from a curve value of 0.771; being used (−0.062) and high mileage (−0.035) pull it down, newer model year, condition and model pull it partly back, ending at 0.701 against an actual 0.654.

<p align="center">
<img width="990" height="720" alt="SHAP waterfall for one contract" src="images/shap_waterfall.png" />
</p>

### 6. Backtesting
#### 6.1 Metrics and Flags
**Out-of-time Backtest:** test predictions are evaluated overall, by sold month and by vehicle dimension (segment, used type, condition, age band, car model). Bias carries a 95% normal interval and coverage a 95% Wilson interval. Levels with fewer than 30 contracts are not reported.

```
[Flags]
MAE of p50  > 0.05
|bias|      > 0.03  and the 95% interval excludes zero
Coverage    < 70.00%
```

#### 6.2 Performance over Time
**Market Shock:** the error is concentrated in March to May 2020, Thailand's COVID-19 lockdown months. In April the model over-predicts RVR by 0.0956 and the p10-p90 band covers only 45.12% of outcomes; by July the bias is +0.0042 and coverage 89.97%.

<div align="center">

| Period | n | MAE | Stage 2 gain | Bias | Coverage |
|:---:|:---:|:---:|:---:|:---:|:---:|
| All test months | 7,396 | 0.0640 | 15.19% | -0.0420 | 75.85% |
| Shock (2020-03 to 2020-05) | 3,350 | 0.0814 | 6.69% | -0.0735 | 60.99% |
| **Other months** | 4,046 | **0.0496** | **24.53%** | **-0.0159** | **88.16%** |

</div>

Outside the shock the model meets every threshold, and Stage 2 lowers MAE by a quarter.

<p align="center">
<img width="1484" height="470" alt="Monthly bias and coverage on the test period" src="images/backtest_over_time.png" />
</p>

#### 6.3 Performance by Vehicle Dimension
**Remaining Weaknesses:** re-running the vehicle slices outside the shock months separates model weaknesses from the market effect. Every remaining flag points the same way: the model over-values the collateral.

<div align="center">

| Level | n | MAE | Bias | Coverage |
|:---:|:---:|:---:|:---:|:---:|
| condition = Salvage | 79 | 0.1137 | -0.0932 | 84.81% |
| used_type = Used | 414 | 0.0790 | -0.0472 | 84.54% |
| segment = standard_Diesel | 30 | 0.1170 | -0.0641 | 63.33% |
| car_model = Camry | 33 | 0.1313 | 0.0062 | 63.64% |
| segment = luxury_Diesel | 128 | 0.0533 | -0.0384 | 83.59% |

</div>

<p align="center">
<img width="1003" height="1084" alt="Bias by level with 95% intervals" src="images/backtest_bias.png" />
</p>

#### 6.4 Market Overlay
**Multiplicative Factor:** in the shock months realised RVR was 12% to 15% below p50 in every age band, while the additive gap shrank for older cars, so the shock is proportional. The models have no calendar-time feature, so the market level is applied outside them:

```math
\text{RVR}^{\text{stress}}_{q} = \text{RVR}_{q} \cdot (1 + f), \qquad f = \frac{1}{n} \sum_{i \in \text{period}} \frac{\text{RVR}_i}{\text{RVR}_{i,\,p50}} - 1
```

<div align="center">

| Scenario | Months | n | Factor | Coverage before | Coverage after |
|:---:|:---:|:---:|:---:|:---:|:---:|
| base | – | – | 0.00% | – | – |
| covid_shock | 2020-03 to 2020-05 | 3,350 | -13.10% | 60.99% | 82.60% |
| covid_peak | 2020-04 | 1,137 | -16.79% | 45.12% | 86.19% |

</div>

The factor is calibrated and checked on the same months, so coverage after is in-sample: it shows that one proportional factor describes the fall, not how well the overlay would predict a new one. The market level also moved before 2020 (monthly actual / p50 from +9.10% in 2018-02 to -6.95% in 2019-12, on training sales), so the factors measure the distance from the 2017-2019 average rather than the effect of COVID-19 alone. Applied to the test portfolio, the scenarios lower collateral at 3 years from THB 2.90 bn to 2.52 bn (shock) and 2.42 bn (peak), and raise the p50 LTV from 1.64 to 1.88 and 1.97.

<div align="center">

| Grade | base | covid_shock | covid_peak |
|:---:|:---:|:---:|:---:|
| A | 15.48% | 2.42% | 0.00% |
| B | 33.13% | 0.27% | 1.88% |
| C | 30.30% | 47.30% | 4.03% |
| D | 21.09% | 50.01% | 94.09% |

</div>

> Note: The grade mix reacts strongly because stress RVR is concentrated: grade B spans only 0.4795 to 0.4934, so a 13% fall moves most contracts across several cut-offs at once. Under stress scenarios the haircut and LTV of each contract are more informative than the grade mix.

<p align="center">
<img width="1490" height="470" alt="Collateral and LTV by market scenario" src="images/collateral_scenarios.png" />
</p>

### 7. Pricing New Contracts
#### 7.1 Input and Checks
**New Contracts:** contracts written after the modelling window have no sale yet. Each row provides the contract fields (`contract_id`, `contract_date`, `term_months`, `car_price`, `down_percent`), the vehicle attributes and `km_per_month`, the **expected** usage over the contract. Brand tier and segment are derived with the same rule as in data preparation.

**Input Checks:** every contract is checked against a profile of the training data before pricing.

```
[Checks on data/new/new_contracts.csv]
NC-007  segment      luxury_CNG   reject   No Stage 1 curve for this segment
NC-008  term_months  96           reject   Term beyond 84 months seen in data
NC-005  color        White        warning  Category not seen in training
NC-006  car_model    Yaris Cross  warning  Category not seen in training
```

#### 7.2 RV at Maturity and Market Scenarios
**Outputs:** RV at the end of each contract's term, a yearly schedule up to the term and the collateral grade at 36 months; then the same contracts under the Section 6.4 factors.

<div align="center">

| Contract | Model | Type | Term | p50 RVR at term | p50 price base (THB) | covid_shock (THB) | covid_peak (THB) | Grade base / shock / peak |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| NC-001 | Fortuner | New | 60 | 0.5447 | 816,983 | 709,925 | 679,849 | A / A / B |
| NC-002 | D-Cab | New | 48 | 0.5301 | 503,595 | 437,603 | 419,064 | B / C / D |
| NC-003 | Yaris | New | 48 | 0.5137 | 318,479 | 276,745 | 265,021 | B / C / D |
| NC-004 | Altis | Used | 36 | 0.4129 | 227,094 | 197,336 | 188,975 | D / D / D |
| NC-005 | C-Cab | New | 60 | 0.4502 | 351,119 | 305,108 | 292,182 | C / D / D |
| NC-006 | Yaris Cross | New | 48 | 0.5123 | 455,929 | 396,184 | 379,399 | B / C / D |

</div>

<p align="center">
<img width="990" height="480" alt="Projected RVR at contract maturity" src="images/new_contracts_rv_at_term.png" />
</p>

> Note: The models learned prices from contracts sold between 2017 and 2019. The base projection is the residual value if used-car prices behave as in that period; the scenarios show the same contracts if prices fall as in the 2020 shock. Neither is a forecast of today's market level, which requires recalibration on recent sales.

## Limitations
- **Salvage and used vehicles:** both are over-valued even outside the shock months (bias −0.0932 and −0.0472). Data are limited and the error is one-sided, so these contracts deserve an additional haircut or separate treatment.
- **Thin segments and models:** `standard_Diesel`, Camry and Van have fewer than 60 test contracts each, with coverage below 70.00%; results for them should be monitored as data accumulate rather than relied on.
- **Mileage:** `km_per_month` is computed from mileage at sale. At pricing time it must be an assumption about future usage, and it is the third most important location feature.
- **Colour:** `color` was only recorded for sales from April 2019 onwards; every earlier sale is `Unknown`. Part of its SHAP share (6.66% of location) may therefore reflect when the vehicle was sold rather than the colour itself.
- **LTV:** without repayment schedules the LTV uses the financed amount at origination and is an upper bound.
- **Market overlay:** the factors describe the 2020 shock and are stress views, not forecasts of the current market level.
- **Time axis:** `age_months` is the contract holding period. For used vehicles at contract it differs from the vehicle's age, which enters Stage 2 through `model_age` and `used_type`.

## License
MIT · Built for learning purposes
