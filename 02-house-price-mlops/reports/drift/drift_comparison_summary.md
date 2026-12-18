# Statistical Data Drift Comparison Summary

## 1. Scenario Overview (3-Way Validation Protocol)

| Metric | `normal_iid` (`X_train` vs `X_holdout_test`) | `normal` (`X_train` vs Kaggle `test.csv`) | `drifted` (`X_train` vs synthetic shifted `test.csv`) |
|---|---:|---:|---:|
| Reference / Comparison rows | 1022 / 219 | 1022 / 1459 | 1022 / 1459 |
| Significant drift (`PSI >= 0.25`) | 0 | 0 | **10** |
| Moderate drift (`0.10–0.25`) | 2 | 0 | 0 |
| No drift (`PSI < 0.10`) | 77 | 79 | 69 |
| BH-FDR significant (`q < 0.05`) | 0 | 0 | 10 |
| Dataset status | `NO_DRIFT` | `NO_DRIFT` | **`DRIFT_DETECTED`** |

## 2. Prediction Distribution Drift (`SalePrice` USD)

| Scenario | Median Pred USD | PSI | Status | KS Stat | p-value |
|---|---:|---:|---|---:|---:|
| `normal_iid` | $150,176.64 | `0.0762` | `NO_DRIFT` | `0.1014` | 0.0456 |
| `normal` | $158,391.28 | `0.0176` | `NO_DRIFT` | `0.0525` | 0.0695 |
| `drifted` | **$218,162.93** | **`0.5685`** | **`SIGNIFICANT_DRIFT`** | `0.3156` | 0.00e+00 |
| *Reference (`X_train`)* | *$166,068.84* | *—* | *Baseline* | *—* | *—* |

## 3. Sensitivity Check — Intentionally Drifted Features (`10` Injected)

| Feature | Transformation | Normal IID PSI | Normal PSI | Drifted PSI | Drifted Status | Drifted q-value |
|---|---|---:|---:|---:|---|---:|
| `GrLivArea` | Numeric scale x1.35 + N(0, 25) noise | `0.0548` | `0.0257` | **`0.8141`** | `SIGNIFICANT_DRIFT` | 0.00e+00 |
| `1stFlrSF` | Numeric scale x1.35 + N(0, 25) noise | `0.0407` | `0.0086` | **`0.7500`** | `SIGNIFICANT_DRIFT` | 0.00e+00 |
| `TotalBsmtSF` | Numeric scale x1.35 + N(0, 25) noise | `0.0217` | `0.0170` | **`0.5931`** | `SIGNIFICANT_DRIFT` | 0.00e+00 |
| `LotFrontage` | Additive +18.0 ft shift + 15% extra missingness | `0.1420` | `0.0175` | **`0.6950`** | `SIGNIFICANT_DRIFT` | 0.00e+00 |
| `YearBuilt` | Temporal shift +15 years (capped at YrSold) | `0.0213` | `0.0050` | **`0.8132`** | `SIGNIFICANT_DRIFT` | 0.00e+00 |
| `YearRemodAdd` | Temporal shift +15 years (bounded [YearBuilt, YrSold]) | `0.0252` | `0.0107` | **`2.5768`** | `SIGNIFICANT_DRIFT` | 0.00e+00 |
| `OverallQual` | Ordinal shift +2 points (clipped to [1, 10]) | `0.0633` | `0.0146` | **`1.9728`** | `SIGNIFICANT_DRIFT` | 0.00e+00 |
| `Neighborhood` | 40% reassigned to upscale areas (NridgHt/NoRidge/StoneBr) | `0.0922` | `0.0552` | **`0.8572`** | `SIGNIFICANT_DRIFT` | 0.00e+00 |
| `KitchenQual` | 45% of non-Ex rows upgraded to Ex (60%) / Gd (40%) | `0.0196` | `0.0063` | **`0.5528`** | `SIGNIFICANT_DRIFT` | 0.00e+00 |
| `SaleType` | 25% reassigned to New construction sales | `0.0878` | `0.0089` | **`0.4090`** | `SIGNIFICANT_DRIFT` | 0.00e+00 |

## 4. Specificity Check — Untouched Control Features (`0%` Modified)

| Feature | Type | Normal PSI | Drifted PSI | Drifted Status |
|---|---|---:|---:|---|
| `LotArea` | numeric | `0.0162` | `0.0162` | `NO_DRIFT` |
| `OverallCond` | numeric | `0.0026` | `0.0026` | `NO_DRIFT` |
| `MSZoning` | categorical | `0.0223` | `0.0223` | `NO_DRIFT` |
| `CentralAir` | categorical | `0.0003` | `0.0003` | `NO_DRIFT` |
| `Foundation` | categorical | `0.0038` | `0.0038` | `NO_DRIFT` |
| `RoofStyle` | categorical | `0.0091` | `0.0091` | `NO_DRIFT` |

## 5. Limitations of Statistical Drift Detection

- **Univariate blind spot:** PSI, KS, and Chi-Square evaluate one feature at a time and cannot capture shifts in feature correlations or interaction ratios (e.g., `GrLivArea / TotalBsmtSF`).
- **Covariate shift != accuracy degradation:** In a sparse `Lasso` model (`126 / 251` active encoded features), drift in zero-coefficient features has zero effect on MAE; conversely, *concept drift* (a changed relationship between features and `SalePrice`) cannot be detected without new ground-truth labels.
- **Sample-size sensitivity & multiple testing:** Large samples turn tiny, practically irrelevant shifts into `p < 0.05`, while running 79 simultaneous tests inflates false positives. This pipeline mitigates both by reporting effect sizes (PSI, Cramer's V) alongside Benjamini-Hochberg FDR-adjusted `q_value`.
- **Zero-inflation & rare categories:** Heavily sparse features such as `PoolArea` (~99.5% zeros) and rare nominal levels (`RoofMatl`, `Utilities`) weaken quantile binning and Chi-Square expected-count assumptions; binary zero/non-zero fallback and `__OTHER_RARE__` pooling mitigate instability and emit `low_power_warning` flags.
- **Binning & smoothing hyperparameter sensitivity:** Exact PSI values depend on bin count (`n_bins=10`) and smoothing floor (`epsilon=1e-4`) applied to empty bins and unseen categories.
- **Offline batch reporting vs. real-time alerting:** Batch diagnostics complement live Grafana feature histograms; automated retraining triggers and real-time drift alerts are deferred to scheduled orchestration.

## 6. Visualizations

- `figures/top_psi_comparison.png` — Top 15 features ranked by Drifted PSI across all 3 scenarios.
- `figures/drifted_feature_distributions.png` — Distribution shifts across continuous, temporal, ordinal, categorical, and predicted USD outputs.
