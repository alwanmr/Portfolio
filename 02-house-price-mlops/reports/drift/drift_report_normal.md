# Data Drift Report — `normal`

- **Generated (UTC):** `2026-12-18T12:07:48.206775+00:00`
- **Reference Dataset:** `train.csv (X_train, 70% split)` (`1022` rows)
- **Comparison Dataset:** `data/raw/test.csv (unlabeled Kaggle test)` (`1459` rows)
- **Dataset Status:** **`NO_DRIFT`**

## Summary Metrics

| Metric | Value |
|---|---|
| Total features evaluated | 79 (34 numeric, 45 categorical) |
| Significant drift (`PSI >= 0.25`) | 0 |
| Moderate drift (`0.10 <= PSI < 0.25`) | 0 |
| No drift (`PSI < 0.10`) | 79 |
| Elevated drift ratio (`Mod + Sig`) | 0.00% |
| Statistically significant (raw `p < 0.05`) | 6 |
| Statistically significant (BH-FDR `q < 0.05`) | 0 |
| Low-power warnings | 18 |

## Prediction Distribution Drift (`SalePrice` USD)

| Metric | Reference (`X_train`) | Comparison | Drift Signal |
|---|---:|---:|---|
| Median predicted USD | $166,068.84 | $158,391.28 | PSI = `0.0176` (`NO_DRIFT`) |
| Mean predicted USD | $179,975.97 | $177,840.29 | KS = `0.0525` (`p = 0.0695`) |
| p10 – p90 range USD | $104,980 – $272,030 | $103,811 – $282,925 | Model: `model_pipeline.joblib` |

> *Reference predictions are in-sample (X_train) from the regularized Lasso pipeline (baseline validation overfit gap ~$857 USD).*

## Top 20 Features Ranked by PSI

| Feature | Type | Binning | PSI | Status | Stat (`KS` / `Chi2`) | Effect Size | p-value | FDR q-value | Missing Δ | Warning |
|---|---|---|---:|---|---:|---:|---:|---:|---:|---|
| `Neighborhood` | categorical | `categorical_exact` | `0.0552` | `NO_DRIFT` | 31.636 (chi2_stat) | 0.113 (cramers_v) | 0.1363 | 0.6728 | +0.0% | low_power |
| `HouseStyle` | categorical | `categorical_exact` | `0.0429` | `NO_DRIFT` | 18.498 (chi2_stat) | 0.086 (cramers_v) | 0.0099 | 0.3916 | +0.0% | low_power |
| `MoSold` | categorical | `categorical_exact` | `0.0405` | `NO_DRIFT` | 23.388 (chi2_stat) | 0.097 (cramers_v) | 0.0156 | 0.4102 | +0.0% | - |
| `MasVnrArea` | numeric | `quantile` | `0.0312` | `NO_DRIFT` | 0.036 (ks_stat) | 0.036 (ks_stat) | 0.4104 | 1.0000 | +0.7% | - |
| `GarageCars` | numeric | `quantile` | `0.0270` | `NO_DRIFT` | 0.040 (ks_stat) | 0.040 (ks_stat) | 0.2903 | 1.0000 | +0.1% | - |
| `GrLivArea` | numeric | `quantile` | `0.0257` | `NO_DRIFT` | 0.061 (ks_stat) | 0.061 (ks_stat) | 0.0221 | 0.4370 | +0.0% | - |
| `GarageQual` | categorical | `categorical_exact` | `0.0231` | `NO_DRIFT` | 9.324 (chi2_stat) | 0.061 (cramers_v) | 0.0535 | 0.5280 | +0.1% | low_power |
| `MSZoning` | categorical | `categorical_exact` | `0.0223` | `NO_DRIFT` | 10.453 (chi2_stat) | 0.065 (cramers_v) | 0.0634 | 0.5280 | +0.3% | low_power |
| `MSSubClass` | categorical | `categorical_exact` | `0.0193` | `NO_DRIFT` | 10.799 (chi2_stat) | 0.066 (cramers_v) | 0.7018 | 1.0000 | +0.0% | low_power |
| `Exterior2nd` | categorical | `categorical_exact` | `0.0191` | `NO_DRIFT` | 7.956 (chi2_stat) | 0.057 (cramers_v) | 0.7173 | 1.0000 | +0.1% | - |
| `Heating` | categorical | `categorical_exact` | `0.0190` | `NO_DRIFT` | 9.929 (chi2_stat) | 0.063 (cramers_v) | 0.0070 | 0.3916 | +0.0% | - |
| `GarageArea` | numeric | `quantile` | `0.0190` | `NO_DRIFT` | 0.046 (ks_stat) | 0.046 (ks_stat) | 0.1596 | 0.7418 | +0.1% | - |
| `BsmtUnfSF` | numeric | `quantile` | `0.0184` | `NO_DRIFT` | 0.027 (ks_stat) | 0.027 (ks_stat) | 0.7572 | 1.0000 | +0.1% | - |
| `Fence` | categorical | `categorical_exact` | `0.0180` | `NO_DRIFT` | 8.818 (chi2_stat) | 0.060 (cramers_v) | 0.0658 | 0.5280 | -0.1% | low_power |
| `LotFrontage` | numeric | `quantile` | `0.0175` | `NO_DRIFT` | 0.034 (ks_stat) | 0.034 (ks_stat) | 0.5813 | 1.0000 | -3.0% | - |
| `TotalBsmtSF` | numeric | `quantile` | `0.0170` | `NO_DRIFT` | 0.038 (ks_stat) | 0.038 (ks_stat) | 0.3272 | 1.0000 | +0.1% | - |
| `LotConfig` | categorical | `categorical_exact` | `0.0165` | `NO_DRIFT` | 9.758 (chi2_stat) | 0.063 (cramers_v) | 0.0447 | 0.5280 | +0.0% | - |
| `LotArea` | numeric | `quantile` | `0.0162` | `NO_DRIFT` | 0.050 (ks_stat) | 0.050 (ks_stat) | 0.0931 | 0.5280 | +0.0% | - |
| `TotRmsAbvGrd` | numeric | `quantile` | `0.0151` | `NO_DRIFT` | 0.051 (ks_stat) | 0.051 (ks_stat) | 0.0821 | 0.5280 | +0.0% | - |
| `OverallQual` | numeric | `quantile` | `0.0146` | `NO_DRIFT` | 0.040 (ks_stat) | 0.040 (ks_stat) | 0.2714 | 1.0000 | +0.0% | - |

## Limitations & Interpretation Notes

- **Univariate blind spot:** PSI, KS, and Chi-Square evaluate one feature at a time and cannot capture shifts in feature correlations or interaction ratios (e.g., `GrLivArea / TotalBsmtSF`).
- **Covariate shift != accuracy degradation:** In a sparse `Lasso` model (`126 / 251` active encoded features), drift in zero-coefficient features has zero effect on MAE; conversely, *concept drift* (a changed relationship between features and `SalePrice`) cannot be detected without new ground-truth labels.
- **Sample-size sensitivity & multiple testing:** Large samples turn tiny, practically irrelevant shifts into `p < 0.05`, while running 79 simultaneous tests inflates false positives. This pipeline mitigates both by reporting effect sizes (PSI, Cramer's V) alongside Benjamini-Hochberg FDR-adjusted `q_value`.
- **Zero-inflation & rare categories:** Heavily sparse features such as `PoolArea` (~99.5% zeros) and rare nominal levels (`RoofMatl`, `Utilities`) weaken quantile binning and Chi-Square expected-count assumptions; binary zero/non-zero fallback and `__OTHER_RARE__` pooling mitigate instability and emit `low_power_warning` flags.
- **Binning & smoothing hyperparameter sensitivity:** Exact PSI values depend on bin count (`n_bins=10`) and smoothing floor (`epsilon=1e-4`) applied to empty bins and unseen categories.
- **Offline batch reporting vs. real-time alerting:** Batch diagnostics complement live Grafana feature histograms; automated retraining triggers and real-time drift alerts are deferred to scheduled orchestration.
