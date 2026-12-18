# Data Drift Report — `drifted`

- **Generated (UTC):** `2026-12-18T12:07:48.536885+00:00`
- **Reference Dataset:** `train.csv (X_train, 70% split)` (`1022` rows)
- **Comparison Dataset:** `synthetic drifted test.csv (seed=42)` (`1459` rows)
- **Dataset Status:** **`DRIFT_DETECTED`**

## Summary Metrics

| Metric | Value |
|---|---|
| Total features evaluated | 79 (34 numeric, 45 categorical) |
| Significant drift (`PSI >= 0.25`) | 10 |
| Moderate drift (`0.10 <= PSI < 0.25`) | 0 |
| No drift (`PSI < 0.10`) | 69 |
| Elevated drift ratio (`Mod + Sig`) | 12.66% |
| Statistically significant (raw `p < 0.05`) | 15 |
| Statistically significant (BH-FDR `q < 0.05`) | 10 |
| Low-power warnings | 17 |

## Prediction Distribution Drift (`SalePrice` USD)

| Metric | Reference (`X_train`) | Comparison | Drift Signal |
|---|---:|---:|---|
| Median predicted USD | $166,068.84 | $218,162.93 | PSI = `0.5685` (`SIGNIFICANT_DRIFT`) |
| Mean predicted USD | $179,975.97 | $238,268.64 | KS = `0.3156` (`p = 0.00e+00`) |
| p10 – p90 range USD | $104,980 – $272,030 | $141,534 – $367,837 | Model: `model_pipeline.joblib` |

> *Reference predictions are in-sample (X_train) from the regularized Lasso pipeline (baseline validation overfit gap ~$857 USD).*

## Top 20 Features Ranked by PSI

| Feature | Type | Binning | PSI | Status | Stat (`KS` / `Chi2`) | Effect Size | p-value | FDR q-value | Missing Δ | Warning |
|---|---|---|---:|---|---:|---:|---:|---:|---:|---|
| `YearRemodAdd` | numeric | `quantile` | `2.5768` | `SIGNIFICANT_DRIFT` | 0.357 (ks_stat) | 0.357 (ks_stat) | 0.00e+00 | 0.00e+00 | +0.0% | - |
| `OverallQual` | numeric | `quantile` | `1.9728` | `SIGNIFICANT_DRIFT` | 0.518 (ks_stat) | 0.518 (ks_stat) | 0.00e+00 | 0.00e+00 | +0.0% | - |
| `Neighborhood` | categorical | `categorical_exact` | `0.8572` | `SIGNIFICANT_DRIFT` | 412.135 (chi2_stat) | 0.408 (cramers_v) | 0.00e+00 | 0.00e+00 | +0.0% | - |
| `GrLivArea` | numeric | `quantile` | `0.8141` | `SIGNIFICANT_DRIFT` | 0.348 (ks_stat) | 0.348 (ks_stat) | 0.00e+00 | 0.00e+00 | +0.0% | - |
| `YearBuilt` | numeric | `quantile` | `0.8132` | `SIGNIFICANT_DRIFT` | 0.277 (ks_stat) | 0.277 (ks_stat) | 0.00e+00 | 0.00e+00 | +0.0% | - |
| `1stFlrSF` | numeric | `quantile` | `0.7500` | `SIGNIFICANT_DRIFT` | 0.348 (ks_stat) | 0.348 (ks_stat) | 0.00e+00 | 0.00e+00 | +0.0% | - |
| `LotFrontage` | numeric | `quantile` | `0.6950` | `SIGNIFICANT_DRIFT` | 0.408 (ks_stat) | 0.408 (ks_stat) | 0.00e+00 | 0.00e+00 | +9.4% | - |
| `TotalBsmtSF` | numeric | `quantile` | `0.5931` | `SIGNIFICANT_DRIFT` | 0.330 (ks_stat) | 0.330 (ks_stat) | 0.00e+00 | 0.00e+00 | +0.1% | - |
| `KitchenQual` | categorical | `categorical_exact` | `0.5528` | `SIGNIFICANT_DRIFT` | 272.714 (chi2_stat) | 0.332 (cramers_v) | 0.00e+00 | 0.00e+00 | +0.1% | low_power |
| `SaleType` | categorical | `categorical_exact` | `0.4090` | `SIGNIFICANT_DRIFT` | 201.986 (chi2_stat) | 0.285 (cramers_v) | 0.00e+00 | 0.00e+00 | +0.0% | - |
| `HouseStyle` | categorical | `categorical_exact` | `0.0429` | `NO_DRIFT` | 18.498 (chi2_stat) | 0.086 (cramers_v) | 0.0099 | 0.0653 | +0.0% | low_power |
| `MoSold` | categorical | `categorical_exact` | `0.0405` | `NO_DRIFT` | 23.388 (chi2_stat) | 0.097 (cramers_v) | 0.0156 | 0.0947 | +0.0% | - |
| `MasVnrArea` | numeric | `quantile` | `0.0312` | `NO_DRIFT` | 0.036 (ks_stat) | 0.036 (ks_stat) | 0.4104 | 0.9537 | +0.7% | - |
| `GarageCars` | numeric | `quantile` | `0.0270` | `NO_DRIFT` | 0.040 (ks_stat) | 0.040 (ks_stat) | 0.2903 | 0.7908 | +0.1% | - |
| `GarageQual` | categorical | `categorical_exact` | `0.0231` | `NO_DRIFT` | 9.324 (chi2_stat) | 0.061 (cramers_v) | 0.0535 | 0.2642 | +0.1% | low_power |
| `MSZoning` | categorical | `categorical_exact` | `0.0223` | `NO_DRIFT` | 10.453 (chi2_stat) | 0.065 (cramers_v) | 0.0634 | 0.2888 | +0.3% | low_power |
| `MSSubClass` | categorical | `categorical_exact` | `0.0193` | `NO_DRIFT` | 10.799 (chi2_stat) | 0.066 (cramers_v) | 0.7018 | 1.0000 | +0.0% | low_power |
| `Exterior2nd` | categorical | `categorical_exact` | `0.0191` | `NO_DRIFT` | 7.956 (chi2_stat) | 0.057 (cramers_v) | 0.7173 | 1.0000 | +0.1% | - |
| `Heating` | categorical | `categorical_exact` | `0.0190` | `NO_DRIFT` | 9.929 (chi2_stat) | 0.063 (cramers_v) | 0.0070 | 0.0501 | +0.0% | - |
| `GarageArea` | numeric | `quantile` | `0.0190` | `NO_DRIFT` | 0.046 (ks_stat) | 0.046 (ks_stat) | 0.1596 | 0.5044 | +0.1% | - |

## Limitations & Interpretation Notes

- **Univariate blind spot:** PSI, KS, and Chi-Square evaluate one feature at a time and cannot capture shifts in feature correlations or interaction ratios (e.g., `GrLivArea / TotalBsmtSF`).
- **Covariate shift != accuracy degradation:** In a sparse `Lasso` model (`126 / 251` active encoded features), drift in zero-coefficient features has zero effect on MAE; conversely, *concept drift* (a changed relationship between features and `SalePrice`) cannot be detected without new ground-truth labels.
- **Sample-size sensitivity & multiple testing:** Large samples turn tiny, practically irrelevant shifts into `p < 0.05`, while running 79 simultaneous tests inflates false positives. This pipeline mitigates both by reporting effect sizes (PSI, Cramer's V) alongside Benjamini-Hochberg FDR-adjusted `q_value`.
- **Zero-inflation & rare categories:** Heavily sparse features such as `PoolArea` (~99.5% zeros) and rare nominal levels (`RoofMatl`, `Utilities`) weaken quantile binning and Chi-Square expected-count assumptions; binary zero/non-zero fallback and `__OTHER_RARE__` pooling mitigate instability and emit `low_power_warning` flags.
- **Binning & smoothing hyperparameter sensitivity:** Exact PSI values depend on bin count (`n_bins=10`) and smoothing floor (`epsilon=1e-4`) applied to empty bins and unseen categories.
- **Offline batch reporting vs. real-time alerting:** Batch diagnostics complement live Grafana feature histograms; automated retraining triggers and real-time drift alerts are deferred to scheduled orchestration.
