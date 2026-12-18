# Data Drift Report — `normal_iid`

- **Generated (UTC):** `2026-12-18T12:07:47.897746+00:00`
- **Reference Dataset:** `train.csv (X_train, 70% split)` (`1022` rows)
- **Comparison Dataset:** `train.csv (X_test holdout, 15% split)` (`219` rows)
- **Dataset Status:** **`NO_DRIFT`**

## Summary Metrics

| Metric | Value |
|---|---|
| Total features evaluated | 79 (34 numeric, 45 categorical) |
| Significant drift (`PSI >= 0.25`) | 0 |
| Moderate drift (`0.10 <= PSI < 0.25`) | 2 |
| No drift (`PSI < 0.10`) | 77 |
| Elevated drift ratio (`Mod + Sig`) | 2.53% |
| Statistically significant (raw `p < 0.05`) | 6 |
| Statistically significant (BH-FDR `q < 0.05`) | 0 |
| Low-power warnings | 21 |

## Prediction Distribution Drift (`SalePrice` USD)

| Metric | Reference (`X_train`) | Comparison | Drift Signal |
|---|---:|---:|---|
| Median predicted USD | $166,068.84 | $150,176.64 | PSI = `0.0762` (`NO_DRIFT`) |
| Mean predicted USD | $179,975.97 | $170,050.69 | KS = `0.1014` (`p = 0.0456`) |
| p10 – p90 range USD | $104,980 – $272,030 | $99,980 – $252,214 | Model: `model_pipeline.joblib` |

> *Reference predictions are in-sample (X_train) from the regularized Lasso pipeline (baseline validation overfit gap ~$857 USD).*

## Top 20 Features Ranked by PSI

| Feature | Type | Binning | PSI | Status | Stat (`KS` / `Chi2`) | Effect Size | p-value | FDR q-value | Missing Δ | Warning |
|---|---|---|---:|---|---:|---:|---:|---:|---:|---|
| `LotFrontage` | numeric | `quantile` | `0.1420` | `MODERATE_DRIFT` | 0.069 (ks_stat) | 0.069 (ks_stat) | 0.4112 | 0.9663 | -9.5% | - |
| `MasVnrType` | categorical | `categorical_exact` | `0.1305` | `MODERATE_DRIFT` | 15.430 (chi2_stat) | 0.112 (cramers_v) | 0.0015 | 0.0749 | +13.5% | low_power |
| `GarageQual` | categorical | `categorical_exact` | `0.0994` | `NO_DRIFT` | 3.778 (chi2_stat) | 0.055 (cramers_v) | 0.2864 | 0.8593 | +2.5% | low_power |
| `Neighborhood` | categorical | `categorical_exact` | `0.0922` | `NO_DRIFT` | 8.799 (chi2_stat) | 0.084 (cramers_v) | 0.9215 | 1.0000 | +0.0% | - |
| `SaleType` | categorical | `categorical_exact` | `0.0878` | `NO_DRIFT` | 0.707 (chi2_stat) | 0.024 (cramers_v) | 0.8715 | 1.0000 | +0.0% | low_power |
| `MoSold` | categorical | `categorical_exact` | `0.0863` | `NO_DRIFT` | 17.734 (chi2_stat) | 0.120 (cramers_v) | 0.0880 | 0.6046 | +0.0% | - |
| `MasVnrArea` | numeric | `quantile` | `0.0853` | `NO_DRIFT` | 0.138 (ks_stat) | 0.138 (ks_stat) | 0.0019 | 0.0749 | +0.6% | - |
| `GarageArea` | numeric | `quantile` | `0.0846` | `NO_DRIFT` | 0.125 (ks_stat) | 0.125 (ks_stat) | 0.0064 | 0.1676 | +0.0% | - |
| `MSZoning` | categorical | `categorical_exact` | `0.0828` | `NO_DRIFT` | 3.540 (chi2_stat) | 0.053 (cramers_v) | 0.3156 | 0.8593 | +0.0% | low_power |
| `GarageCars` | numeric | `quantile` | `0.0787` | `NO_DRIFT` | 0.106 (ks_stat) | 0.106 (ks_stat) | 0.0331 | 0.4361 | +0.0% | - |
| `MSSubClass` | categorical | `categorical_exact` | `0.0766` | `NO_DRIFT` | 8.304 (chi2_stat) | 0.082 (cramers_v) | 0.5038 | 1.0000 | +0.0% | - |
| `Exterior2nd` | categorical | `categorical_exact` | `0.0748` | `NO_DRIFT` | 4.646 (chi2_stat) | 0.061 (cramers_v) | 0.7031 | 1.0000 | +0.0% | - |
| `LotArea` | numeric | `quantile` | `0.0668` | `NO_DRIFT` | 0.089 (ks_stat) | 0.089 (ks_stat) | 0.1057 | 0.6046 | +0.0% | - |
| `HouseStyle` | categorical | `categorical_exact` | `0.0648` | `NO_DRIFT` | 6.910 (chi2_stat) | 0.075 (cramers_v) | 0.2274 | 0.8593 | +0.0% | - |
| `OverallQual` | numeric | `quantile` | `0.0633` | `NO_DRIFT` | 0.115 (ks_stat) | 0.115 (ks_stat) | 0.0150 | 0.2970 | +0.0% | - |
| `WoodDeckSF` | numeric | `quantile` | `0.0592` | `NO_DRIFT` | 0.091 (ks_stat) | 0.091 (ks_stat) | 0.0929 | 0.6046 | +0.0% | - |
| `GarageYrBlt` | numeric | `quantile` | `0.0584` | `NO_DRIFT` | 0.069 (ks_stat) | 0.069 (ks_stat) | 0.3889 | 0.9600 | +2.5% | - |
| `GrLivArea` | numeric | `quantile` | `0.0548` | `NO_DRIFT` | 0.087 (ks_stat) | 0.087 (ks_stat) | 0.1224 | 0.6449 | +0.0% | - |
| `LotConfig` | categorical | `categorical_exact` | `0.0547` | `NO_DRIFT` | 8.676 (chi2_stat) | 0.084 (cramers_v) | 0.0697 | 0.6046 | +0.0% | low_power |
| `Electrical` | categorical | `categorical_exact` | `0.0522` | `NO_DRIFT` | 4.467 (chi2_stat) | 0.060 (cramers_v) | 0.1071 | 0.6046 | -0.1% | - |

## Limitations & Interpretation Notes

- **Univariate blind spot:** PSI, KS, and Chi-Square evaluate one feature at a time and cannot capture shifts in feature correlations or interaction ratios (e.g., `GrLivArea / TotalBsmtSF`).
- **Covariate shift != accuracy degradation:** In a sparse `Lasso` model (`126 / 251` active encoded features), drift in zero-coefficient features has zero effect on MAE; conversely, *concept drift* (a changed relationship between features and `SalePrice`) cannot be detected without new ground-truth labels.
- **Sample-size sensitivity & multiple testing:** Large samples turn tiny, practically irrelevant shifts into `p < 0.05`, while running 79 simultaneous tests inflates false positives. This pipeline mitigates both by reporting effect sizes (PSI, Cramer's V) alongside Benjamini-Hochberg FDR-adjusted `q_value`.
- **Zero-inflation & rare categories:** Heavily sparse features such as `PoolArea` (~99.5% zeros) and rare nominal levels (`RoofMatl`, `Utilities`) weaken quantile binning and Chi-Square expected-count assumptions; binary zero/non-zero fallback and `__OTHER_RARE__` pooling mitigate instability and emit `low_power_warning` flags.
- **Binning & smoothing hyperparameter sensitivity:** Exact PSI values depend on bin count (`n_bins=10`) and smoothing floor (`epsilon=1e-4`) applied to empty bins and unseen categories.
- **Offline batch reporting vs. real-time alerting:** Batch diagnostics complement live Grafana feature histograms; automated retraining triggers and real-time drift alerts are deferred to scheduled orchestration.
