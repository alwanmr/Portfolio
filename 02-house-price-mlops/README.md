# House Price Prediction — End-to-End MLOps Pipeline

Production-style MLOps system for residential property valuation (`SalePrice` in USD) using the **Ames Housing** dataset (Kaggle *House Prices: Advanced Regression Techniques*). This repository moves beyond a standalone notebook into a reproducible ML lifecycle: leak-free modular training, automated quality-gate enforcement, MLflow Model Registry alias routing (`@champion` / `@challenger` / `@previous`), token-protected zero-restart hot-reload via FastAPI, a 4-service Docker Compose stack with Prometheus & Grafana, and offline statistical drift diagnostics with CI exit codes.

| Metric / Capability | Verified Result |
|---|---|
| **Champion Model** | `Lasso` (`alpha=0.00035`, `log1p`/`expm1`) — **126 / 251** active encoded features |
| **Holdout Test (`n=219`)** | MAE **`$14,588.88`** · RMSE **`$26,442.07`** · R² **`0.9081`** · MAPE **`7.96%`** |
| **Validation (`n=219`)** | MAE **`$13,319.08`** · RMSE **`$18,642.90`** · R² **`0.9447`** · Overfit Gap **`$856.56`** |
| **Quality Gates** | **5 / 5 passed** (`QG-01`–`QG-05`); underfit models blocked from Registry |
| **Automated Tests** | **`34 passed`** (`pytest -v` covering API, hot-reload, monitoring, drift, quality gates) |
| **Containerized Stack** | 4 healthy services (`mlflow`, `api`, `prometheus`, `grafana`) — zero bundled `.joblib` in API image |
| **Statistical Drift (`79` features)** | `normal`: `NO_DRIFT` (exit `0`) · `drifted`: `10/10` detected, `6/6` controls clean (exit `1`) |

![Grafana MLOps Operational Monitoring Dashboard](docs/screenshots/06_grafana_dashboard.png)

---

## Architecture Overview

Training and serving are strictly decoupled. The FastAPI image never imports `src/train.py` or bundles serialized model weights; it resolves the active model dynamically from the MLflow Model Registry via `MODEL_ALIAS` (`champion` by default).

```mermaid
flowchart LR
    A["data/raw/train.csv<br/>(1,460 x 79)"] --> B["src/train.py<br/>Pipeline + QG-01..QG-05"]
    B -->|PASS| C["MLflow Tracking & Registry<br/>house-price-lasso<br/>@champion / @challenger / @previous"]
    B -->|FAIL| D["Logged Only<br/>(Registry Blocked)"]
    C -->|"models:/...@champion"| E["FastAPI Service (:8000)<br/>/predict · /health · /metrics<br/>POST /admin/reload"]
    E -->|"Scrape 5s"| F["Prometheus (:9090)<br/>5 Alert Rules"]
    F --> G["Grafana (:3000)<br/>14-Panel Dashboard"]
    E --> H["Structured JSON Logs<br/>request_id + Redaction"]
    A --> I["scripts/run_drift_report.py<br/>PSI · KS · Chi-Square · BH-FDR"]
```

| Layer | Responsibility | Key Files |
|---|---|---|
| **Research & Validation** | Exploratory analysis, preprocessing ablation, multi-model selection, modular parity check | `notebooks/01_research_and_experimentation.ipynb`, `notebooks/02_modular_pipeline_validation.ipynb` |
| **Training & Quality Gates** | Deterministic `70:15:15` split, custom scikit-learn transformers, `QG-01`–`QG-05`, MLflow logging | `config.yaml`, `src/config.py`, `src/data.py`, `src/features.py`, `src/evaluate.py`, `src/train.py` |
| **Registry Lifecycle** | Automated `@champion`/`@challenger` routing, atomic promote & rollback to `@previous` | `scripts/promote.py`, `scripts/rollback.py` |
| **Model Serving API** | Pydantic schema (`79` raw features, `extra="forbid"`), thread-safe `RLock` hot-reload, constant-time `ADMIN_TOKEN` guard | `app/main.py`, `app/schemas.py`, `app/model_loader.py`, `app/logging_config.py` |
| **Observability** | JSON logs (secret redaction, low-noise scrape down-leveling), Prometheus metrics & alerts, provisioned Grafana | `monitoring/prometheus/`, `monitoring/grafana/`, `scripts/generate_traffic.py` |
| **Offline Drift Engine** | 3-way PSI, KS, Chi-Square (+ rare pooling, Cramér's V), BH-FDR, prediction drift, CI exit codes | `src/drift.py`, `scripts/run_drift_report.py`, `reports/drift/` |
| **Verification** | Automated API, monitoring config, drift edge-case, and quality-gate unit tests + HTTP smoke test | `tests/`, `scripts/smoke_test.py` |

---

## Problem, Dataset & Model Selection

* **Task & Data:** Supervised regression predicting `SalePrice` (USD) from **79 raw predictive features** (34 numeric/temporal, 45 categorical: 20 ordinal, 24 nominal including coded `MSSubClass`, and cyclical `MoSold`).
* **Source & Privacy:** [Kaggle — House Prices: Advanced Regression Techniques](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques) (Ames Housing dataset compiled by Dean De Cock, Iowa State University). Raw files in `data/raw/` (`train.csv`, `test.csv`, `data_description.txt`) total **< 1 MB** for immediate clone-and-run reproducibility. No PII is present; the row index `Id` is stripped prior to modeling and excluded from prediction logs.
* **Split Discipline:** Deterministic `70:15:15` split (`1,022` train / `219` validation / `219` holdout test, `random_state=42`). All imputers, scalers, encoders, and quantile bins fit exclusively on `X_train`.
* **Feature Pipeline (`79 → 251` encoded features):** `DomainSemanticImputer` (15 structural `"None"`, 9 structural zeros, `Neighborhood`-grouped `LotFrontage` median, `HasGarageYrBlt` binary indicator) → `DomainFeatureEngineer` (15 domain features across `area`, `rooms`, `amenities`, `interactions`) → `CyclicalMonthEncoder` (`MoSold_sin`, `MoSold_cos`) → `ColumnTransformer` (`log1p` + `StandardScaler` on continuous skewed features, ordinal mapping, one-hot encoding).

### Why `Lasso` Over Tree Ensembles?

On a compact tabular dataset (`1,022` training rows) with a wide encoded space (`250–251` features), L1-regularized linear regression wrapped in `TransformedTargetRegressor(log1p / expm1)` generalized substantially better than gradient boosting. Reference anchors from exploratory modeling (`notebooks/01_research_and_experimentation.ipynb`, validation set `n=219`, USD scale):

| Candidate | Model | Train MAE | Val MAE | Val RMSE | Val R² | Overfit Gap | Active Features |
|---|---|---:|---:|---:|---:|---:|---:|
| `BASE-01` | `DummyRegressor` (median floor) | — | `$58,741.92` | — | — | — | 0 |
| `EXP-01` | `Ridge` (raw target, minimal prep) | — | `$18,951.16` | — | — | — | — |
| `TUN-03` | `XGBRegressor` (5-fold CV tuned) | `$7,528.05` | `$14,101.88` | `$20,113.65` | `0.9356` | `$6,573.83` | All (`250`) |
| `TUN-02` | `Ridge` (`alpha=15.0`, tuned) | `$13,284.96` | `$13,917.09` | `$19,818.70` | `0.9375` | `$632.13` | `250 / 250` |
| `MOD-02` | `Lasso` (`alpha=0.0005`) | `$12,814.98` | `$13,460.95` | `$18,749.60` | `0.9440` | `$645.97` | `110 / 250` |
| **`TUN-01`** | **`Lasso` (`alpha=0.00035`, selected)** | **`$12,465.12`** | **`$13,322.57`** | **`$18,644.60`** | **`0.9447`** | **`$857.46`** | **`126 / 250`** |

Adding `HasGarageYrBlt` in the modular `src/` pipeline expanded the encoded matrix to **`251` features** while keeping **`126`** active non-zero coefficients and shifting holdout MAE by `~$2.39` (`$14,591.27` notebook → **`$14,588.88`** modular pipeline).

---

## Quality Gates & MLflow Lifecycle

Every `python -m src.train` run logs parameters, metrics, model signature (`float64`-safe input schema so future `NaN` values remain accepted), quality-gate tags, and `training_report.json` to MLflow (`house-price-prediction`). Runs failing any gate are still logged for auditability but **blocked from Model Registry registration**.

| Gate | Rule | Champion (`v1`, `alpha=0.00035`) | Challenger (`v2`, `alpha=0.0004`) | Rejected (`alpha=0.5`) |
|---|---|---:|---:|---:|
| `QG-01` | `test_mae <= $16,500.00` | `$14,588.88` (PASS) | `$14,616.30` (PASS) | `$55,773.36` (FAIL) |
| `QG-02` | `test_rmse <= $28,000.00` | `$26,442.07` (PASS) | `$26,655.13` (PASS) | `$87,500.82` (FAIL) |
| `QG-03` | `test_r2 >= 0.9000` | `0.9081` (PASS) | `0.9066` (PASS) | `-0.0061` (FAIL) |
| `QG-04` | `val_overfit_gap_mae <= $2,500.00` | `$856.56` (PASS) | `$781.88` (PASS) | `$3,818.65` (FAIL) |
| `QG-05` | `inference_integrity == 1.0` | `1.0000` (PASS) | `1.0000` (PASS) | `1.0000` (PASS) |
| **Registry Outcome** | **Auto-alias routing** | **`@champion` (`126 / 251` active)** | **`@challenger` (`120 / 251` active)** | **Blocked (not registered)** |

*`QG-05` runs prediction smoke checks on both the `219`-row holdout split and all `1,459` unlabeled rows in `data/raw/test.csv` (median predicted price for `v1`: `$158,391.28`). `alpha=0.5` and `alpha=0.5` yield identical constant-prediction metrics because L1 zeroes out every coefficient.*

---

## Quickstart — Run From Zero

### Prerequisites
* **Docker Desktop** (or Docker Engine + Compose v2) running.
* **Python 3.11+** with `venv`.
* Ports `3000`, `5000`, `8000`, and `9090` available on `127.0.0.1`.

### 1. Environment Setup

**Windows (PowerShell):**
```powershell
git clone <https://github.com/alwanmr/Portfolio.git>
cd Portfolio/02-house-price-mlops
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
```

**macOS / Linux (Bash):**
```bash
git clone <https://github.com/alwanmr/Portfolio.git>
cd Portfolio/02-house-price-mlops
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Edit `.env` locally (never commit it) and set strong values for `ADMIN_TOKEN` and `GRAFANA_ADMIN_PASSWORD`.

### 2. Start the 4-Service Docker Compose Stack

The `Dockerfile` uses a single-stage `python:3.11-slim` image running as non-root `appuser`, pinned identically to host scientific packages (`mlflow==2.22.5`, `scikit-learn==1.5.2`, `numpy==1.26.4`, `pandas==2.3.3`) to prevent serialization drift.

```powershell
docker compose up -d --build
docker compose ps
```

| Service | Container | Host URL (`127.0.0.1`) | Notes |
|---|---|---|---|
| MLflow Tracking & Registry | `house-price-mlflow` | `http://localhost:5000` | SQLite backend + `--serve-artifacts` (`mlflow-artifacts:/1`) |
| FastAPI Serving | `house-price-api` | `http://localhost:8000` | Starts in `503 degraded` until `@champion` is registered |
| Prometheus | `house-price-prometheus` | `http://localhost:9090` | Scrapes `api:8000/metrics` every `5s` (`7d` retention) |
| Grafana | `house-price-grafana` | `http://localhost:3000` | Auto-provisioned datasource & dashboard (`editable: false`) |

### 3. Train, Gate & Register Models

Point the host CLI to the containerized MLflow server and run the three lifecycle scenarios:

```powershell
$env:MLFLOW_TRACKING_URI = "http://localhost:5000"

# Baseline -> PASS QG-01..QG-05 -> registered as v1 (@champion)
python -m src.train --alpha 0.00035 --run-name lasso-baseline-v1

# Underfit -> FAIL QG-01..QG-04 -> logged to Tracking, blocked from Registry
python -m src.train --alpha 0.5 --run-name lasso-underfit-gate-fail

# Candidate -> PASS QG-01..QG-05 -> registered as v2 (@challenger)
python -m src.train --alpha 0.0004 --run-name lasso-candidate-v2
```

*(Pass `--skip-registry` when syncing `artifacts/model_pipeline.joblib` locally without creating a new Registry version. For standalone local tracking without Docker, omit the URI override to default to `sqlite:///mlflow.db`.)*

### 4. Hot-Reload, Smoke Test, Promote & Rollback

Load `ADMIN_TOKEN` from `.env` and trigger a zero-restart reload on the running API container:

**PowerShell:**
```powershell
Get-Content .env | Where-Object { $_ -match '^ADMIN_TOKEN=' } | ForEach-Object { $env:ADMIN_TOKEN = ($_ -split '=', 2)[1] }
python -m scripts.smoke_test --base-url [http://127.0.0.1:8000](http://127.0.0.1:8000) --expected-version 1 --expected-alias champion --test-auth --admin-token $env:ADMIN_TOKEN

# Promote v2 -> @champion (archives v1 to @previous) and hot-reload
python -m scripts.promote --version 2
curl.exe -X POST [http://127.0.0.1:8000/admin/reload](http://127.0.0.1:8000/admin/reload) -H "X-Admin-Token: $env:ADMIN_TOKEN"

# Roll back @champion -> @previous (v1) and hot-reload
python -m scripts.rollback
curl.exe -X POST [http://127.0.0.1:8000/admin/reload](http://127.0.0.1:8000/admin/reload) -H "X-Admin-Token: $env:ADMIN_TOKEN"
```

**Bash:**
```bash
export ADMIN_TOKEN="$(grep '^ADMIN_TOKEN=' .env | cut -d '=' -f2-)"
python -m scripts.smoke_test --base-url [http://127.0.0.1:8000](http://127.0.0.1:8000) --expected-version 1 --expected-alias champion --test-auth --admin-token "$ADMIN_TOKEN"
python -m scripts.promote --version 2
curl -X POST [http://127.0.0.1:8000/admin/reload](http://127.0.0.1:8000/admin/reload) -H "X-Admin-Token: $ADMIN_TOKEN"
python -m scripts.rollback
curl -X POST [http://127.0.0.1:8000/admin/reload](http://127.0.0.1:8000/admin/reload) -H "X-Admin-Token: $ADMIN_TOKEN"
```

`POST /admin/reload` validates `X-Admin-Token` using `secrets.compare_digest` (`503` unconfigured, `401` missing, `403` invalid) and swaps the loaded pipeline under an `RLock`, preserving the *last known good* model on any reload failure.

### 5. Traffic Simulation, Grafana & Automated Tests

```powershell
# Populate Prometheus & Grafana with normal and shifted luxury traffic
python -m scripts.generate_traffic --scenario normal --count 80 --seed 42
python -m scripts.generate_traffic --scenario luxury_shift --count 40 --seed 42

# Run full pytest suite (34 test cases)
pytest -v

# Stop containers while preserving MLflow, Prometheus, and Grafana volumes
docker compose down
```

Open Grafana at `http://localhost:3000` (credentials from `.env`) → folder **MLOps Monitoring** → dashboard **House Price Prediction — MLOps Operational Monitoring** (UID `house-price-mlops-overview`, 14 panels across 3 rows, `5s` refresh).

---

## Observability & Structured Logging

* **Prometheus Metrics (`/metrics`):**
  * *HTTP Golden Signals:* `http_requests_total` (`method`, `endpoint`, `status_code`), `http_request_duration_seconds` (`5 ms`–`5 s` buckets).
  * *Model State:* `model_loaded` (`1`/`0`), `model_info` (version, alias), `model_reload_total` (`status`), `model_predictions_total`.
  * *Online Distribution Histograms:* `model_prediction_value_usd` (`$50K`–`$1M`) plus 3 core numeric drivers (`model_feature_gr_liv_area_sqft`, `model_feature_total_bsmt_sf`, `model_feature_overall_qual`).
* **5 Alert Rules (`monitoring/prometheus/alert_rules.yml`):** `HousePriceAPIDown`, `HousePriceModelNotLoaded`, `HousePriceHighErrorRate5xx` (excludes `/health` and applies traffic floor `> 0.02 req/s`), `HousePriceHighLatencyP95` (traffic floor `> 0.05 req/s`), and `HousePriceReloadFailures` (`for: 0m` immediate alert on `>= 3` failures in `5m`).
* **Structured JSON Logs (`app/logging_config.py`):** Each successful `POST /predict` emits **2 correlated JSON lines** linked by `request_id`: `prediction_completed` (recording `key_features` only — `GrLivArea`, `TotalBsmtSF`, `OverallQual`) and `http_request` (status code and latency). Recursive secret redaction strips tokens/URI credentials, while `/health` and `/metrics` are down-leveled to `DEBUG` so `5s` Prometheus scrapes do not drown `INFO` logs.

Sample `docker compose logs api` lines *(from a local baseline rerun where `alpha=0.00035` was registered as version `"3"`; a fresh clone starts at `"1"`)*:

```json
{"timestamp_utc": "2026-12-17T16:38:51.699569+00:00", "level": "INFO", "logger": "app.main", "event": "prediction_completed", "service": "house-price-api", "request_id": "0aa79f58-3ed3-4a8b-bfaf-28b5f6b8d092", "message": "Prediction completed", "model_name": "house-price-lasso", "model_version": "3", "model_alias": "champion", "run_id": "e2f81a67c490485bb0d95a8aa2f8ee1c", "predicted_sale_price": 254974.56, "inference_latency_ms": 35.62, "key_features": {"GrLivArea": 1685.0, "TotalBsmtSF": 1685.0, "OverallQual": 8.0}}
{"timestamp_utc": "2026-12-17T16:38:51.700348+00:00", "level": "INFO", "logger": "app.main", "event": "http_request", "service": "house-price-api", "request_id": "0aa79f58-3ed3-4a8b-bfaf-28b5f6b8d092", "message": "HTTP request completed", "method": "POST", "path": "/predict", "endpoint": "/predict", "status_code": 200, "latency_ms": 37.2}
```

---

## Statistical Data Drift Detection

`src/drift.py` and `scripts/run_drift_report.py` evaluate all **79 raw features** (34 numeric/temporal, 45 categorical) against `X_train` (`1,022` rows) across 3 scenarios using:
* **PSI** (`n_bins=10`, `zero_inflated_threshold=0.85` binary fallback for sparse features like `PoolArea`, explicit missingness bin, smoothing floor `epsilon=0.0001`). Thresholds: `< 0.10` (`NO_DRIFT`), `0.10–0.25` (`MODERATE_DRIFT`), `>= 0.25` (`SIGNIFICANT_DRIFT`).
* **Two-sample Kolmogorov–Smirnov (KS)** for numeric/temporal columns + missing-rate delta.
* **Pearson Chi-Square + Cramér's V** for categorical columns with rare pooling (`chi2_min_expected=5.0` → `"__OTHER_RARE__"`) and `low_power_warning` flags.
* **Benjamini–Hochberg FDR correction** (`alpha=0.05`) controlling false discoveries across 79 simultaneous tests.
* **Prediction distribution drift** scoring shifted `SalePrice` USD outputs from `artifacts/model_pipeline.joblib` (`v1`).

```powershell
# Full reports + figures + CI exit codes
python -m scripts.run_drift_report --check-scenario normal   # exits 0 (NO_DRIFT)
python -m scripts.run_drift_report --check-scenario drifted  # exits 1 (DRIFT_DETECTED)
```

### 3-Way Scenario Summary

| Scenario | Comparison Dataset | Rows | Sig / Mod / None | BH-FDR Sig | Pred USD Median | Pred PSI | Status (Exit) |
|---|---|---:|---:|---:|---:|---:|---|
| `normal_iid` | Holdout `X_test` | 219 | `0 / 2 / 77` | `0` | `$150,177` | `0.0762` | `NO_DRIFT` (`0`) |
| `normal` | Unlabeled `test.csv` | 1,459 | `0 / 0 / 79` | `0` | `$158,391` | `0.0176` | `NO_DRIFT` (`0`) |
| `drifted` | Synthetic shift (`seed=42`) | 1,459 | `10 / 0 / 69` | `10` | **`$218,163`** | **`0.5685`** | **`DRIFT_DETECTED` (`1`)** |

*All 10 injected features (`GrLivArea`, `1stFlrSF`, `TotalBsmtSF`, `LotFrontage`, `YearBuilt`, `YearRemodAdd`, `OverallQual`, `Neighborhood`, `KitchenQual`, `SaleType`) scored `SIGNIFICANT_DRIFT` (`q=0.00`), while all 6 untouched controls (`LotArea`, `OverallCond`, `MSZoning`, `CentralAir`, `Foundation`, `RoofStyle`) remained `NO_DRIFT` (`PSI <= 0.0223`, `q >= 0.2888`).*

| Top Drifted PSI Comparison (3 Scenarios) | Representative Feature & USD Prediction Shifts |
|---|---|
| ![Top 15 features ranked by Drifted PSI comparing normal IID, normal, and synthetic drifted scenarios](reports/drift/figures/top_psi_comparison.png) | ![Six-panel distribution shift plot across GrLivArea, YearBuilt, OverallQual, Neighborhood, KitchenQual, and predicted SalePrice](reports/drift/figures/drifted_feature_distributions.png) |

* **Why Pushgateway Is Deferred:** Computing quantile bins, KS, and Chi-Square over 79 features (45 categorical) inside `/predict` would hurt serving latency and inflate Prometheus cardinality. Live Grafana histograms cover real-time operational shifts; in production, `scripts/run_drift_report.py` runs on a schedule (Cron/Airflow/Prefect) pushing only scalar summary gauges (`data_drift_psi`, `prediction_drift_psi`) to Pushgateway.
* **Key Limitations:** (1) Univariate tests miss joint correlation shifts; (2) covariate shift != accuracy degradation (drift on zero-coefficient Lasso features has zero MAE impact, and concept drift requires ground-truth labels); (3) large `n` inflates raw `p < 0.05` (mitigated via BH-FDR + effect size); (4) `YearRemodAdd` (`PSI=2.5768`) and `OverallQual` (`PSI=1.9728`) are amplified by upper-bound capping/clipping into the top bin; (5) PSI depends on `n_bins=10` and `epsilon=1e-4`; (6) `PoolArea` sparsity and rare categories trigger fallback/pooling warnings.

---

## Verification Evidence

| Quality Gate Pass (`alpha=0.0004`) | Quality Gate Fail (`alpha=0.5`, Registry Blocked) |
|---|---|
| ![Terminal and MLflow output showing QG-01 through QG-05 passing for baseline Lasso](docs/screenshots/01_train_gate_pass.png) | ![Terminal and MLflow output showing underfit Lasso failing quality gates and blocked from Registry](docs/screenshots/01_train_gate_fail.png) |

| MLflow Model Registry & Aliases | Docker Compose (4 Healthy Services) & Smoke Test |
|---|---|
| ![MLflow Model Registry showing registered versions and champion, challenger, and previous aliases](docs/screenshots/02_mlflow_registry.png) | ![Terminal showing all four Docker Compose containers healthy and smoke_test.py passing](docs/screenshots/04_docker_smoke_test.png) |

<details>
<summary><strong>More Verification Screenshots</strong> (promote/rollback transitions, JSON logs, drift CLI exit codes)</summary>

| Promote Transition (`/health`) | Rollback Transition (`/health`) |
|---|---|
| ![API health response after promoting candidate version to champion and reloading without restart](docs/screenshots/03_promote_health.png) | ![API health response after rolling back champion to previous version and reloading without restart](docs/screenshots/03_rollback_health.png) |

| Structured JSON API Logs | Drift Report CLI Exit Codes |
|---|---|
| ![Structured JSON logs emitted by FastAPI container showing request_id correlation](docs/screenshots/05_json_logs.png) | ![Drift report CLI summary showing exit code 0 for normal and exit code 1 for drifted](docs/screenshots/07_drift_report.png) |

</details>

> **Note**: Earlier terminal/plot captures may display minor decimal variations from a previous execution run.

---

## Repository Structure

```text
02-house-price-mlops/
├── .dockerignore
├── .env.example                    # Safe environment variable template (no real secrets)
├── .gitignore
├── Dockerfile                      # Single-stage python:3.11-slim, non-root appuser
├── README.md
├── config.yaml                     # Paths, split, model params, quality gates, drift thresholds
├── docker-compose.yml              # 4-service stack: mlflow, api, prometheus, grafana
├── pyproject.toml
├── requirements.txt                # Production & Docker pinned dependencies (includes matplotlib for drift plots)
├── app/                            # FastAPI serving, Pydantic schemas, RLock loader, JSON logging
├── data/raw/                       # Ames Housing train.csv, test.csv, data_description.txt (< 1 MB)
├── docs/screenshots/               # 9 PNG verification artifacts
├── monitoring/
│   ├── grafana/                    # Provisioned datasource, dashboard config, 14-panel JSON
│   └── prometheus/                 # prometheus.yml, alert_rules.yml (5 rules)
├── notebooks/
│   ├── 01_research_and_experimentation.ipynb
│   ├── 02_modular_pipeline_validation.ipynb
│   └── requirements-notebooks.txt  # Optional research-only deps (xgboost, seaborn, jupyter, ipykernel)
├── reports/drift/                  # 3-way Markdown/JSON reports & 2 PNG figures
├── scripts/                        # promote.py, rollback.py, smoke_test.py, generate_traffic.py, run_drift_report.py
├── src/                            # config.py, data.py, features.py, evaluate.py, train.py, drift.py
└── tests/                          # 34 pytest cases (api, drift, monitoring, quality_gate)
```

*(To re-run the exploratory notebooks locally, install `pip install -r notebooks/requirements-notebooks.txt` on top of the main environment.)*

---

## What I Would Do Differently in Real Production

* **Managed Registry & Storage:** Replace local SQLite + filesystem volume with managed PostgreSQL + S3/GCS with automated backups.
* **Secrets & Edge Security:** Move `ADMIN_TOKEN` and credentials into AWS Secrets Manager / Vault behind HTTPS with OAuth2/mTLS and rate limiting.
* **Alerting & Automated Drift Jobs:** Add Prometheus Alertmanager (Slack/PagerDuty routing) and schedule `scripts/run_drift_report.py` via Airflow/Prefect/Cron pushing scalar PSI gauges to Pushgateway, with retraining gated by human-in-the-loop approval.
* **Data Versioning & CI/CD:** Version datasets and schemas with DVC or a feature store, and run lint, `pytest`, container vulnerability scanning, and smoke tests on every pull request with canary/blue-green rollouts.
