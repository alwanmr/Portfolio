"""
Statistical data drift detection engine for the House Price Prediction MLOps pipeline.

Implements:
  - Population Stability Index (PSI) for numeric and categorical features
    (quantile binning, zero-inflated binary fallback, explicit missingness bin,
    epsilon smoothing with renormalization)
  - Two-sample Kolmogorov-Smirnov (KS) test for numeric/temporal features
  - Pearson Chi-Square contingency test with rare-category pooling and Cramer's V
    for categorical features (including ordinal, nominal, MSSubClass, and MoSold)
  - Benjamini-Hochberg False Discovery Rate (FDR) adjustment across tested features
  - Controlled deterministic synthetic drift generation (with untouched control features)
  - Optional prediction distribution drift check using artifacts/model_pipeline.joblib
  - Strict JSON reports, Markdown reports, comparison summary, and PNG visualizations
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import math
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import joblib
import matplotlib
import numpy as np
import pandas as pd
from scipy import stats

from src.config import (
    ALL_RAW_FEATURES,
    CYCLICAL_MONTH_COL,
    MODEL_ARTIFACT_PATH,
    NOMINAL_COLS,
    ORDINAL_COLS,
    PROJECT_ROOT,
    RANDOM_SEED,
    RAW_NUMERIC_TEMPORAL_COLS,
    load_yaml_config,
)

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

MISSING_NUMERIC_LABEL = "__MISSING__"
MISSING_CATEGORY_LABEL = "Missing/None"
RARE_CATEGORY_LABEL = "__OTHER_RARE__"

NUMERIC_DRIFT_FEATURES: List[str] = list(RAW_NUMERIC_TEMPORAL_COLS)  # 34 features
CATEGORICAL_DRIFT_FEATURES: List[str] = (
    list(ORDINAL_COLS) + list(NOMINAL_COLS) + [CYCLICAL_MONTH_COL]
)  # 20 + 24 + 1 = 45 features

assert len(NUMERIC_DRIFT_FEATURES) + len(CATEGORICAL_DRIFT_FEATURES) == len(ALL_RAW_FEATURES)

# Exact features intentionally shifted vs kept untouched for specificity validation
INJECTED_DRIFT_FEATURES: Dict[str, str] = {
    "GrLivArea": "Numeric scale x1.35 + N(0, 25) noise",
    "1stFlrSF": "Numeric scale x1.35 + N(0, 25) noise",
    "TotalBsmtSF": "Numeric scale x1.35 + N(0, 25) noise",
    "LotFrontage": "Additive +18.0 ft shift + 15% extra missingness",
    "YearBuilt": "Temporal shift +15 years (capped at YrSold)",
    "YearRemodAdd": "Temporal shift +15 years (bounded [YearBuilt, YrSold])",
    "OverallQual": "Ordinal shift +2 points (clipped to [1, 10])",
    "Neighborhood": "40% reassigned to upscale areas (NridgHt/NoRidge/StoneBr)",
    "KitchenQual": "45% of non-Ex rows upgraded to Ex (60%) / Gd (40%)",
    "SaleType": "25% reassigned to New construction sales",
}

CONTROL_FEATURES: List[str] = [
    "LotArea",
    "OverallCond",
    "MSZoning",
    "CentralAir",
    "Foundation",
    "RoofStyle",
]

LIMITATIONS_NOTES: List[str] = [
    (
        "**Univariate blind spot:** PSI, KS, and Chi-Square evaluate one feature at a time "
        "and cannot capture shifts in feature correlations or interaction ratios "
        "(e.g., `GrLivArea / TotalBsmtSF`)."
    ),
    (
        "**Covariate shift != accuracy degradation:** In a sparse `Lasso` model (`126 / 251` "
        "active encoded features), drift in zero-coefficient features has zero effect on MAE; "
        "conversely, *concept drift* (a changed relationship between features and `SalePrice`) "
        "cannot be detected without new ground-truth labels."
    ),
    (
        "**Sample-size sensitivity & multiple testing:** Large samples turn tiny, practically "
        "irrelevant shifts into `p < 0.05`, while running 79 simultaneous tests inflates false "
        "positives. This pipeline mitigates both by reporting effect sizes (PSI, Cramer's V) "
        "alongside Benjamini-Hochberg FDR-adjusted `q_value`."
    ),
    (
        "**Zero-inflation & rare categories:** Heavily sparse features such as `PoolArea` "
        "(~99.5% zeros) and rare nominal levels (`RoofMatl`, `Utilities`) weaken quantile binning "
        "and Chi-Square expected-count assumptions; binary zero/non-zero fallback and "
        "`__OTHER_RARE__` pooling mitigate instability and emit `low_power_warning` flags."
    ),
    (
        "**Binning & smoothing hyperparameter sensitivity:** Exact PSI values depend on bin count "
        "(`n_bins=10`) and smoothing floor (`epsilon=1e-4`) applied to empty bins and unseen "
        "categories."
    ),
    (
        "**Offline batch reporting vs. real-time alerting:** Batch diagnostics complement "
        "live Grafana feature histograms; automated retraining triggers and real-time "
        "drift alerts are deferred to scheduled orchestration."
    ),
]


@dataclass(frozen=True)
class DriftConfig:
    """Configuration values governing drift scoring, thresholds, and artifact paths."""

    reports_dir: Path
    figures_dir: Path
    random_seed: int = RANDOM_SEED
    n_bins: int = 10
    psi_epsilon: float = 1e-4
    zero_inflated_threshold: float = 0.85
    chi2_min_expected: float = 5.0
    alpha: float = 0.05
    psi_moderate: float = 0.10
    psi_significant: float = 0.25
    dataset_moderate_ratio: float = 0.10
    include_prediction_drift: bool = True


def load_drift_config(yaml_cfg: Optional[Dict[str, Any]] = None) -> DriftConfig:
    """Load drift settings from config.yaml with safe defaults."""
    cfg = yaml_cfg if yaml_cfg is not None else load_yaml_config()
    section = cfg.get("drift", {}) if isinstance(cfg, dict) else {}
    thresholds = section.get("thresholds", {})

    reports_rel = section.get("reports_dir", "reports/drift")
    figures_rel = section.get("figures_dir", "reports/drift/figures")
    return DriftConfig(
        reports_dir=PROJECT_ROOT / reports_rel,
        figures_dir=PROJECT_ROOT / figures_rel,
        random_seed=int(section.get("random_seed", RANDOM_SEED)),
        n_bins=int(section.get("n_bins", 10)),
        psi_epsilon=float(section.get("psi_epsilon", 1e-4)),
        zero_inflated_threshold=float(section.get("zero_inflated_threshold", 0.85)),
        chi2_min_expected=float(section.get("chi2_min_expected", 5.0)),
        alpha=float(section.get("alpha", 0.05)),
        psi_moderate=float(thresholds.get("psi_moderate", 0.10)),
        psi_significant=float(thresholds.get("psi_significant", 0.25)),
        dataset_moderate_ratio=float(thresholds.get("dataset_moderate_ratio", 0.10)),
        include_prediction_drift=bool(section.get("include_prediction_drift", True)),
    )


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _clean_float(value: Optional[float], digits: int = 6) -> Optional[float]:
    if value is None:
        return None
    fval = float(value)
    if not math.isfinite(fval):
        return None
    return round(fval, digits)


def _classify_psi(psi_value: float, config: DriftConfig) -> str:
    if psi_value >= config.psi_significant:
        return "SIGNIFICANT_DRIFT"
    if psi_value >= config.psi_moderate:
        return "MODERATE_DRIFT"
    return "NO_DRIFT"


def _compute_psi_from_counts(
    ref_counts: np.ndarray,
    comp_counts: np.ndarray,
    epsilon: float,
) -> float:
    """Compute smoothed, renormalized Population Stability Index from aligned counts."""
    ref_arr = np.asarray(ref_counts, dtype=float)
    comp_arr = np.asarray(comp_counts, dtype=float)
    ref_total = float(ref_arr.sum())
    comp_total = float(comp_arr.sum())

    if ref_total <= 0.0 or comp_total <= 0.0 or ref_arr.size == 0:
        return 0.0

    ref_prop = np.maximum(ref_arr / ref_total, epsilon)
    comp_prop = np.maximum(comp_arr / comp_total, epsilon)
    ref_prop = ref_prop / ref_prop.sum()
    comp_prop = comp_prop / comp_prop.sum()

    psi = float(np.sum((comp_prop - ref_prop) * np.log(comp_prop / ref_prop)))
    return max(0.0, psi)


def _normalize_categorical_value(value: Any) -> str:
    """Convert raw categorical/coded values into consistent string labels."""
    if pd.isna(value):
        return MISSING_CATEGORY_LABEL
    if isinstance(value, (bool, np.bool_)):
        return str(bool(value))
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if isinstance(value, (float, np.floating)):
        fval = float(value)
        if math.isfinite(fval) and fval.is_integer():
            return str(int(fval))
        return str(fval)
    return str(value).strip()


def apply_benjamini_hochberg(p_values: Sequence[Optional[float]]) -> List[Optional[float]]:
    """
    Apply Benjamini-Hochberg FDR correction across all non-null p-values.
    Preserves None entries for tests that could not be computed.
    """
    indexed: List[Tuple[int, float]] = [
        (idx, float(p))
        for idx, p in enumerate(p_values)
        if p is not None and math.isfinite(float(p))
    ]
    adjusted: List[Optional[float]] = [None] * len(p_values)
    m = len(indexed)
    if m == 0:
        return adjusted

    indexed.sort(key=lambda pair: pair[1])
    raw_q = np.empty(m, dtype=float)
    for rank_idx, (_, p_val) in enumerate(indexed, start=1):
        raw_q[rank_idx - 1] = (m / rank_idx) * p_val

    # Enforce backward monotonicity and clamp to [0.0, 1.0]
    monotone_q = np.minimum.accumulate(raw_q[::-1])[::-1]
    monotone_q = np.clip(monotone_q, 0.0, 1.0)

    for pos, (orig_idx, _) in enumerate(indexed):
        adjusted[orig_idx] = float(monotone_q[pos])
    return adjusted


def _bin_numeric_arrays(
    ref_valid: np.ndarray,
    comp_valid: np.ndarray,
    n_bins: int,
    zero_inflated_threshold: float,
) -> Tuple[np.ndarray, np.ndarray, str, int]:
    """Compute aligned histogram bin counts for valid numeric observations."""
    unique_vals = np.unique(ref_valid)
    zero_fraction = float(np.mean(ref_valid == 0.0))

    if unique_vals.size <= 1:
        const_val = float(unique_vals[0])
        if const_val == 0.0:
            ref_counts = np.array([np.sum(ref_valid == 0.0), np.sum(ref_valid != 0.0)], dtype=float)
            comp_counts = np.array([np.sum(comp_valid == 0.0), np.sum(comp_valid != 0.0)], dtype=float)
            return ref_counts, comp_counts, "zero_inflated_binary", 2
        ref_counts = np.array([np.sum(ref_valid == const_val), np.sum(ref_valid != const_val)], dtype=float)
        comp_counts = np.array([np.sum(comp_valid == const_val), np.sum(comp_valid != const_val)], dtype=float)
        return ref_counts, comp_counts, "constant_equality", 2

    if (ref_valid >= 0.0).all() and zero_fraction >= zero_inflated_threshold:
        ref_counts = np.array([np.sum(ref_valid == 0.0), np.sum(ref_valid != 0.0)], dtype=float)
        comp_counts = np.array([np.sum(comp_valid == 0.0), np.sum(comp_valid != 0.0)], dtype=float)
        return ref_counts, comp_counts, "zero_inflated_binary", 2

    quantile_edges = np.quantile(ref_valid, np.linspace(0.0, 1.0, n_bins + 1))
    unique_edges = np.unique(quantile_edges)

    if unique_edges.size < 3:
        midpoint = float((unique_edges[0] + unique_edges[-1]) / 2.0)
        ref_counts = np.array([np.sum(ref_valid <= midpoint), np.sum(ref_valid > midpoint)], dtype=float)
        comp_counts = np.array([np.sum(comp_valid <= midpoint), np.sum(comp_valid > midpoint)], dtype=float)
        return ref_counts, comp_counts, "binary_midpoint", 2

    interior_edges = unique_edges[1:-1]
    n_value_bins = int(interior_edges.size + 1)
    ref_idx = np.searchsorted(interior_edges, ref_valid, side="left")
    comp_idx = np.searchsorted(interior_edges, comp_valid, side="left")
    ref_counts = np.bincount(ref_idx, minlength=n_value_bins).astype(float)
    comp_counts = np.bincount(comp_idx, minlength=n_value_bins).astype(float)
    return ref_counts, comp_counts, "quantile", n_value_bins


def compute_numeric_drift(
    feature_name: str,
    ref_series: pd.Series,
    comp_series: pd.Series,
    config: DriftConfig,
) -> Dict[str, Any]:
    """Compute PSI, two-sample KS test, and distribution summaries for a numeric feature."""
    ref_num = pd.to_numeric(ref_series, errors="coerce")
    comp_num = pd.to_numeric(comp_series, errors="coerce")

    n_ref = int(len(ref_num))
    n_comp = int(len(comp_num))
    ref_missing = int(ref_num.isna().sum())
    comp_missing = int(comp_num.isna().sum())
    miss_rate_ref = float(ref_missing / n_ref) if n_ref > 0 else 0.0
    miss_rate_comp = float(comp_missing / n_comp) if n_comp > 0 else 0.0

    ref_valid = ref_num.dropna().to_numpy(dtype=float)
    comp_valid = comp_num.dropna().to_numpy(dtype=float)

    low_power_warning = False

    if ref_valid.size == 0:
        binning_mode = "all_missing"
        ref_counts = np.array([float(ref_missing)], dtype=float)
        comp_counts = np.array([float(comp_missing)], dtype=float)
        num_bins_used = 1
        ks_stat: Optional[float] = None
        p_value: Optional[float] = None
        low_power_warning = True
    else:
        val_ref_counts, val_comp_counts, binning_mode, num_bins_used = _bin_numeric_arrays(
            ref_valid=ref_valid,
            comp_valid=comp_valid,
            n_bins=config.n_bins,
            zero_inflated_threshold=config.zero_inflated_threshold,
        )
        if ref_missing > 0 or comp_missing > 0:
            ref_counts = np.append(val_ref_counts, float(ref_missing))
            comp_counts = np.append(val_comp_counts, float(comp_missing))
            num_bins_used += 1
        else:
            ref_counts = val_ref_counts
            comp_counts = val_comp_counts

        if comp_valid.size == 0:
            ks_stat = None
            p_value = None
            low_power_warning = True
        else:
            ks_result = stats.ks_2samp(ref_valid, comp_valid, method="auto")
            ks_stat = float(ks_result.statistic)
            p_value = float(ks_result.pvalue)
            if ref_valid.size < 30 or comp_valid.size < 30:
                low_power_warning = True

    psi_val = _compute_psi_from_counts(ref_counts, comp_counts, epsilon=config.psi_epsilon)
    drift_status = _classify_psi(psi_val, config)

    return {
        "feature": feature_name,
        "feature_type": "numeric",
        "test_name": "ks_2samp",
        "binning_mode": binning_mode,
        "num_bins": int(num_bins_used),
        "psi": _clean_float(psi_val, 6),
        "drift_status": drift_status,
        "statistic_name": "ks_stat",
        "statistic_value": _clean_float(ks_stat, 6),
        "effect_size_name": "ks_stat",
        "effect_size_value": _clean_float(ks_stat, 6),
        "p_value": _clean_float(p_value, 8),
        "q_value": None,  # Populated after Benjamini-Hochberg adjustment
        "stat_significant_raw": bool(p_value is not None and p_value < config.alpha),
        "stat_significant_fdr": False,
        "missing_rate_ref": _clean_float(miss_rate_ref, 6),
        "missing_rate_comp": _clean_float(miss_rate_comp, 6),
        "missing_rate_delta": _clean_float(miss_rate_comp - miss_rate_ref, 6),
        "ref_mean": _clean_float(float(np.mean(ref_valid)) if ref_valid.size > 0 else None, 4),
        "comp_mean": _clean_float(float(np.mean(comp_valid)) if comp_valid.size > 0 else None, 4),
        "ref_median": _clean_float(float(np.median(ref_valid)) if ref_valid.size > 0 else None, 4),
        "comp_median": _clean_float(float(np.median(comp_valid)) if comp_valid.size > 0 else None, 4),
        "unseen_category_count": 0,
        "pooled_rare_categories": 0,
        "low_power_warning": low_power_warning,
    }


def compute_categorical_drift(
    feature_name: str,
    ref_series: pd.Series,
    comp_series: pd.Series,
    config: DriftConfig,
) -> Dict[str, Any]:
    """Compute categorical PSI, Chi-Square test (with rare pooling), and Cramer's V."""
    n_ref = int(len(ref_series))
    n_comp = int(len(comp_series))
    ref_missing = int(ref_series.isna().sum())
    comp_missing = int(comp_series.isna().sum())
    miss_rate_ref = float(ref_missing / n_ref) if n_ref > 0 else 0.0
    miss_rate_comp = float(comp_missing / n_comp) if n_comp > 0 else 0.0

    ref_norm = [_normalize_categorical_value(v) for v in ref_series.tolist()]
    comp_norm = [_normalize_categorical_value(v) for v in comp_series.tolist()]
    ref_counts_map = Counter(ref_norm)
    comp_counts_map = Counter(comp_norm)

    all_cats = sorted(set(ref_counts_map.keys()) | set(comp_counts_map.keys()))
    unseen_cats = sorted(set(comp_counts_map.keys()) - set(ref_counts_map.keys()))

    ref_vec = np.array([ref_counts_map.get(c, 0) for c in all_cats], dtype=float)
    comp_vec = np.array([comp_counts_map.get(c, 0) for c in all_cats], dtype=float)
    psi_val = _compute_psi_from_counts(ref_vec, comp_vec, epsilon=config.psi_epsilon)
    drift_status = _classify_psi(psi_val, config)

    # Rare-category pooling based on independence expected counts < chi2_min_expected
    total_n = n_ref + n_comp
    kept_ref: List[float] = []
    kept_comp: List[float] = []
    rare_ref = 0.0
    rare_comp = 0.0
    pooled_rare_count = 0

    for cat in all_cats:
        r_cnt = float(ref_counts_map.get(cat, 0))
        c_cnt = float(comp_counts_map.get(cat, 0))
        col_total = r_cnt + c_cnt
        exp_ref = (col_total * n_ref / total_n) if total_n > 0 else 0.0
        exp_comp = (col_total * n_comp / total_n) if total_n > 0 else 0.0

        if min(exp_ref, exp_comp) < config.chi2_min_expected:
            rare_ref += r_cnt
            rare_comp += c_cnt
            pooled_rare_count += 1
        else:
            kept_ref.append(r_cnt)
            kept_comp.append(c_cnt)

    if pooled_rare_count > 0:
        kept_ref.append(rare_ref)
        kept_comp.append(rare_comp)

    low_power_warning = False
    if len(kept_ref) < 2:
        chi2_stat = 0.0
        p_value = 1.0
        cramers_v = 0.0
        low_power_warning = True
    else:
        contingency = np.vstack([kept_ref, kept_comp])
        chi2_raw, p_raw, _, expected = stats.chi2_contingency(contingency, correction=False)
        chi2_stat = float(chi2_raw)
        p_value = float(p_raw)
        # For a 2 x K contingency table (K >= 2), min(rows - 1, cols - 1) == 1
        cramers_v = float(math.sqrt(chi2_stat / total_n)) if total_n > 0 else 0.0
        if (expected < config.chi2_min_expected).any() or (expected < 1.0).any():
            low_power_warning = True

    ref_top_cat = ref_counts_map.most_common(1)[0][0] if ref_counts_map else None
    comp_top_cat = comp_counts_map.most_common(1)[0][0] if comp_counts_map else None

    return {
        "feature": feature_name,
        "feature_type": "categorical",
        "test_name": "chi2_contingency",
        "binning_mode": "categorical_exact",
        "num_bins": int(len(all_cats)),
        "psi": _clean_float(psi_val, 6),
        "drift_status": drift_status,
        "statistic_name": "chi2_stat",
        "statistic_value": _clean_float(chi2_stat, 6),
        "effect_size_name": "cramers_v",
        "effect_size_value": _clean_float(cramers_v, 6),
        "p_value": _clean_float(p_value, 8),
        "q_value": None,
        "stat_significant_raw": bool(p_value < config.alpha),
        "stat_significant_fdr": False,
        "missing_rate_ref": _clean_float(miss_rate_ref, 6),
        "missing_rate_comp": _clean_float(miss_rate_comp, 6),
        "missing_rate_delta": _clean_float(miss_rate_comp - miss_rate_ref, 6),
        "ref_top_category": ref_top_cat,
        "comp_top_category": comp_top_cat,
        "unseen_category_count": int(len(unseen_cats)),
        "pooled_rare_categories": int(pooled_rare_count),
        "low_power_warning": low_power_warning,
    }


def generate_drifted_dataset(
    base_df: pd.DataFrame,
    seed: int = RANDOM_SEED,
) -> pd.DataFrame:
    """
    Create a deterministic intentionally drifted copy of ``base_df`` simulating an
    upscale/newer housing market shift while keeping control features untouched.
    """
    rng = np.random.default_rng(seed)
    drifted = base_df.copy()
    n_rows = len(drifted)

    # 1. Scale shifts on continuous living/basement areas (+35% + light Gaussian noise)
    for col in ("GrLivArea", "1stFlrSF", "TotalBsmtSF"):
        if col in drifted.columns:
            num = pd.to_numeric(drifted[col], errors="coerce").astype("float64")
            mask = num.notna()
            noise = rng.normal(0.0, 25.0, size=int(mask.sum()))
            updated = np.clip(num.loc[mask].to_numpy(dtype=float) * 1.35 + noise, 0.0, None)
            num.loc[mask] = np.round(updated, 1)
            drifted[col] = num

    # 2. Additive shift + extra missingness on LotFrontage (+18 ft, +15% NaNs on valid rows)
    if "LotFrontage" in drifted.columns:
        lot = pd.to_numeric(drifted["LotFrontage"], errors="coerce").astype("float64")
        valid_mask = lot.notna()
        lot.loc[valid_mask] = lot.loc[valid_mask] + 18.0
        drop_mask = valid_mask & (rng.random(n_rows) < 0.15)
        lot.loc[drop_mask] = np.nan
        drifted["LotFrontage"] = lot

    # 3. Temporal shift (+15 years) preserving YearBuilt <= YearRemodAdd <= YrSold
    if "YearBuilt" in drifted.columns and "YrSold" in drifted.columns:
        yb = pd.to_numeric(drifted["YearBuilt"], errors="coerce").astype("float64")
        ys = pd.to_numeric(drifted["YrSold"], errors="coerce").astype("float64")
        mask = yb.notna() & ys.notna()
        yb.loc[mask] = np.minimum(yb.loc[mask] + 15.0, ys.loc[mask])
        drifted["YearBuilt"] = yb

        if "YearRemodAdd" in drifted.columns:
            yr = pd.to_numeric(drifted["YearRemodAdd"], errors="coerce").astype("float64")
            rmask = yr.notna() & yb.notna() & ys.notna()
            yr.loc[rmask] = np.maximum(
                np.minimum(yr.loc[rmask] + 15.0, ys.loc[rmask]),
                yb.loc[rmask],
            )
            drifted["YearRemodAdd"] = yr

    # 4. Ordinal quality shift (+2 points, clipped to valid Ames scale [1, 10])
    if "OverallQual" in drifted.columns:
        qual = pd.to_numeric(drifted["OverallQual"], errors="coerce").astype("float64")
        qmask = qual.notna()
        qual.loc[qmask] = np.clip(qual.loc[qmask] + 2.0, 1.0, 10.0)
        drifted["OverallQual"] = qual

    # 5. Nominal neighborhood composition shift (40% -> upscale neighborhoods)
    if "Neighborhood" in drifted.columns:
        nb_mask = rng.random(n_rows) < 0.40
        upscale_choices = rng.choice(
            ["NridgHt", "NoRidge", "StoneBr"],
            size=int(nb_mask.sum()),
        )
        drifted["Neighborhood"] = drifted["Neighborhood"].astype(object)
        drifted.loc[nb_mask, "Neighborhood"] = upscale_choices

    # 6. Kitchen quality upgrade (45% of non-Ex rows -> Ex/Gd)
    if "KitchenQual" in drifted.columns:
        kq = drifted["KitchenQual"].astype(object)
        eligible = kq.notna() & (kq != "Ex")
        upgrade_mask = eligible & (rng.random(n_rows) < 0.45)
        upgrades = rng.choice(["Ex", "Gd"], size=int(upgrade_mask.sum()), p=[0.60, 0.40])
        kq.loc[upgrade_mask] = upgrades
        drifted["KitchenQual"] = kq

    # 7. SaleType shift (25% -> New construction sales)
    if "SaleType" in drifted.columns:
        st_mask = rng.random(n_rows) < 0.25
        drifted["SaleType"] = drifted["SaleType"].astype(object)
        drifted.loc[st_mask, "SaleType"] = "New"

    return drifted


def compute_prediction_drift(
    reference_df: pd.DataFrame,
    comparison_df: pd.DataFrame,
    config: DriftConfig,
    model_path: Path = MODEL_ARTIFACT_PATH,
    predictor_fn: Optional[Callable[[pd.DataFrame], np.ndarray]] = None,
) -> Optional[Dict[str, Any]]:
    """
    Evaluate drift on model-predicted USD SalePrice using the saved sklearn Pipeline.
    Returns None if the model artifact is unavailable and no predictor_fn is supplied.
    """
    if predictor_fn is None:
        if not model_path.exists():
            return None
        pipeline = joblib.load(model_path)
        predictor_fn = pipeline.predict

    ref_preds = np.asarray(predictor_fn(reference_df[ALL_RAW_FEATURES]), dtype=float)
    comp_preds = np.asarray(predictor_fn(comparison_df[ALL_RAW_FEATURES]), dtype=float)

    stats_result = compute_numeric_drift(
        feature_name="predicted_sale_price_usd",
        ref_series=pd.Series(ref_preds),
        comp_series=pd.Series(comp_preds),
        config=config,
    )
    stats_result["ref_p10"] = _clean_float(float(np.quantile(ref_preds, 0.10)), 2)
    stats_result["ref_p90"] = _clean_float(float(np.quantile(ref_preds, 0.90)), 2)
    stats_result["comp_p10"] = _clean_float(float(np.quantile(comp_preds, 0.10)), 2)
    stats_result["comp_p90"] = _clean_float(float(np.quantile(comp_preds, 0.90)), 2)
    stats_result["model_artifact"] = str(model_path.name)
    stats_result["note"] = (
        "Reference predictions are in-sample (X_train) from the regularized Lasso pipeline "
        "(baseline validation overfit gap ~$857 USD)."
    )
    return stats_result, ref_preds, comp_preds


def evaluate_dataset_drift(
    reference_df: pd.DataFrame,
    comparison_df: pd.DataFrame,
    scenario_name: str,
    reference_name: str,
    comparison_name: str,
    config: Optional[DriftConfig] = None,
    numeric_features: Sequence[str] = NUMERIC_DRIFT_FEATURES,
    categorical_features: Sequence[str] = CATEGORICAL_DRIFT_FEATURES,
    include_prediction_drift: bool = False,
    model_path: Path = MODEL_ARTIFACT_PATH,
    predictor_fn: Optional[Callable[[pd.DataFrame], np.ndarray]] = None,
) -> Dict[str, Any]:
    """Run full univariate drift analysis across numeric and categorical feature suites."""
    cfg = config or load_drift_config()
    results: List[Dict[str, Any]] = []

    for col in numeric_features:
        if col in reference_df.columns and col in comparison_df.columns:
            results.append(compute_numeric_drift(col, reference_df[col], comparison_df[col], cfg))

    for col in categorical_features:
        if col in reference_df.columns and col in comparison_df.columns:
            results.append(compute_categorical_drift(col, reference_df[col], comparison_df[col], cfg))

    # Apply Benjamini-Hochberg FDR adjustment across all evaluated features
    raw_pvals = [row["p_value"] for row in results]
    q_vals = apply_benjamini_hochberg(raw_pvals)
    for row, q_val in zip(results, q_vals):
        row["q_value"] = _clean_float(q_val, 8)
        row["stat_significant_fdr"] = bool(q_val is not None and q_val < cfg.alpha)

    # Sort descending by PSI for clear triage
    results.sort(key=lambda r: (-(r["psi"] or 0.0), r["feature"]))

    total_features = len(results)
    significant_count = sum(1 for r in results if r["drift_status"] == "SIGNIFICANT_DRIFT")
    moderate_count = sum(1 for r in results if r["drift_status"] == "MODERATE_DRIFT")
    no_drift_count = sum(1 for r in results if r["drift_status"] == "NO_DRIFT")
    stat_raw_count = sum(1 for r in results if r["stat_significant_raw"])
    stat_fdr_count = sum(1 for r in results if r["stat_significant_fdr"])
    low_power_count = sum(1 for r in results if r["low_power_warning"])
    elevated_ratio = float((significant_count + moderate_count) / total_features) if total_features > 0 else 0.0

    dataset_drift_detected = bool(
        significant_count >= 1 or elevated_ratio >= cfg.dataset_moderate_ratio
    )

    prediction_drift: Optional[Dict[str, Any]] = None
    if include_prediction_drift:
        pred_bundle = compute_prediction_drift(
            reference_df=reference_df,
            comparison_df=comparison_df,
            config=cfg,
            model_path=model_path,
            predictor_fn=predictor_fn,
        )
        if pred_bundle is not None:
            prediction_drift = pred_bundle[0]

    return {
        "scenario": scenario_name,
        "generated_at_utc": _utc_now_iso(),
        "reference_dataset": reference_name,
        "comparison_dataset": comparison_name,
        "reference_rows": int(len(reference_df)),
        "comparison_rows": int(len(comparison_df)),
        "config": {
            "n_bins": cfg.n_bins,
            "psi_epsilon": cfg.psi_epsilon,
            "zero_inflated_threshold": cfg.zero_inflated_threshold,
            "chi2_min_expected": cfg.chi2_min_expected,
            "alpha": cfg.alpha,
            "psi_moderate_threshold": cfg.psi_moderate,
            "psi_significant_threshold": cfg.psi_significant,
            "dataset_moderate_ratio_threshold": cfg.dataset_moderate_ratio,
            "random_seed": cfg.random_seed,
        },
        "summary": {
            "total_features_evaluated": total_features,
            "numeric_features": sum(1 for r in results if r["feature_type"] == "numeric"),
            "categorical_features": sum(1 for r in results if r["feature_type"] == "categorical"),
            "significant_drift_count": significant_count,
            "moderate_drift_count": moderate_count,
            "no_drift_count": no_drift_count,
            "elevated_drift_ratio": _clean_float(elevated_ratio, 4),
            "stat_significant_raw_count": stat_raw_count,
            "stat_significant_fdr_count": stat_fdr_count,
            "low_power_warning_count": low_power_count,
            "dataset_status": "DRIFT_DETECTED" if dataset_drift_detected else "NO_DRIFT",
            "top_drifted_features": [r["feature"] for r in results[:5]],
        },
        "prediction_drift": prediction_drift,
        "features": results,
    }


def _fmt_num(val: Optional[float], decimals: int = 4) -> str:
    if val is None:
        return "N/A"
    return f"{val:.{decimals}f}"


def _fmt_pval(val: Optional[float]) -> str:
    if val is None:
        return "N/A"
    if val < 0.0001:
        return f"{val:.2e}"
    return f"{val:.4f}"


def render_drift_report_markdown(report: Dict[str, Any]) -> str:
    """Render an individual drift evaluation JSON report as clean Markdown."""
    s = report["summary"]
    lines: List[str] = [
        f"# Data Drift Report — `{report['scenario']}`",
        "",
        f"- **Generated (UTC):** `{report['generated_at_utc']}`",
        f"- **Reference Dataset:** `{report['reference_dataset']}` (`{report['reference_rows']}` rows)",
        f"- **Comparison Dataset:** `{report['comparison_dataset']}` (`{report['comparison_rows']}` rows)",
        f"- **Dataset Status:** **`{s['dataset_status']}`**",
        "",
        "## Summary Metrics",
        "",
        "| Metric | Value |",
        "|---|---|",
        f"| Total features evaluated | {s['total_features_evaluated']} ({s['numeric_features']} numeric, {s['categorical_features']} categorical) |",
        f"| Significant drift (`PSI >= {report['config']['psi_significant_threshold']:.2f}`) | {s['significant_drift_count']} |",
        f"| Moderate drift (`{report['config']['psi_moderate_threshold']:.2f} <= PSI < {report['config']['psi_significant_threshold']:.2f}`) | {s['moderate_drift_count']} |",
        f"| No drift (`PSI < {report['config']['psi_moderate_threshold']:.2f}`) | {s['no_drift_count']} |",
        f"| Elevated drift ratio (`Mod + Sig`) | {s['elevated_drift_ratio'] * 100:.2f}% |",
        f"| Statistically significant (raw `p < {report['config']['alpha']}`) | {s['stat_significant_raw_count']} |",
        f"| Statistically significant (BH-FDR `q < {report['config']['alpha']}`) | {s['stat_significant_fdr_count']} |",
        f"| Low-power warnings | {s['low_power_warning_count']} |",
        "",
    ]

    pred = report.get("prediction_drift")
    if pred is not None:
        lines.extend(
            [
                "## Prediction Distribution Drift (`SalePrice` USD)",
                "",
                "| Metric | Reference (`X_train`) | Comparison | Drift Signal |",
                "|---|---:|---:|---|",
                f"| Median predicted USD | ${pred['ref_median']:,.2f} | ${pred['comp_median']:,.2f} | PSI = `{_fmt_num(pred['psi'], 4)}` (`{pred['drift_status']}`) |",
                f"| Mean predicted USD | ${pred['ref_mean']:,.2f} | ${pred['comp_mean']:,.2f} | KS = `{_fmt_num(pred['statistic_value'], 4)}` (`p = {_fmt_pval(pred['p_value'])}`) |",
                f"| p10 – p90 range USD | ${pred['ref_p10']:,.0f} – ${pred['ref_p90']:,.0f} | ${pred['comp_p10']:,.0f} – ${pred['comp_p90']:,.0f} | Model: `{pred['model_artifact']}` |",
                "",
                f"> *{pred['note']}*",
                "",
            ]
        )

    lines.extend(
        [
            "## Top 20 Features Ranked by PSI",
            "",
            "| Feature | Type | Binning | PSI | Status | Stat (`KS` / `Chi2`) | Effect Size | p-value | FDR q-value | Missing Δ | Warning |",
            "|---|---|---|---:|---|---:|---:|---:|---:|---:|---|",
        ]
    )

    for row in report["features"][:20]:
        stat_str = f"{_fmt_num(row['statistic_value'], 3)} ({row['statistic_name']})"
        eff_str = f"{_fmt_num(row['effect_size_value'], 3)} ({row['effect_size_name']})"
        miss_delta_str = f"{(row['missing_rate_delta'] or 0.0) * 100:+.1f}%"
        warn_str = "low_power" if row["low_power_warning"] else "-"
        lines.append(
            f"| `{row['feature']}` | {row['feature_type']} | `{row['binning_mode']}` | "
            f"`{_fmt_num(row['psi'], 4)}` | `{row['drift_status']}` | {stat_str} | {eff_str} | "
            f"{_fmt_pval(row['p_value'])} | {_fmt_pval(row['q_value'])} | {miss_delta_str} | {warn_str} |"
        )

    lines.extend(
        [
            "",
            "## Limitations & Interpretation Notes",
            "",
            *[f"- {note}" for note in LIMITATIONS_NOTES],
            "",
        ]
    )
    return "\n".join(lines)


def render_comparison_summary_markdown(
    normal_iid_report: Dict[str, Any],
    normal_report: Dict[str, Any],
    drifted_report: Dict[str, Any],
) -> str:
    """Render side-by-side summary comparing normal_iid, normal, and drifted reports."""
    s_iid = normal_iid_report["summary"]
    s_norm = normal_report["summary"]
    s_drift = drifted_report["summary"]

    norm_map = {r["feature"]: r for r in normal_report["features"]}
    drift_map = {r["feature"]: r for r in drifted_report["features"]}
    iid_map = {r["feature"]: r for r in normal_iid_report["features"]}

    lines: List[str] = [
        "# Statistical Data Drift Comparison Summary",
        "",
        "## 1. Scenario Overview (3-Way Validation Protocol)",
        "",
        "| Metric | `normal_iid` (`X_train` vs `X_holdout_test`) | `normal` (`X_train` vs Kaggle `test.csv`) | `drifted` (`X_train` vs synthetic shifted `test.csv`) |",
        "|---|---:|---:|---:|",
        f"| Reference / Comparison rows | {normal_iid_report['reference_rows']} / {normal_iid_report['comparison_rows']} | {normal_report['reference_rows']} / {normal_report['comparison_rows']} | {drifted_report['reference_rows']} / {drifted_report['comparison_rows']} |",
        f"| Significant drift (`PSI >= 0.25`) | {s_iid['significant_drift_count']} | {s_norm['significant_drift_count']} | **{s_drift['significant_drift_count']}** |",
        f"| Moderate drift (`0.10–0.25`) | {s_iid['moderate_drift_count']} | {s_norm['moderate_drift_count']} | {s_drift['moderate_drift_count']} |",
        f"| No drift (`PSI < 0.10`) | {s_iid['no_drift_count']} | {s_norm['no_drift_count']} | {s_drift['no_drift_count']} |",
        f"| BH-FDR significant (`q < 0.05`) | {s_iid['stat_significant_fdr_count']} | {s_norm['stat_significant_fdr_count']} | {s_drift['stat_significant_fdr_count']} |",
        f"| Dataset status | `{s_iid['dataset_status']}` | `{s_norm['dataset_status']}` | **`{s_drift['dataset_status']}`** |",
        "",
    ]

    # Prediction drift comparison row if available
    p_iid = normal_iid_report.get("prediction_drift")
    p_norm = normal_report.get("prediction_drift")
    p_drift = drifted_report.get("prediction_drift")
    if p_iid and p_norm and p_drift:
        lines.extend(
            [
                "## 2. Prediction Distribution Drift (`SalePrice` USD)",
                "",
                "| Scenario | Median Pred USD | PSI | Status | KS Stat | p-value |",
                "|---|---:|---:|---|---:|---:|",
                f"| `normal_iid` | ${p_iid['comp_median']:,.2f} | `{_fmt_num(p_iid['psi'], 4)}` | `{p_iid['drift_status']}` | `{_fmt_num(p_iid['statistic_value'], 4)}` | {_fmt_pval(p_iid['p_value'])} |",
                f"| `normal` | ${p_norm['comp_median']:,.2f} | `{_fmt_num(p_norm['psi'], 4)}` | `{p_norm['drift_status']}` | `{_fmt_num(p_norm['statistic_value'], 4)}` | {_fmt_pval(p_norm['p_value'])} |",
                f"| `drifted` | **${p_drift['comp_median']:,.2f}** | **`{_fmt_num(p_drift['psi'], 4)}`** | **`{p_drift['drift_status']}`** | `{_fmt_num(p_drift['statistic_value'], 4)}` | {_fmt_pval(p_drift['p_value'])} |",
                f"| *Reference (`X_train`)* | *${p_norm['ref_median']:,.2f}* | *—* | *Baseline* | *—* | *—* |",
                "",
            ]
        )

    lines.extend(
        [
            "## 3. Sensitivity Check — Intentionally Drifted Features (`10` Injected)",
            "",
            "| Feature | Transformation | Normal IID PSI | Normal PSI | Drifted PSI | Drifted Status | Drifted q-value |",
            "|---|---|---:|---:|---:|---|---:|",
        ]
    )
    for feat, desc in INJECTED_DRIFT_FEATURES.items():
        r_i, r_n, r_d = iid_map[feat], norm_map[feat], drift_map[feat]
        lines.append(
            f"| `{feat}` | {desc} | `{_fmt_num(r_i['psi'], 4)}` | `{_fmt_num(r_n['psi'], 4)}` | "
            f"**`{_fmt_num(r_d['psi'], 4)}`** | `{r_d['drift_status']}` | {_fmt_pval(r_d['q_value'])} |"
        )

    lines.extend(
        [
            "",
            "## 4. Specificity Check — Untouched Control Features (`0%` Modified)",
            "",
            "| Feature | Type | Normal PSI | Drifted PSI | Drifted Status |",
            "|---|---|---:|---:|---|",
        ]
    )
    for feat in CONTROL_FEATURES:
        r_n, r_d = norm_map[feat], drift_map[feat]
        lines.append(
            f"| `{feat}` | {r_d['feature_type']} | `{_fmt_num(r_n['psi'], 4)}` | "
            f"`{_fmt_num(r_d['psi'], 4)}` | `{r_d['drift_status']}` |"
        )

    lines.extend(
        [
            "",
            "## 5. Limitations of Statistical Drift Detection",
            "",
            *[f"- {note}" for note in LIMITATIONS_NOTES],
            "",
            "## 6. Visualizations",
            "",
            "- `figures/top_psi_comparison.png` — Top 15 features ranked by Drifted PSI across all 3 scenarios.",
            "- `figures/drifted_feature_distributions.png` — Distribution shifts across continuous, temporal, ordinal, categorical, and predicted USD outputs.",
            "",
        ]
    )
    return "\n".join(lines)


def write_drift_report_files(
    report: Dict[str, Any],
    output_dir: Path,
    basename: str,
) -> Tuple[Path, Path]:
    """Persist drift report strictly as RFC-8259 JSON and Markdown."""
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / f"{basename}.json"
    md_path = output_dir / f"{basename}.md"

    json_text = json.dumps(report, indent=2, allow_nan=False)
    json_path.write_text(json_text + "\n", encoding="utf-8")
    md_path.write_text(render_drift_report_markdown(report), encoding="utf-8")
    return json_path, md_path


def plot_top_psi_comparison(
    normal_iid_report: Dict[str, Any],
    normal_report: Dict[str, Any],
    drifted_report: Dict[str, Any],
    output_path: Path,
    top_n: int = 15,
) -> Path:
    """Plot horizontal grouped bar chart of Top-N features ranked by Drifted PSI."""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    top_rows = drifted_report["features"][:top_n]
    features = [r["feature"] for r in top_rows][::-1]

    iid_map = {r["feature"]: float(r["psi"] or 0.0) for r in normal_iid_report["features"]}
    norm_map = {r["feature"]: float(r["psi"] or 0.0) for r in normal_report["features"]}
    drift_map = {r["feature"]: float(r["psi"] or 0.0) for r in drifted_report["features"]}

    y = np.arange(len(features))
    bar_h = 0.26

    fig, ax = plt.subplots(figsize=(11, 7.5))
    ax.barh(y - bar_h, [iid_map[f] for f in features], height=bar_h, label="Normal IID (Holdout)", color="#4C78A8")
    ax.barh(y, [norm_map[f] for f in features], height=bar_h, label="Normal (Kaggle test.csv)", color="#F58518")
    ax.barh(y + bar_h, [drift_map[f] for f in features], height=bar_h, label="Drifted (Synthetic shift)", color="#E45756")

    ax.axvline(0.10, color="#999999", linestyle="--", linewidth=1.2, label="Moderate threshold (PSI = 0.10)")
    ax.axvline(0.25, color="#333333", linestyle=":", linewidth=1.4, label="Significant threshold (PSI = 0.25)")

    ax.set_yticks(y)
    ax.set_yticklabels(features, fontsize=9)
    ax.set_xlabel("Population Stability Index (PSI)", fontsize=10)
    ax.set_title(
        f"Top {top_n} Features by Drifted PSI — 3-Way Scenario Comparison",
        fontsize=12,
        fontweight="bold",
        pad=12,
    )
    ax.grid(axis="x", alpha=0.25)
    ax.legend(loc="lower right", fontsize=8.5, frameon=True)
    fig.tight_layout()
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_drifted_feature_distributions(
    reference_df: pd.DataFrame,
    normal_df: pd.DataFrame,
    drifted_df: pd.DataFrame,
    output_path: Path,
    ref_preds: Optional[np.ndarray] = None,
    normal_preds: Optional[np.ndarray] = None,
    drifted_preds: Optional[np.ndarray] = None,
) -> Path:
    """Plot 2x3 panel illustrating representative numeric, ordinal, categorical, and USD shifts."""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(2, 3, figsize=(15, 8.8))
    c_ref, c_norm, c_drift = "#4C78A8", "#F58518", "#E45756"

    # (0, 0) GrLivArea histogram
    ax = axes[0, 0]
    for label, s, color in [
        ("Ref (X_train)", reference_df["GrLivArea"], c_ref),
        ("Normal (test.csv)", normal_df["GrLivArea"], c_norm),
        ("Drifted", drifted_df["GrLivArea"], c_drift),
    ]:
        vals = pd.to_numeric(s, errors="coerce").dropna()
        ax.hist(vals, bins=25, density=True, alpha=0.45, label=label, color=color, edgecolor="none")
    ax.set_title("GrLivArea (sq ft) — Scale Shift (+35%)", fontsize=10, fontweight="bold")
    ax.set_ylabel("Density")
    ax.grid(alpha=0.2)
    ax.legend(fontsize=7.5)

    # (0, 1) YearBuilt histogram
    ax = axes[0, 1]
    for label, s, color in [
        ("Ref (X_train)", reference_df["YearBuilt"], c_ref),
        ("Normal (test.csv)", normal_df["YearBuilt"], c_norm),
        ("Drifted", drifted_df["YearBuilt"], c_drift),
    ]:
        vals = pd.to_numeric(s, errors="coerce").dropna()
        ax.hist(vals, bins=22, density=True, alpha=0.45, label=label, color=color, edgecolor="none")
    ax.set_title("YearBuilt — Temporal Shift (+15 yrs)", fontsize=10, fontweight="bold")
    ax.grid(alpha=0.2)

    # (0, 2) OverallQual discrete bar chart
    ax = axes[0, 2]
    levels = list(range(1, 11))
    x = np.arange(len(levels))
    w = 0.27
    for offset, label, s, color in [
        (-w, "Ref", reference_df["OverallQual"], c_ref),
        (0.0, "Normal", normal_df["OverallQual"], c_norm),
        (w, "Drifted", drifted_df["OverallQual"], c_drift),
    ]:
        vc = pd.to_numeric(s, errors="coerce").round().value_counts(normalize=True)
        heights = [float(vc.get(lv, 0.0)) for lv in levels]
        ax.bar(x + offset, heights, width=w, label=label, color=color, alpha=0.88)
    ax.set_xticks(x)
    ax.set_xticklabels([str(lv) for lv in levels], fontsize=8)
    ax.set_title("OverallQual (1–10) — Ordinal Shift (+2)", fontsize=10, fontweight="bold")
    ax.grid(axis="y", alpha=0.2)

    # (1, 0) Neighborhood top categories
    ax = axes[1, 0]
    top_nb = ["NAmes", "CollgCr", "OldTown", "NridgHt", "NoRidge", "StoneBr"]
    x_nb = np.arange(len(top_nb))
    for offset, label, s, color in [
        (-w, "Ref", reference_df["Neighborhood"], c_ref),
        (0.0, "Normal", normal_df["Neighborhood"], c_norm),
        (w, "Drifted", drifted_df["Neighborhood"], c_drift),
    ]:
        vc = s.map(_normalize_categorical_value).value_counts(normalize=True)
        heights = [float(vc.get(cat, 0.0)) for cat in top_nb]
        ax.bar(x_nb + offset, heights, width=w, label=label, color=color, alpha=0.88)
    ax.set_xticks(x_nb)
    ax.set_xticklabels(top_nb, rotation=22, ha="right", fontsize=8)
    ax.set_ylabel("Proportion")
    ax.set_title("Neighborhood — Upscale Composition Shift", fontsize=10, fontweight="bold")
    ax.grid(axis="y", alpha=0.2)

    # (1, 1) KitchenQual proportions
    ax = axes[1, 1]
    kq_order = ["Fa", "TA", "Gd", "Ex"]
    x_kq = np.arange(len(kq_order))
    for offset, label, s, color in [
        (-w, "Ref", reference_df["KitchenQual"], c_ref),
        (0.0, "Normal", normal_df["KitchenQual"], c_norm),
        (w, "Drifted", drifted_df["KitchenQual"], c_drift),
    ]:
        vc = s.map(_normalize_categorical_value).value_counts(normalize=True)
        heights = [float(vc.get(cat, 0.0)) for cat in kq_order]
        ax.bar(x_kq + offset, heights, width=w, label=label, color=color, alpha=0.88)
    ax.set_xticks(x_kq)
    ax.set_xticklabels(kq_order, fontsize=8.5)
    ax.set_title("KitchenQual — Quality Upgrade Shift", fontsize=10, fontweight="bold")
    ax.grid(axis="y", alpha=0.2)

    # (1, 2) Predicted SalePrice (USD) if available, otherwise LotFrontage
    ax = axes[1, 2]
    if ref_preds is not None and normal_preds is not None and drifted_preds is not None:
        for label, arr, color in [
            ("Ref (X_train)", ref_preds / 1000.0, c_ref),
            ("Normal (test.csv)", normal_preds / 1000.0, c_norm),
            ("Drifted", drifted_preds / 1000.0, c_drift),
        ]:
            ax.hist(arr, bins=25, density=True, alpha=0.45, label=label, color=color, edgecolor="none")
        ax.set_title("Predicted SalePrice ($K USD)", fontsize=10, fontweight="bold")
        ax.set_xlabel("Predicted Price ($K USD)")
    else:
        for label, s, color in [
            ("Ref (X_train)", reference_df["LotFrontage"], c_ref),
            ("Normal (test.csv)", normal_df["LotFrontage"], c_norm),
            ("Drifted", drifted_df["LotFrontage"], c_drift),
        ]:
            vals = pd.to_numeric(s, errors="coerce").dropna()
            ax.hist(vals, bins=25, density=True, alpha=0.45, label=label, color=color, edgecolor="none")
        ax.set_title("LotFrontage (ft) — Shift + Missingness", fontsize=10, fontweight="bold")
        ax.set_xlabel("LotFrontage (ft)")
    ax.grid(alpha=0.2)

    fig.suptitle(
        "Representative Feature & Prediction Distribution Shifts (Reference vs Normal vs Drifted)",
        fontsize=13,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return output_path