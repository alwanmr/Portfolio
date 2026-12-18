"""
Standalone web model exporter for TypeScript/Next.js inference (Vercel).

Dynamically inspects the fitted scikit-learn Pipeline
(artifacts/model_pipeline.joblib) and exports:
  1. Full preprocessing contract (DomainSemanticImputer, DomainFeatureEngineer,
     CyclicalMonthEncoder, ColumnTransformer scalers/categories).
  2. Exact active Lasso coefficients (coef != 0.0), intercept, and training
     encoded feature means for exact log1p-space attribution ("Why this Price?").
  3. Metrics & Quality Gates (QG-01..QG-05) computed directly from the exported
     artifact on the deterministic 70:15:15 split (single source of truth).
  4. X_train distribution summaries for out-of-distribution / Luxury Shift hints.
  5. Four realistic 79-feature UI presets (Entry, Mid-Market, Luxury, Real Holdout).
  6. Golden test vectors (including test.csv Id=1461 and edge-case imputations).

Runs an internal pure-Python forward pass (zero sklearn/numpy) on the reloaded
JSON payload to prove self-contained parity (< $0.0001 max error).

Usage:
    python -m scripts.export_web_model
    python -m scripts.export_web_model --output artifacts/model_web_export.json
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
import sklearn

from src.config import (
    ALL_RAW_FEATURES,
    BASELINE_BENCHMARKS,
    CODED_NOMINAL_COLS,
    ID_COL,
    METRICS_ARTIFACT_PATH,
    MLFLOW_CONFIG,
    MODEL_ARTIFACT_PATH,
    RANDOM_SEED,
    RAW_NUMERIC_TEMPORAL_COLS,
    RAW_TEST_PATH,
    STRUCTURAL_NA_CATEGORICAL_COLS,
    STRUCTURAL_ZERO_NUM_COLS,
    TRAINING_REPORT_ARTIFACT_PATH,
)
from src.data import load_raw_train_data, make_deterministic_splits
from src.evaluate import (
    check_inference_integrity,
    compute_regression_metrics,
    evaluate_quality_gates,
)

NUMERIC_TEMPORAL_COLS: Tuple[str, ...] = tuple(RAW_NUMERIC_TEMPORAL_COLS) + ("MoSold",)
NUMERIC_TEMPORAL_SET = set(NUMERIC_TEMPORAL_COLS)
STRUCTURAL_NA_CAT_SET = set(STRUCTURAL_NA_CATEGORICAL_COLS)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _is_missing(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, (float, np.floating)):
        return math.isnan(float(value))
    if isinstance(value, str):
        return value.strip() == ""
    try:
        return bool(pd.isna(value))
    except (TypeError, ValueError):
        return False


def _normalize_ms_subclass(value: Any) -> Optional[str]:
    """Mirror app/model_loader.py normalization so MSSubClass matches OHE keys."""
    if _is_missing(value):
        return None
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if isinstance(value, (float, np.floating)) and float(value).is_integer():
        return str(int(value))
    text = str(value).strip()
    if not text:
        return None
    if text.endswith(".0") and text[:-2].isdigit():
        return text[:-2]
    return text


def _prepare_input_dataframe(features: Dict[str, Any]) -> pd.DataFrame:
    """Mirror app/model_loader.prepare_input_dataframe without importing mlflow."""
    row: Dict[str, Any] = {}
    for col in ALL_RAW_FEATURES:
        val = features.get(col, None)
        if col == "MSSubClass":
            norm = _normalize_ms_subclass(val)
            row[col] = np.nan if norm is None else norm
        elif col in NUMERIC_TEMPORAL_SET:
            row[col] = np.nan if _is_missing(val) else float(val)
        else:
            row[col] = np.nan if _is_missing(val) else str(val)

    df = pd.DataFrame([row], columns=ALL_RAW_FEATURES)
    for col in NUMERIC_TEMPORAL_COLS:
        df[col] = pd.to_numeric(df[col], errors="coerce").astype("float64")
    return df


def _to_json_scalar(col: str, value: Any) -> Any:
    if col == "MSSubClass":
        return _normalize_ms_subclass(value)
    if _is_missing(value):
        return None
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if col in NUMERIC_TEMPORAL_SET:
        fval = float(value)
        return int(fval) if fval.is_integer() and col in {
            "OverallQual",
            "OverallCond",
            "YearBuilt",
            "YearRemodAdd",
            "BsmtFullBath",
            "BsmtHalfBath",
            "FullBath",
            "HalfBath",
            "BedroomAbvGr",
            "KitchenAbvGr",
            "TotRmsAbvGrd",
            "Fireplaces",
            "GarageYrBlt",
            "GarageCars",
            "YrSold",
            "MoSold",
        } else fval
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return float(value)
    return str(value)


def _row_to_feature_dict(
    row: pd.Series,
    fill_preset_defaults: bool = False,
    lot_frontage_by_nbhd: Optional[Dict[str, float]] = None,
    global_lot_frontage_median: float = 0.0,
    numeric_medians: Optional[Dict[str, float]] = None,
    categorical_modes: Optional[Dict[str, str]] = None,
) -> Dict[str, Any]:
    """Convert a pandas row to an exact 79-feature JSON-safe dict."""
    out: Dict[str, Any] = {}
    for col in ALL_RAW_FEATURES:
        val = _to_json_scalar(col, row[col])
        if fill_preset_defaults and val is None:
            if col in STRUCTURAL_NA_CAT_SET:
                val = "None"
            elif col in STRUCTURAL_ZERO_NUM_COLS:
                val = 0.0
            elif col == "LotFrontage":
                nbhd = _to_json_scalar("Neighborhood", row["Neighborhood"])
                if lot_frontage_by_nbhd and nbhd in lot_frontage_by_nbhd:
                    val = float(lot_frontage_by_nbhd[nbhd])
                else:
                    val = float(global_lot_frontage_median)
            elif col == "GarageYrBlt":
                yb = _to_json_scalar("YearBuilt", row["YearBuilt"])
                val = int(yb) if yb is not None else None
            elif numeric_medians and col in numeric_medians:
                val = float(numeric_medians[col])
            elif categorical_modes and col in categorical_modes:
                val = str(categorical_modes[col])
        out[col] = val

    # Ensure preset GarageYrBlt obeys <= YrSold anomaly repair so UI matches model input
    if (
        fill_preset_defaults
        and out.get("GarageYrBlt") is not None
        and out.get("YrSold") is not None
        and float(out["GarageYrBlt"]) > float(out["YrSold"])
    ):
        out["GarageYrBlt"] = int(out["YrSold"])

    return out


def _compute_distribution_summary(
    X_train: pd.DataFrame,
    train_preds_usd: np.ndarray,
) -> Dict[str, Any]:
    """Compute X_train quantiles and summary stats for Luxury Shift / OOD hints."""
    numeric_stats: Dict[str, Dict[str, float]] = {}
    quantiles = (0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99)

    for col in list(NUMERIC_TEMPORAL_COLS):
        series = pd.to_numeric(X_train[col], errors="coerce").dropna()
        if series.empty:
            continue
        qvals = np.quantile(series.to_numpy(dtype=float), quantiles)
        numeric_stats[col] = {
            "min": float(series.min()),
            "p05": float(qvals[0]),
            "p10": float(qvals[1]),
            "p25": float(qvals[2]),
            "p50": float(qvals[3]),
            "p75": float(qvals[4]),
            "p90": float(qvals[5]),
            "p95": float(qvals[6]),
            "p99": float(qvals[7]),
            "max": float(series.max()),
            "mean": float(series.mean()),
            "std": float(series.std(ddof=0)),
        }

    pred_q = np.quantile(train_preds_usd, (0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99))
    pred_summary = {
        "min": float(np.min(train_preds_usd)),
        "p05": float(pred_q[0]),
        "p10": float(pred_q[1]),
        "p25": float(pred_q[2]),
        "p50": float(pred_q[3]),
        "p75": float(pred_q[4]),
        "p90": float(pred_q[5]),
        "p95": float(pred_q[6]),
        "p99": float(pred_q[7]),
        "max": float(np.max(train_preds_usd)),
        "mean": float(np.mean(train_preds_usd)),
    }

    return {
        "reference_split": "X_train",
        "reference_rows": int(len(X_train)),
        "numeric_features": numeric_stats,
        "predicted_sale_price_usd": pred_summary,
        "luxury_shift_thresholds": {
            "sale_price_p90_usd": float(pred_q[5]),
            "gr_liv_area_p90_sqft": float(numeric_stats["GrLivArea"]["p90"]),
            "total_bsmt_sf_p90_sqft": float(numeric_stats["TotalBsmtSF"]["p90"]),
            "overall_qual_p90": float(numeric_stats["OverallQual"]["p90"]),
        },
    }


def _select_presets(
    X_test: pd.DataFrame,
    y_test: pd.Series,
    test_preds: np.ndarray,
    raw_df: pd.DataFrame,
    lot_frontage_by_nbhd: Dict[str, float],
    global_lot_frontage_median: float,
    numeric_medians: Dict[str, float],
    categorical_modes: Dict[str, str],
) -> List[Dict[str, Any]]:
    """Select 4 distinct, physically realistic holdout properties as UI presets."""
    used_pos: set[int] = set()

    def pick_closest(
        mask: np.ndarray,
        target_usd: float,
        fallback_mask: Optional[np.ndarray] = None,
    ) -> int:
        candidates = [i for i in np.where(mask)[0].tolist() if i not in used_pos]
        if not candidates and fallback_mask is not None:
            candidates = [i for i in np.where(fallback_mask)[0].tolist() if i not in used_pos]
        if not candidates:
            candidates = [i for i in range(len(test_preds)) if i not in used_pos]
        best = min(candidates, key=lambda i: abs(float(test_preds[i]) - target_usd))
        used_pos.add(best)
        return best

    has_garage = X_test["GarageCars"].fillna(0).to_numpy(dtype=float) >= 1
    has_2car_garage = X_test["GarageCars"].fillna(0).to_numpy(dtype=float) >= 2
    has_bsmt = X_test["TotalBsmtSF"].fillna(0).to_numpy(dtype=float) > 0
    overall_qual = X_test["OverallQual"].fillna(0).to_numpy(dtype=float)
    y_arr = y_test.to_numpy(dtype=float)
    rel_err = np.abs(y_arr - test_preds) / np.maximum(y_arr, 1.0)

    idx_entry = pick_closest(
        (test_preds < 140000.0) & has_garage & has_bsmt,
        target_usd=120000.0,
        fallback_mask=(test_preds < 140000.0),
    )
    idx_mid = pick_closest(
        (test_preds >= 140000.0) & (test_preds <= 220000.0) & has_2car_garage & has_bsmt,
        target_usd=175000.0,
        fallback_mask=(test_preds >= 140000.0) & (test_preds <= 220000.0),
    )
    idx_lux = pick_closest(
        (test_preds > 220000.0) & (overall_qual >= 8) & has_2car_garage & has_bsmt,
        target_usd=320000.0,
        fallback_mask=(test_preds > 220000.0),
    )
    idx_holdout = pick_closest(
        (rel_err <= 0.05) & (y_arr >= 150000.0) & (y_arr <= 260000.0) & has_garage & has_bsmt,
        target_usd=195000.0,
        fallback_mask=(rel_err <= 0.10),
    )

    specs = [
        ("entry", "Entry Home", "Compact starter home tier (< $140k)", idx_entry, False),
        ("mid_market", "Mid-Market Home", "Typical family home tier ($140k–$220k)", idx_mid, False),
        ("luxury", "Luxury Home", "Upscale specification tier (> $220k)", idx_lux, False),
        (
            "holdout_real",
            "Real Holdout Test",
            "Unseen holdout test row with ground-truth SalePrice",
            idx_holdout,
            True,
        ),
    ]

    presets: List[Dict[str, Any]] = []
    for preset_id, label, desc, pos, include_actual in specs:
        orig_idx = X_test.index[pos]
        row = X_test.iloc[pos]
        raw_id = int(raw_df.loc[orig_idx, ID_COL]) if ID_COL in raw_df.columns else int(orig_idx)
        actual_usd = float(y_test.iloc[pos]) if include_actual else None
        feat_dict = _row_to_feature_dict(
            row,
            fill_preset_defaults=True,
            lot_frontage_by_nbhd=lot_frontage_by_nbhd,
            global_lot_frontage_median=global_lot_frontage_median,
            numeric_medians=numeric_medians,
            categorical_modes=categorical_modes,
        )
        presets.append(
            {
                "id": preset_id,
                "label": label,
                "description": desc,
                "source": "holdout_test_split",
                "ames_id": raw_id,
                "actual_sale_price": actual_usd,
                "features": feat_dict,
            }
        )
    return presets


def _pure_python_predict(export_obj: Dict[str, Any], raw_features: Dict[str, Any]) -> Tuple[float, float]:
    """
    Zero-dependency pure-Python reference inference mirroring the future
    TypeScript implementation line-for-line. Returns (log_pred, usd_pred).
    """
    imp = export_obj["imputer"]
    fe = export_obj["feature_engineering"]
    prep = export_obj["preprocessing"]
    model = export_obj["model"]

    row: Dict[str, Any] = dict(raw_features)

    # 1. MSSubClass normalization (mirrors app/model_loader.py + imputer step 1)
    for col in imp["coded_nominal_cols"]:
        norm = _normalize_ms_subclass(row.get(col))
        row[col] = "nan" if norm is None else norm

    # 2. Structural categorical NAs -> "None"
    for col in imp["structural_na_categorical_cols"]:
        val = row.get(col)
        row[col] = "None" if _is_missing(val) else str(val)

    # 3. Structural numeric NAs -> 0.0
    for col in imp["structural_zero_num_cols"]:
        val = row.get(col)
        row[col] = 0.0 if _is_missing(val) else float(val)

    # 4. LotFrontage group-median imputation by Neighborhood
    if _is_missing(row.get("LotFrontage")):
        nbhd = row.get("Neighborhood")
        nbhd_key = None if _is_missing(nbhd) else str(nbhd)
        if nbhd_key is not None and nbhd_key in imp["lot_frontage_by_neighborhood"]:
            row["LotFrontage"] = float(imp["lot_frontage_by_neighborhood"][nbhd_key])
        else:
            row["LotFrontage"] = float(imp["global_lot_frontage_median"])
    else:
        row["LotFrontage"] = float(row["LotFrontage"])

    # 5. GarageYrBlt missingness flag, > YrSold repair, and YearBuilt fallback
    raw_gyb = row.get("GarageYrBlt")
    gyb_missing = _is_missing(raw_gyb)
    row[imp["garage_yr_blt_rule"]["has_indicator_col"]] = 0.0 if gyb_missing else 1.0
    if not gyb_missing:
        gyb_val = float(raw_gyb)
        if not _is_missing(row.get("YrSold")) and gyb_val > float(row["YrSold"]):
            gyb_val = float(row["YrSold"])
        row["GarageYrBlt"] = gyb_val
    elif not _is_missing(row.get("YearBuilt")):
        row["GarageYrBlt"] = float(row["YearBuilt"])
    else:
        row["GarageYrBlt"] = None

    # 6. Residual numeric medians and categorical modes
    for col, med in imp["numeric_medians"].items():
        row[col] = float(med) if _is_missing(row.get(col)) else float(row[col])
    for col, mode in imp["categorical_modes"].items():
        row[col] = str(mode) if _is_missing(row.get(col)) else str(row[col])

    # 7. DomainFeatureEngineer
    groups = fe["domain_groups"]
    if "area" in groups:
        row["TotalSF"] = row["TotalBsmtSF"] + row["1stFlrSF"] + row["2ndFlrSF"]
        row["TotalPorchSF"] = (
            row["OpenPorchSF"]
            + row["EnclosedPorch"]
            + row["3SsnPorch"]
            + row["ScreenPorch"]
            + row["WoodDeckSF"]
        )
        row["LivingAreaRatio"] = row["GrLivArea"] / row["LotArea"] if row["LotArea"] > 0 else 0.0
        row["SecondFlrRatio"] = row["2ndFlrSF"] / row["GrLivArea"] if row["GrLivArea"] > 0 else 0.0
    if "rooms" in groups:
        row["TotalBathrooms"] = (
            row["FullBath"]
            + 0.5 * row["HalfBath"]
            + row["BsmtFullBath"]
            + 0.5 * row["BsmtHalfBath"]
        )
        row["AvgRoomSize"] = row["GrLivArea"] / row["TotRmsAbvGrd"] if row["TotRmsAbvGrd"] > 0 else 0.0
        row["BedroomRatio"] = (
            row["BedroomAbvGr"] / row["TotRmsAbvGrd"] if row["TotRmsAbvGrd"] > 0 else 0.0
        )
    if "amenities" in groups:
        row["HasPool"] = 1.0 if row["PoolArea"] > 0 else 0.0
        row["Has2ndFloor"] = 1.0 if row["2ndFlrSF"] > 0 else 0.0
        row["HasGarage"] = 1.0 if row["GarageArea"] > 0 else 0.0
        row["HasBsmt"] = 1.0 if row["TotalBsmtSF"] > 0 else 0.0
        row["HasFireplace"] = 1.0 if row["Fireplaces"] > 0 else 0.0
    if "interactions" in groups:
        total_sf = row["TotalSF"] if "TotalSF" in row else (
            row["TotalBsmtSF"] + row["1stFlrSF"] + row["2ndFlrSF"]
        )
        row["OverallQual_x_TotalSF"] = row["OverallQual"] * total_sf
        row["OverallQual_x_GrLivArea"] = row["OverallQual"] * row["GrLivArea"]
        row["OverallGrade"] = row["OverallQual"] * row["OverallCond"]

    # 8. CyclicalMonthEncoder
    cyc = fe["cyclical_month"]
    angle = 2.0 * math.pi * (float(row[cyc["col"]]) / float(cyc["period"]))
    row[cyc["sin_col"]] = math.sin(angle)
    row[cyc["cos_col"]] = math.cos(angle)

    # 9. ColumnTransformer in exact fitted order
    x_encoded: List[float] = []

    cont = prep["continuous_log"]
    clip_min = float(cont["log1p_clip_min"])
    for col, mean, scale in zip(cont["columns"], cont["mean"], cont["scale"]):
        v = math.log1p(max(clip_min, float(row[col])))
        x_encoded.append((v - mean) / scale)

    disc = prep["discrete_year_binary"]
    for col, mean, scale in zip(disc["columns"], disc["mean"], disc["scale"]):
        x_encoded.append((float(row[col]) - mean) / scale)

    ord_cfg = prep["ordinal"]
    unk_val = float(ord_cfg["unknown_value"])
    for col, cats, mean, scale in zip(
        ord_cfg["columns"], ord_cfg["categories"], ord_cfg["mean"], ord_cfg["scale"]
    ):
        val = str(row[col])
        code = float(cats.index(val)) if val in cats else unk_val
        x_encoded.append((code - mean) / scale)

    nom = prep["nominal"]
    for col, cats in zip(nom["columns"], nom["categories"]):
        val = str(row[col])
        for cat in cats:
            x_encoded.append(1.0 if val == cat else 0.0)

    assert len(x_encoded) == model["n_encoded_features"], (
        f"Encoded length mismatch: {len(x_encoded)} != {model['n_encoded_features']}"
    )

    # 10. Sparse Lasso dot product + expm1
    log_pred = float(model["intercept"])
    for term in model["active_coefficients"]:
        log_pred += float(term["coef"]) * x_encoded[int(term["index"])]

    usd_pred = math.expm1(log_pred)
    return log_pred, usd_pred


def export_web_model(
    model_path: Path,
    output_path: Path,
    run_label: str = "lasso-baseline-v1",
    registry_alias: str = "champion",
) -> Dict[str, Any]:
    if not model_path.exists():
        raise FileNotFoundError(f"Fitted pipeline artifact not found: {model_path}")

    pipeline = joblib.load(model_path)
    preprocessor = pipeline.named_steps["preprocessor"]
    ttr = pipeline.named_steps["model"]
    lasso = ttr.regressor_

    imputer = preprocessor.named_steps["semantic_imputer"]
    domain_fe = preprocessor.named_steps["domain_features"]
    cyc_enc = preprocessor.named_steps["cyclical_month"]
    ct = preprocessor.named_steps["column_transformer"]

    # Load deterministic 70:15:15 split (read-only)
    raw_df = load_raw_train_data()
    splits = make_deterministic_splits(raw_df, random_state=RANDOM_SEED, save_processed=False)

    # Load unlabeled Kaggle test.csv for QG-05 & golden vector row 0 (Id=1461)
    unlabeled_df = pd.read_csv(RAW_TEST_PATH)
    unlabeled_X = unlabeled_df[ALL_RAW_FEATURES]

    # Predictions & metrics directly from the exported artifact (single source of truth)
    train_preds = pipeline.predict(splits.X_train)
    val_preds = pipeline.predict(splits.X_val)
    test_preds = pipeline.predict(splits.X_test)
    unlabeled_preds = pipeline.predict(unlabeled_X)

    train_metrics = compute_regression_metrics(splits.y_train, train_preds)
    val_metrics = compute_regression_metrics(splits.y_val, val_preds)
    test_metrics = compute_regression_metrics(splits.y_test, test_preds)
    val_overfit_gap_mae = float(val_metrics["mae"] - train_metrics["mae"])

    holdout_int = check_inference_integrity(test_preds)
    unlabeled_int = check_inference_integrity(unlabeled_preds)
    holdout_ratio = float(holdout_int["integrity_ratio"]) if isinstance(holdout_int, dict) else float(holdout_int)
    unlabeled_ratio = float(unlabeled_int["integrity_ratio"]) if isinstance(unlabeled_int, dict) else float(unlabeled_int)
    integrity_ratio = float(min(holdout_ratio, unlabeled_ratio))

    flat_metrics = {
        "train_mae": float(train_metrics["mae"]),
        "val_mae": float(val_metrics["mae"]),
        "val_rmse": float(val_metrics["rmse"]),
        "val_r2": float(val_metrics["r2"]),
        "val_overfit_gap_mae": val_overfit_gap_mae,
        "test_mae": float(test_metrics["mae"]),
        "test_rmse": float(test_metrics["rmse"]),
        "test_r2": float(test_metrics["r2"]),
        "test_mape": float(test_metrics["mape"]),
        "inference_integrity": integrity_ratio,
    }

    gate_eval = evaluate_quality_gates(flat_metrics)
    if isinstance(gate_eval, dict):
        all_gates_passed = bool(gate_eval["all_passed"])
        gate_results = gate_eval["gates"]
    else:
        all_gates_passed, gate_results = bool(gate_eval[0]), gate_eval[1]

    # Compare against existing training_report.json / evaluation_report.json if present
    report_diff_notes: List[str] = []
    for candidate_report in (TRAINING_REPORT_ARTIFACT_PATH, METRICS_ARTIFACT_PATH):
        if candidate_report.exists():
            with open(candidate_report, "r", encoding="utf-8") as f:
                existing = json.load(f)
            existing_test_mae = (
                existing.get("metrics", {}).get("test", {}).get("mae")
                or existing.get("test", {}).get("mae")
            )
            if existing_test_mae is not None and abs(float(existing_test_mae) - test_metrics["mae"]) > 0.05:
                report_diff_notes.append(
                    f"{candidate_report.name} test_mae={float(existing_test_mae):.2f} "
                    f"vs exported artifact test_mae={test_metrics['mae']:.2f}"
                )

    # Extract fitted ColumnTransformer parameters dynamically
    transformer_map = {name: (trans, list(cols)) for name, trans, cols in ct.transformers_}
    cont_pipe, cont_cols = transformer_map["continuous_log"]
    disc_pipe, disc_cols = transformer_map["discrete_year_binary"]
    ord_pipe, ord_cols = transformer_map["ordinal"]
    nom_pipe, nom_cols = transformer_map["nominal"]

    cont_scaler = cont_pipe.named_steps["scaler"]
    disc_scaler = disc_pipe.named_steps["scaler"]
    ord_enc = ord_pipe.named_steps["ordinal"]
    ord_scaler = ord_pipe.named_steps["scaler"]
    ohe = nom_pipe.named_steps["onehot"]

    feature_names_out = [str(n) for n in ct.get_feature_names_out()]
    ord_categories = [[str(v) for v in cats] for cats in ord_enc.categories_]
    nom_categories = [[str(v) for v in cats] for cats in ohe.categories_]

    # Build index -> (block, source_feature, category) lookup and verify exact alignment
    feature_meta: List[Dict[str, Optional[str]]] = []
    cont_names: List[str] = []
    for col in cont_cols:
        cont_names.append(col)
        feature_meta.append({"block": "continuous_log", "source_feature": col, "category": None})
    disc_names: List[str] = []
    for col in disc_cols:
        disc_names.append(col)
        feature_meta.append({"block": "discrete_year_binary", "source_feature": col, "category": None})
    ord_names: List[str] = []
    for col in ord_cols:
        ord_names.append(col)
        feature_meta.append({"block": "ordinal", "source_feature": col, "category": None})
    nom_names: List[str] = []
    for col, cats in zip(nom_cols, nom_categories):
        for cat in cats:
            expected_name = f"{col}_{cat}"
            nom_names.append(expected_name)
            feature_meta.append({"block": "nominal", "source_feature": col, "category": cat})

    reconstructed_names = cont_names + disc_names + ord_names + nom_names
    if reconstructed_names != feature_names_out:
        raise ValueError(
            "ColumnTransformer feature order mismatch between manual extraction and get_feature_names_out()."
        )

    coefs = np.asarray(lasso.coef_, dtype=float)
    intercept = float(lasso.intercept_)
    if coefs.size != len(feature_names_out):
        raise ValueError(f"Coefficient count {coefs.size} != feature count {len(feature_names_out)}")

    # Compute exact training encoded means for additive log1p-space attribution
    X_train_enc = preprocessor.transform(splits.X_train)
    train_encoded_means = np.mean(X_train_enc, axis=0)
    reference_log_pred_mean = float(intercept + np.dot(coefs, train_encoded_means))

    # Sanity check: dot product against mean encoded row matches mean log1p(train_preds)
    direct_mean_log_pred = float(np.mean(np.log1p(train_preds)))
    if abs(reference_log_pred_mean - direct_mean_log_pred) > 1e-8:
        raise ValueError(
            f"Reference log pred identity failed: {reference_log_pred_mean} vs {direct_mean_log_pred}"
        )

    active_indices = np.where(coefs != 0.0)[0].tolist()
    active_gt_1e12 = int(np.sum(np.abs(coefs) > 1e-12))
    tiny_coefs = [
        {"index": int(i), "name": feature_names_out[i], "coef": float(coefs[i])}
        for i in active_indices
        if abs(float(coefs[i])) <= 1e-12
    ]

    active_coefficients = [
        {
            "index": int(i),
            "name": feature_names_out[i],
            "block": feature_meta[i]["block"],
            "source_feature": feature_meta[i]["source_feature"],
            "category": feature_meta[i]["category"],
            "coef": float(coefs[i]),
            "train_mean": float(train_encoded_means[i]),
        }
        for i in active_indices
    ]

    # Distribution summary for Luxury Shift / OOD indicator
    distribution_summary = _compute_distribution_summary(splits.X_train, train_preds)

    # 4 realistic 79-feature presets from holdout test split
    lot_frontage_by_nbhd = {
        str(k): float(v) for k, v in imputer.lot_frontage_by_neighborhood_.items()
    }
    global_lf_med = float(imputer.global_lot_frontage_median_)
    numeric_medians = {str(k): float(v) for k, v in imputer.numeric_medians_.items()}
    categorical_modes = {str(k): str(v) for k, v in imputer.categorical_modes_.items()}

    presets = _select_presets(
        X_test=splits.X_test,
        y_test=splits.y_test,
        test_preds=test_preds,
        raw_df=raw_df,
        lot_frontage_by_nbhd=lot_frontage_by_nbhd,
        global_lot_frontage_median=global_lf_med,
        numeric_medians=numeric_medians,
        categorical_modes=categorical_modes,
    )

    # Build golden test vectors (test.csv Id=1461 + 4 presets + 2 edge cases)
    row0_raw = _row_to_feature_dict(unlabeled_X.iloc[0], fill_preset_defaults=False)
    row0_id = int(unlabeled_df.iloc[0][ID_COL])

    # Edge case 1: LotFrontage null -> neighborhood median, GarageYrBlt > YrSold -> capped, PoolQC null -> "None", MSSubClass="60.0"
    edge1_features = dict(presets[1]["features"])
    edge1_features["MSSubClass"] = "60.0"
    edge1_features["LotFrontage"] = None
    edge1_features["GarageYrBlt"] = 2025
    edge1_features["YrSold"] = 2010
    edge1_features["PoolQC"] = None
    edge1_features["Alley"] = None

    # Edge case 2: Missing GarageYrBlt (HasGarageYrBlt=0), unseen nominal RoofMatl, unknown ordinal ExterQual
    edge2_features = dict(presets[0]["features"])
    edge2_features["GarageYrBlt"] = None
    edge2_features["GarageType"] = None
    edge2_features["GarageFinish"] = None
    edge2_features["GarageQual"] = None
    edge2_features["GarageCond"] = None
    edge2_features["GarageCars"] = None
    edge2_features["GarageArea"] = None
    edge2_features["RoofMatl"] = "UNSEEN_ROOF_MATL"
    edge2_features["ExterQual"] = "UNKNOWN_QUAL"

    golden_candidates: List[Tuple[str, str, Optional[int], Optional[float], Dict[str, Any]]] = [
        ("test_csv_row_0", "Unlabeled Kaggle test.csv row 0 (matches FastAPI/Docker smoke test)", row0_id, None, row0_raw),
    ]
    for p in presets:
        golden_candidates.append(
            (
                f"preset_{p['id']}",
                f"UI preset: {p['label']} ({p['source']})",
                p["ames_id"],
                p["actual_sale_price"],
                p["features"],
            )
        )
    golden_candidates.append(
        (
            "edge_imputation_and_repair",
            "Tests LotFrontage=null (neighborhood median), GarageYrBlt>YrSold cap, PoolQC=null, MSSubClass='60.0'",
            None,
            None,
            edge1_features,
        )
    )
    golden_candidates.append(
        (
            "edge_missing_garage_and_unseen_cats",
            "Tests HasGarageYrBlt=0, structural garage NAs, unseen RoofMatl (OHE ignore), unknown ExterQual (ordinal -1)",
            None,
            None,
            edge2_features,
        )
    )

    golden_vectors: List[Dict[str, Any]] = []
    for vec_id, vec_desc, ames_id, actual_usd, feat_dict in golden_candidates:
        df_in = _prepare_input_dataframe(feat_dict)
        sk_usd = float(pipeline.predict(df_in)[0])
        sk_log = float(np.log1p(sk_usd))
        golden_vectors.append(
            {
                "id": vec_id,
                "description": vec_desc,
                "ames_id": ames_id,
                "actual_sale_price": actual_usd,
                "expected_log_pred": sk_log,
                "expected_usd": sk_usd,
                "features": feat_dict,
            }
        )

    export_payload: Dict[str, Any] = {
        "schema_version": "1.0.0",
        "exported_at_utc": _utc_now_iso(),
        "source_artifact": str(model_path.as_posix()),
        "runtime_versions": {
            "scikit_learn": sklearn.__version__,
            "numpy": np.__version__,
            "pandas": pd.__version__,
        },
        "model": {
            "run_label": run_label,
            "registered_model_name": MLFLOW_CONFIG["registered_model_name"],
            "registry_alias": registry_alias,
            "type": type(lasso).__name__,
            "alpha": float(lasso.alpha),
            "max_iter": int(lasso.max_iter),
            "random_seed": RANDOM_SEED,
            "target_transform": "log1p",
            "target_inverse_transform": "expm1",
            "n_raw_features": len(ALL_RAW_FEATURES),
            "n_encoded_features": len(feature_names_out),
            "n_active_nonzero_exact": len(active_indices),
            "n_active_nonzero_gt_1e12": active_gt_1e12,
            "tiny_coefs_le_1e12": tiny_coefs,
            "intercept": intercept,
            "reference_log_pred_mean": reference_log_pred_mean,
            "reference_pred_mean_usd_geometric": float(math.expm1(reference_log_pred_mean)),
            "active_coefficients": active_coefficients,
        },
        "metrics_and_gates": {
            "split_sizes": {
                "train": int(len(splits.X_train)),
                "val": int(len(splits.X_val)),
                "test": int(len(splits.X_test)),
                "unlabeled_test_csv": int(len(unlabeled_X)),
            },
            "metrics": {
                "train": train_metrics,
                "validation": {**val_metrics, "overfit_gap_mae": val_overfit_gap_mae},
                "test": test_metrics,
                "inference_integrity": integrity_ratio,
            },
            "quality_gates": gate_results,
            "all_gates_passed": all_gates_passed,
            "config_baseline_benchmarks": BASELINE_BENCHMARKS,
            "report_diff_notes": report_diff_notes,
        },
        "imputer": {
            "coded_nominal_cols": list(CODED_NOMINAL_COLS),
            "structural_na_categorical_cols": list(STRUCTURAL_NA_CATEGORICAL_COLS),
            "structural_zero_num_cols": list(STRUCTURAL_ZERO_NUM_COLS),
            "lot_frontage_by_neighborhood": lot_frontage_by_nbhd,
            "global_lot_frontage_median": global_lf_med,
            "garage_yr_blt_rule": {
                "has_indicator_col": "HasGarageYrBlt",
                "cap_at_yr_sold": True,
                "fallback_col": "YearBuilt",
            },
            "numeric_medians": numeric_medians,
            "categorical_modes": categorical_modes,
        },
        "feature_engineering": {
            "domain_groups": list(domain_fe.groups),
            "cyclical_month": {
                "col": str(cyc_enc.col),
                "period": int(cyc_enc.period),
                "sin_col": f"{cyc_enc.col}_sin",
                "cos_col": f"{cyc_enc.col}_cos",
            },
            "formulas": {
                "area": {
                    "TotalSF": "TotalBsmtSF + 1stFlrSF + 2ndFlrSF",
                    "TotalPorchSF": "OpenPorchSF + EnclosedPorch + 3SsnPorch + ScreenPorch + WoodDeckSF",
                    "LivingAreaRatio": "LotArea > 0 ? GrLivArea / LotArea : 0",
                    "SecondFlrRatio": "GrLivArea > 0 ? 2ndFlrSF / GrLivArea : 0",
                },
                "rooms": {
                    "TotalBathrooms": "FullBath + 0.5*HalfBath + BsmtFullBath + 0.5*BsmtHalfBath",
                    "AvgRoomSize": "TotRmsAbvGrd > 0 ? GrLivArea / TotRmsAbvGrd : 0",
                    "BedroomRatio": "TotRmsAbvGrd > 0 ? BedroomAbvGr / TotRmsAbvGrd : 0",
                },
                "amenities": {
                    "HasPool": "PoolArea > 0 ? 1 : 0",
                    "Has2ndFloor": "2ndFlrSF > 0 ? 1 : 0",
                    "HasGarage": "GarageArea > 0 ? 1 : 0",
                    "HasBsmt": "TotalBsmtSF > 0 ? 1 : 0",
                    "HasFireplace": "Fireplaces > 0 ? 1 : 0",
                },
                "interactions": {
                    "OverallQual_x_TotalSF": "OverallQual * TotalSF",
                    "OverallQual_x_GrLivArea": "OverallQual * GrLivArea",
                    "OverallGrade": "OverallQual * OverallCond",
                },
            },
        },
        "preprocessing": {
            "raw_features": list(ALL_RAW_FEATURES),
            "continuous_log": {
                "columns": cont_cols,
                "log1p_clip_min": 0.0,
                "mean": [float(x) for x in cont_scaler.mean_],
                "scale": [float(x) for x in cont_scaler.scale_],
                "feature_names": cont_names,
            },
            "discrete_year_binary": {
                "columns": disc_cols,
                "mean": [float(x) for x in disc_scaler.mean_],
                "scale": [float(x) for x in disc_scaler.scale_],
                "feature_names": disc_names,
            },
            "ordinal": {
                "columns": ord_cols,
                "categories": ord_categories,
                "unknown_value": float(ord_enc.unknown_value),
                "mean": [float(x) for x in ord_scaler.mean_],
                "scale": [float(x) for x in ord_scaler.scale_],
                "feature_names": ord_names,
            },
            "nominal": {
                "columns": nom_cols,
                "categories": nom_categories,
                "handle_unknown": "ignore",
                "feature_names": nom_names,
            },
        },
        "distribution_summary": distribution_summary,
        "presets": presets,
        "golden_test_vectors": golden_vectors,
    }

    # Strict RFC-8259 JSON serialization (forbids NaN / Infinity)
    serialized = json.dumps(export_payload, indent=2, ensure_ascii=False, allow_nan=False)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(serialized, encoding="utf-8")

    # Reload JSON & run zero-dependency pure-Python parity check on ALL golden vectors
    reloaded = json.loads(output_path.read_text(encoding="utf-8"))
    max_abs_err = 0.0
    print("=== WEB MODEL EXPORT SUMMARY ===")
    print(f"Output file            : {output_path} ({output_path.stat().st_size / 1024:.1f} KB)")
    print(f"Lasso alpha            : {reloaded['model']['alpha']}")
    print(f"Encoded features       : {reloaded['model']['n_encoded_features']}")
    print(f"Active nonzero (exact) : {reloaded['model']['n_active_nonzero_exact']}")
    print(f"Active nonzero (>1e-12): {reloaded['model']['n_active_nonzero_gt_1e12']}")
    if tiny_coefs:
        print(f"Tiny coefs (<=1e-12)   : {tiny_coefs}")
    print(
        f"Exported Test Metrics  : MAE=${test_metrics['mae']:,.2f} | "
        f"RMSE=${test_metrics['rmse']:,.2f} | R2={test_metrics['r2']:.4f} | "
        f"MAPE={test_metrics['mape']*100:.2f}%"
    )
    print(
        f"Val / Overfit Gap      : Val MAE=${val_metrics['mae']:,.2f} | "
        f"Train MAE=${train_metrics['mae']:,.2f} | Gap=${val_overfit_gap_mae:,.2f}"
    )
    print(f"Quality Gates          : {'ALL PASSED' if all_gates_passed else 'FAILED'} ({len(gate_results)} checks)")
    if report_diff_notes:
        print("Report diff warnings   :")
        for note in report_diff_notes:
            print(f"  - {note}")

    print("\n--- PRESETS (HOLD-OUT TEST SPLIT) ---")
    for p in reloaded["presets"]:
        vec = next(v for v in reloaded["golden_test_vectors"] if v["id"] == f"preset_{p['id']}")
        actual_str = f"${p['actual_sale_price']:,.2f}" if p["actual_sale_price"] is not None else "N/A"
        print(f"  {p['id']:12s} | Ames Id={p['ames_id']} | Pred=${vec['expected_usd']:,.2f} | Actual={actual_str}")

    print("\n--- PURE-PYTHON PARITY CHECK (RELOADED JSON vs SCIKIT-LEARN) ---")
    for vec in reloaded["golden_test_vectors"]:
        _, py_usd = _pure_python_predict(reloaded, vec["features"])
        diff = abs(py_usd - float(vec["expected_usd"]))
        max_abs_err = max(max_abs_err, diff)
        print(
            f"  {vec['id']:36s} | sklearn=${vec['expected_usd']:,.2f} | "
            f"json_py=${py_usd:,.2f} | abs_diff=${diff:.8f}"
        )

    assert max_abs_err < 1e-4, f"Parity check failed: max_abs_err=${max_abs_err:.8f}"
    print(f"\n[OK] Pure-Python JSON parity PASSED (max_abs_diff=${max_abs_err:.10f})")
    return reloaded


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export fitted Lasso pipeline artifact to self-contained JSON for Next.js/TypeScript."
    )
    parser.add_argument(
        "--model-path",
        type=Path,
        default=MODEL_ARTIFACT_PATH,
        help=f"Path to fitted joblib pipeline (default: {MODEL_ARTIFACT_PATH}).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("artifacts/model_web_export.json"),
        help="Destination JSON path (default: artifacts/model_web_export.json).",
    )
    parser.add_argument(
        "--run-label",
        type=str,
        default="lasso-baseline-v1",
        help="Label identifying the exported run (default: lasso-baseline-v1).",
    )
    parser.add_argument(
        "--alias",
        type=str,
        default="champion",
        help="MLflow registry alias label (default: champion).",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    export_web_model(
        model_path=args.model_path,
        output_path=args.output,
        run_label=args.run_label,
        registry_alias=args.alias,
    )