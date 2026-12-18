"""
Main CLI entrypoint (`python -m src.train`) executing the end-to-end modular
training, evaluation, calibrated quality-gate verification (QG-01..QG-05),
MLflow experiment tracking, and conditional MLflow Model Registry registration.
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path
from typing import Any, Dict, Optional

import joblib
import mlflow
import mlflow.sklearn
from mlflow.exceptions import MlflowException
from mlflow.models import infer_signature
from mlflow.tracking import MlflowClient
import numpy as np
import pandas as pd
from sklearn.compose import TransformedTargetRegressor
from sklearn.linear_model import Lasso
from sklearn.pipeline import Pipeline

from src.config import (
    BASELINE_BENCHMARKS,
    LASSO_PARAMS,
    METRICS_ARTIFACT_PATH,
    MLFLOW_CONFIG,
    MODEL_ARTIFACT_PATH,
    MODEL_NAME,
    RANDOM_SEED,
    RAW_TEST_PATH,
    RAW_TRAIN_PATH,
    TRAINING_REPORT_ARTIFACT_PATH,
)
from src.data import (
    load_raw_test_data,
    load_raw_train_data,
    make_deterministic_splits,
)
from src.evaluate import (
    build_mlflow_metrics_payload,
    build_quality_gate_tags,
    check_inference_integrity,
    compute_regression_metrics,
    evaluate_quality_gates,
    format_quality_gate_summary,
)
from src.features import build_preprocessor

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger(__name__)


def build_training_pipeline(
    alpha: Optional[float] = None,
    max_iter: Optional[int] = None,
    random_state: int = RANDOM_SEED,
) -> Pipeline:
    """
    Construct the unified end-to-end Pipeline combining leak-free preprocessing
    and TransformedTargetRegressor(Lasso) in log1p/expm1 target space.
    """
    params = dict(LASSO_PARAMS)
    if alpha is not None:
        params["alpha"] = float(alpha)
    if max_iter is not None:
        params["max_iter"] = int(max_iter)
    params["random_state"] = int(random_state)

    preprocessor = build_preprocessor()
    regressor = TransformedTargetRegressor(
        regressor=Lasso(**params),
        func=np.log1p,
        inverse_func=np.expm1,
    )

    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("model", regressor),
        ]
    )


def _prepare_signature_sample(X_sample: pd.DataFrame) -> pd.DataFrame:
    """
    Cast integer columns to float64 before inferring the MLflow model signature
    so missing values (NaN) in integer fields are accepted during inference.
    """
    sample = X_sample.copy()
    int_cols = sample.select_dtypes(include=["int64", "int32"]).columns
    for col in int_cols:
        sample[col] = sample[col].astype("float64")
    return sample


def _setup_mlflow() -> MlflowClient:
    """Configure MLflow Tracking URI and ensure the target experiment exists."""
    tracking_uri = MLFLOW_CONFIG["tracking_uri"]
    raw_artifact_loc = str(MLFLOW_CONFIG["artifact_location"]).strip()
    experiment_name = MLFLOW_CONFIG["experiment_name"]

    mlflow.set_tracking_uri(tracking_uri)
    client = MlflowClient(tracking_uri=tracking_uri)

    experiment = client.get_experiment_by_name(experiment_name)
    if experiment is None:
        is_remote_tracking = tracking_uri.lower().startswith(("http://", "https://"))
        if is_remote_tracking:
            # Let a remote MLflow server (--serve-artifacts) manage mlflow-artifacts:/
            # unless an explicit remote artifact URI scheme is configured.
            remote_schemes = (
                "mlflow-artifacts:",
                "s3://",
                "gs://",
                "wasbs://",
                "abfss://",
            )
            if raw_artifact_loc.lower().startswith(remote_schemes):
                client.create_experiment(
                    name=experiment_name,
                    artifact_location=raw_artifact_loc,
                )
            else:
                client.create_experiment(name=experiment_name)
        else:
            if "://" in raw_artifact_loc:
                artifact_location = raw_artifact_loc
            else:
                artifact_path = Path(raw_artifact_loc).resolve()
                artifact_path.mkdir(parents=True, exist_ok=True)
                artifact_location = artifact_path.as_uri()
            client.create_experiment(
                name=experiment_name,
                artifact_location=artifact_location,
            )

    mlflow.set_experiment(experiment_name)
    return client


def _resolve_automatic_alias(
    client: MlflowClient,
    model_name: str,
    candidate_val_mae: float,
    candidate_test_mae: float,
    explicit_alias: Optional[str] = None,
) -> tuple[str, Dict[str, str]]:
    """
    Automatically assign @champion if none exists yet, or stage subsequent
    quality-gate-passing models as @challenger with metric comparison tags
    against the active @champion (unless overridden via --alias).
    """
    champion_alias = MLFLOW_CONFIG["aliases"]["champion"]
    challenger_alias = MLFLOW_CONFIG["aliases"]["challenger"]

    if explicit_alias:
        return explicit_alias, {"alias_assignment_mode": "manual_override"}

    try:
        champ_mv = client.get_model_version_by_alias(
            name=model_name, alias=champion_alias
        )
    except MlflowException:
        return champion_alias, {
            "alias_assignment_mode": "auto_initial_champion",
            "beats_champion": "true",
        }

    champ_run = client.get_run(champ_mv.run_id)
    champ_val_mae = float(champ_run.data.metrics.get("val_mae", float("inf")))
    champ_test_mae = float(champ_run.data.metrics.get("test_mae", float("inf")))

    val_mae_delta = candidate_val_mae - champ_val_mae
    test_mae_delta = candidate_test_mae - champ_test_mae
    beats_champion = candidate_val_mae < champ_val_mae

    comparison_tags = {
        "alias_assignment_mode": "auto_metric_evaluation",
        "compared_against_champion_version": str(champ_mv.version),
        "val_mae_delta_vs_champion": f"{val_mae_delta:+.2f}",
        "test_mae_delta_vs_champion": f"{test_mae_delta:+.2f}",
        "beats_champion": "true" if beats_champion else "false",
    }
    return challenger_alias, comparison_tags


def run_training_pipeline(
    train_path: Path = RAW_TRAIN_PATH,
    test_path: Path = RAW_TEST_PATH,
    model_output_path: Path = MODEL_ARTIFACT_PATH,
    metrics_output_path: Path = METRICS_ARTIFACT_PATH,
    training_report_path: Path = TRAINING_REPORT_ARTIFACT_PATH,
    random_state: int = RANDOM_SEED,
    alpha: Optional[float] = None,
    max_iter: Optional[int] = None,
    run_name: Optional[str] = None,
    alias: Optional[str] = None,
    skip_registry: bool = False,
) -> Dict[str, Any]:
    """
    Execute end-to-end training, evaluation, quality-gate verification,
    MLflow Tracking logging, and conditional Model Registry registration.
    """
    active_alpha = float(alpha if alpha is not None else LASSO_PARAMS["alpha"])
    active_max_iter = int(max_iter if max_iter is not None else LASSO_PARAMS["max_iter"])
    active_params = {
        "alpha": active_alpha,
        "max_iter": active_max_iter,
        "random_state": int(random_state),
    }

    client = _setup_mlflow()
    registered_model_name = MLFLOW_CONFIG["registered_model_name"]

    # 1. Load & deterministically split labeled dataset (70:15:15)
    raw_df = load_raw_train_data(train_path)
    splits = make_deterministic_splits(
        raw_df,
        random_state=random_state,
        save_processed=True,
    )

    # 2. Fit unified pipeline strictly on training split
    pipeline = build_training_pipeline(
        alpha=active_alpha,
        max_iter=active_max_iter,
        random_state=random_state,
    )
    fit_start = time.perf_counter()
    pipeline.fit(splits.X_train, splits.y_train)
    fit_time_sec = time.perf_counter() - fit_start

    # 3. Inspect encoded dimensionality and Lasso sparsity
    fitted_ttr = pipeline.named_steps["model"]
    fitted_lasso = fitted_ttr.regressor_

    n_encoded_features = int(fitted_lasso.coef_.shape[0])
    n_active_features = int(np.sum(np.abs(fitted_lasso.coef_) > 1e-12))

    # 4. Compute USD-scale metrics across Train, Validation, and Holdout Test
    train_preds = pipeline.predict(splits.X_train)
    val_preds = pipeline.predict(splits.X_val)
    test_preds = pipeline.predict(splits.X_test)

    train_metrics = compute_regression_metrics(splits.y_train, train_preds)
    val_metrics = compute_regression_metrics(splits.y_val, val_preds)
    test_metrics = compute_regression_metrics(splits.y_test, test_preds)

    val_overfit_gap_mae = float(val_metrics["mae"] - train_metrics["mae"])

    # 5. Unlabeled test.csv inference smoke test & holdout integrity check
    X_infer, infer_ids = load_raw_test_data(test_path)
    infer_preds = pipeline.predict(X_infer)

    holdout_integrity = check_inference_integrity(test_preds)
    unlabeled_integrity = check_inference_integrity(infer_preds)
    combined_integrity_ratio = float(
        min(
            holdout_integrity["integrity_ratio"],
            unlabeled_integrity["integrity_ratio"],
        )
    )
    combined_integrity = {
        **unlabeled_integrity,
        "holdout_integrity_ratio": holdout_integrity["integrity_ratio"],
        "unlabeled_integrity_ratio": unlabeled_integrity["integrity_ratio"],
        "integrity_ratio": combined_integrity_ratio,
    }

    # 6. Flatten metrics & verify calibrated quality gates (QG-01..QG-05)
    flat_metrics = build_mlflow_metrics_payload(
        train_metrics=train_metrics,
        val_metrics=val_metrics,
        test_metrics=test_metrics,
        integrity_report=combined_integrity,
    )
    qg_report = evaluate_quality_gates(flat_metrics)
    all_gates_passed = bool(qg_report["all_passed"])
    failed_gates = [g["gate_id"] for g in qg_report["gates"] if not g["passed"]]

    # 7. Persist local serialized artifact only if quality gates pass
    max_reload_diff: Optional[float] = None
    if all_gates_passed:
        model_output_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(pipeline, model_output_path)

        reloaded_pipeline = joblib.load(model_output_path)
        reloaded_val_preds = reloaded_pipeline.predict(splits.X_val)
        max_reload_diff = float(np.max(np.abs(val_preds - reloaded_val_preds)))
        assert max_reload_diff < 1e-9, f"Reloaded artifact mismatch: {max_reload_diff}"

    # 8. Build structured evaluation report
    report: Dict[str, Any] = {
        "model": MODEL_NAME,
        "hyperparameters": active_params,
        "random_seed": int(random_state),
        "feature_dimensions": {
            "raw_features": int(splits.X_train.shape[1]),
            "encoded_features": n_encoded_features,
            "active_nonzero_features": n_active_features,
        },
        "metrics": {
            "train": train_metrics,
            "validation": {
                **val_metrics,
                "overfit_gap_mae": val_overfit_gap_mae,
            },
            "holdout_test": test_metrics,
        },
        "baseline_benchmarks": BASELINE_BENCHMARKS,
        "inference_smoke_test": {
            "rows_scored": int(len(infer_ids)),
            **combined_integrity,
        },
        "quality_gates": qg_report,
        "artifacts": {
            "model_path": str(model_output_path) if all_gates_passed else None,
            "metrics_path": str(metrics_output_path) if all_gates_passed else None,
            "training_report_path": str(training_report_path),
            "reload_max_abs_diff": max_reload_diff,
        },
    }

    training_report_path.parent.mkdir(parents=True, exist_ok=True)
    with open(training_report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    if all_gates_passed:
        metrics_output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(metrics_output_path, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)

    # 9. MLflow Experiment Tracking & Conditional Model Registry Gate
    effective_run_name = run_name or f"lasso-alpha-{active_alpha:g}"
    registered_version: Optional[str] = None
    resolved_alias: Optional[str] = None

    with mlflow.start_run(run_name=effective_run_name) as run:
        # Log hyperparameters & dataset metadata to MLflow Tracking
        mlflow.log_params(
            {
                "model_type": "Lasso",
                "target_transform": "log1p",
                "alpha": active_alpha,
                "max_iter": active_max_iter,
                "random_state": int(random_state),
                "n_raw_features": int(splits.X_train.shape[1]),
                "n_encoded_features": n_encoded_features,
                "n_active_features": n_active_features,
                "train_rows": int(len(splits.X_train)),
                "val_rows": int(len(splits.X_val)),
                "test_rows": int(len(splits.X_test)),
            }
        )

        # Log train, validation, and holdout test metrics to MLflow Tracking
        mlflow.log_metrics(
            {
                "train_mae": float(train_metrics["mae"]),
                "train_rmse": float(train_metrics["rmse"]),
                "train_r2": float(train_metrics["r2"]),
                "train_mape": float(train_metrics["mape"]),
                "val_mae": float(val_metrics["mae"]),
                "val_rmse": float(val_metrics["rmse"]),
                "val_r2": float(val_metrics["r2"]),
                "val_mape": float(val_metrics["mape"]),
                "test_mae": float(test_metrics["mae"]),
                "test_rmse": float(test_metrics["rmse"]),
                "test_r2": float(test_metrics["r2"]),
                "test_mape": float(test_metrics["mape"]),
                "overfit_gap_mae": val_overfit_gap_mae,
                "integrity_ratio": combined_integrity_ratio,
                "n_active_features": float(n_active_features),
                "fit_time_sec": round(float(fit_time_sec), 4),
            }
        )

        # Log quality-gate governance tags to MLflow Tracking
        qg_tags = build_quality_gate_tags(qg_report)
        mlflow.set_tags(
            {
                **qg_tags,
                "quality_gate_status": "PASSED" if all_gates_passed else "FAILED",
                "failed_gates": ",".join(failed_gates) if failed_gates else "NONE",
                "dataset_split": "70-15-15",
                "pipeline_version": "v1-mlflow",
            }
        )

        # Log serialized sklearn Pipeline with inferred input/output signature
        raw_sample = splits.X_train.head(5)
        input_example = _prepare_signature_sample(raw_sample)
        signature = infer_signature(input_example, pipeline.predict(raw_sample))
        mlflow.sklearn.log_model(
            sk_model=pipeline,
            artifact_path="model",
            signature=signature,
            input_example=input_example,
        )

        # Log evaluation report JSON as run artifact
        if training_report_path.exists():
            mlflow.log_artifact(str(training_report_path), artifact_path="reports")

        # Conditional Model Registry registration
        if all_gates_passed and not skip_registry:
            model_uri = f"runs:/{run.info.run_id}/model"
            mv = mlflow.register_model(
                model_uri=model_uri,
                name=registered_model_name,
            )
            registered_version = str(mv.version)

            resolved_alias, comparison_tags = _resolve_automatic_alias(
                client=client,
                model_name=registered_model_name,
                candidate_val_mae=val_metrics["mae"],
                candidate_test_mae=test_metrics["mae"],
                explicit_alias=alias,
            )

            client.set_model_version_tag(
                name=registered_model_name,
                version=registered_version,
                key="quality_gate_status",
                value="PASSED",
            )
            client.set_model_version_tag(
                name=registered_model_name,
                version=registered_version,
                key="alpha",
                value=str(active_alpha),
            )
            client.set_model_version_tag(
                name=registered_model_name,
                version=registered_version,
                key="test_mae",
                value=f"{test_metrics['mae']:.2f}",
            )
            client.set_model_version_tag(
                name=registered_model_name,
                version=registered_version,
                key="source_run_id",
                value=run.info.run_id,
            )
            for tag_key, tag_val in comparison_tags.items():
                client.set_model_version_tag(
                    name=registered_model_name,
                    version=registered_version,
                    key=tag_key,
                    value=tag_val,
                )

            client.set_registered_model_alias(
                name=registered_model_name,
                alias=resolved_alias,
                version=registered_version,
            )
            logger.info(
                "[REGISTRY] REGISTERED %s v%s with alias @%s (mode=%s)",
                registered_model_name,
                registered_version,
                resolved_alias,
                comparison_tags["alias_assignment_mode"],
            )
        elif not all_gates_passed:
            logger.warning(
                "[REGISTRY] BLOCKED registration for run_id=%s | Failed gates: %s",
                run.info.run_id,
                ", ".join(failed_gates),
            )

        report["mlflow"] = {
            "tracking_uri": MLFLOW_CONFIG["tracking_uri"],
            "experiment_name": MLFLOW_CONFIG["experiment_name"],
            "run_id": run.info.run_id,
            "run_name": effective_run_name,
            "registered_model_name": registered_model_name,
            "registered_version": registered_version,
            "alias_assigned": resolved_alias,
        }

    # Re-write training report with populated mlflow run_id & version metadata
    with open(training_report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run modular house price training pipeline with MLflow tracking & quality gates."
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=None,
        help="Lasso L1 regularization strength (default from config: 0.00035).",
    )
    parser.add_argument(
        "--max-iter",
        type=int,
        default=None,
        help="Maximum iterations for Lasso coordinate descent (default: 30000).",
    )
    parser.add_argument(
        "--run-name",
        type=str,
        default=None,
        help="Optional custom MLflow run name.",
    )
    parser.add_argument(
        "--alias",
        type=str,
        default=None,
        help="Optional MLflow Model Registry alias to assign if quality gates pass (e.g., champion, challenger).",
    )
    parser.add_argument(
        "--skip-registry",
        action="store_true",
        help="Log run to MLflow Tracking without registering model version.",
    )
    parser.add_argument(
        "--strict-exit",
        action="store_true",
        help="Exit with non-zero status code if any quality gate fails.",
    )
    return parser.parse_args()


def main() -> None:
    """CLI entrypoint for reproducible MLflow-integrated pipeline execution."""
    args = parse_args()
    report = run_training_pipeline(
        alpha=args.alpha,
        max_iter=args.max_iter,
        run_name=args.run_name,
        alias=args.alias,
        skip_registry=args.skip_registry,
    )

    dims = report["feature_dimensions"]
    m_train = report["metrics"]["train"]
    m_val = report["metrics"]["validation"]
    m_test = report["metrics"]["holdout_test"]
    qg = report["quality_gates"]
    mlf = report["mlflow"]

    print("=" * 72)
    print("MODULAR TRAINING PIPELINE — MLFLOW EXECUTION SUMMARY")
    print("=" * 72)
    print(
        f"Model           : {report['model']} (alpha={report['hyperparameters']['alpha']}, "
        f"seed={report['random_seed']})"
    )
    print(
        f"Features        : {dims['raw_features']} raw -> {dims['encoded_features']} encoded "
        f"({dims['active_nonzero_features']} active non-zero)"
    )
    print("-" * 72)
    print(f"Train MAE       : ${m_train['mae']:,.2f}")
    print(
        f"Validation      : MAE=${m_val['mae']:,.2f} | RMSE=${m_val['rmse']:,.2f} | "
        f"R2={m_val['r2']:.4f} | Overfit Gap=${m_val['overfit_gap_mae']:,.2f}"
    )
    print(
        f"Holdout Test    : MAE=${m_test['mae']:,.2f} | RMSE=${m_test['rmse']:,.2f} | "
        f"R2={m_test['r2']:.4f} | MAPE={m_test['mape'] * 100:.2f}%"
    )
    print("-" * 72)
    print(format_quality_gate_summary(qg))
    print("-" * 72)
    reg_ver = mlf["registered_version"]
    registry_status = f"v{reg_ver}" if reg_ver else "NOT REGISTERED (BLOCKED)"

    print(f"MLflow URI      : {mlf['tracking_uri']}")
    print(f"Experiment      : {mlf['experiment_name']}")
    print(f"Run ID / Name   : {mlf['run_id']} ({mlf['run_name']})")
    print(f"Registry Result : {mlf['registered_model_name']} -> {registry_status}")
    if mlf["alias_assigned"]:
        print(f"Assigned Alias  : @{mlf['alias_assigned']}")
    print(f"Training Report : {report['artifacts']['training_report_path']}")
    print("=" * 72)

    if args.strict_exit and not qg["all_passed"]:
        raise RuntimeError("One or more quality gates failed.")


if __name__ == "__main__":
    main()