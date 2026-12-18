"""
Automated unit tests for quality-gate evaluation (QG-01..QG-05)
and automatic MLflow Model Registry alias routing.
"""

from __future__ import annotations

from pathlib import Path

import mlflow
from mlflow.tracking import MlflowClient
import pytest
from sklearn.dummy import DummyRegressor

from src.config import MLFLOW_CONFIG
from src.evaluate import (
    build_mlflow_metrics_payload,
    build_quality_gate_tags,
    evaluate_quality_gates,
)
from src.train import _resolve_automatic_alias


def test_quality_gate_passes_for_valid_baseline_metrics() -> None:
    """Eligible model metrics within baseline thresholds must pass all 5 gates."""
    payload = build_mlflow_metrics_payload(
        train_metrics={"mae": 12462.52, "rmse": 17500.0, "r2": 0.9510, "mape": 0.071},
        val_metrics={"mae": 13319.08, "rmse": 18642.90, "r2": 0.9447, "mape": 0.075},
        test_metrics={"mae": 14588.88, "rmse": 26442.07, "r2": 0.9081, "mape": 0.0796},
        integrity_report={"integrity_ratio": 1.0},
    )
    report = evaluate_quality_gates(payload)
    tags = build_quality_gate_tags(report)

    assert report["all_passed"] is True
    assert len(report["gates"]) == 5
    assert all(g["passed"] for g in report["gates"])
    assert tags["quality_gate_status"] == "PASSED"


def test_quality_gate_blocks_underfit_and_corrupted_predictions() -> None:
    """Underfit MAE/R2 and degraded prediction integrity must trigger gate failures."""
    payload = build_mlflow_metrics_payload(
        train_metrics={"mae": 54000.0, "rmse": 72000.0, "r2": 0.15, "mape": 0.31},
        val_metrics={"mae": 55100.0, "rmse": 74000.0, "r2": 0.12, "mape": 0.32},
        test_metrics={"mae": 55773.36, "rmse": 76000.0, "r2": 0.10, "mape": 0.33},
        integrity_report={"integrity_ratio": 0.95},
    )
    report = evaluate_quality_gates(payload)
    failed_ids = {g["gate_id"] for g in report["gates"] if not g["passed"]}

    assert report["all_passed"] is False
    assert {"QG-01", "QG-02", "QG-03", "QG-05"}.issubset(failed_ids)


def test_automatic_alias_routing_in_isolated_registry(tmp_path: Path) -> None:
    """First passing model becomes @champion; second becomes @challenger with metric delta."""
    db_uri = f"sqlite:///{(tmp_path / 'test_mlflow.db').as_posix()}"
    artifact_uri = (tmp_path / "mlruns").as_uri()
    model_name = "test-house-price-lasso"

    mlflow.set_tracking_uri(db_uri)
    client = MlflowClient(tracking_uri=db_uri)
    client.create_experiment("test-registry-exp", artifact_location=artifact_uri)
    mlflow.set_experiment("test-registry-exp")

    # Register v1 -> should automatically receive @champion
    with mlflow.start_run(run_name="run-1") as r1:
        mlflow.log_metrics({"val_mae": 13319.08, "test_mae": 14588.88})
        mlflow.sklearn.log_model(DummyRegressor().fit([[0]], [1]), artifact_path="model")
        mv1 = mlflow.register_model(f"runs:/{r1.info.run_id}/model", model_name)

    alias1, tags1 = _resolve_automatic_alias(
        client=client,
        model_name=model_name,
        candidate_val_mae=13319.08,
        candidate_test_mae=14588.88,
    )
    client.set_registered_model_alias(model_name, alias1, str(mv1.version))

    assert alias1 == MLFLOW_CONFIG["aliases"]["champion"]
    assert tags1["alias_assignment_mode"] == "auto_initial_champion"

    # Register v2 -> should automatically receive @challenger with comparison tags
    with mlflow.start_run(run_name="run-2") as r2:
        mlflow.log_metrics({"val_mae": 13350.00, "test_mae": 14616.30})
        mlflow.sklearn.log_model(DummyRegressor().fit([[0]], [1]), artifact_path="model")
        mv2 = mlflow.register_model(f"runs:/{r2.info.run_id}/model", model_name)

    alias2, tags2 = _resolve_automatic_alias(
        client=client,
        model_name=model_name,
        candidate_val_mae=13350.00,
        candidate_test_mae=14616.30,
    )
    client.set_registered_model_alias(model_name, alias2, str(mv2.version))

    assert alias2 == MLFLOW_CONFIG["aliases"]["challenger"]
    assert tags2["alias_assignment_mode"] == "auto_metric_evaluation"
    assert tags2["compared_against_champion_version"] == "1"
    assert tags2["beats_champion"] == "false"