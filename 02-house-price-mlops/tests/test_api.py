"""
Automated unit and integration tests for the FastAPI model-serving layer.

All tests run in isolation without mutating the project's live mlflow.db store.
"""

from __future__ import annotations

from pathlib import Path
import re
from types import SimpleNamespace
from typing import Any, Callable, Dict, List, Optional

from fastapi.testclient import TestClient
import mlflow
from mlflow.tracking import MlflowClient
import numpy as np
import pandas as pd
import pytest
from sklearn.dummy import DummyRegressor

from app.main import create_app
from app.model_loader import ModelManager, redact_tracking_uri
from app.schemas import EXAMPLE_HOUSE_FEATURES
from src.config import ALL_RAW_FEATURES


class RecordingModel:
    """Minimal stub model that records incoming DataFrames and returns fixed outputs."""

    def __init__(self, output_value: float = 208500.55) -> None:
        self.output_value = output_value
        self.captured_frames: List[pd.DataFrame] = []

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        self.captured_frames.append(X.copy())
        return np.array([self.output_value], dtype=float)


def _build_fake_manager(
    versions: Dict[str, tuple[str, Any, Dict[str, str]]],
    active_version_ref: Dict[str, Optional[str]],
    fail_flag: Optional[Dict[str, bool]] = None,
) -> ModelManager:
    """Construct a ModelManager backed by an in-memory registry stub."""

    class FakeClient:
        def __init__(self, _uri: str) -> None:
            pass

        def get_model_version_by_alias(self, name: str, alias: str) -> SimpleNamespace:
            if fail_flag and fail_flag.get("enabled"):
                raise RuntimeError("Simulated MLflow Registry outage")
            ver = active_version_ref.get("version")
            if ver is None or ver not in versions:
                raise RuntimeError(f"Alias '{alias}' not found for model '{name}'")
            run_id, _model, tags = versions[ver]
            return SimpleNamespace(version=ver, run_id=run_id, tags=tags)

    def fake_loader(version_uri: str) -> Any:
        if fail_flag and fail_flag.get("enabled"):
            raise RuntimeError("Simulated artifact load failure")
        ver = version_uri.rsplit("/", 1)[-1]
        return versions[ver][1]

    return ModelManager(
        tracking_uri="sqlite:///test_isolated.db",
        model_name="house-price-lasso",
        alias="champion",
        loader_fn=fake_loader,
        client_factory=FakeClient,
    )


def _extract_counter_value(metrics_text: str, metric_name: str, label_fragment: str) -> float:
    """Parse a Prometheus counter sample matching a label substring."""
    pattern = re.compile(
        rf"^{re.escape(metric_name)}\{{[^}}]*{re.escape(label_fragment)}[^}}]*\}}\s+([0-9eE+\-\.]+)$",
        re.MULTILINE,
    )
    matches = pattern.findall(metrics_text)
    return sum(float(m) for m in matches)


@pytest.fixture(autouse=True)
def _restore_mlflow_tracking_uri():
    """Prevent tests from leaking changes to MLflow's global tracking URI."""
    previous_uri = mlflow.get_tracking_uri()
    try:
        yield
    finally:
        mlflow.set_tracking_uri(previous_uri)


def test_health_ready_returns_200_with_metadata() -> None:
    model_v1 = RecordingModel(208500.55)
    manager = _build_fake_manager(
        versions={
            "1": (
                "run-v1-abc",
                model_v1,
                {"quality_gate_status": "PASSED", "promoted_at_utc": "2026-12-16T10:00:00+00:00"},
            )
        },
        active_version_ref={"version": "1"},
    )
    app = create_app(model_manager=manager)

    with TestClient(app) as client:
        response = client.get("/health")

    assert response.status_code == 200
    assert "X-Request-ID" in response.headers
    body = response.json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True
    assert body["model_name"] == "house-price-lasso"
    assert body["model_alias"] == "champion"
    assert body["model_version"] == "1"
    assert body["run_id"] == "run-v1-abc"
    assert body["quality_gate_status"] == "PASSED"
    assert body["last_error"] is None


def test_root_returns_service_info_and_links() -> None:
    model_v1 = RecordingModel(208500.55)
    manager = _build_fake_manager(
        versions={"1": ("run-v1-abc", model_v1, {"quality_gate_status": "PASSED"})},
        active_version_ref={"version": "1"},
    )
    app = create_app(model_manager=manager)

    with TestClient(app) as client:
        response = client.get("/")

    assert response.status_code == 200
    body = response.json()
    assert body["service"] == "House Price Prediction API"
    assert body["status"] == "ok"
    assert body["model_alias"] == "champion"
    assert body["model_version"] == "1"
    assert body["endpoints"]["docs"] == "/docs"
    assert body["endpoints"]["health"] == "/health"


def test_health_degraded_returns_503_when_startup_load_fails() -> None:
    manager = _build_fake_manager(
        versions={},
        active_version_ref={"version": None},
        fail_flag={"enabled": True},
    )
    app = create_app(model_manager=manager)

    with TestClient(app) as client:
        health_resp = client.get("/health")
        predict_resp = client.post("/predict", json=EXAMPLE_HOUSE_FEATURES)

    assert health_resp.status_code == 503
    health_body = health_resp.json()
    assert health_body["status"] == "degraded"
    assert health_body["model_loaded"] is False
    assert health_body["model_version"] is None
    assert "Simulated MLflow Registry outage" in health_body["last_error"]

    assert predict_resp.status_code == 503
    assert predict_resp.json()["error"] == "model_unavailable"


def test_predict_full_payload_aligns_schema_and_float64_dtypes() -> None:
    model_v1 = RecordingModel(208500.554)
    manager = _build_fake_manager(
        versions={"1": ("run-v1", model_v1, {"quality_gate_status": "PASSED"})},
        active_version_ref={"version": "1"},
    )
    app = create_app(model_manager=manager)

    with TestClient(app) as client:
        response = client.post("/predict", json=EXAMPLE_HOUSE_FEATURES)

    assert response.status_code == 200
    body = response.json()
    assert body["predicted_sale_price"] == 208500.55
    assert body["currency"] == "USD"
    assert body["model_name"] == "house-price-lasso"
    assert body["model_version"] == "1"
    assert body["model_alias"] == "champion"
    assert body["run_id"] == "run-v1"
    assert body["request_id"] == response.headers["X-Request-ID"]

    assert len(model_v1.captured_frames) == 1
    df = model_v1.captured_frames[0]
    assert df.shape == (1, 79)
    assert list(df.columns) == list(ALL_RAW_FEATURES)
    assert "Id" not in df.columns
    assert "SalePrice" not in df.columns
    assert df["MSSubClass"].iloc[0] == "60"
    for col in ("LotFrontage", "1stFlrSF", "2ndFlrSF", "3SsnPorch", "GarageYrBlt", "MoSold"):
        assert df[col].dtype == np.float64


def test_predict_partial_payload_normalizes_subclass_and_nulls() -> None:
    model_v1 = RecordingModel(165000.0)
    manager = _build_fake_manager(
        versions={"1": ("run-v1", model_v1, {"quality_gate_status": "PASSED"})},
        active_version_ref={"version": "1"},
    )
    app = create_app(model_manager=manager)

    partial_payload = {
        "MSSubClass": "60.0",
        "GrLivArea": 1500,
        "GarageYrBlt": None,
    }
    with TestClient(app) as client:
        response = client.post("/predict", json=partial_payload)

    assert response.status_code == 200
    df = model_v1.captured_frames[0]
    assert df["MSSubClass"].iloc[0] == "60"
    assert df["GrLivArea"].iloc[0] == 1500.0
    assert df["GrLivArea"].dtype == np.float64
    assert df["GarageYrBlt"].dtype == np.float64
    assert pd.isna(df["GarageYrBlt"].iloc[0])
    assert df["LotFrontage"].dtype == np.float64
    assert pd.isna(df["LotFrontage"].iloc[0])


def test_predict_rejects_forbidden_extra_fields_with_hints() -> None:
    model_v1 = RecordingModel(180000.0)
    manager = _build_fake_manager(
        versions={"1": ("run-v1", model_v1, {"quality_gate_status": "PASSED"})},
        active_version_ref={"version": "1"},
    )
    app = create_app(model_manager=manager)

    bad_payload = {
        **EXAMPLE_HOUSE_FEATURES,
        "Id": 1461,
        "SalePrice": 200000,
        "UnknownFeature": "abc",
    }
    with TestClient(app) as client:
        response = client.post("/predict", json=bad_payload)

    assert response.status_code == 422
    body = response.json()
    assert body["error"] == "forbidden_extra_fields"
    assert set(body["forbidden_fields"]) == {"Id", "SalePrice", "UnknownFeature"}
    joined_hints = " ".join(body["hints"])
    assert "Id" in joined_hints
    assert "SalePrice" in joined_hints
    assert "UnknownFeature" in joined_hints


def test_predict_rejects_invalid_domain_ranges_and_bool_subclass() -> None:
    model_v1 = RecordingModel(180000.0)
    manager = _build_fake_manager(
        versions={"1": ("run-v1", model_v1, {"quality_gate_status": "PASSED"})},
        active_version_ref={"version": "1"},
    )
    app = create_app(model_manager=manager)

    bad_payload = {
        "OverallQual": 15,
        "MoSold": 13,
        "LotArea": -100,
        "MSSubClass": True,
    }
    with TestClient(app) as client:
        response = client.post("/predict", json=bad_payload)

    assert response.status_code == 422
    assert response.json()["error"] == "validation_error"


@pytest.mark.parametrize("bad_value", [float("nan"), float("inf"), 0.0, -5000.0])
def test_predict_returns_500_on_invalid_model_output(bad_value: float) -> None:
    bad_model = RecordingModel(bad_value)
    manager = _build_fake_manager(
        versions={"1": ("run-v1", bad_model, {"quality_gate_status": "PASSED"})},
        active_version_ref={"version": "1"},
    )
    app = create_app(model_manager=manager)

    with TestClient(app) as client:
        response = client.post("/predict", json=EXAMPLE_HOUSE_FEATURES)

    assert response.status_code == 500
    assert response.json()["error"] == "prediction_integrity_error"


def test_metrics_endpoint_exposes_prometheus_series_and_increments() -> None:
    model_v1 = RecordingModel(195000.0)
    manager = _build_fake_manager(
        versions={"1": ("run-v1", model_v1, {"quality_gate_status": "PASSED"})},
        active_version_ref={"version": "1"},
    )
    app = create_app(model_manager=manager)

    with TestClient(app) as client:
        before_resp = client.get("/metrics")
        assert before_resp.status_code == 200
        assert before_resp.headers["content-type"].startswith("text/plain")
        before_preds = _extract_counter_value(
            before_resp.text, "model_predictions_total", 'status="success"'
        )

        pred_resp = client.post("/predict", json=EXAMPLE_HOUSE_FEATURES)
        assert pred_resp.status_code == 200

        after_resp = client.get("/metrics")
        assert after_resp.status_code == 200
        after_preds = _extract_counter_value(
            after_resp.text, "model_predictions_total", 'status="success"'
        )

    assert after_preds == before_preds + 1.0
    for expected_metric in (
        "http_requests_total",
        "http_request_duration_seconds",
        "model_predictions_total",
        "model_prediction_value_usd",
        "model_loaded",
        "model_info",
        "model_reload_total",
    ):
        assert expected_metric in after_resp.text


def test_admin_reload_auth_matrix_and_hot_swap(monkeypatch: pytest.MonkeyPatch) -> None:
    active_ref: Dict[str, Optional[str]] = {"version": "1"}
    manager = _build_fake_manager(
        versions={
            "1": ("run-v1", RecordingModel(150000.0), {"quality_gate_status": "PASSED"}),
            "2": ("run-v2", RecordingModel(225000.0), {"quality_gate_status": "PASSED"}),
        },
        active_version_ref=active_ref,
    )
    app = create_app(model_manager=manager)

    with TestClient(app) as client:
        # Unconfigured server token -> 503
        monkeypatch.delenv("ADMIN_TOKEN", raising=False)
        resp_unconfigured = client.post("/admin/reload")
        assert resp_unconfigured.status_code == 503
        assert resp_unconfigured.json()["error"] == "admin_token_unconfigured"

        # Configured token tests
        monkeypatch.setenv("ADMIN_TOKEN", "super-secret-test-token")

        resp_missing = client.post("/admin/reload")
        assert resp_missing.status_code == 401
        assert resp_missing.json()["error"] == "missing_admin_token"

        resp_wrong = client.post("/admin/reload", headers={"X-Admin-Token": "wrong-token"})
        assert resp_wrong.status_code == 403
        assert resp_wrong.json()["error"] == "invalid_admin_token"

        # Switch alias to v2 and trigger authorized reload -> 200
        active_ref["version"] = "2"
        resp_ok = client.post(
            "/admin/reload", headers={"X-Admin-Token": "super-secret-test-token"}
        )
        assert resp_ok.status_code == 200
        reload_body = resp_ok.json()
        assert reload_body["status"] == "reloaded"
        assert reload_body["previous_version"] == "1"
        assert reload_body["model_version"] == "2"
        assert reload_body["run_id"] == "run-v2"

        health_after = client.get("/health")
        assert health_after.status_code == 200
        assert health_after.json()["model_version"] == "2"

        pred_after = client.post("/predict", json=EXAMPLE_HOUSE_FEATURES)
        assert pred_after.status_code == 200
        assert pred_after.json()["predicted_sale_price"] == 225000.0
        assert pred_after.json()["model_version"] == "2"


def test_admin_reload_failure_preserves_last_known_good_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fail_flag = {"enabled": False}
    manager = _build_fake_manager(
        versions={
            "1": ("run-v1", RecordingModel(175000.0), {"quality_gate_status": "PASSED"})
        },
        active_version_ref={"version": "1"},
        fail_flag=fail_flag,
    )
    app = create_app(model_manager=manager)
    monkeypatch.setenv("ADMIN_TOKEN", "valid-token")

    with TestClient(app) as client:
        assert client.get("/health").json()["model_version"] == "1"

        fail_flag["enabled"] = True
        reload_resp = client.post("/admin/reload", headers={"X-Admin-Token": "valid-token"})
        assert reload_resp.status_code == 503
        assert reload_resp.json()["error"] == "model_reload_failed"

        # Active model v1 must still serve traffic cleanly
        health_resp = client.get("/health")
        assert health_resp.status_code == 200
        assert health_resp.json()["model_loaded"] is True
        assert health_resp.json()["model_version"] == "1"
        assert "Simulated MLflow Registry outage" in health_resp.json()["last_error"]

        pred_resp = client.post("/predict", json=EXAMPLE_HOUSE_FEATURES)
        assert pred_resp.status_code == 200
        assert pred_resp.json()["predicted_sale_price"] == 175000.0


def test_model_manager_tracks_live_alias_switch_in_isolated_registry(tmp_path: Path) -> None:
    db_uri = f"sqlite:///{(tmp_path / 'api_test_mlflow.db').as_posix()}"
    artifact_uri = (tmp_path / "mlruns").as_uri()
    model_name = "test-api-house-price-lasso"

    mlflow.set_tracking_uri(db_uri)
    client = MlflowClient(tracking_uri=db_uri)
    client.create_experiment("test-api-registry-exp", artifact_location=artifact_uri)
    mlflow.set_experiment("test-api-registry-exp")

    with mlflow.start_run(run_name="v1-run") as r1:
        mlflow.sklearn.log_model(
            DummyRegressor(strategy="constant", constant=150000.0).fit([[0]], [150000.0]),
            artifact_path="model",
        )
        mv1 = mlflow.register_model(f"runs:/{r1.info.run_id}/model", model_name)
    client.set_model_version_tag(model_name, str(mv1.version), "quality_gate_status", "PASSED")
    client.set_registered_model_alias(model_name, "champion", str(mv1.version))

    with mlflow.start_run(run_name="v2-run") as r2:
        mlflow.sklearn.log_model(
            DummyRegressor(strategy="constant", constant=225000.0).fit([[0]], [225000.0]),
            artifact_path="model",
        )
        mv2 = mlflow.register_model(f"runs:/{r2.info.run_id}/model", model_name)
    client.set_model_version_tag(model_name, str(mv2.version), "quality_gate_status", "PASSED")
    client.set_registered_model_alias(model_name, "challenger", str(mv2.version))

    manager = ModelManager(tracking_uri=db_uri, model_name=model_name, alias="champion")

    # Initial load -> v1
    prev0, meta1 = manager.reload()
    assert prev0 is None
    assert meta1.model_version == "1"
    pred1, _ = manager.predict(EXAMPLE_HOUSE_FEATURES)
    assert pred1 == 150000.0

    # Promote v2 -> reload -> v2
    client.set_registered_model_alias(model_name, "champion", str(mv2.version))
    prev1, meta2 = manager.reload()
    assert prev1 == "1"
    assert meta2.model_version == "2"
    pred2, _ = manager.predict(EXAMPLE_HOUSE_FEATURES)
    assert pred2 == 225000.0

    # Rollback to v1 -> reload -> v1
    client.set_registered_model_alias(model_name, "champion", str(mv1.version))
    prev2, meta3 = manager.reload()
    assert prev2 == "2"
    assert meta3.model_version == "1"
    pred3, _ = manager.predict(EXAMPLE_HOUSE_FEATURES)
    assert pred3 == 150000.0


def test_redact_tracking_uri_strips_credentials() -> None:
    assert (
        redact_tracking_uri("postgresql://mlflow_user:s3cr3t@db.internal:5432/mlflow")
        == "postgresql://***@db.internal:5432/mlflow"
    )
    assert redact_tracking_uri("sqlite:///mlflow.db") == "sqlite:///mlflow.db"