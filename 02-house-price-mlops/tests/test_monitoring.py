"""
Automated unit tests for operational monitoring, structured JSON logging,
Prometheus config/alerts, and Grafana provisioning artifacts.
"""

from __future__ import annotations

import io
import json
import logging
from pathlib import Path
import re
from types import SimpleNamespace
from typing import Any, Dict, List, Optional

from fastapi.testclient import TestClient
import numpy as np
import pandas as pd
import pytest
import yaml

from app.logging_config import JsonLogFormatter, request_id_ctx
from app.main import create_app
from app.model_loader import ModelManager
from app.schemas import EXAMPLE_HOUSE_FEATURES

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class _StubModel:
    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return np.array([215000.0], dtype=float)


def _make_manager() -> ModelManager:
    class _FakeClient:
        def __init__(self, _uri: str) -> None:
            pass

        def get_model_version_by_alias(self, name: str, alias: str) -> SimpleNamespace:
            return SimpleNamespace(
                version="1",
                run_id="run-monitoring-test",
                tags={"quality_gate_status": "PASSED"},
            )

    return ModelManager(
        tracking_uri="sqlite:///test_monitoring_isolated.db",
        model_name="house-price-lasso",
        alias="champion",
        loader_fn=lambda _uri: _StubModel(),
        client_factory=_FakeClient,
    )


def _extract_metric_total(metrics_text: str, metric_name: str) -> float:
    pattern = re.compile(rf"^{re.escape(metric_name)}(?:\{{[^}}]*\}})?\s+([0-9eE+\-\.]+)$", re.MULTILINE)
    return sum(float(val) for val in pattern.findall(metrics_text))


def test_json_formatter_emits_required_fields_and_request_id() -> None:
    stream = io.StringIO()
    handler = logging.StreamHandler(stream)
    handler.setFormatter(JsonLogFormatter())

    test_logger = logging.getLogger("monitoring.test.fields")
    test_logger.handlers = [handler]
    test_logger.setLevel(logging.INFO)
    test_logger.propagate = False

    token = request_id_ctx.set("req-12345")
    try:
        test_logger.info(
            "Prediction finished",
            extra={"event": "prediction_completed", "model_version": "1"},
        )
    finally:
        request_id_ctx.reset(token)

    parsed = json.loads(stream.getvalue().strip())
    for required_key in (
        "timestamp_utc",
        "level",
        "logger",
        "event",
        "service",
        "request_id",
        "message",
    ):
        assert required_key in parsed
    assert parsed["level"] == "INFO"
    assert parsed["event"] == "prediction_completed"
    assert parsed["service"] == "house-price-api"
    assert parsed["request_id"] == "req-12345"
    assert parsed["model_version"] == "1"


def test_json_formatter_redacts_secrets_and_uri_credentials(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    secret = "ultra-secret-admin-token-9876"
    monkeypatch.setenv("ADMIN_TOKEN", secret)

    stream = io.StringIO()
    handler = logging.StreamHandler(stream)
    handler.setFormatter(JsonLogFormatter())

    test_logger = logging.getLogger("monitoring.test.redaction")
    test_logger.handlers = [handler]
    test_logger.setLevel(logging.INFO)
    test_logger.propagate = False

    test_logger.warning(
        f"Failed calling http://alice:superpass@mlflow:5000 with Bearer abc.def.ghi and {secret}",
        extra={
            "event": "security_check",
            "x_admin_token": secret,
            "authorization": "Bearer xyz123",
            "nested": {"password": "pw", "safe_key": "ok"},
        },
    )

    raw_output = stream.getvalue()
    assert secret not in raw_output
    assert "superpass" not in raw_output
    assert "abc.def.ghi" not in raw_output
    assert "xyz123" not in raw_output

    parsed = json.loads(raw_output.strip())
    assert parsed["x_admin_token"] == "[REDACTED]"
    assert parsed["authorization"] == "[REDACTED]"
    assert parsed["nested"]["password"] == "[REDACTED]"
    assert parsed["nested"]["safe_key"] == "ok"
    assert "***:***@" in parsed["message"]


def test_predict_records_feature_histograms_and_json_logs() -> None:
    stream = io.StringIO()
    handler = logging.StreamHandler(stream)
    handler.setFormatter(JsonLogFormatter())

    app_logger = logging.getLogger("app.main")
    prev_handlers = list(app_logger.handlers)
    prev_level = app_logger.level
    prev_propagate = app_logger.propagate
    app_logger.handlers = [handler]
    app_logger.setLevel(logging.INFO)
    app_logger.propagate = False

    try:
        app = create_app(model_manager=_make_manager())
        with TestClient(app) as client:
            before_text = client.get("/metrics").text
            b_area = _extract_metric_total(before_text, "model_feature_gr_liv_area_sqft_count")
            b_bsmt = _extract_metric_total(before_text, "model_feature_total_bsmt_sf_count")
            b_qual = _extract_metric_total(before_text, "model_feature_overall_qual_count")

            resp = client.post(
                "/predict",
                json=EXAMPLE_HOUSE_FEATURES,
                headers={"X-Request-ID": "monitoring-req-predict"},
            )
            assert resp.status_code == 200

            after_text = client.get("/metrics").text
            assert _extract_metric_total(after_text, "model_feature_gr_liv_area_sqft_count") == b_area + 1.0
            assert _extract_metric_total(after_text, "model_feature_total_bsmt_sf_count") == b_bsmt + 1.0
            assert _extract_metric_total(after_text, "model_feature_overall_qual_count") == b_qual + 1.0
    finally:
        app_logger.handlers = prev_handlers
        app_logger.setLevel(prev_level)
        app_logger.propagate = prev_propagate

    log_lines = [json.loads(line) for line in stream.getvalue().splitlines() if line.strip()]
    pred_logs = [entry for entry in log_lines if entry.get("event") == "prediction_completed"]
    assert len(pred_logs) == 1
    assert pred_logs[0]["request_id"] == "monitoring-req-predict"
    assert pred_logs[0]["model_version"] == "1"
    assert pred_logs[0]["predicted_sale_price"] == 215000.0
    assert "GrLivArea" in pred_logs[0]["key_features"]


def test_admin_reload_unauthorized_never_logs_secret_token(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("ADMIN_TOKEN", "expected-test-token")
    attempted_token = "wrong-secret-token-attempt-999"

    stream = io.StringIO()
    handler = logging.StreamHandler(stream)
    handler.setFormatter(JsonLogFormatter())

    app_logger = logging.getLogger("app.main")
    prev_handlers = list(app_logger.handlers)
    prev_level = app_logger.level
    prev_propagate = app_logger.propagate
    app_logger.handlers = [handler]
    app_logger.setLevel(logging.INFO)
    app_logger.propagate = False

    try:
        app = create_app(model_manager=_make_manager())
        with TestClient(app) as client:
            resp = client.post("/admin/reload", headers={"X-Admin-Token": attempted_token})
            assert resp.status_code == 403
    finally:
        app_logger.handlers = prev_handlers
        app_logger.setLevel(prev_level)
        app_logger.propagate = prev_propagate

    raw_logs = stream.getvalue()
    assert attempted_token not in raw_logs
    assert "expected-test-token" not in raw_logs
    log_entries = [json.loads(line) for line in raw_logs.splitlines() if line.strip()]
    unauth = [e for e in log_entries if e.get("event") == "model_reload_unauthorized"]
    assert len(unauth) == 1
    assert unauth[0]["reason"] == "invalid_admin_token"


def test_prometheus_config_and_alert_rules_are_valid_yaml() -> None:
    prom_path = PROJECT_ROOT / "monitoring" / "prometheus" / "prometheus.yml"
    alerts_path = PROJECT_ROOT / "monitoring" / "prometheus" / "alert_rules.yml"

    prom_cfg = yaml.safe_load(prom_path.read_text(encoding="utf-8"))
    jobs = {job["job_name"]: job for job in prom_cfg["scrape_configs"]}
    assert "house-price-api" in jobs
    api_job = jobs["house-price-api"]
    assert api_job["metrics_path"] == "/metrics"
    assert "api:8000" in api_job["static_configs"][0]["targets"]
    assert "/etc/prometheus/alert_rules.yml" in prom_cfg["rule_files"]

    alerts_cfg = yaml.safe_load(alerts_path.read_text(encoding="utf-8"))
    rules = alerts_cfg["groups"][0]["rules"]
    rule_names = {r["alert"] for r in rules}
    assert {
        "HousePriceAPIDown",
        "HousePriceModelNotLoaded",
        "HousePriceHighErrorRate5xx",
        "HousePriceHighLatencyP95",
        "HousePriceReloadFailures",
    }.issubset(rule_names)
    reload_rule = next(r for r in rules if r["alert"] == "HousePriceReloadFailures")
    assert "status=~" in reload_rule["expr"]


def test_grafana_provisioning_and_dashboard_are_valid() -> None:
    ds_path = (
        PROJECT_ROOT / "monitoring" / "grafana" / "provisioning" / "datasources" / "prometheus.yml"
    )
    dash_prov_path = (
        PROJECT_ROOT / "monitoring" / "grafana" / "provisioning" / "dashboards" / "dashboards.yml"
    )
    dash_json_path = (
        PROJECT_ROOT / "monitoring" / "grafana" / "dashboards" / "house_price_overview.json"
    )

    ds_cfg = yaml.safe_load(ds_path.read_text(encoding="utf-8"))
    assert ds_cfg["datasources"][0]["uid"] == "prometheus"
    assert ds_cfg["datasources"][0]["url"] == "http://prometheus:9090"

    prov_cfg = yaml.safe_load(dash_prov_path.read_text(encoding="utf-8"))
    assert prov_cfg["providers"][0]["options"]["path"] == "/var/lib/grafana/dashboards"

    dashboard = json.loads(dash_json_path.read_text(encoding="utf-8"))
    assert dashboard["uid"] == "house-price-mlops-overview"
    data_panels = [p for p in dashboard["panels"] if p["type"] != "row"]
    assert len(data_panels) == 14
    for panel in data_panels:
        assert panel["datasource"]["uid"] == "prometheus"
        assert len(panel["targets"]) >= 1
