"""
End-to-end HTTP smoke test for the House Price Prediction FastAPI service.

Validates /health, /predict (using a real unlabeled Kaggle test.csv row),
strict 422 rejection of forbidden fields (Id, SalePrice), /metrics, and
optional /admin/reload authentication and hot-reload verification.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
import sys
from typing import Any, Dict, Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import httpx
import numpy as np
import pandas as pd

from src.config import ALL_RAW_FEATURES, RAW_TEST_PATH
from src.data import load_raw_test_data


def _to_json_value(value: Any) -> Any:
    """Convert pandas/numpy scalars and NaNs into strict RFC-8259 JSON values."""
    if value is None or pd.isna(value):
        return None
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, (float, np.floating)):
        fval = float(value)
        if not math.isfinite(fval):
            return None
        return int(fval) if fval.is_integer() else fval
    return value


def _build_payload_from_test_row(row_index: int) -> tuple[int, Dict[str, Any]]:
    """Load an unlabeled row from data/raw/test.csv and strip identifier metadata."""
    X_infer, infer_ids = load_raw_test_data(RAW_TEST_PATH)
    if not (0 <= row_index < len(X_infer)):
        raise ValueError(
            f"row_index={row_index} out of range for {len(X_infer)} rows in {RAW_TEST_PATH}."
        )
    row_id = int(infer_ids.iloc[row_index])
    row = X_infer.iloc[row_index]
    payload = {col: _to_json_value(row[col]) for col in ALL_RAW_FEATURES}
    return row_id, payload


def run_smoke_test(
    base_url: str,
    row_index: int = 0,
    timeout: float = 15.0,
    expected_version: Optional[str] = None,
    expected_alias: Optional[str] = None,
    test_auth: bool = False,
    admin_token: Optional[str] = None,
) -> None:
    """Execute smoke-test assertions against a running FastAPI server."""
    clean_url = base_url.rstrip("/")
    row_id, payload = _build_payload_from_test_row(row_index)

    print(f"=== SMOKE TEST: {clean_url} (test.csv row_index={row_index}, Id={row_id}) ===")

    with httpx.Client(base_url=clean_url, timeout=timeout) as client:
        # 1. Optional authorized /admin/reload first so subsequent checks reflect new alias
        if admin_token is not None:
            reload_resp = client.post(
                "/admin/reload", headers={"X-Admin-Token": admin_token}
            )
            assert reload_resp.status_code == 200, (
                f"/admin/reload failed: HTTP {reload_resp.status_code} | {reload_resp.text}"
            )
            rb = reload_resp.json()
            print(
                f"[PASS] POST /admin/reload (authorized) | "
                f"v{rb.get('previous_version')} -> v{rb['model_version']} (@{rb['model_alias']})"
            )

        # 2. Optional unauthorized /admin/reload checks (401 & 403)
        if test_auth:
            missing_resp = client.post("/admin/reload")
            assert missing_resp.status_code == 401, (
                "Expected HTTP 401 when X-Admin-Token is missing "
                f"(got {missing_resp.status_code}: {missing_resp.text}). "
                "Ensure ADMIN_TOKEN is configured on the running server."
            )
            wrong_resp = client.post(
                "/admin/reload", headers={"X-Admin-Token": "__invalid_smoke_token__"}
            )
            assert wrong_resp.status_code == 403, (
                f"Expected HTTP 403 for invalid X-Admin-Token "
                f"(got {wrong_resp.status_code}: {wrong_resp.text})."
            )
            print("[PASS] POST /admin/reload auth guards | missing=401, invalid=403")

        # 3. GET /health
        health_resp = client.get("/health")
        assert health_resp.status_code == 200, (
            f"/health failed: HTTP {health_resp.status_code} | {health_resp.text}"
        )
        hb = health_resp.json()
        assert hb["status"] == "ok" and hb["model_loaded"] is True
        if expected_version is not None:
            assert hb["model_version"] == str(expected_version), (
                f"Expected model_version={expected_version}, got {hb['model_version']}"
            )
        if expected_alias is not None:
            assert hb["model_alias"] == expected_alias, (
                f"Expected model_alias={expected_alias}, got {hb['model_alias']}"
            )
        print(
            f"[PASS] GET  /health | status={hb['status']} | "
            f"{hb['model_name']}@{hb['model_alias']} -> v{hb['model_version']} "
            f"(run_id={hb['run_id']})"
        )

        # 4. POST /predict (real unlabeled Kaggle row)
        pred_resp = client.post("/predict", json=payload)
        assert pred_resp.status_code == 200, (
            f"/predict failed: HTTP {pred_resp.status_code} | {pred_resp.text}"
        )
        pb = pred_resp.json()
        price = float(pb["predicted_sale_price"])
        assert math.isfinite(price) and price > 0.0, f"Invalid predicted price: {price}"
        assert pb["model_version"] == hb["model_version"]
        assert pb["currency"] == "USD"
        print(
            f"[PASS] POST /predict | Id={row_id} -> ${price:,.2f} USD "
            f"(v{pb['model_version']}, request_id={pb['request_id']})"
        )

        # 5. Strict schema check: reject Id & SalePrice with HTTP 422 and explicit hints
        bad_payload = {**payload, "Id": row_id, "SalePrice": 200000}
        bad_resp = client.post("/predict", json=bad_payload)
        assert bad_resp.status_code == 422, (
            f"Expected HTTP 422 for forbidden fields, got {bad_resp.status_code}"
        )
        bb = bad_resp.json()
        assert bb["error"] == "forbidden_extra_fields"
        assert {"Id", "SalePrice"}.issubset(set(bb.get("forbidden_fields") or []))
        print(
            f"[PASS] POST /predict (forbidden Id/SalePrice) | "
            f"HTTP 422 | forbidden_fields={bb['forbidden_fields']}"
        )

        # 6. GET /metrics
        metrics_resp = client.get("/metrics")
        assert metrics_resp.status_code == 200, (
            f"/metrics failed: HTTP {metrics_resp.status_code}"
        )
        assert metrics_resp.headers["content-type"].startswith("text/plain")
        for metric_name in (
            "http_requests_total",
            "http_request_duration_seconds",
            "model_predictions_total",
            "model_loaded",
            "model_info",
        ):
            assert metric_name in metrics_resp.text, (
                f"Missing Prometheus metric '{metric_name}' in /metrics output."
            )
        print("[PASS] GET  /metrics | Prometheus text exposition & core series verified")

    print("=== ALL SMOKE TEST CHECKS PASSED ===")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run HTTP smoke tests against the House Price Prediction FastAPI service."
    )
    parser.add_argument(
        "--base-url",
        type=str,
        default="http://127.0.0.1:8000",
        help="Target FastAPI base URL (default: http://127.0.0.1:8000).",
    )
    parser.add_argument(
        "--row-index",
        type=int,
        default=0,
        help="Row index from data/raw/test.csv to send to /predict (default: 0).",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=15.0,
        help="HTTP client timeout in seconds (default: 15.0).",
    )
    parser.add_argument(
        "--expected-version",
        type=str,
        default=None,
        help="Optional assertion on active MLflow model_version (e.g., 1 or 2).",
    )
    parser.add_argument(
        "--expected-alias",
        type=str,
        default=None,
        help="Optional assertion on active MLflow model_alias (e.g., champion).",
    )
    parser.add_argument(
        "--test-auth",
        action="store_true",
        help="Verify missing (401) and invalid (403) X-Admin-Token guards on /admin/reload.",
    )
    parser.add_argument(
        "--admin-token",
        type=str,
        default=None,
        help="If supplied, triggers authorized POST /admin/reload before verifying /health & /predict.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    try:
        run_smoke_test(
            base_url=args.base_url,
            row_index=args.row_index,
            timeout=args.timeout,
            expected_version=args.expected_version,
            expected_alias=args.expected_alias,
            test_auth=args.test_auth,
            admin_token=args.admin_token,
        )
    except Exception as exc:
        print(f"[FAIL] Smoke test failed: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()