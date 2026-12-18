"""
Deterministic HTTP traffic generator for validating Prometheus and Grafana.

Examples:
  python -m scripts.generate_traffic --count 80 --interval 0.15 --error-ratio 0.10
  python -m scripts.generate_traffic --count 40 --interval 0.15 --scenario luxury_shift --error-ratio 0.0
"""

from __future__ import annotations

import argparse
import statistics
import time
from typing import Any, Dict, List

import httpx
import numpy as np
import pandas as pd

from src.config import ID_COL, RAW_TEST_PATH, TARGET_COL


def _to_json_safe(value: Any) -> Any:
    """Convert pandas/NumPy scalars and missing values to JSON-safe Python types."""
    if pd.isna(value):
        return None
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    return value


def load_candidate_rows(scenario: str) -> List[tuple[Any, Dict[str, Any]]]:
    """Load and sanitize unlabeled Ames Housing rows matching the requested scenario."""
    if not RAW_TEST_PATH.exists():
        raise FileNotFoundError(f"Dataset not found at {RAW_TEST_PATH}.")

    df = pd.read_csv(RAW_TEST_PATH)
    if scenario == "luxury_shift":
        mask = (df["GrLivArea"].fillna(0) >= 2000) | (df["OverallQual"].fillna(0) >= 8)
        filtered = df.loc[mask]
        if len(filtered) == 0:
            raise ValueError("No rows matched luxury_shift criteria.")
        df = filtered

    rows: List[tuple[Any, Dict[str, Any]]] = []
    for _, row in df.iterrows():
        row_id = _to_json_safe(row[ID_COL]) if ID_COL in row.index else None
        payload: Dict[str, Any] = {}
        for col in df.columns:
            if col in (ID_COL, TARGET_COL):
                continue
            payload[col] = _to_json_safe(row[col])
        rows.append((row_id, payload))
    return rows


def run_traffic(
    base_url: str,
    count: int,
    interval: float,
    error_ratio: float,
    scenario: str,
    seed: int,
    timeout: float,
) -> None:
    if count <= 0:
        raise ValueError("--count must be greater than 0.")
    if not (0.0 <= error_ratio <= 1.0):
        raise ValueError("--error-ratio must be between 0.0 and 1.0.")

    rng = np.random.default_rng(seed)
    rows = load_candidate_rows(scenario=scenario)
    sampled_indices = rng.integers(0, len(rows), size=count)
    error_flags = rng.random(count) < error_ratio

    status_counts: Dict[str, int] = {}
    latencies_ms: List[float] = []
    predicted_prices: List[float] = []
    versions_seen: set[str] = set()

    print(
        f"=== TRAFFIC GENERATOR: {base_url} | count={count} | "
        f"scenario={scenario} | error_ratio={error_ratio:.2f} | seed={seed} ==="
    )

    with httpx.Client(base_url=base_url.rstrip("/"), timeout=timeout) as client:
        for i in range(count):
            row_id, base_payload = rows[int(sampled_indices[i])]
            if bool(error_flags[i]):
                payload = {**base_payload, "Id": row_id or 9999, "SalePrice": 200000}
            else:
                payload = base_payload

            t0 = time.perf_counter()
            try:
                resp = client.post("/predict", json=payload)
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                latencies_ms.append(elapsed_ms)
                code_key = str(resp.status_code)
                status_counts[code_key] = status_counts.get(code_key, 0) + 1

                if resp.status_code == 200:
                    body = resp.json()
                    predicted_prices.append(float(body["predicted_sale_price"]))
                    versions_seen.add(f"v{body['model_version']}@{body['model_alias']}")
            except httpx.HTTPError as exc:
                status_counts["network_error"] = status_counts.get("network_error", 0) + 1
                print(f"[WARN] Request {i + 1}/{count} failed: {exc}")

            if interval > 0 and i < count - 1:
                time.sleep(interval)

    print("--- SUMMARY ---")
    print(f"Status counts   : {status_counts}")
    print(f"Models observed : {sorted(versions_seen) if versions_seen else ['none']}")
    if latencies_ms:
        p50 = statistics.median(latencies_ms)
        p95 = float(np.percentile(latencies_ms, 95))
        print(f"Client latency  : p50={p50:.2f} ms | p95={p95:.2f} ms | max={max(latencies_ms):.2f} ms")
    if predicted_prices:
        print(
            f"Predicted USD   : min=${min(predicted_prices):,.2f} | "
            f"median=${statistics.median(predicted_prices):,.2f} | "
            f"max=${max(predicted_prices):,.2f}"
        )
    print("=== TRAFFIC GENERATION COMPLETE ===")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Send deterministic prediction traffic to the FastAPI serving layer."
    )
    parser.add_argument("--base-url", type=str, default="http://127.0.0.1:8000")
    parser.add_argument("--count", type=int, default=60)
    parser.add_argument("--interval", type=float, default=0.1)
    parser.add_argument("--error-ratio", type=float, default=0.10)
    parser.add_argument(
        "--scenario",
        type=str,
        choices=("normal", "luxury_shift"),
        default="normal",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--timeout", type=float, default=10.0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_traffic(
        base_url=args.base_url,
        count=args.count,
        interval=args.interval,
        error_ratio=args.error_ratio,
        scenario=args.scenario,
        seed=args.seed,
        timeout=args.timeout,
    )


if __name__ == "__main__":
    main()
