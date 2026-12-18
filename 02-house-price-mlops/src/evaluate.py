"""
USD-scale regression metrics (MAE, RMSE, R2, MAPE), inference integrity checks,
calibrated quality-gate verification (QG-01..QG-05), and MLflow payload helpers.
"""

from typing import Any, Dict, List
import numpy as np
from sklearn.metrics import (
    mean_absolute_error,
    mean_absolute_percentage_error,
    r2_score,
    root_mean_squared_error,
)

from src.config import QUALITY_GATES


def compute_regression_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> Dict[str, float]:
    """Compute standardized USD-scale metrics: MAE, RMSE, R2, and MAPE."""
    y_true_arr = np.asarray(y_true, dtype=float)
    y_pred_arr = np.asarray(y_pred, dtype=float)

    return {
        "mae": float(mean_absolute_error(y_true_arr, y_pred_arr)),
        "rmse": float(root_mean_squared_error(y_true_arr, y_pred_arr)),
        "r2": float(r2_score(y_true_arr, y_pred_arr)),
        "mape": float(mean_absolute_percentage_error(y_true_arr, y_pred_arr)),
    }


def check_inference_integrity(predictions: np.ndarray) -> Dict[str, Any]:
    """Verify predictions are 100% finite and strictly positive (> $0)."""
    preds = np.asarray(predictions, dtype=float)
    total = int(preds.size)
    finite_count = int(np.isfinite(preds).sum())
    positive_count = int((preds > 0.0).sum())
    valid_count = int((np.isfinite(preds) & (preds > 0.0)).sum())
    integrity_ratio = float(valid_count / total) if total > 0 else 0.0

    return {
        "total_predictions": total,
        "finite_count": finite_count,
        "positive_count": positive_count,
        "valid_count": valid_count,
        "integrity_ratio": integrity_ratio,
        "min_prediction": float(np.nanmin(preds)) if total > 0 else float("nan"),
        "median_prediction": float(np.nanmedian(preds)) if total > 0 else float("nan"),
        "max_prediction": float(np.nanmax(preds)) if total > 0 else float("nan"),
    }


def evaluate_quality_gates(
    summary_metrics: Dict[str, float],
    gates: Dict[str, Dict[str, Any]] = QUALITY_GATES,
) -> Dict[str, Any]:
    """Evaluate all calibrated quality gates (QG-01..QG-05) against observed metrics."""
    results: List[Dict[str, Any]] = []
    all_passed = True

    for gate_id, spec in gates.items():
        metric_name = spec["metric"]
        operator = spec["operator"]
        threshold = float(spec["threshold"])
        observed = float(summary_metrics[metric_name])

        if operator == "<=":
            passed = observed <= threshold
        elif operator == "<":
            passed = observed < threshold
        elif operator == ">=":
            passed = observed >= threshold
        elif operator == ">":
            passed = observed > threshold
        elif operator == "==":
            passed = bool(np.isclose(observed, threshold))
        else:
            raise ValueError(f"Unsupported quality gate operator: {operator}")

        if not passed:
            all_passed = False

        results.append(
            {
                "gate_id": gate_id,
                "metric": metric_name,
                "observed": observed,
                "operator": operator,
                "threshold": threshold,
                "passed": bool(passed),
                "description": spec["description"],
            }
        )

    return {
        "all_passed": all_passed,
        "gates": results,
    }


def build_mlflow_metrics_payload(
    train_metrics: Dict[str, float],
    val_metrics: Dict[str, float],
    test_metrics: Dict[str, float],
    integrity_report: Dict[str, Any],
) -> Dict[str, float]:
    """
    Flatten split metrics and integrity diagnostics into a single numeric dictionary
    compatible with both evaluate_quality_gates() and mlflow.log_metrics().
    """
    val_overfit_gap_mae = float(val_metrics["mae"] - train_metrics["mae"])

    return {
        "train_mae": float(train_metrics["mae"]),
        "train_rmse": float(train_metrics["rmse"]),
        "train_r2": float(train_metrics["r2"]),
        "train_mape": float(train_metrics["mape"]),
        "val_mae": float(val_metrics["mae"]),
        "val_rmse": float(val_metrics["rmse"]),
        "val_r2": float(val_metrics["r2"]),
        "val_mape": float(val_metrics["mape"]),
        "val_overfit_gap_mae": val_overfit_gap_mae,
        "test_mae": float(test_metrics["mae"]),
        "test_rmse": float(test_metrics["rmse"]),
        "test_r2": float(test_metrics["r2"]),
        "test_mape": float(test_metrics["mape"]),
        "inference_integrity": float(integrity_report["integrity_ratio"]),
    }


def build_quality_gate_tags(
    gate_evaluation: Dict[str, Any],
    pipeline_stage: str = "mlflow-integration",
) -> Dict[str, str]:
    """Convert quality-gate evaluation results into string tags for MLflow Tracking."""
    all_passed = bool(gate_evaluation["all_passed"])
    failed_gates = [
        gate["gate_id"] for gate in gate_evaluation["gates"] if not gate["passed"]
    ]

    tags: Dict[str, str] = {
        "pipeline_stage": pipeline_stage,
        "quality_gate_status": "PASSED" if all_passed else "FAILED",
        "failed_gates": ",".join(failed_gates) if failed_gates else "none",
    }

    for gate in gate_evaluation["gates"]:
        tag_key = f"{gate['gate_id'].lower().replace('-', '_')}_{gate['metric']}"
        tags[tag_key] = "PASS" if gate["passed"] else "FAIL"

    return tags


def format_quality_gate_summary(gate_evaluation: Dict[str, Any]) -> str:
    """Format a human-readable quality-gate report for CLI logging."""
    lines = ["QUALITY GATE VERIFICATION (QG-01..QG-05)", "-" * 65]
    for gate in gate_evaluation["gates"]:
        status = "PASS" if gate["passed"] else "FAIL"
        lines.append(
            f"[{status}] {gate['gate_id']} | {gate['metric']}: "
            f"{gate['observed']:.4f} {gate['operator']} {gate['threshold']:.4f}"
        )
    lines.append("-" * 65)
    overall = "PASSED (Eligible for Registry)" if gate_evaluation["all_passed"] else "FAILED (Registry Blocked)"
    lines.append(f"OVERALL STATUS: {overall}")
    return "\n".join(lines)