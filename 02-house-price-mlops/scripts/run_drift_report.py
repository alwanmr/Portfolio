"""
CLI runner to generate statistical data drift reports and visualizations.

Runs a 3-way validation protocol against X_train (reference, 1,022 rows):
  1. normal_iid : X_train vs X_test holdout (219 rows)   — false-positive floor check
  2. normal     : X_train vs Kaggle test.csv (1,459 rows) — real-world unlabeled baseline
  3. drifted    : X_train vs synthetic shifted test.csv   — sensitivity & specificity check

Usage:
  python -m scripts.run_drift_report
  python -m scripts.run_drift_report --skip-prediction-drift --no-plots
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import joblib
import numpy as np

from src.config import ALL_RAW_FEATURES, MODEL_ARTIFACT_PATH
from src.data import load_raw_test_data, load_raw_train_data, make_deterministic_splits
from src.drift import (
    CONTROL_FEATURES,
    INJECTED_DRIFT_FEATURES,
    evaluate_dataset_drift,
    generate_drifted_dataset,
    load_drift_config,
    plot_drifted_feature_distributions,
    plot_top_psi_comparison,
    render_comparison_summary_markdown,
    write_drift_report_files,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run statistical data drift analysis (PSI, KS, Chi-Square, BH-FDR)."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Override output directory for drift reports (default: config.yaml).",
    )
    parser.add_argument(
        "--skip-prediction-drift",
        action="store_true",
        help="Disable optional SalePrice prediction distribution drift check.",
    )
    parser.add_argument(
        "--no-plots",
        action="store_true",
        help="Skip generating PNG visualization charts.",
    )
    parser.add_argument(
        "--check-scenario",
        type=str,
        choices=["normal_iid", "normal", "drifted"],
        default=None,
        help="Optional scenario to evaluate for CI exit code (1 if DRIFT_DETECTED, else 0).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_drift_config()
    output_dir = args.output_dir or cfg.reports_dir
    figures_dir = (output_dir / "figures") if args.output_dir else cfg.figures_dir
    use_pred_drift = cfg.include_prediction_drift and (not args.skip_prediction_drift)

    print("=== STATISTICAL DATA DRIFT ANALYSIS ===")
    raw_train = load_raw_train_data()
    splits = make_deterministic_splits(
        raw_train,
        random_state=cfg.random_seed,
        save_processed=False,
    )
    X_ref = splits.X_train
    X_holdout = splits.X_test
    X_normal, _ = load_raw_test_data()
    X_drifted = generate_drifted_dataset(X_normal, seed=cfg.random_seed)

    print(
        f"Reference X_train   : {X_ref.shape}\n"
        f"Normal IID Holdout  : {X_holdout.shape}\n"
        f"Normal test.csv     : {X_normal.shape}\n"
        f"Drifted test.csv    : {X_drifted.shape} (seed={cfg.random_seed})"
    )

    predictor_fn = None
    ref_preds = None
    normal_preds = None
    drifted_preds = None
    if use_pred_drift and MODEL_ARTIFACT_PATH.exists():
        pipeline = joblib.load(MODEL_ARTIFACT_PATH)
        predictor_fn = pipeline.predict
        ref_preds = np.asarray(predictor_fn(X_ref[ALL_RAW_FEATURES]), dtype=float)
        normal_preds = np.asarray(predictor_fn(X_normal[ALL_RAW_FEATURES]), dtype=float)
        drifted_preds = np.asarray(predictor_fn(X_drifted[ALL_RAW_FEATURES]), dtype=float)
        print(f"Prediction drift    : ENABLED ({MODEL_ARTIFACT_PATH.name})")
    elif use_pred_drift:
        print(f"Prediction drift    : SKIPPED ({MODEL_ARTIFACT_PATH} not found)")
        use_pred_drift = False
    else:
        print("Prediction drift    : DISABLED (--skip-prediction-drift)")

    report_iid = evaluate_dataset_drift(
        reference_df=X_ref,
        comparison_df=X_holdout,
        scenario_name="normal_iid",
        reference_name="train.csv (X_train, 70% split)",
        comparison_name="train.csv (X_test holdout, 15% split)",
        config=cfg,
        include_prediction_drift=use_pred_drift,
        predictor_fn=predictor_fn,
    )
    report_normal = evaluate_dataset_drift(
        reference_df=X_ref,
        comparison_df=X_normal,
        scenario_name="normal",
        reference_name="train.csv (X_train, 70% split)",
        comparison_name="data/raw/test.csv (unlabeled Kaggle test)",
        config=cfg,
        include_prediction_drift=use_pred_drift,
        predictor_fn=predictor_fn,
    )
    report_drifted = evaluate_dataset_drift(
        reference_df=X_ref,
        comparison_df=X_drifted,
        scenario_name="drifted",
        reference_name="train.csv (X_train, 70% split)",
        comparison_name=f"synthetic drifted test.csv (seed={cfg.random_seed})",
        config=cfg,
        include_prediction_drift=use_pred_drift,
        predictor_fn=predictor_fn,
    )

    write_drift_report_files(report_iid, output_dir, "drift_report_normal_iid")
    write_drift_report_files(report_normal, output_dir, "drift_report_normal")
    write_drift_report_files(report_drifted, output_dir, "drift_report_drifted")

    summary_md = render_comparison_summary_markdown(
        normal_iid_report=report_iid,
        normal_report=report_normal,
        drifted_report=report_drifted,
    )
    summary_path = output_dir / "drift_comparison_summary.md"
    summary_path.write_text(summary_md, encoding="utf-8")

    if not args.no_plots:
        plot_top_psi_comparison(
            normal_iid_report=report_iid,
            normal_report=report_normal,
            drifted_report=report_drifted,
            output_path=figures_dir / "top_psi_comparison.png",
            top_n=15,
        )
        plot_drifted_feature_distributions(
            reference_df=X_ref,
            normal_df=X_normal,
            drifted_df=X_drifted,
            output_path=figures_dir / "drifted_feature_distributions.png",
            ref_preds=ref_preds,
            normal_preds=normal_preds,
            drifted_preds=drifted_preds,
        )

    print("\n--- SCENARIO SUMMARY ---")
    for label, rep in [
        ("normal_iid", report_iid),
        ("normal    ", report_normal),
        ("drifted   ", report_drifted),
    ]:
        s = rep["summary"]
        pred_note = ""
        if rep.get("prediction_drift"):
            pd_info = rep["prediction_drift"]
            pred_note = f" | Pred USD median=${pd_info['comp_median']:,.0f} (PSI={pd_info['psi']:.4f})"
        print(
            f"[{label}] status={s['dataset_status']:<14} | "
            f"sig={s['significant_drift_count']:2d} | mod={s['moderate_drift_count']:2d} | "
            f"none={s['no_drift_count']:2d} | fdr_sig={s['stat_significant_fdr_count']:2d}{pred_note}"
        )

    drift_map = {r["feature"]: r for r in report_drifted["features"]}
    print("\n--- INJECTED FEATURE SENSITIVITY (drifted) ---")
    for feat in INJECTED_DRIFT_FEATURES:
        row = drift_map[feat]
        print(f"  {feat:<14} PSI={row['psi']:.4f} | {row['drift_status']:<17} | q={row['q_value']}")

    print("\n--- CONTROL FEATURE SPECIFICITY (drifted) ---")
    for feat in CONTROL_FEATURES:
        row = drift_map[feat]
        print(f"  {feat:<14} PSI={row['psi']:.4f} | {row['drift_status']:<17} | q={row['q_value']}")

    print(f"\n[OK] Reports written to: {output_dir}")
    if not args.no_plots:
        print(f"[OK] Figures written to: {figures_dir}")

    if args.check_scenario is not None:
        scenario_reports = {
            "normal_iid": report_iid,
            "normal": report_normal,
            "drifted": report_drifted,
        }
        selected_status = scenario_reports[args.check_scenario]["summary"]["dataset_status"]
        exit_code = 1 if selected_status == "DRIFT_DETECTED" else 0
        print(
            f"[EXIT_CHECK] scenario={args.check_scenario} "
            f"status={selected_status} exit_code={exit_code}"
        )
        sys.exit(exit_code)


if __name__ == "__main__":
    main()