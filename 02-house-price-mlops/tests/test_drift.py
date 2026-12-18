"""
Automated unit tests for statistical data drift detection (src/drift.py).
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

from src.drift import (
    DriftConfig,
    apply_benjamini_hochberg,
    compute_categorical_drift,
    compute_numeric_drift,
    evaluate_dataset_drift,
    generate_drifted_dataset,
    plot_drifted_feature_distributions,
    plot_top_psi_comparison,
    render_comparison_summary_markdown,
    write_drift_report_files,
)


def _make_config(tmp_path: Path) -> DriftConfig:
    return DriftConfig(
        reports_dir=tmp_path / "drift",
        figures_dir=tmp_path / "drift" / "figures",
        random_seed=42,
        n_bins=10,
        psi_epsilon=1e-4,
        zero_inflated_threshold=0.85,
        chi2_min_expected=5.0,
        alpha=0.05,
        psi_moderate=0.10,
        psi_significant=0.25,
        dataset_moderate_ratio=0.10,
        include_prediction_drift=False,
    )


def _make_synthetic_housing_df(n: int = 300, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        {
            "GrLivArea": rng.normal(1500.0, 280.0, size=n).clip(600.0, 3800.0),
            "1stFlrSF": rng.normal(1100.0, 220.0, size=n).clip(400.0, 2800.0),
            "TotalBsmtSF": rng.normal(1050.0, 240.0, size=n).clip(0.0, 2600.0),
            "LotFrontage": rng.normal(70.0, 15.0, size=n).clip(25.0, 150.0),
            "YearBuilt": rng.integers(1950, 2006, size=n),
            "YearRemodAdd": rng.integers(1975, 2008, size=n),
            "YrSold": rng.integers(2006, 2011, size=n),
            "OverallQual": rng.integers(4, 8, size=n),
            "LotArea": rng.normal(9500.0, 1800.0, size=n).clip(2000.0, 25000.0),
            "OverallCond": rng.integers(4, 8, size=n),
            "Neighborhood": rng.choice(
                ["NAmes", "CollgCr", "OldTown", "Edwards", "Somerst"],
                size=n,
                p=[0.30, 0.25, 0.20, 0.15, 0.10],
            ),
            "KitchenQual": rng.choice(["Fa", "TA", "Gd", "Ex"], size=n, p=[0.05, 0.55, 0.33, 0.07]),
            "SaleType": rng.choice(["WD", "New", "COD"], size=n, p=[0.85, 0.08, 0.07]),
            "MSZoning": rng.choice(["RL", "RM", "FV"], size=n, p=[0.75, 0.15, 0.10]),
            "CentralAir": rng.choice(["Y", "N"], size=n, p=[0.90, 0.10]),
            "Foundation": rng.choice(["PConc", "CBlock", "BrkTil"], size=n, p=[0.45, 0.45, 0.10]),
            "RoofStyle": rng.choice(["Gable", "Hip"], size=n, p=[0.78, 0.22]),
        }
    )


def test_identical_distributions_produce_zero_drift(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path)
    df = _make_synthetic_housing_df(n=250, seed=7)

    report = evaluate_dataset_drift(
        reference_df=df,
        comparison_df=df.copy(),
        scenario_name="identity",
        reference_name="ref",
        comparison_name="ref",
        config=cfg,
        numeric_features=["GrLivArea", "LotFrontage", "OverallQual"],
        categorical_features=["Neighborhood", "KitchenQual", "SaleType"],
    )

    assert report["summary"]["dataset_status"] == "NO_DRIFT"
    assert report["summary"]["significant_drift_count"] == 0
    assert report["summary"]["moderate_drift_count"] == 0
    for row in report["features"]:
        assert row["psi"] == pytest.approx(0.0, abs=1e-9)
        assert row["p_value"] == pytest.approx(1.0, abs=1e-9)
        assert row["q_value"] == pytest.approx(1.0, abs=1e-9)


def test_numeric_shift_detected_by_psi_and_ks(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path)
    rng = np.random.default_rng(1)
    ref = pd.Series(rng.normal(1500.0, 250.0, size=500))
    comp = ref * 1.40

    result = compute_numeric_drift("GrLivArea", ref, comp, cfg)
    assert result["drift_status"] == "SIGNIFICANT_DRIFT"
    assert result["psi"] >= 0.25
    assert result["statistic_value"] > 0.30
    assert result["p_value"] < 0.001
    assert result["binning_mode"] == "quantile"


def test_categorical_shift_and_unseen_category_handled_safely(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path)
    ref = pd.Series(["RL"] * 200 + ["RM"] * 100 + ["FV"] * 100)
    comp = pd.Series(["RL"] * 80 + ["RM"] * 120 + ["FV"] * 100 + ["BrandNewZone"] * 100)

    result = compute_categorical_drift("MSZoning", ref, comp, cfg)
    assert result["drift_status"] == "SIGNIFICANT_DRIFT"
    assert result["unseen_category_count"] == 1
    assert math.isfinite(result["psi"])
    assert 0.0 <= result["effect_size_value"] <= 1.0
    assert result["p_value"] < 0.001


def test_zero_inflated_and_missingness_shift_edge_cases(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path)
    ref = pd.Series([0.0] * 198 + [400.0, 500.0])
    comp = pd.Series([0.0] * 140 + [450.0] * 20 + [np.nan] * 40)

    result = compute_numeric_drift("PoolArea", ref, comp, cfg)
    assert result["binning_mode"] == "zero_inflated_binary"
    assert result["missing_rate_ref"] == pytest.approx(0.0)
    assert result["missing_rate_comp"] == pytest.approx(0.20)
    assert result["missing_rate_delta"] == pytest.approx(0.20)
    assert math.isfinite(result["psi"]) and result["psi"] > 0.25


def test_rare_category_pooling_triggers_other_rare_and_warning(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path)
    ref = pd.Series(["AllPub"] * 199 + ["NoSeWa"])
    comp = pd.Series(["AllPub"] * 198 + ["NoSeWa", "ELO"])

    result = compute_categorical_drift("Utilities", ref, comp, cfg)
    assert result["pooled_rare_categories"] >= 2
    assert result["low_power_warning"] is True
    assert math.isfinite(result["psi"])
    assert math.isfinite(result["p_value"])


def test_benjamini_hochberg_fdr_monotonicity_and_bounds() -> None:
    raw = [0.001, 0.02, 0.80, None, 0.015]
    adjusted = apply_benjamini_hochberg(raw)

    assert adjusted[3] is None
    non_null = [adjusted[0], adjusted[4], adjusted[1], adjusted[2]]
    assert all(0.0 <= q <= 1.0 for q in non_null)
    assert non_null == sorted(non_null)
    assert adjusted[0] == pytest.approx(0.004, abs=1e-9)
    assert adjusted[2] == pytest.approx(0.80, abs=1e-9)


def test_synthetic_drift_and_report_artifacts_end_to_end(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path)
    ref = _make_synthetic_housing_df(n=1000, seed=10)
    normal = _make_synthetic_housing_df(n=1000, seed=11)
    drifted = generate_drifted_dataset(normal, seed=42)

    # Control columns must remain byte-for-byte identical after drift injection
    control_cols = ("LotArea", "OverallCond", "MSZoning", "CentralAir", "Foundation", "RoofStyle")
    for ctrl in control_cols:
        pd.testing.assert_series_equal(normal[ctrl], drifted[ctrl])

    num_cols = [
        "GrLivArea", "1stFlrSF", "TotalBsmtSF", "LotFrontage",
        "YearBuilt", "YearRemodAdd", "OverallQual", "LotArea", "OverallCond",
    ]
    cat_cols = [
        "Neighborhood", "KitchenQual", "SaleType",
        "MSZoning", "CentralAir", "Foundation", "RoofStyle",
    ]

    rep_iid = evaluate_dataset_drift(ref, normal, "normal_iid", "ref", "iid", cfg, num_cols, cat_cols)
    rep_norm = evaluate_dataset_drift(ref, normal, "normal", "ref", "normal", cfg, num_cols, cat_cols)
    rep_drift = evaluate_dataset_drift(ref, drifted, "drifted", "ref", "drifted", cfg, num_cols, cat_cols)

    assert rep_drift["summary"]["dataset_status"] == "DRIFT_DETECTED"
    norm_map = {r["feature"]: r for r in rep_norm["features"]}
    drift_map = {r["feature"]: r for r in rep_drift["features"]}

    assert drift_map["GrLivArea"]["drift_status"] == "SIGNIFICANT_DRIFT"
    assert drift_map["Neighborhood"]["drift_status"] == "SIGNIFICANT_DRIFT"

    # Untouched control features must keep identical PSI & status between normal and drifted
    for ctrl in control_cols:
        assert drift_map[ctrl]["psi"] == pytest.approx(norm_map[ctrl]["psi"], abs=1e-12)
        assert drift_map[ctrl]["drift_status"] == norm_map[ctrl]["drift_status"]

    assert drift_map["LotArea"]["drift_status"] == "NO_DRIFT"

    json_path, md_path = write_drift_report_files(rep_drift, cfg.reports_dir, "drift_report_drifted")
    loaded = json.loads(json_path.read_text(encoding="utf-8"))
    assert loaded["scenario"] == "drifted"
    assert len(loaded["features"]) == len(num_cols) + len(cat_cols)
    assert len(md_path.read_text(encoding="utf-8")) > 200

    summary_md = render_comparison_summary_markdown(rep_iid, rep_norm, rep_drift)
    assert "DRIFT_DETECTED" in summary_md

    p1 = plot_top_psi_comparison(rep_iid, rep_norm, rep_drift, cfg.figures_dir / "top_psi.png", top_n=10)
    p2 = plot_drifted_feature_distributions(ref, normal, drifted, cfg.figures_dir / "dists.png")
    assert p1.exists() and p1.stat().st_size > 1000
    assert p2.exists() and p2.stat().st_size > 1000


@pytest.mark.parametrize(
    ("scenario", "expected_code"),
    [("normal", 0), ("drifted", 1)],
)
def test_drift_cli_check_scenario_exit_codes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    scenario: str,
    expected_code: int,
) -> None:
    """CLI --check-scenario must exit 0 for normal and 1 when DRIFT_DETECTED."""
    from scripts import run_drift_report

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_drift_report",
            "--output-dir",
            str(tmp_path),
            "--skip-prediction-drift",
            "--no-plots",
            "--check-scenario",
            scenario,
        ],
    )
    with pytest.raises(SystemExit) as exc_info:
        run_drift_report.main()

    assert exc_info.value.code == expected_code
    captured = capsys.readouterr().out
    assert f"[EXIT_CHECK] scenario={scenario}" in captured
    assert f"exit_code={expected_code}" in captured
    assert (tmp_path / "drift_comparison_summary.md").exists()