"""Verification and scientific-integrity tests for Phase 1 clinical pipeline."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_loader import DEFAULT_ZIP_PATH, PROCESSED_DIR, load_plausibility_limits, verify_archive_integrity
from src.data_quality import data_quality_report
from src.preprocessing import build_non_overlapping_paired_cohort


def test_raw_archive_integrity() -> None:
    res = verify_archive_integrity(DEFAULT_ZIP_PATH)
    assert res["official_match"] is True, "Raw archive SHA-256 mismatch!"
    assert res["uncompressed_size_mb"] > 800, "Unexpected CSV size!"
    print("[PASS] Raw archive intact and SHA-256 verified.")


def test_baseline_patient_uniqueness_and_plausibility() -> None:
    bl_path = PROCESSED_DIR / "diabetia_baseline_patients.parquet"
    assert bl_path.exists(), "Baseline parquet missing — run pipeline first."
    bl = pd.read_parquet(bl_path)

    # 1. Exact patient uniqueness (1 row = 1 active patient)
    assert len(bl) == 136_674, f"Expected 136,674 active patients, got {len(bl)}"
    assert bl["cx_curp"].is_unique, "Baseline cohort contains repeated patients!"

    # 2. Zero empty windows
    assert bl["careunit"].notna().all(), "Null careunit found in baseline cohort!"
    assert (bl["count_cx_w"] >= 1).all(), "Zero-visit row found in baseline cohort!"

    # 3. Physiological consistency SBP > DBP
    both_bp = bl["fn_ta_systolic_median"].notna() & bl["fn_ta_diastolic_median"].notna()
    assert (bl.loc[both_bp, "fn_ta_systolic_median"] > bl.loc[both_bp, "fn_ta_diastolic_median"]).all(), (
        "Found SBP <= DBP after plausibility cleaning!"
    )

    # 4. All variables satisfy official extreme bounds
    limits = load_plausibility_limits()
    dqr = data_quality_report(bl, limits_df=limits)
    plaus = dqr["plausibility_table"]
    assert int(plaus["n_implausible"].sum()) == 0, f"Residual implausible values:\n{plaus[plaus['n_implausible']>0]}"
    print("[PASS] Baseline cohort is patient-unique, active-only, and 100% plausibility-compliant.")


def test_privacy_hardened_csv_deliverables() -> None:
    for fname in [
        "diabetia_baseline_clean_deidentified.csv",
        "diabetia_hba1c_regression_deidentified.csv",
    ]:
        p = PROCESSED_DIR / fname
        assert p.exists(), f"Missing processed CSV deliverable: {p}"
        cols = set(pd.read_csv(p, nrows=5).columns)
        forbidden = {"cx_curp", "id", "birthdate", "first_cx", "last_cx"}
        assert cols.isdisjoint(forbidden), f"Sensitive columns leaked into {fname}: {cols & forbidden}"
    print("[PASS] Shareable CSV deliverables exclude raw identifiers and exact birth/visit dates.")


def test_results_and_figures_exist() -> None:
    res_path = PROJECT_ROOT / "reports" / "phase1_results.json"
    assert res_path.exists(), "Missing reports/phase1_results.json"
    data = json.loads(res_path.read_text(encoding="utf-8"))

    # Verify leakage-free HbA1c regression metrics are sensible and consistent
    simple_r2 = data["regression"]["simple_all_baseline"]["test_metrics"]["R2"]
    mult_r2 = data["regression"]["multiple_core"]["test_metrics"]["R2"]
    assert 0.15 < simple_r2 < 0.65, f"Unexpected simple R2: {simple_r2}"
    assert 0.15 < mult_r2 < 0.70, f"Unexpected multiple R2: {mult_r2}"
    assert data["regression"]["multiple_core"]["diagnostics"]["max_vif"] < 10.0, "Severe VIF detected!"

    # Verify all 9 figures generated and non-empty
    fig_dir = PROJECT_ROOT / "reports" / "figures"
    expected_figs = [
        "fig1_cohort_and_windows.png",
        "fig2_missingness_mechanisms.png",
        "fig3_clinical_histograms.png",
        "fig4_boxplots_by_t2d.png",
        "fig5_correlation_heatmap.png",
        "fig6_simple_regression.png",
        "fig7_multiple_regression.png",
        "fig8_kmeans_selection_pca.png",
        "fig9_kmeans_clinical_profiles.png",
    ]
    for fn in expected_figs:
        fp = fig_dir / fn
        assert fp.exists() and fp.stat().st_size > 20_000, f"Missing or empty figure: {fp}"
    print("[PASS] All numerical metrics verified and all 9 high-DPI figures exist.")


def test_executed_notebook_and_pdf_report() -> None:
    nb_path = PROJECT_ROOT / "notebooks" / "LatrecheKhalil_AI.ipynb"
    assert nb_path.exists(), f"Missing notebook: {nb_path}"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
    assert len(code_cells) >= 12, "Unexpectedly few code cells in notebook."
    n_images = 0
    for idx, cell in enumerate(code_cells, 1):
        assert cell.get("execution_count") is not None, f"Code cell {idx} was not executed!"
        for out in cell.get("outputs", []):
            assert out.get("output_type") != "error", f"Execution error in cell {idx}: {out.get('evalue')}"
            if "data" in out and "image/png" in out["data"]:
                n_images += 1
    assert n_images == 9, f"Expected 9 embedded PNG plots in executed notebook, found {n_images}"

    pdf_path = PROJECT_ROOT / "reports" / "final_report.pdf"
    assert pdf_path.exists() and pdf_path.stat().st_size > 500_000, "Missing or unexpectedly small PDF report!"
    print(f"[PASS] Executed notebook verified ({len(code_cells)}/{len(code_cells)} code cells, 0 errors, {n_images} plots) & PDF exists.")


def main() -> None:
    test_raw_archive_integrity()
    test_baseline_patient_uniqueness_and_plausibility()
    test_privacy_hardened_csv_deliverables()
    test_results_and_figures_exist()
    test_executed_notebook_and_pdf_report()
    print("\nALL PHASE 1 VERIFICATION TESTS PASSED.")


if __name__ == "__main__":
    main()
