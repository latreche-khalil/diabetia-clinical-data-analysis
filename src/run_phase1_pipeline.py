"""End-to-end Phase 1 reproducible runner for DiabetIA clinical analysis.

Generates:
  1. Compact processed baseline & HbA1c cohorts in `data/processed/`.
  2. All 9 analytical high-DPI figures in `reports/figures/`.
  3. Structured numerical audit & modeling outputs in `reports/phase1_results.json`.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.analysis import (
    plot_boxplots_by_t2d,
    plot_clinical_histograms,
    plot_cluster_clinical_profiles,
    plot_clustering_selection_and_pca,
    plot_correlation_heatmap,
    plot_missingness_mechanisms,
    plot_multiple_regression_diagnostics,
    plot_simple_regression,
    plot_window_and_patient_structure,
    run_chi_square_tests,
    run_correlation_tests,
    run_group_comparison_tests,
    run_paired_longitudinal_tests,
)
from src.data_loader import (
    DEFAULT_ZIP_PATH,
    audit_raw_schema_streaming,
    load_clinical_subset,
    load_data_dictionary,
    load_plausibility_limits,
    save_processed_datasets,
    verify_archive_integrity,
)
from src.data_quality import analyze_window_overlap, data_quality_report
from src.modeling import (
    compare_patient_grouped_vs_naive_cv,
    evaluate_kmeans_range,
    fit_final_kmeans,
    fit_multiple_linear_regression,
    fit_simple_linear_regression,
)
from src.preprocessing import (
    apply_plausibility_cleaning,
    build_baseline_patient_cohort,
    build_non_overlapping_paired_cohort,
    derive_clinical_features,
    filter_active_windows,
    prepare_clustering_cohort,
    prepare_hba1c_regression_cohort,
)

FIGURES_DIR = PROJECT_ROOT / "reports" / "figures"
RESULTS_JSON = PROJECT_ROOT / "reports" / "phase1_results.json"


def _df_to_records(df: pd.DataFrame) -> list[dict]:
    clean = df.copy()
    for col in clean.columns:
        if isinstance(clean[col].dtype, pd.CategoricalDtype):
            clean[col] = clean[col].astype(str)
    return json.loads(clean.to_json(orient="records"))


def main() -> None:
    t0 = time.time()
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    print("=== Phase 1 Clinical Data Analysis Pipeline (DiabetIA) ===")

    # 1. Integrity & Official Metadata
    integrity = verify_archive_integrity(DEFAULT_ZIP_PATH)
    print(f"[1/8] Archive verified: {integrity['uncompressed_size_mb']} MB | SHA-256 match={integrity['official_match']}")

    dict_df = load_data_dictionary()
    limits_df = load_plausibility_limits()
    group_counts = dict_df["Group_Clean"].value_counts().to_dict()

    # 2. Full 520-column streaming audit (exact counts across all 477,036 x 520)
    full_audit = audit_raw_schema_streaming(DEFAULT_ZIP_PATH)
    print(
        f"[2/8] Full streaming audit: {full_audit['n_rows']:,} rows x {full_audit['n_cols']} cols | "
        f"{full_audit['unique_patients']:,} patients | global missing={full_audit['global_missing_pct']}%"
    )

    # 3. Projected Phase 1 clinical subset & data quality report
    raw_df = load_clinical_subset(DEFAULT_ZIP_PATH)
    overlap_audit = analyze_window_overlap(raw_df)
    raw_dqr = data_quality_report(raw_df, limits_df=limits_df)
    print(f"[3/8] Loaded Phase 1 subset: {raw_df.shape} | warnings={len(raw_dqr['warnings'])}")

    # 4. Cleaning, feature derivation & baseline patient-unique cohort
    active_df, active_log = filter_active_windows(raw_df)
    active_feat_df = derive_clinical_features(active_df)
    active_clean_df, plaus_audit = apply_plausibility_cleaning(active_feat_df, limits_df)
    baseline_df = build_baseline_patient_cohort(active_clean_df)

    # Regression & clustering cohorts (all strictly patient-unique at baseline)
    hba1c_baseline_df, hba1c_flow = prepare_hba1c_regression_cohort(baseline_df)
    hba1c_multiwin_df, hba1c_mw_flow = prepare_hba1c_regression_cohort(active_clean_df)
    cluster_features = [
        "age_at_wx",
        "bmi_median",
        "fn_ta_systolic_median",
        "fn_ta_diastolic_median",
        "in_glucose_median",
    ]
    cluster_df, cluster_flow = prepare_clustering_cohort(baseline_df, cluster_features)

    # Save compact processed deliverables
    saved_paths = save_processed_datasets(baseline_df, hba1c_baseline_df)
    print(
        f"[4/8] Baseline patients={len(baseline_df):,} | HbA1c reg cohort={len(hba1c_baseline_df):,} | "
        f"Clustering cohort={len(cluster_df):,}"
    )

    # 5. Descriptive Statistics (`df.describe()`)
    core_desc_cols = [
        "age_at_wx",
        "count_cx_w",
        "bmi_median",
        "fn_ta_systolic_median",
        "fn_ta_diastolic_median",
        "in_heart_rate_median",
        "in_glucose_median",
        "fn_fasting_glucose_median",
        "fn_hemoglobin_median",
        "fn_triglycerides_median",
        "fn_cholesterol_median",
        "fn_creatinine_median",
    ]
    desc_df = baseline_df[core_desc_cols].describe().T.round(2).reset_index().rename(columns={"index": "variable"})

    # 6. Statistical Hypothesis Testing Suite
    corr_pairs = [
        ("fn_fasting_glucose_median", "fn_hemoglobin_median", "Fasting Glucose vs. HbA1c (T2D baseline)"),
        ("fn_triglycerides_median", "fn_hemoglobin_median", "Triglycerides vs. HbA1c (T2D baseline)"),
        ("fn_cholesterol_median", "fn_hemoglobin_median", "Total Cholesterol vs. HbA1c (T2D baseline)"),
        ("age_at_wx", "fn_ta_systolic_median", "Age vs. Systolic BP (full baseline)"),
        ("bmi_median", "fn_ta_systolic_median", "BMI vs. Systolic BP (full baseline)"),
        ("bmi_median", "in_glucose_median", "BMI vs. Blood Glucose (full baseline)"),
        ("age_at_wx", "in_glucose_median", "Age vs. Blood Glucose (full baseline)"),
    ]
    corr_res = run_correlation_tests(baseline_df, corr_pairs)

    chi2_pairs = [
        ("cs_sex", "t2d_group", "Sex vs. Baseline T2D Stratum"),
        ("has_htn", "t2d_group", "Essential Hypertension vs. Baseline T2D Stratum"),
        ("has_dyslip", "t2d_group", "Dyslipidemia vs. Baseline T2D Stratum"),
        ("bmi_category", "t2d_group", "WHO BMI Category vs. Baseline T2D Stratum"),
    ]
    chi2_res = run_chi_square_tests(baseline_df, chi2_pairs)

    group_vars = [
        ("age_at_wx", "Age (years)"),
        ("bmi_median", "BMI (kg/m²)"),
        ("fn_ta_systolic_median", "Systolic BP (mmHg)"),
        ("fn_ta_diastolic_median", "Diastolic BP (mmHg)"),
        ("in_glucose_median", "Blood Glucose (mg/dL)"),
        ("count_cx_w", "Visits per 2-Yr Window"),
    ]
    kw_omnibus, kw_posthoc = run_group_comparison_tests(baseline_df, group_vars)

    paired_vars = [
        ("bmi_median", "BMI (kg/m²)"),
        ("fn_ta_systolic_median", "Systolic BP (mmHg)"),
        ("fn_ta_diastolic_median", "Diastolic BP (mmHg)"),
        ("in_glucose_median", "Blood Glucose (mg/dL)"),
    ]
    paired_df = build_non_overlapping_paired_cohort(
        active_clean_df, [v[0] for v in paired_vars]
    )
    wilcoxon_res = run_paired_longitudinal_tests(paired_df, paired_vars)
    print(
        f"[5/8] Statistical tests completed | paired non-overlapping patients={len(paired_df):,}"
    )

    # 7. Linear Regression (Simple + Multiple + Sensitivity + Patient-Grouped Leakage Check)
    # Use all baseline patients with plausible HbA1c + Fasting Glucose for Simple Linear Regression
    simple_base = baseline_df[["fn_fasting_glucose_median", "fn_hemoglobin_median"]].dropna()
    simple_res = fit_simple_linear_regression(
        simple_base,
        feature="fn_fasting_glucose_median",
        target="fn_hemoglobin_median",
        random_state=42,
    )

    # Multiple Linear Regression (core clinical/biochemical predictors — zero leakage)
    mult_features = [
        "fn_fasting_glucose_median",
        "log1p_triglycerides",
        "fn_cholesterol_median",
        "bmi_median",
        "fn_ta_systolic_median",
        "fn_ta_diastolic_median",
        "age_at_wx",
        "sex_male",
        "log1p_visits",
    ]
    mult_res = fit_multiple_linear_regression(
        hba1c_baseline_df,
        features=mult_features,
        target="fn_hemoglobin_median",
        random_state=42,
    )

    # Sensitivity model including antidiabetic prescription intensity & HTN (confounding by indication check)
    sens_features = mult_features + ["antidiabetics_count", "has_htn"]
    sens_res = fit_multiple_linear_regression(
        hba1c_baseline_df,
        features=sens_features,
        target="fn_hemoglobin_median",
        random_state=42,
    )

    # Also fit simple regression on the SAME N=3,680 multiple-regression sample for apples-to-apples comparison
    simple_matched = fit_simple_linear_regression(
        hba1c_baseline_df,
        feature="fn_fasting_glucose_median",
        target="fn_hemoglobin_median",
        random_state=42,
    )

    # Patient-grouped vs Naive CV on multi-window HbA1c observations
    leakage_cv_df = compare_patient_grouped_vs_naive_cv(
        hba1c_multiwin_df,
        features=mult_features,
        target="fn_hemoglobin_median",
        patient_col="cx_curp",
        random_state=42,
    )
    print(
        f"[6/8] Regression done | Simple Test R2={simple_res['test_metrics']['R2']:.4f} (n={simple_res['n_total']:,}) | "
        f"Multiple Test R2={mult_res['test_metrics']['R2']:.4f} (n={mult_res['n_total']:,})"
    )

    # 8. Personal Initiative: K-Means Unsupervised Clinical Profile Discovery
    k_metrics_df = evaluate_kmeans_range(
        cluster_df,
        features=cluster_features,
        log_features=("in_glucose_median", "bmi_median"),
        k_range=range(2, 9),
        random_state=42,
        silhouette_sample_size=5000,
    )
    # Choose K=4 (strong elbow bend + competitive silhouette + distinct cardiometabolic resolution)
    # Let's inspect k_metrics_df dynamically and confirm K=4 vs highest silhouette in logs!
    print("K-Means selection metrics:\n", k_metrics_df.to_string(index=False))
    chosen_k = 4
    cluster_res = fit_final_kmeans(
        cluster_df,
        features=cluster_features,
        k=chosen_k,
        log_features=("in_glucose_median", "bmi_median"),
        random_state=42,
        silhouette_sample_size=5000,
    )
    print(f"[7/8] K-Means (K={chosen_k}) done | N={cluster_res['n_patients']:,} | Silhouette={cluster_res['silhouette']:.4f}")
    print("Cluster post-hoc summary:\n", cluster_res["posthoc_summary"].to_string(index=False))

    # 9. Generate all 9 high-DPI analytical figures
    figs = [
        ("fig1_cohort_and_windows.png", plot_window_and_patient_structure(active_clean_df, raw_df, FIGURES_DIR / "fig1_cohort_and_windows.png")),
        ("fig2_missingness_mechanisms.png", plot_missingness_mechanisms(baseline_df, FIGURES_DIR / "fig2_missingness_mechanisms.png")),
        ("fig3_clinical_histograms.png", plot_clinical_histograms(baseline_df, FIGURES_DIR / "fig3_clinical_histograms.png")),
        ("fig4_boxplots_by_t2d.png", plot_boxplots_by_t2d(baseline_df, FIGURES_DIR / "fig4_boxplots_by_t2d.png")),
        ("fig5_correlation_heatmap.png", plot_correlation_heatmap(baseline_df, hba1c_baseline_df, FIGURES_DIR / "fig5_correlation_heatmap.png")),
        ("fig6_simple_regression.png", plot_simple_regression(simple_res, FIGURES_DIR / "fig6_simple_regression.png")),
        ("fig7_multiple_regression.png", plot_multiple_regression_diagnostics(mult_res, FIGURES_DIR / "fig7_multiple_regression.png")),
        ("fig8_kmeans_selection_pca.png", plot_clustering_selection_and_pca(k_metrics_df, cluster_res, FIGURES_DIR / "fig8_kmeans_selection_pca.png")),
        ("fig9_kmeans_clinical_profiles.png", plot_cluster_clinical_profiles(cluster_res, FIGURES_DIR / "fig9_kmeans_clinical_profiles.png")),
    ]
    for _, fig in figs:
        plt.close(fig)
    print(f"[8/8] Generated {len(figs)} publication-grade figures in {FIGURES_DIR}")

    # Save structured numerical results JSON for exact reporting
    results_payload = {
        "integrity": integrity,
        "dictionary_group_counts": group_counts,
        "full_raw_audit": {k: v for k, v in full_audit.items() if k != "column_summary"},
        "window_overlap": overlap_audit,
        "raw_subset_warnings": raw_dqr["warnings"],
        "active_window_log": active_log,
        "plausibility_cleaning": _df_to_records(plaus_audit),
        "baseline_t2d_strata": baseline_df["t2d_group"].value_counts().to_dict(),
        "baseline_sex_counts": baseline_df["cs_sex"].value_counts().to_dict(),
        "baseline_describe": _df_to_records(desc_df),
        "hba1c_baseline_flow": hba1c_flow,
        "hba1c_multiwindow_flow": hba1c_mw_flow,
        "clustering_flow": cluster_flow,
        "statistics": {
            "correlations": _df_to_records(corr_res),
            "chi_square": _df_to_records(chi2_res),
            "kruskal_welch_omnibus": _df_to_records(kw_omnibus),
            "mannwhitney_posthoc": _df_to_records(kw_posthoc),
            "wilcoxon_paired_longitudinal": _df_to_records(wilcoxon_res),
        },
        "regression": {
            "simple_all_baseline": {
                "n_total": simple_res["n_total"],
                "n_train": simple_res["n_train"],
                "n_test": simple_res["n_test"],
                "intercept": round(simple_res["intercept"], 4),
                "slope": round(simple_res["slope"], 5),
                "slope_95ci": [round(x, 5) for x in simple_res["slope_95ci"]],
                "slope_p_value": simple_res["slope_p_value"],
                "train_metrics": simple_res["train_metrics"],
                "test_metrics": simple_res["test_metrics"],
                "cv5_metrics": simple_res["cv5_metrics"],
            },
            "simple_matched_sample": {
                "n_total": simple_matched["n_total"],
                "test_metrics": simple_matched["test_metrics"],
                "cv5_metrics": simple_matched["cv5_metrics"],
            },
            "multiple_core": {
                "n_total": mult_res["n_total"],
                "n_train": mult_res["n_train"],
                "n_test": mult_res["n_test"],
                "train_metrics": mult_res["train_metrics"],
                "test_metrics": mult_res["test_metrics"],
                "train_adj_r2": mult_res["train_adj_r2"],
                "f_stat": mult_res["f_stat"],
                "f_pvalue": mult_res["f_pvalue"],
                "cv5_metrics": mult_res["cv5_metrics"],
                "diagnostics": mult_res["diagnostics"],
                "coef_table": _df_to_records(mult_res["coef_table"]),
            },
            "multiple_sensitivity_meds": {
                "n_total": sens_res["n_total"],
                "test_metrics": sens_res["test_metrics"],
                "cv5_metrics": sens_res["cv5_metrics"],
                "coef_table": _df_to_records(sens_res["coef_table"]),
            },
            "patient_grouped_vs_naive_cv": _df_to_records(leakage_cv_df),
        },
        "clustering": {
            "features": cluster_features,
            "k_metrics": _df_to_records(k_metrics_df),
            "chosen_k": chosen_k,
            "n_patients": cluster_res["n_patients"],
            "silhouette": cluster_res["silhouette"],
            "inertia": cluster_res["inertia"],
            "pca_explained_variance": [round(x, 4) for x in cluster_res["pca_explained_variance"]],
            "centroid_zscores": cluster_res["centroid_zscores"].reset_index().rename(columns={"index": "cluster"}).to_dict(orient="records"),
            "profile_summary": _df_to_records(cluster_res["profile_summary"]),
            "posthoc_summary": _df_to_records(cluster_res["posthoc_summary"]),
        },
        "saved_processed_files": {k: str(v) for k, v in saved_paths.items()},
    }
    RESULTS_JSON.write_text(json.dumps(results_payload, indent=2), encoding="utf-8")
    print(f"Saved complete numerical outputs to {RESULTS_JSON} in {time.time()-t0:.1f}s.")


if __name__ == "__main__":
    main()
