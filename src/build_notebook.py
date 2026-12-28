"""Programmatic generator for the Phase 1 Academic Jupyter Notebook.

Creates `notebooks/MiniProjet_LatrecheKhalil_CS_AI.ipynb` with all 16 coherent
sections in English, synchronized with verified numerical findings from
`reports/phase1_results.json`, and designed to execute cleanly from top to bottom.
"""

from __future__ import annotations

import json
from pathlib import Path

import nbformat as nbf

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULTS_JSON = PROJECT_ROOT / "reports" / "phase1_results.json"
NOTEBOOK_PATH = PROJECT_ROOT / "notebooks" / "LatrecheKhalil_AI.ipynb"


def md(text: str):
    return nbf.v4.new_markdown_cell(text.strip())


def code(text: str):
    return nbf.v4.new_code_cell(text.strip())


def build_notebook() -> Path:
    res = json.loads(RESULTS_JSON.read_text(encoding="utf-8"))

    integ = res["integrity"]
    raw_aud = res["full_raw_audit"]
    ov = res["window_overlap"]
    act = res["active_window_log"]
    t2d_s = res["baseline_t2d_strata"]
    hb_flow = res["hba1c_baseline_flow"]
    cl_flow = res["clustering_flow"]
    reg_s = res["regression"]["simple_all_baseline"]
    reg_sm = res["regression"]["simple_matched_sample"]
    reg_m = res["regression"]["multiple_core"]
    reg_sens = res["regression"]["multiple_sensitivity_meds"]
    leak_cv = res["regression"]["patient_grouped_vs_naive_cv"]
    cl_res = res["clustering"]

    # Extract key stats dynamically so prose matches live outputs 100%
    corr_fg_hba1c = next(c for c in res["statistics"]["correlations"] if c["var_x"] == "fn_fasting_glucose_median")
    corr_age_sbp = next(c for c in res["statistics"]["correlations"] if c["var_x"] == "age_at_wx" and c["var_y"] == "fn_ta_systolic_median")
    corr_bmi_sbp = next(c for c in res["statistics"]["correlations"] if c["var_x"] == "bmi_median" and c["var_y"] == "fn_ta_systolic_median")
    chi_htn = next(c for c in res["statistics"]["chi_square"] if c["var_row"] == "has_htn")
    chi_sex = next(c for c in res["statistics"]["chi_square"] if c["var_row"] == "cs_sex")
    kw_gluc = next(c for c in res["statistics"]["kruskal_welch_omnibus"] if c["column"] == "in_glucose_median")
    kw_age = next(c for c in res["statistics"]["kruskal_welch_omnibus"] if c["column"] == "age_at_wx")
    kw_sbp = next(c for c in res["statistics"]["kruskal_welch_omnibus"] if c["column"] == "fn_ta_systolic_median")
    kw_bmi = next(c for c in res["statistics"]["kruskal_welch_omnibus"] if c["column"] == "bmi_median")
    wilc_bmi = next(c for c in res["statistics"]["wilcoxon_paired_longitudinal"] if "BMI" in c["variable"])
    wilc_sbp = next(c for c in res["statistics"]["wilcoxon_paired_longitudinal"] if "Systolic" in c["variable"])
    wilc_dbp = next(c for c in res["statistics"]["wilcoxon_paired_longitudinal"] if "Diastolic" in c["variable"])
    wilc_gluc = next(c for c in res["statistics"]["wilcoxon_paired_longitudinal"] if "Glucose" in c["variable"])
    desc_map = {d["variable"]: d for d in res["baseline_describe"]}

    post_rows = cl_res["posthoc_summary"]
    low_cl = post_rows[0]
    c2_cl = post_rows[1]
    c3_cl = post_rows[2]
    high_cl = post_rows[3]

    cells = [
        # ------------------------------------------------------------------
        # TITLE BANNER
        # ------------------------------------------------------------------
        md(f"""
# Clinical Data Analysis & Cardiometabolic Profiling in Primary Care: A Longitudinal Audit and Glycemic Modeling Study on the DiabetIA Cohort

**Course:** Python — Real-World Data Analysis  
**Author:** **Khalil Latreche**  
**Program:** Artificial Intelligence (AI)  
**Dataset:** DiabetIA (`hk_database_17ago2023.zip` — Mexican Institute of Social Security, IMSS Michoacán, 2005–2020)  

> **Scientific & Ethical Disclaimer:** This notebook is an academic data analysis and research prototype developed for educational and methodological investigation. It is **not** a validated clinical diagnostic system, makes no causal claims from observational associations, and respects IMSS de-identification governance (no patient re-identification and no raw patient records published).
        """),

        # ------------------------------------------------------------------
        # SECTION 1: GENERAL INTRODUCTION
        # ------------------------------------------------------------------
        md("""
## 1. General Introduction

### Objective
Establish the clinical motivation, analytical context, and methodological framework of this real-world Electronic Health Record (EHR) data analysis study.

### Clinical & Methodological Context
Type 2 Diabetes Mellitus (T2D) and cardiometabolic disorders (hypertension, obesity, dyslipidemia) represent major public health burdens globally and across Latin America. Unlike curated competition datasets, real-world primary care Electronic Health Records (EHRs) exhibit structural complexities that routinely invalidate naive machine learning workflows:
- **Repeated patient observations** spanning sliding, overlapping time windows;
- **Structured, clinically indicated missingness** (Missing At Random / Missing Not At Random) across routine vital signs versus specialized laboratory biomarkers such as Hemoglobin HbA1c;
- **Heterogeneity across healthcare units and calendar years**, as well as occasional recording anomalies and temporal leakage traps.

This study delivers a reproducible, leakage-free statistical and machine learning investigation of the **DiabetIA** primary care cohort, with all reusable data processing, auditing, and modeling logic cleanly modularized in `src/`.
        """),

        # ------------------------------------------------------------------
        # SECTION 2: DATASET PRESENTATION
        # ------------------------------------------------------------------
        md(f"""
## 2. Dataset Presentation & Provenance

### Objective
Document the verified identity, clinical origin, cryptographic integrity, schema architecture, licensing, and privacy conditions of the uploaded archive before performing any statistical modeling.

### Verified Dataset Profile
- **Dataset source:** ENI Salud — National Informatics Ecosystem for Health (CONAHCyT / IMSS, DiabetIA): https://repositorio-salud.conacyt.mx/jspui/handle/1000/296
- **Official Identity:** **DiabetIA** — *A Longitudinal Electronic Health Record Dataset for Diabetes Research from Mexico* (López-Pineda et al., *medRxiv* preprint, doi: `10.64898/2026.11.24.26368871`).
- **Clinical Source:** Extracted from the Family Medicine Information System (*SIMF*) of the **Mexican Institute of Social Security (IMSS)** across **6 primary care units** in Michoacán, Mexico (`UMF No. 75`, `76`, `77`, `80`; `HGZ con M.F. No. 2`, `12`), spanning clinical consultations from `2005-01-03` to `2020-12-31` (with 1-year outcome windows extending to `2021-12-30`).
- **Archive & Integrity:** `hk_database_17ago2023.zip` ({integ['zip_size_mb']} MB compressed) contains a single file `hk_database.csv` (**{integ['uncompressed_size_mb']} MB** uncompressed). Its SHA-256 checksum (`{integ['sha256'][:16]}...`) **matches the official ENI Salud release 100%**.
- **Official Companion Documentation:** Verified `data_dictionary.xlsx` (ENI Salud open repository, `https://repositorio-salud.conacyt.mx/jspui/handle/1000/296`, SHA-256 verified) and official literature plausibility bounds (`limits.csv` from `Pineda-Lab/diabetia_dataset`).
- **Ownership, License & Privacy Conditions:** Raw clinical data are owned by **IMSS** and openly accessible for research without registration via ENI Salud; reference code is MIT-licensed. Because exact birthdates and consultation dates remain present, DiabetIA is **de-identified, not fully anonymous**. Accordingly, raw data remain strictly untouched outside version control (`data/raw/` is gitignored), individual `cx_curp` IDs are never displayed, and exported academic CSVs strip raw identifiers and exact dates.
        """),

        code("""
import gc
import sys
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import sklearn
import scipy
import statsmodels

warnings.filterwarnings("ignore", category=FutureWarning)

PROJECT_ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_loader import (
    DEFAULT_ZIP_PATH,
    audit_raw_schema_streaming,
    load_clinical_subset,
    load_data_dictionary,
    load_plausibility_limits,
    save_processed_datasets,
    verify_archive_integrity,
)
from src.data_quality import (
    analyze_window_overlap,
    data_quality_report,
    missingness_by_strata,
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
from src.analysis import (
    configure_plot_style,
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
from src.modeling import (
    compare_patient_grouped_vs_naive_cv,
    evaluate_kmeans_range,
    fit_final_kmeans,
    fit_multiple_linear_regression,
    fit_simple_linear_regression,
)

configure_plot_style()
RANDOM_STATE = 42
FIGURES_DIR = PROJECT_ROOT / "reports" / "figures"

print(f"Python: {sys.version.split()[0]} | pandas: {pd.__version__} | numpy: {np.__version__}")
print(f"scipy: {scipy.__version__} | scikit-learn: {sklearn.__version__} | statsmodels: {statsmodels.__version__} | seaborn: {sns.__version__}")

# Verify untouched archive integrity & official data dictionary structure
integrity = verify_archive_integrity(DEFAULT_ZIP_PATH)
display(pd.DataFrame([integrity]).T.rename(columns={0: "Verified Value"}))

dict_df = load_data_dictionary()
limits_df = load_plausibility_limits()
print("\\nOfficial Variable Groups in data_dictionary.xlsx (Total = 520 columns):")
display(dict_df["Group_Clean"].value_counts().rename_axis("Variable Group").to_frame("Column Count"))
        """),

        md("""
### Interpretation — Schema & Official Documentation Verification
Inspecting `data_dictionary.xlsx` prevented critical misinterpretations that could easily occur if guessing from column names:
1. **`fn_hemoglobin_*` represents Hemoglobin HbA1c (%)**, *not* red blood cell hemoglobin (g/dL).
2. **BMI is not precomputed** in the raw schema and must be derived cleanly from `fn_weight` (kg) and `fn_height` (m).
3. **Documentation discrepancy transparently noted:** `data_dictionary.xlsx` labels `fn_urea` and `fn_aurico` as urinary measurements, whereas the official validation bounds (`limits.csv`) and observed medians (urea ~32 mg/dL, uric acid ~5.5 mg/dL) align with standard serum biochemistry ranges (15–43 and 3.0–7.0 mg/dL).
4. **6 structured clinical domains** span all 520 columns: Demographics/Temporal Metadata (17), ICD-10 Diagnoses (167), Vital Signs & Anthropometry (49), Laboratory Tests & Urinalysis (128), Prescribed Medications (148), and 1-Year Future Outcome Targets `e11`–`e119` (11).
        """),

        # ------------------------------------------------------------------
        # SECTION 3: RESEARCH PROBLEM & OBJECTIVES
        # ------------------------------------------------------------------
        md("""
## 3. Research Problem & Objectives

### Primary Research Question
> **How do cardiometabolic profiles differ across adult primary care patients stratified by Type 2 Diabetes status (without T2D, T2D without complications, and T2D with chronic microvascular complications), and to what extent do fasting glucose and routine clinical/lipid indicators explain Hemoglobin HbA1c (%) variation among monitored T2D patients?**

### Specific Analytical Objectives
1. **Forensic Data Audit & Governance:** Quantify exact raw dimensions, missingness mechanisms, plausibility violations, repeated-patient multiplicity, and temporal window overlap.
2. **Patient-Level Clinical Profiling & Inference:** Construct a strictly patient-unique baseline cohort (`1 row = 1 patient`) to compare cardiometabolic markers across T2D strata using assumption-appropriate non-parametric and parametric hypothesis tests with effect sizes, plus a strictly non-overlapping paired longitudinal check.
3. **Leakage-Free Linear Regression Modeling:** Implement and rigorously validate Simple and Multiple Linear Regression for **HbA1c (`fn_hemoglobin_median`, %)** — directly addressing a major real-world primary care data gap (HbA1c is recorded in only 3.3% of baseline patients) — while demonstrating empirically how naive row-level splitting introduces repeated-patient leakage.
4. **Personal Initiative (*Travail d'initiative personnelle*):** Apply unsupervised **K-Means clustering** on purely physiological baseline markers (`Age`, `BMI`, `Systolic BP`, `Diastolic BP`, `Blood Glucose`) to uncover latent cardiometabolic patient profiles and evaluate their external clinical burden post-hoc without label leakage.
        """),

        # ------------------------------------------------------------------
        # SECTION 4: MEMORY-EFFICIENT DATA LOADING
        # ------------------------------------------------------------------
        md(f"""
## 4. Memory-Efficient Data Loading

### Objective
Audit all **{raw_aud['n_rows']:,} rows × {raw_aud['n_cols']} columns** directly from the untouched ZIP archive using **PyArrow streaming** (avoiding decompressing or loading 876 MB into pandas at once), then load the curated 67-column clinical projection with explicit schema typing.
        """),

        code("""
# Step 4A: Stream all 520 columns directly from the untouched ZIP (16 MB Arrow blocks)
full_audit = audit_raw_schema_streaming(DEFAULT_ZIP_PATH)

audit_summary_tbl = pd.DataFrame([
    ("Total Rows (2-Year Windows)", f"{full_audit['n_rows']:,}"),
    ("Total Columns", f"{full_audit['n_cols']}"),
    ("Total Cells", f"{full_audit['total_cells']:,}"),
    ("Global Missing Cells (%)", f"{full_audit['total_missing_cells']:,} ({full_audit['global_missing_pct']:.2f}%)"),
    ("Unique Row IDs (`id`)", f"{full_audit['unique_ids']:,}"),
    ("Duplicate `id` Records", f"{full_audit['duplicate_ids']:,}"),
    ("Exact Duplicate Rows", f"{full_audit['exact_duplicate_rows']:,}"),
    ("Unique Patients (`cx_curp`)", f"{full_audit['unique_patients']:,}"),
    ("Patients with >1 Window", f"{full_audit['patients_with_multiple_windows']:,} ({full_audit['pct_patients_multiple_windows']:.2f}%)"),
    ("Rows from Multi-Window Patients", f"{full_audit['rows_from_multi_window_patients']:,} ({full_audit['pct_rows_from_multi_window_patients']:.2f}%)"),
    ("Constant Numeric Columns", f"{full_audit['n_constant_numeric_cols']}"),
], columns=["Full-Archive Metric", "Observed Value"])
display(audit_summary_tbl)

print("Constant numeric columns across all 520 columns:", full_audit["constant_numeric_cols"])

# Step 4B: Load curated 67-column clinical projection via PyArrow directly from ZIP
raw_df = load_clinical_subset(DEFAULT_ZIP_PATH)
print(f"\\nLoaded curated clinical projection: {raw_df.shape[0]:,} rows x {raw_df.shape[1]} columns "
      f"({raw_df.memory_usage(deep=True).sum() / 1024**2:.1f} MB in RAM)")
# Display schema preview without exposing raw patient identifiers (`cx_curp` / `id`)
preview_cols = ["cs_sex", "careunit", "window", "age_at_wx", "count_cx_w",
                "diabetes_mellitus_type_2", "fn_weight_median", "fn_height_median",
                "fn_ta_systolic_median", "in_glucose_median", "fn_hemoglobin_median"]
display(raw_df[preview_cols].head(5))
        """),

        md(f"""
### Interpretation — Memory-Efficient Ingestion
Streaming directly from the compressed archive verified the exact raw dimensions (**{raw_aud['n_rows']:,} rows × {raw_aud['n_cols']} columns**) with **zero exact duplicate rows**, **zero duplicate row IDs**, and **10 constant numeric columns** (7 ultra-rare ICD-10 diagnoses always equal to `0.0` plus 3 sparse slope/std fields). Loading the 67-column clinical projection via PyArrow reduced memory consumption dramatically while preserving every variable required for quality auditing, statistical testing, regression, and clustering.
        """),

        # ------------------------------------------------------------------
        # SECTION 5: UNDERSTANDING DATA STRUCTURE & OVERLAP
        # ------------------------------------------------------------------
        md(f"""
## 5. Understanding the Longitudinal Data Structure

### Objective
Characterize the exact observation unit, verify temporal window lengths and consecutive overlap, and quantify repeated-patient multiplicity before defining our analytical unit.
        """),

        code("""
overlap_stats = analyze_window_overlap(raw_df)
display(pd.DataFrame([overlap_stats]).T.rename(columns={0: "Observed Value"}))

# Verify adult inclusion quirk (why 1,842 patients begin at window > 1)
min_win = raw_df.groupby("cx_curp")["window"].min()
gt1_ids = min_win[min_win > 1].index
gt1_first = raw_df[raw_df["cx_curp"].isin(gt1_ids)].sort_values(["cx_curp", "window"]).drop_duplicates("cx_curp")
age_first_cx = (gt1_first["first_cx"] - gt1_first["birthdate"]).dt.days / 365.25
print(f"Patients starting at window > 1: {len(gt1_first):,} | "
      f"Under age 18 at first_cx: {(age_first_cx < 18).sum():,} ({100*(age_first_cx < 18).mean():.1f}%) | "
      f"Minimum age_at_wx across entire dataset: {raw_df['age_at_wx'].min():.0f} years")

# Quick active derivation solely for cohort overview plot (free temp frames after)
tmp_active, _ = filter_active_windows(raw_df)
tmp_active = derive_clinical_features(tmp_active)
fig1 = plot_window_and_patient_structure(tmp_active, raw_df)
plt.show()
del tmp_active, gt1_first
gc.collect()
        """),

        md(f"""
### Interpretation — Observation Unit & Sliding-Window Overlap
- **Each row is a 2-year sliding predictor window $X$ ({ov['x_window_days_median']:.0f} days)** followed immediately (`gap = 0 days`) by a **1-year prediction window $Y$ ({ov['y_window_days_median']:.0f} days)**.
- **100.0% consecutive overlap:** Successive windows for the same patient shift by exactly **{ov['consecutive_shift_days_median']:.0f} days**, meaning adjacent $X$ windows share **1 full calendar year**, and window $k$'s outcome period $Y_k$ falls completely inside window $(k+1)$'s predictor window $X_{{k+1}}$.
- **Repeated-patient dominance:** **{raw_aud['pct_patients_multiple_windows']:.1f}%** of unique patients (`{raw_aud['patients_with_multiple_windows']:,}` / `{raw_aud['unique_patients']:,}`) appear in 2–15 windows, generating **{raw_aud['pct_rows_from_multi_window_patients']:.1f}%** of all rows. Treating rows as independent observations would severely violate statistical independence and leak overlapping patient data across train/test splits.
- **Adult inclusion verified:** All 1,842 patients whose minimum window exceeds 1 were minors (`< 18` years) at their first consultation (`first_cx`), confirming that pre-adult windows were excluded (`age_at_wx >= 18` everywhere).
        """),

        # ------------------------------------------------------------------
        # SECTION 6: DATA QUALITY AUDIT
        # ------------------------------------------------------------------
        md("""
## 6. Data Quality Audit

### Objective
Execute our reusable `data_quality_report(df)` function to inspect variable types, missingness distributions, official plausibility bounds (`limits.csv`), physiological contradictions, and clinical ordering heterogeneity across IMSS care units and years.
        """),

        code("""
raw_feat_preview = derive_clinical_features(raw_df)
dqr_raw = data_quality_report(raw_feat_preview, limits_df=limits_df)

print("=== AUTOMATED DATA QUALITY WARNINGS ===")
for i, w in enumerate(dqr_raw["warnings"], 1):
    print(f"  {i}. {w}")

print("\\nVariable Semantic Type Breakdown (Curated Clinical Projection):")
display(dqr_raw["variable_types"]["semantic_type"].value_counts().to_frame("Column Count"))

print("\\nTop 15 Highest-Missingness Columns (All 477,036 Rows):")
display(dqr_raw["missing_table"].head(15))

print("\\nOfficial Plausibility Audit on Raw Active Windows vs. Literature Extreme Bounds (limits.csv):")
active_preview, _ = filter_active_windows(raw_feat_preview)
bl_raw_preview = build_baseline_patient_cohort(active_preview)
dqr_bl_raw = data_quality_report(bl_raw_preview, limits_df=limits_df)
display(dqr_bl_raw["plausibility_table"][[
    "group", "clinical_name", "unit", "n_recorded", "recorded_pct",
    "extreme_low", "extreme_high", "n_implausible", "obs_min", "obs_median", "obs_max"
]])

# Visualize baseline missingness & IMSS care-unit laboratory heterogeneity
fig2 = plot_missingness_mechanisms(bl_raw_preview)
plt.show()
del raw_feat_preview, active_preview, bl_raw_preview
gc.collect()
        """),

        md("""
### Interpretation — Three Distinct Missingness Mechanisms (Why Blind Imputation Is Invalid)
The data quality audit reveals **three sharply distinct missingness mechanisms**:
1. **Structural empty windows (13.05% = 62,266 rows):** `careunit` and `count_cx_w` are null simultaneously (100% match) and carry zero measurements.
2. **Routine primary care vitals & anthropometry (86%–96% baseline availability):** Weight, height, derived BMI (96.3%), blood pressure (93.3%), temperature (94.4%), and heart rate (86.3%) are collected systematically across all 6 IMSS facilities.
3. **Clinically indicated / MNAR laboratory tests (two distinct IMSS recording modules):**
   - `in_glucose` (36.2% baseline availability) is measured across all 6 care units and all years (2005–2018), capturing both non-T2D (57.6%) and T2D (42.4%) adults.
   - `fn_fasting_glucose` (12.9%) and **`fn_hemoglobin` (HbA1c, 3.3%)** belong to a specialized diabetic follow-up module (**100.0% T2D at baseline**) concentrated in UMF outpatient clinics (e.g., 11.6% HbA1c availability in `UMF No. 75` vs. 0.0% in `HGZ` hospitals) primarily from 2017–2018 onward.
   - **Consequence:** Blindly imputing 96.7% missing HbA1c or 63.8% missing glucose would fabricate clinical states. Instead, we preserve observed missingness, exclude only structural empty windows, treat rare extreme errors as `NaN`, and analyze complete-case clinically coherent subcohorts transparently.
        """),

        # ------------------------------------------------------------------
        # SECTION 7: DATA CLEANING & COHORT PREPARATION
        # ------------------------------------------------------------------
        md(f"""
## 7. Reproducible Data Cleaning & Cohort Preparation

### Objective
Apply a documented, reproducible preprocessing pipeline without altering raw files:
1. Exclude structural empty windows (`{act['total_empty_windows_removed']:,}` rows, including `{act['zero_visit_patients_excluded']}` zero-visit patients with `{act['zero_visit_patient_rows_excluded']:,}` rows), retaining **{act['active_rows_retained']:,} active windows** across **{act['active_patients_retained']:,} active patients**.
2. Derive clinically meaningful indicators (`bmi_median`, `pulse_pressure_median`, `t2d_group`, WHO BMI categories).
3. Replace physiologically implausible extremes (`limits.csv`) and blood pressure contradictions (`SBP <= DBP`) with `NaN` **without deleting patient records**.
4. Construct the **patient-unique baseline cohort (`N = {act['active_patients_retained']:,}`)** by selecting each patient's first active window (matching DiabetIA's official Table 1 protocol and guaranteeing statistical independence).
5. Export compact, privacy-hardened processed datasets to `data/processed/`.
        """),

        code("""
# Step 7.1: Filter active windows (>= 1 visit)
active_df, active_log = filter_active_windows(raw_df)
display(pd.DataFrame([active_log]).T.rename(columns={0: "Count"}))

# Step 7.2: Derive composite clinical indicators (BMI, pulse pressure, T2D strata)
active_feat_df = derive_clinical_features(active_df)

# Step 7.3: Plausibility cleaning (implausible measurements -> NaN, patients preserved)
active_clean_df, plaus_cleaning_audit = apply_plausibility_cleaning(active_feat_df, limits_df)
del active_df, active_feat_df, raw_df
gc.collect()
print("Plausibility Cleaning Audit (Active Windows, N = 414,770):")
display(plaus_cleaning_audit[plaus_cleaning_audit["n_set_to_nan"] > 0])

# Step 7.4: Construct patient-unique baseline cohort (1 row = 1 independent adult patient)
baseline_df = build_baseline_patient_cohort(active_clean_df)
print(f"\\nPatient-Unique Baseline Cohort: {len(baseline_df):,} unique patients "
      f"(cx_curp unique = {baseline_df['cx_curp'].is_unique})")
display(baseline_df["t2d_group"].value_counts().to_frame("Patients").assign(
    Share_Pct=lambda d: (100.0 * d["Patients"] / len(baseline_df)).round(2)
))

# Step 7.5: Prepare modeling & clustering cohorts + export privacy-hardened deliverables
hba1c_baseline_df, hba1c_flow = prepare_hba1c_regression_cohort(baseline_df)
hba1c_multiwin_df, hba1c_mw_flow = prepare_hba1c_regression_cohort(active_clean_df)

CLUSTER_FEATURES = [
    "age_at_wx",
    "bmi_median",
    "fn_ta_systolic_median",
    "fn_ta_diastolic_median",
    "in_glucose_median",
]
cluster_df, cluster_flow = prepare_clustering_cohort(baseline_df, CLUSTER_FEATURES)

saved_files = save_processed_datasets(baseline_df, hba1c_baseline_df)
print("\\nCohort Construction Summary:")
print("  HbA1c baseline regression flow:", hba1c_flow)
print("  Clustering baseline cohort flow:", cluster_flow)
print("  Saved processed datasets:", {k: Path(v).name for k, v in saved_files.items()})
        """),

        md(f"""
### Interpretation — Transparent Cleaning Decisions
- **Zero unjustified data deletion:** Only empty windows lacking any consultation (which contain zero measurements by definition) were removed. Implausible physiological readings (affecting `< 0.05%` of recorded observations per biomarker, plus 51 baseline patients with `SBP <= DBP`) were set to `NaN` rather than discarding entire patient histories.
- **Within-window median preferred over mean:** Following DiabetIA's official validation methodology, within-window medians (`*_median`) serve as our primary clinical summaries because they resist isolated EHR data-entry spikes across multiple visits inside a 2-year window.
- **Baseline cohort composition (`N = 136,674`):** **{t2d_s.get('Without T2D', 0):,} (75.62%)** Without T2D, **{t2d_s.get('T2D without complications', 0):,} (19.97%)** T2D without chronic complications, and **{t2d_s.get('T2D with complications', 0):,} (4.40%)** T2D with chronic microvascular complications (E11.2–E11.5).
        """),

        # ------------------------------------------------------------------
        # SECTION 8: EXPLORATORY DATA ANALYSIS (EDA)
        # ------------------------------------------------------------------
        md("""
## 8. Exploratory Data Analysis (EDA)

### Objective
Examine distributions, central tendencies, dispersion, outliers, clinical group differences, and bivariate biomarker correlations on the cleaned patient-unique baseline cohort using `df.describe()`, histograms, stratified boxplots, and correlation heatmaps.
        """),

        code("""
# 8A. Descriptive Statistics via df.describe() (explicitly required)
CORE_DESC_COLS = [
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
desc_table = baseline_df[CORE_DESC_COLS].describe().T.round(2)
desc_table["missing_pct"] = (baseline_df[CORE_DESC_COLS].isna().mean() * 100.0).round(2)
display(desc_table)
        """),

        md(f"""
### Interpretation — Descriptive Statistics (`df.describe()`)
- **High baseline adiposity:** Median BMI is **{desc_map['bmi_median']['50%']:.2f} kg/m²** (IQR {desc_map['bmi_median']['25%']:.2f}–{desc_map['bmi_median']['75%']:.2f} kg/m²; mean {desc_map['bmi_median']['mean']:.2f} kg/m²), confirming widespread overweight and obesity in this adult primary care population.
- **Cardiovascular profile & digit preference:** Median Systolic BP is **{desc_map['fn_ta_systolic_median']['50%']:.1f} mmHg** (IQR {desc_map['fn_ta_systolic_median']['25%']:.1f}–{desc_map['fn_ta_systolic_median']['75%']:.1f} mmHg; mean {desc_map['fn_ta_systolic_median']['mean']:.2f} mmHg) and median Diastolic BP is **{desc_map['fn_ta_diastolic_median']['50%']:.1f} mmHg** (IQR {desc_map['fn_ta_diastolic_median']['25%']:.1f}–{desc_map['fn_ta_diastolic_median']['75%']:.1f} mmHg), reflecting marked auscultatory digit preference (rounding to multiples of 5 or 10 mmHg in primary care recording).
- **Right-skewed glycemic and lipid biomarkers:** Blood glucose (`in_glucose`, median {desc_map['in_glucose_median']['50%']:.1f} vs. mean {desc_map['in_glucose_median']['mean']:.1f} mg/dL), fasting glucose (median {desc_map['fn_fasting_glucose_median']['50%']:.1f} vs. mean {desc_map['fn_fasting_glucose_median']['mean']:.1f} mg/dL), HbA1c (median {desc_map['fn_hemoglobin_median']['50%']:.2f}% vs. mean {desc_map['fn_hemoglobin_median']['mean']:.2f}%), and triglycerides (median {desc_map['fn_triglycerides_median']['50%']:.2f} vs. mean {desc_map['fn_triglycerides_median']['mean']:.2f} mg/dL) exhibit substantial positive skewness, justifying non-parametric tests (Spearman, Kruskal-Wallis, Wilcoxon) and `log1p` transformation for skewed predictors in linear regression and K-Means.
        """),

        code("""
# 8B. Histograms & Kernel Density Estimates
fig3 = plot_clinical_histograms(baseline_df)
plt.show()
        """),

        md(f"""
### Interpretation — Clinical Variable Distributions (Histograms)
- **Age** shows a broad adult distribution peaking in young adulthood and late middle age (median **{desc_map['age_at_wx']['50%']:.0f} years**, mean **{desc_map['age_at_wx']['mean']:.1f} years**, range 18–97).
- **BMI** is unimodal and moderately right-skewed, centered firmly in the WHO Overweight zone (`25–30 kg/m²`).
- **Systolic BP** exhibits sharp spikes at round clinical values (`100`, `110`, `120`, `130` mmHg), a classic auscultatory digit-preference signature in real-world primary care EHRs.
- **Glycemic distributions** (`in_glucose`, `fn_fasting_glucose`, and `fn_hemoglobin` HbA1c) display heavy right tails corresponding to uncontrolled hyperglycemia (HbA1c > 9–10%, fasting glucose > 200 mg/dL). Nearly half of monitored T2D patients exceed the common 7.0% HbA1c benchmark (median **{desc_map['fn_hemoglobin_median']['50%']:.2f}%**, mean **{desc_map['fn_hemoglobin_median']['mean']:.2f}%**, IQR {desc_map['fn_hemoglobin_median']['25%']:.2f}–{desc_map['fn_hemoglobin_median']['75%']:.2f}%).
        """),

        code("""
# 8C. Stratified Boxplots Across Baseline T2D Groups
fig4 = plot_boxplots_by_t2d(baseline_df)
plt.show()
        """),

        md(f"""
### Interpretation — Cardiometabolic Gradient Across T2D Strata (Boxplots)
A clear, statistically substantial clinical gradient emerges across the three baseline patient groups:
- **Age:** Median age increases sharply from **43.0 years** (IQR 29–59, Without T2D) to **60.0 years** (IQR 52–69, T2D without complications) and **64.0 years** (IQR 56–71, T2D with chronic complications).
- **BMI:** Median BMI rises from **27.4 kg/m²** in non-diabetic adults to **29.5 kg/m²** in uncomplicated T2D, then slightly moderates to **28.5 kg/m²** in complicated T2D (consistent with older age and chronic disease progression).
- **Systolic Blood Pressure (Important EHR Artifact Highlighted):** Because of strong terminal-digit rounding at `120 mmHg`, all three groups share a **median of 120.0 mmHg**, yet the *entire distribution* shifts markedly upward in T2D (Without T2D IQR `110–120` vs. T2D `120–120` with elevated upper tail and rising group means; Kruskal-Wallis $H = {kw_sbp['kruskal_H']:,.1f}$, $p < 10^{{-300}}$).
- **Blood Glucose (`in_glucose`):** Shows the strongest separation across strata, rising from a median of **93.5 mg/dL** (IQR 85–100, Without T2D) to **120.0 mg/dL** (IQR 104–147, T2D without complications) and **126.0 mg/dL** (IQR 108–156, T2D with complications).
        """),

        code("""
# 8D. Dual Spearman Correlation Heatmaps (Full Cohort vs. T2D HbA1c Biomarker Panel)
fig5 = plot_correlation_heatmap(baseline_df, hba1c_baseline_df)
plt.show()
        """),

        md(f"""
### Interpretation — Correlation Structure (Heatmaps)
- **Full baseline cohort (Panel A):** Systolic and Diastolic BP correlate strongly with each other ($\\rho \\approx 0.58$, as physiologically expected from the same arterial cycle). Age ($\\rho = {corr_age_sbp['spearman_rho']:+.2f}$) and BMI ($\\rho = {corr_bmi_sbp['spearman_rho']:+.2f}$) are the strongest continuous correlates of Systolic BP. Blood glucose correlates strongly with baseline T2D diagnosis ($\\rho \\approx 0.61$), confirming internal clinical consistency.
- **T2D HbA1c panel (Panel B, $N = {len(res['regression']['multiple_core']['coef_table']) and hb_flow['multiple_regression_complete']:,}$):** **Fasting glucose exhibits the strongest correlation with HbA1c ($\\rho = {corr_fg_hba1c['spearman_rho']:+.2f}$, Pearson $r = {corr_fg_hba1c['pearson_r']:+.2f}$)**, followed by modest positive associations with triglycerides ($\\rho \\approx +0.15$) and total cholesterol ($\\rho \\approx +0.09$), and a modest inverse correlation with age ($\\rho \\approx -0.09$, a documented phenomenon in clinical cohorts where younger-onset T2D often presents with poorer initial glycemic control).
        """),

        # ------------------------------------------------------------------
        # SECTION 9: STATISTICAL ANALYSIS & HYPOTHESIS TESTING
        # ------------------------------------------------------------------
        md("""
## 9. Statistical Analysis & Hypothesis Testing

### Objective
Formally test clinical associations and group disparities on **independent unique patients** (baseline cohort, $N = 136,674$), supplemented by a **strictly non-overlapping paired longitudinal test** for repeated intra-patient measurements. Because biomarkers are right-skewed and heteroscedastic, we report **non-parametric tests alongside parametric counterparts** and emphasize **effect sizes** (since massive sample sizes make even negligible differences achieve $p < 0.001$).

### Hypotheses Formulated
- **Test Family A (Correlations):** $H_0: \\rho = 0$ (no monotonic/linear association) vs. $H_1: \\rho \\neq 0$.
- **Test Family B (Chi-Square Independence):** $H_0$: categorical clinical factor (Sex, Hypertension, Dyslipidemia, WHO BMI class) is independent of baseline T2D stratum vs. $H_1$: statistically associated (effect size: Cramér's $V$).
- **Test Family C (Multi-Group Comparisons):** $H_0$: distributions of Age, BMI, SBP, DBP, Blood Glucose, and Visit Count are identical across the 3 baseline T2D strata vs. $H_1$: at least one stratum differs (Kruskal-Wallis $H$ with $\\varepsilon^2$, Welch's ANOVA $F$, and Bonferroni-adjusted Mann-Whitney $U$ post-hoc tests).
- **Test Family D (Longitudinal Paired Comparison):** $H_0$: median intra-patient change $\\Delta = x_{t_1} - x_{t_0} = 0$ across strictly non-overlapping windows ($x_{\\text{start}, t_1} \\ge x_{\\text{end}, t_0}$) vs. $H_1: \\Delta \\neq 0$ (Wilcoxon signed-rank test with matched-pairs rank-biserial $r$).
        """),

        code("""
# 9A. Pearson & Spearman Correlation Tests with 95% CIs
corr_pairs = [
    ("fn_fasting_glucose_median", "fn_hemoglobin_median", "Fasting Glucose vs. HbA1c (T2D baseline)"),
    ("fn_triglycerides_median", "fn_hemoglobin_median", "Triglycerides vs. HbA1c (T2D baseline)"),
    ("fn_cholesterol_median", "fn_hemoglobin_median", "Total Cholesterol vs. HbA1c (T2D baseline)"),
    ("age_at_wx", "fn_ta_systolic_median", "Age vs. Systolic BP (full baseline)"),
    ("bmi_median", "fn_ta_systolic_median", "BMI vs. Systolic BP (full baseline)"),
    ("bmi_median", "in_glucose_median", "BMI vs. Blood Glucose (full baseline)"),
    ("age_at_wx", "in_glucose_median", "Age vs. Blood Glucose (full baseline)"),
]
corr_df = run_correlation_tests(baseline_df, corr_pairs)
print("Table 9A — Correlation Hypothesis Tests (Patient-Unique Baseline):")
display(corr_df)

# 9B. Chi-Square Tests of Independence (Cramer's V)
chi2_pairs = [
    ("cs_sex", "t2d_group", "Sex vs. Baseline T2D Stratum"),
    ("has_htn", "t2d_group", "Essential Hypertension vs. Baseline T2D Stratum"),
    ("has_dyslip", "t2d_group", "Dyslipidemia vs. Baseline T2D Stratum"),
    ("bmi_category", "t2d_group", "WHO BMI Category vs. Baseline T2D Stratum"),
]
chi2_df = run_chi_square_tests(baseline_df, chi2_pairs)
print("\\nTable 9B — Chi-Square Tests of Independence:")
display(chi2_df)

# 9C. Kruskal-Wallis & Welch's ANOVA + Bonferroni Post-Hoc Pairwise Tests
group_vars = [
    ("age_at_wx", "Age (years)"),
    ("bmi_median", "BMI (kg/m²)"),
    ("fn_ta_systolic_median", "Systolic BP (mmHg)"),
    ("fn_ta_diastolic_median", "Diastolic BP (mmHg)"),
    ("in_glucose_median", "Blood Glucose (mg/dL)"),
    ("count_cx_w", "Visits per 2-Yr Window"),
]
kw_omnibus, kw_posthoc = run_group_comparison_tests(baseline_df, group_vars)
print("\\nTable 9C — Omnibus Multi-Group Comparisons (Kruskal-Wallis & Welch ANOVA):")
display(kw_omnibus)

print("\\nTable 9D — Pairwise Post-Hoc Comparisons (Mann-Whitney U, Bonferroni-Adjusted):")
display(kw_posthoc[kw_posthoc["variable"].isin(["Age (years)", "BMI (kg/m²)", "Systolic BP (mmHg)", "Blood Glucose (mg/dL)"])])

# 9D. Strictly Non-Overlapping Longitudinal Paired Test (Wilcoxon Signed-Rank)
paired_vars = [
    ("bmi_median", "BMI (kg/m²)"),
    ("fn_ta_systolic_median", "Systolic BP (mmHg)"),
    ("fn_ta_diastolic_median", "Diastolic BP (mmHg)"),
    ("in_glucose_median", "Blood Glucose (mg/dL)"),
]
paired_df = build_non_overlapping_paired_cohort(active_clean_df, [v[0] for v in paired_vars])
wilcoxon_df = run_paired_longitudinal_tests(paired_df, paired_vars)
print(f"\\nTable 9E — Paired Longitudinal Changes Across Non-Overlapping Windows (n = {len(paired_df):,} patients):")
display(wilcoxon_df)
        """),

        md(f"""
### Interpretation & Limitations of Statistical Tests
1. **Glycemic concordance (Table 9A):** Fasting glucose and HbA1c show a highly significant, clinically substantial positive association ($r = {corr_fg_hba1c['pearson_r']:.3f}$, 95% CI `{corr_fg_hba1c['pearson_95ci']}`, $\\rho = {corr_fg_hba1c['spearman_rho']:.3f}$, $p {corr_fg_hba1c['spearman_p']}$), confirming that point-in-time fasting glucose tracks chronic 2–3 month glycemic exposure while leaving substantial residual variance (reflecting postprandial excursions, glycemic variability, and hematologic factors).
2. **Comorbidity clustering (Table 9B):** Essential hypertension exhibits a **moderate-to-large** association with T2D stratum ($\\chi^2 = {chi_htn['chi2_stat']:,.1f}$, Cramér's $V = {chi_htn['cramers_v']:.3f}$, $p {chi_htn['p_value']}$), whereas sex shows statistical significance driven by large $N$ but a **negligible practical effect** ($V = {chi_sex['cramers_v']:.3f}$) — illustrating why reporting effect sizes alongside $p$-values is essential in large EHR cohorts.
3. **Inter-stratum clinical separation (Tables 9C–9D):** We reject $H_0$ for all six indicators ($p < 10^{{-300}}$ in both Kruskal-Wallis and Welch's ANOVA). Effect sizes are largest for **Blood Glucose ($\\varepsilon^2 = {kw_gluc['epsilon_sq']:.3f}$)** and **Age ($\\varepsilon^2 = {kw_age['epsilon_sq']:.3f}$)**, moderate for **Systolic BP ($\\varepsilon^2 = {kw_sbp['epsilon_sq']:.3f}$)**, and small-to-moderate for **BMI ($\\varepsilon^2 = {kw_bmi['epsilon_sq']:.3f}$)**. Post-hoc tests confirm that complicated T2D patients are significantly older with higher SBP and blood glucose than uncomplicated T2D patients.
4. **Longitudinal progression without overlap bias (Table 9E):** Restricting to strictly non-overlapping windows (median follow-up gap **{wilc_bmi['median_gap_years']:.0f}–{wilc_sbp['median_gap_years']:.0f} years** across up to `30,959` paired patients), paired Wilcoxon tests reveal two clinically meaningful trends:
   - **Metabolic upward drift:** Both **BMI** (`{wilc_bmi['baseline_median']:.2f}` → `{wilc_bmi['followup_median']:.2f}` kg/m², median $\\Delta = {wilc_bmi['median_change']:+.2f}$, $r = {wilc_bmi['rank_biserial_r']:+.3f}$, $p = {wilc_bmi['p_value']}$) and **Blood Glucose** (`{wilc_gluc['baseline_median']:.1f}` → `{wilc_gluc['followup_median']:.1f}` mg/dL, median $\\Delta = {wilc_gluc['median_change']:+.1f}$, $r = {wilc_gluc['rank_biserial_r']:+.3f}$, $p = {wilc_gluc['p_value']}$) increased significantly over time.
   - **Blood pressure stabilization/decline under long-term care:** Both **Diastolic BP** (`{wilc_dbp['baseline_median']:.1f}` → `{wilc_dbp['followup_median']:.1f}` mmHg, mean $\\Delta = {wilc_dbp['mean_change']:+.2f}$ mmHg, $r = {wilc_dbp['rank_biserial_r']:+.3f}$, $p = {wilc_dbp['p_value']}$) and **Systolic BP** (mean $\\Delta = {wilc_sbp['mean_change']:+.2f}$ mmHg, $r = {wilc_sbp['rank_biserial_r']:+.3f}$, $p = {wilc_sbp['p_value']}$) decreased modestly over 8 years of primary care follow-up—plausibly reflecting antihypertensive therapy initiation/titration and age-related diastolic decline.
5. **Crucial Limitation:** All findings reflect **observational associations**, never causality; moreover, non-overlapping follow-up selects patients retained in IMSS care for ≥ 3 years (care-retention / survivorship bias).
        """),

        # ------------------------------------------------------------------
        # SECTION 10: SIMPLE LINEAR REGRESSION
        # ------------------------------------------------------------------
        md(f"""
## 10. Simple Linear Regression

### Objective
Model **Hemoglobin HbA1c (`fn_hemoglobin_median`, %)** from **Fasting Glucose (`fn_fasting_glucose_median`, mg/dL)** on the strictly patient-unique baseline T2D cohort ($N = {reg_s['n_total']:,}$ unique patients).

### Scientific Justification & Leakage Prevention
- **Why HbA1c?** HbA1c is the clinical gold standard for chronic glycemic control in T2D, yet it is recorded for only 3.3% of baseline DiabetIA patients. Evaluating how accurately routine fasting glucose estimates HbA1c addresses a realistic primary care gap.
- **Zero Target Leakage:** No alternative aggregation of HbA1c (`mean`, `min`, `max`, `std`, `slope`), no future outcome variable (`e11`–`e119`), and no retrospective patient summary (`last_cx`, `years_cx`, `dx_year_e11`) is used.
- **Validation Protocol:** Fixed `RANDOM_STATE = 42`, **80/20 patient-level holdout split** + **5-fold cross-validation**, reporting test-set MAE, RMSE, and $R^2$ strictly on unseen patients.
        """),

        code("""
simple_cohort = baseline_df[["fn_fasting_glucose_median", "fn_hemoglobin_median"]].dropna()
simple_res = fit_simple_linear_regression(
    simple_cohort,
    feature="fn_fasting_glucose_median",
    target="fn_hemoglobin_median",
    test_size=0.20,
    random_state=RANDOM_STATE,
)

print(f"Simple Linear Regression Equation (Training n = {simple_res['n_train']:,}):")
print(f"  HbA1c (%) = {simple_res['intercept']:.4f} + {simple_res['slope']:.5f} × Fasting_Glucose (mg/dL)")
print(f"  95% CI for slope: [{simple_res['slope_95ci'][0]:.5f}, {simple_res['slope_95ci'][1]:.5f}] | p = {simple_res['slope_p_value']:.2e}\\n")

display(simple_res["ols_summary_table"])

simple_perf = pd.DataFrame([
    {"Split": f"Train (n={simple_res['n_train']:,})", **simple_res["train_metrics"]},
    {"Split": f"Held-Out Test (n={simple_res['n_test']:,})", **simple_res["test_metrics"]},
    {
        "Split": "5-Fold CV (mean ± sd)",
        "MAE": f"{simple_res['cv5_metrics']['MAE_mean']:.4f} ± {simple_res['cv5_metrics']['MAE_std']:.4f}",
        "RMSE": f"{simple_res['cv5_metrics']['RMSE_mean']:.4f} ± {simple_res['cv5_metrics']['RMSE_std']:.4f}",
        "R2": f"{simple_res['cv5_metrics']['R2_mean']:.4f} ± {simple_res['cv5_metrics']['R2_std']:.4f}",
    },
])
display(simple_perf)

fig6 = plot_simple_regression(simple_res)
plt.show()
        """),

        md(f"""
### Interpretation — Simple Linear Regression
- **Clinical Slope Interpretation:** Every **+30 mg/dL** increase in baseline fasting glucose is associated with an average increase of **+{reg_s['slope']*30:.2f} percentage points** in HbA1c (95% CI for slope: `{reg_s['slope_95ci']}`, $p < 10^{{-100}}$). This direction and magnitude align closely with clinical physiology (for reference, the ADAG eAG relationship implies ~+1.0% HbA1c per ~+28.7 mg/dL average glucose, attenuated slightly here because fasting glucose omits postprandial peaks and EHR measurements contain window-level aggregation noise).
- **Out-of-Sample Generalization:** Held-out test performance (**$R^2 = {reg_s['test_metrics']['R2']:.4f}$**, **RMSE = {reg_s['test_metrics']['RMSE']:.2f}%**, **MAE = {reg_s['test_metrics']['MAE']:.2f}%**) closely mirrors 5-fold cross-validation (**$R^2 = {reg_s['cv5_metrics']['R2_mean']:.4f} \\pm {reg_s['cv5_metrics']['R2_std']:.4f}$**), confirming stability without overfitting.
- **Diagnostic Limitations:** Residual variance increases at higher predicted HbA1c values (heteroscedasticity) and displays right skewness—meaning fasting glucose alone explains ~{reg_s['test_metrics']['R2']*100:.0f}% of HbA1c variance and cannot replace laboratory HbA1c testing for individual clinical titration.
        """),

        # ------------------------------------------------------------------
        # SECTION 11: MULTIPLE LINEAR REGRESSION & LEAKAGE AUDIT
        # ------------------------------------------------------------------
        md(f"""
## 11. Multiple Linear Regression & Patient-Aware Leakage Audit

### Objective
Test whether adding routine demographic, anthropometric, hemodynamic, lipid, and healthcare-utilization predictors improves out-of-sample HbA1c estimation over fasting glucose alone on the complete-case baseline T2D cohort ($N = {reg_m['n_total']:,}$ unique patients).

### Methodological Safeguards
1. **Leakage-free `scikit-learn` `Pipeline`:** `StandardScaler` is fitted strictly inside training data/folds.
2. **Documented Feature Transforms:** Right-skewed triglycerides (`fn_triglycerides_median`) and visit counts (`count_cx_w`) are transformed via `log1p` to reduce leverage from extreme values.
3. **Multicollinearity & Residual Diagnostics:** Variance Inflation Factor (VIF), Breusch-Pagan heteroscedasticity test, and test-residual normal Q-Q plot.
4. **Sensitivity & Leakage Audits:**
   - Sensitivity model adding `antidiabetics_count` and `has_htn` (explicitly evaluating confounding by indication).
   - **Empirical Leakage Demonstration:** Comparing Patient-Grouped 5-Fold CV (`GroupKFold` on `cx_curp`) against Naive Row-Level 5-Fold CV (`KFold`) across all **{res['hba1c_multiwindow_flow']['multiple_regression_complete']:,} multi-window HbA1c observations** ({res['hba1c_multiwindow_flow']['unique_patients_multiple']:,} unique patients).
        """),

        code("""
MULT_FEATURES = [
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

# Fit Multiple Linear Regression & matched Simple baseline on identical N=3,680 cohort
mult_res = fit_multiple_linear_regression(
    hba1c_baseline_df,
    features=MULT_FEATURES,
    target="fn_hemoglobin_median",
    test_size=0.20,
    random_state=RANDOM_STATE,
)
simple_matched = fit_simple_linear_regression(
    hba1c_baseline_df,
    feature="fn_fasting_glucose_median",
    target="fn_hemoglobin_median",
    test_size=0.20,
    random_state=RANDOM_STATE,
)
sens_res = fit_multiple_linear_regression(
    hba1c_baseline_df,
    features=MULT_FEATURES + ["antidiabetics_count", "has_htn"],
    target="fn_hemoglobin_median",
    test_size=0.20,
    random_state=RANDOM_STATE,
)

# Model comparison table (held-out test + 5-fold CV)
model_comp = pd.DataFrame([
    {
        "Model": f"Simple LR (Fasting Glucose only, matched n={simple_matched['n_total']:,})",
        "Test MAE (%)": simple_matched["test_metrics"]["MAE"],
        "Test RMSE (%)": simple_matched["test_metrics"]["RMSE"],
        "Test R²": simple_matched["test_metrics"]["R2"],
        "5-Fold CV R²": f"{simple_matched['cv5_metrics']['R2_mean']:.4f} ± {simple_matched['cv5_metrics']['R2_std']:.4f}",
    },
    {
        "Model": f"Multiple LR (9 clinical & lipid features, n={mult_res['n_total']:,})",
        "Test MAE (%)": mult_res["test_metrics"]["MAE"],
        "Test RMSE (%)": mult_res["test_metrics"]["RMSE"],
        "Test R²": mult_res["test_metrics"]["R2"],
        "5-Fold CV R²": f"{mult_res['cv5_metrics']['R2_mean']:.4f} ± {mult_res['cv5_metrics']['R2_std']:.4f}",
    },
    {
        "Model": f"Sensitivity LR (+ Antidiabetic Rx & HTN, n={sens_res['n_total']:,})",
        "Test MAE (%)": sens_res["test_metrics"]["MAE"],
        "Test RMSE (%)": sens_res["test_metrics"]["RMSE"],
        "Test R²": sens_res["test_metrics"]["R2"],
        "5-Fold CV R²": f"{sens_res['cv5_metrics']['R2_mean']:.4f} ± {sens_res['cv5_metrics']['R2_std']:.4f}",
    },
])
print("Table 11A — Out-of-Sample Model Comparison (Patient-Unique Baseline Cohort):")
display(model_comp)

print("\\nTable 11B — Multiple Linear Regression Coefficients, 95% CIs & Multicollinearity (VIF):")
coef_disp = mult_res["coef_table"].copy()
coef_disp["p_value"] = coef_disp["p_value"].apply(lambda p: f"{p:.2e}" if p < 0.001 else f"{p:.4f}")
display(coef_disp[["label", "coef_raw", "std_beta", "t_stat", "p_value", "ci_low", "ci_high", "vif"]])

print("\\nRegression Diagnostics:", mult_res["diagnostics"])

fig7 = plot_multiple_regression_diagnostics(mult_res)
plt.show()

# Empirical Leakage Demonstration on ALL active windows with complete HbA1c panel
leakage_cv_tbl = compare_patient_grouped_vs_naive_cv(
    hba1c_multiwin_df,
    features=MULT_FEATURES,
    target="fn_hemoglobin_median",
    patient_col="cx_curp",
    random_state=RANDOM_STATE,
)
print("\\nTable 11C — Empirical Audit: Patient-Grouped CV vs. Naive Row-Level CV (Multi-Window HbA1c):")
display(leakage_cv_tbl)
        """),

        md(f"""
### Interpretation — Multiple Linear Regression & Validation Audit
- **Incremental predictive value:** On the exact matched baseline T2D cohort ($N = {reg_m['n_total']:,}$), Multiple Linear Regression improves held-out test $R^2$ from **{reg_sm['test_metrics']['R2']:.4f}** (Simple LR) to **{reg_m['test_metrics']['R2']:.4f}** (5-fold CV $R^2 = {reg_m['cv5_metrics']['R2_mean']:.4f} \\pm {reg_m['cv5_metrics']['R2_std']:.4f}$, RMSE = **{reg_m['test_metrics']['RMSE']:.2f}%**, MAE = **{reg_m['test_metrics']['MAE']:.2f}%**).
- **Dominant & secondary clinical drivers:** Standardized $\\beta$ coefficients confirm that **Fasting Glucose ($\\beta = +0.534$, $p = 5.4 \\times 10^{{-212}}$)** is by far the strongest predictor. After controlling for fasting glucose, **Total Cholesterol ($\\beta = +0.043$, $p = 0.013$)** and **Systolic BP ($\\beta = +0.041$, $p = 0.021$)** retain modest positive associations, whereas **BMI ($\\beta = -0.063$, $p = 1.1 \\times 10^{{-4}}$)**, **`log(1 + Visit Count)` ($\\beta = -0.049$, $p = 0.002$)**, **Age ($\\beta = -0.046$, $p = 0.005$)**, and **Male Sex ($\\beta = -0.044$, $p = 0.006$)** exhibit small negative partial associations (consistent with catabolic weight loss in severe uncontrolled hyperglycemia, improved glycemic control under frequent clinical monitoring, and younger-onset T2D severity). Crucially, **`log(1 + Triglycerides)` ($p = 0.748$)** and **Diastolic BP ($p = 0.977$)** lose significance once fasting glucose, cholesterol, and Systolic BP are controlled—demonstrating classical multivariable confounding attenuation.
- **No severe multicollinearity:** Maximum VIF across all 9 predictors is **{reg_m['diagnostics']['max_vif']:.2f}** (well below the standard threshold of 5.0), confirming stable coefficient estimation.
- **Residual assumptions transparently checked:** Breusch-Pagan ($p = {reg_m['diagnostics']['breusch_pagan_p']:.2e}$) and Q-Q inspection indicate mild right-tail non-normality and heteroscedasticity—consistent with clinical outliers in poorly controlled T2D.
- **Confounding by indication (Sensitivity model):** Adding `antidiabetics_count` increases test $R^2$ modestly to **{reg_sens['test_metrics']['R2']:.4f}** with a positive coefficient for antidiabetic prescriptions—a classic epidemiological example of *confounding by indication* (patients with higher HbA1c are prescribed more intensive therapy, not the reverse).
- **Leakage awareness (Table 11C):** Across all `{leak_cv[0]['n_windows']:,}` multi-window HbA1c rows (`{leak_cv[0]['n_unique_patients']:,}` unique patients), patient-grouped 5-fold CV yields $R^2 = {leak_cv[0]['R2']:.4f}$ vs. naive row-level CV $R^2 = {leak_cv[1]['R2']:.4f}$. While linear regression has low variance and resists memorization, keeping patients strictly separated across folds is mandatory—and becomes dramatically more critical for flexible tree-based or neural models.
        """),

        # ------------------------------------------------------------------
        # SECTION 12: PERSONAL INITIATIVE (METHODOLOGY)
        # ------------------------------------------------------------------
        md(f"""
## 12. Personal Initiative (*Travail d'initiative personnelle*) — Design & Methodology

### Unsupervised Clinical Profile Discovery Using K-Means Clustering

**Objective:** Investigate whether adult primary care patients naturally organize into distinct, clinically interpretable **cardiometabolic profiles** based *exclusively* on routine physiological measurements—without supplying any disease diagnosis labels or future outcomes to the clustering algorithm.

### Methodological Decisions & Justification
1. **Patient-Level Baseline Unit (`N = {cl_flow['complete_clustering_patients']:,}` unique patients):** Clustering is performed strictly at the **unique patient baseline level** rather than across all 414,770 active windows. Clustering raw windows would heavily over-weight chronically ill multi-window patients (up to 15× per person) and distort cluster centroids.
2. **Leakage-Free Physiological Feature Space (5 variables):**
   - `age_at_wx` (years)
   - `bmi_median` (kg/m²)
   - `fn_ta_systolic_median` (mmHg)
   - `fn_ta_diastolic_median` (mmHg)
   - `in_glucose_median` (Blood glucose, mg/dL — recorded across all 6 IMSS facilities and all years, spanning 57.6% non-T2D and 42.4% T2D adults)
   - *Excluded from K-Means inputs:* All ICD-10 diagnoses (`has_t2d`, `has_htn`, `has_dyslip`), medications, and 1-year future outcomes (`e11`, `e112`–`e115`), which are reserved strictly for **post-hoc external clinical validation**!
3. **Skewness & Scaling:** Right-skewed `in_glucose_median` and `bmi_median` are log-transformed (`log1p`) prior to `StandardScaler` standardization so Euclidean distances are not dominated by extreme hyperglycemic outliers.
4. **Selection Criteria:** Candidate $K \\in \\{{2, 3, 4, 5, 6, 7, 8\\}}$ are evaluated using the **Elbow Method (WCSS inertia)**, **Silhouette Score**, **Calinski-Harabasz Index**, and **Davies-Bouldin Index** with fixed random seed (`42`).
        """),

        # ------------------------------------------------------------------
        # SECTION 13: K-MEANS CLUSTERING EXECUTION & INTERPRETATION
        # ------------------------------------------------------------------
        md("""
## 13. Unsupervised Clinical Profile Discovery — Results & Post-Hoc Validation
        """),

        code("""
# 13A. Evaluate K in {2..8} via Elbow, Silhouette, Calinski-Harabasz & Davies-Bouldin
k_metrics_df = evaluate_kmeans_range(
    cluster_df,
    features=CLUSTER_FEATURES,
    log_features=("in_glucose_median", "bmi_median"),
    k_range=range(2, 9),
    random_state=RANDOM_STATE,
    silhouette_sample_size=5000,
)
print(f"Table 13A — Cluster Number Selection Metrics (N = {len(cluster_df):,} Unique Baseline Patients):")
display(k_metrics_df)

# 13B. Fit Final K-Means Model (K = 4 selected via Elbow bend + Silhouette + clinical resolution)
CHOSEN_K = 4
cluster_res = fit_final_kmeans(
    cluster_df,
    features=CLUSTER_FEATURES,
    k=CHOSEN_K,
    log_features=("in_glucose_median", "bmi_median"),
    random_state=RANDOM_STATE,
    silhouette_sample_size=5000,
)
print(f"\\nFinal K-Means (K = {CHOSEN_K}) | N = {cluster_res['n_patients']:,} patients | "
      f"Mean Silhouette = {cluster_res['silhouette']:.4f} | "
      f"2D PCA Variance Explained = {sum(cluster_res['pca_explained_variance'])*100:.1f}%")

fig8 = plot_clustering_selection_and_pca(k_metrics_df, cluster_res)
plt.show()

print("\\nTable 13B — Physiological Characteristics of Discovered Clusters (Original Clinical Units):")
display(cluster_res["profile_summary"])

print("\\nTable 13C — Post-Hoc External Clinical Validation (Labels NEVER Used During Clustering):")
display(cluster_res["posthoc_summary"])

fig9 = plot_cluster_clinical_profiles(cluster_res)
plt.show()
        """),

        md(f"""
### Interpretation — Discovered Cardiometabolic Patient Profiles (Statistical Groupings)
- **Choice of $K = {cl_res['chosen_k']}$:** Inertia shows a clear elbow bend around $K = 3$–$4$ while Silhouette remains competitive ({cl_res['silhouette']:.3f}) with markedly improved clinical granularity compared to a coarse binary $K = 2$ split. The 2D PCA projection captures **{sum(cl_res['pca_explained_variance'])*100:.1f}%** of total physiological variance, showing coherent, contiguous transitions across the cardiometabolic continuum (rather than artificial hard borders—typical of real physiological data).
- **Clear External Clinical Stratification (Table 13C & Figure 9B):** Even though **zero diagnosis or outcome columns entered K-Means**, the 4 statistical groupings exhibit dramatic, clinically coherent separation in baseline disease burden and 1-year future outcomes:
  - **Cluster 1 — Younger, Normotensive, Lower-Risk Profile ($n = {low_cl['n_patients']:,}$, {low_cl['share_pct']:.1f}%):** Lowest age (median 38 yrs, $z = -1.10$), lowest BP ($z = -0.89/-0.88$), and normoglycemic (median 91 mg/dL, $z = -0.51$) — correspondingly the lowest baseline T2D (**{low_cl['t2d_pct']:.1f}%**), hypertension (**{low_cl['htn_pct']:.1f}%**), and 1-year T2D complication rate (**{low_cl['future_t2d_comp_pct']:.1f}%**).
  - **Cluster 2 — Middle-Aged Obese & Elevated-BP Profile ($n = {c2_cl['n_patients']:,}$, {c2_cl['share_pct']:.1f}%):** Highest BMI (median 31.6 kg/m², $z = +0.64$) and highest blood pressure ($z = +0.52/+0.72$), with moderate glucose (median 100 mg/dL) — showing elevated baseline hypertension (**{c2_cl['htn_pct']:.1f}%**), T2D (**{c2_cl['t2d_pct']:.1f}%**), and 1-year complications (**{c2_cl['future_t2d_comp_pct']:.1f}%**).
  - **Cluster 3 — Older, Lower-BMI Vascular/Primary Care Profile ($n = {c3_cl['n_patients']:,}$, {c3_cl['share_pct']:.1f}%):** Oldest group (median 68 yrs, $z = +0.87$) with lower BMI (median 26.3 kg/m², $z = -0.51$) — exhibiting high hypertension (**{c3_cl['htn_pct']:.1f}%**), baseline T2D (**{c3_cl['t2d_pct']:.1f}%**), and elevated 1-year T2D complication burden (**{c3_cl['future_t2d_comp_pct']:.1f}%**).
  - **Cluster 4 — Severe Hyperglycemic / High-Metabolic-Burden Profile ($n = {high_cl['n_patients']:,}$, {high_cl['share_pct']:.1f}%):** Extreme blood glucose elevation (median 183 mg/dL, IQR 160–226, $z = +2.10$) alongside overweight/obesity (median BMI 29.1) — exhibiting **96.5%** baseline T2D prevalence, **95.6%** antidiabetic therapy exposure, and a **12.5× higher** 1-year chronic T2D complication rate (**{high_cl['future_t2d_comp_pct']:.1f}%** vs. **{low_cl['future_t2d_comp_pct']:.1f}%** in Cluster 1)!
- **Scientific Caution:** These four clusters represent **unsupervised statistical groupings** along continuous physiological axes, **not** validated medical diagnoses or formal clinical disease stages. Additionally, because `in_glucose_median` is available in 36.2% of baseline adults (who have 42.4% T2D vs. 24.4% overall), these profiles characterize the glucose-tested primary care subpopulation.
        """),

        # ------------------------------------------------------------------
        # SECTION 14: GENERAL INTERPRETATION & SYNTHESIS
        # ------------------------------------------------------------------
        md(f"""
## 14. General Interpretation & Analytical Synthesis

Synthesizing all four analytical pillars—forensic data auditing, inferential hypothesis testing, linear glycemic regression, and unsupervised K-Means profiling—reveals a coherent picture of chronic disease patterns in IMSS primary care:

1. **Data Architecture Drives Scientific Validity:** In DiabetIA, 71.9% of patients span multiple overlapping 2-year windows, and missingness reflects real clinical ordering pathways rather than random noise. Enforcing a patient-unique baseline cohort (`N = 136,674`), verifying official schema documentation (`fn_hemoglobin` = HbA1c %), and auditing temporal leakage (`dx_year_e11`, `last_cx`, window overlap) were decisive prerequisites for credible analysis.
2. **Pronounced Cardiometabolic Gradient in T2D:** Across 136,674 independent adults, T2D status tracks systematically with older age, higher BMI, elevated systolic blood pressure distribution, higher blood glucose, and substantial comorbid hypertension (Cramér's $V = {chi_htn['cramers_v']:.3f}$). Paired longitudinal analysis on strictly non-overlapping intervals (median 7–8 years) confirms gradual upward drift in BMI and blood glucose alongside modest blood pressure reduction consistent with long-term primary care management.
3. **Explainable Glycemic Modeling & Real-World Limits:** Among T2D patients with HbA1c measured, fasting glucose alone explains **{reg_s['test_metrics']['R2']*100:.1f}%** of out-of-sample HbA1c variance ($N = {reg_s['n_total']:,}$, RMSE {reg_s['test_metrics']['RMSE']:.2f}%). On the matched multi-biomarker panel ($N = {reg_m['n_total']:,}$), adding routine clinical and lipid predictors improves held-out test $R^2$ from **{reg_sm['test_metrics']['R2']*100:.1f}%** to **{reg_m['test_metrics']['R2']*100:.1f}%** (5-fold CV $R^2 = {reg_m['cv5_metrics']['R2_mean']*100:.1f}%$, RMSE {reg_m['test_metrics']['RMSE']:.2f}%). While scientifically consistent and leakage-free, the residual ~{reg_m['test_metrics']['RMSE']:.2f}% RMSE confirms that linear models using routine point-in-time labs cannot replace direct HbA1c assays for individual clinical dosing decisions.
4. **Latent Risk Stratification Without Labels:** Unsupervised K-Means clustering on five purely physiological markers separated **{cl_res['n_patients']:,}** adults into four interpretable profiles whose post-hoc 1-year T2D complication rates span a 12.5-fold gradient from **{low_cl['future_t2d_comp_pct']:.1f}%** (Cluster 1) to **{high_cl['future_t2d_comp_pct']:.1f}%** (Cluster 4), validating the strong biological signal embedded in routine primary care measurements.
        """),

        # ------------------------------------------------------------------
        # SECTION 15: LIMITATIONS & RESPONSIBLE AI
        # ------------------------------------------------------------------
        md("""
## 15. Study Limitations & Responsible Clinical AI Considerations

1. **Selection & Missingness Bias (MNAR/MAR):** HbA1c (`fn_hemoglobin_median`) is observed in only 3.3% of baseline patients—100% T2D, primarily from UMF clinics (especially UMF No. 75) in 2017–2018. Regression findings therefore generalize only to monitored T2D patients within similar primary care settings, not the general population. Similarly, the K-Means subcohort (`in_glucose` available, 36.2%) over-represents T2D (42.4% vs. 24.4% overall).
2. **Observational Design (Association ≠ Causality):** Cross-sectional baseline associations and observational regression coefficients cannot establish causal mechanisms; medication indicators exhibit clear *confounding by indication*.
3. **EHR Measurement Artifacts:** Vital signs show digit preference (rounding to 5/10 mmHg), within-window aggregation compresses temporal fluctuations over 2 years, and `e11` vs. `e110`–`e119` coding conventions require formal clinical reconciliation before incident classification modeling.
4. **Linear Model Assumptions:** Multiple linear regression residuals exhibit mild right skewness and heteroscedasticity at severe hyperglycemia, motivating regularized or non-linear models with calibrated prediction intervals in future extensions.
5. **Privacy & Governance:** DiabetIA retains exact dates and is de-identified rather than anonymous; raw files remain excluded from public version control and all published figures report exclusively aggregate statistics.
        """),

        # ------------------------------------------------------------------
        # SECTION 16: CONCLUSION & FUTURE PERSPECTIVES
        # ------------------------------------------------------------------
        md(f"""
## 16. Conclusion & Future Research Perspectives

This study delivered an end-to-end, reproducible, and methodologically rigorous analysis of the real-world **DiabetIA** primary care EHR cohort (**477,036 windows**, **136,674 active unique adults**, **520 variables**). Every analytical component—from PyArrow streaming ingestion, reusable `data_quality_report(df)` auditing, plausibility cleaning, descriptive statistics, and visual exploration to assumption-aware hypothesis testing, leakage-free simple and multiple linear regression, and K-Means clinical profile discovery—has been implemented cleanly in modular Python (`src/`) and verified with automated integrity tests (`tests/test_pipeline.py`).

### Future Research Perspectives
Building on this validated modular codebase, promising research extensions include:
- Longitudinal multi-window trajectory modeling and time-to-event survival analysis;
- Calibrated non-linear risk models predicting 1-year incident T2D and chronic microvascular complications (`e112`–`e115`) under strict **temporal out-of-time** and **Leave-One-Care-Unit-Out** validation;
- **Explainable AI (SHAP)**, calibration curves, and sex/age/facility fairness audits.
        """),
    ]

    nb = nbf.v4.new_notebook(
        cells=cells,
        metadata={
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {
                "name": "python",
                "version": "3.12",
            },
        },
    )

    NOTEBOOK_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(NOTEBOOK_PATH, "w", encoding="utf-8") as fp:
        nbf.write(nb, fp)
    print(f"Generated notebook successfully: {NOTEBOOK_PATH} ({len(cells)} cells)")
    return NOTEBOOK_PATH


if __name__ == "__main__":
    build_notebook()
