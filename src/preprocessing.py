"""Reproducible clinical preprocessing and cohort construction for DiabetIA."""

from __future__ import annotations

from typing import Iterable, Tuple

import numpy as np
import pandas as pd

COMPLICATION_COLS = [
    "type_2_diabetes_mellitus_with_renal_complications",
    "type_2_diabetes_mellitus_with_ophthalmic_complications",
    "type_2_diabetes_mellitus_with_neurological_complications",
    "type_2_diabetes_mellitus_with_peripheral_circulatory_complications",
]

T2D_GROUP_ORDER = [
    "Without T2D",
    "T2D without complications",
    "T2D with complications",
]

FUTURE_COMP_COLS = ["e112", "e113", "e114", "e115"]


def filter_active_windows(df: pd.DataFrame) -> Tuple[pd.DataFrame, dict]:
    """Remove empty 2-year observation windows lacking any clinical visits.

    In DiabetIA, `careunit.notna()` matches `count_cx_w.notna()` on 100% of rows;
    windows without visits contain zero clinical or laboratory measurements.
    """
    n_total_rows = len(df)
    n_total_patients = int(df["cx_curp"].nunique())

    has_any_visit = df["careunit"].notna().groupby(df["cx_curp"]).transform("any")
    n_zero_visit_patients = int(df.loc[~has_any_visit, "cx_curp"].nunique())
    n_zero_visit_rows = int((~has_any_visit).sum())

    active_mask = df["careunit"].notna()
    active_df = df.loc[active_mask].copy().reset_index(drop=True)

    log = {
        "raw_rows": n_total_rows,
        "raw_patients": n_total_patients,
        "zero_visit_patients_excluded": n_zero_visit_patients,
        "zero_visit_patient_rows_excluded": n_zero_visit_rows,
        "empty_windows_among_active_patients": int((has_any_visit & (~active_mask)).sum()),
        "total_empty_windows_removed": int((~active_mask).sum()),
        "active_rows_retained": len(active_df),
        "active_patients_retained": int(active_df["cx_curp"].nunique()),
    }
    return active_df, log


def derive_clinical_features(df: pd.DataFrame) -> pd.DataFrame:
    """Derive clinically grounded composite features without altering raw columns."""
    out = df.copy()

    # Body Mass Index (kg/m^2) using within-window median weight (kg) and height (m)
    if {"fn_weight_median", "fn_height_median"}.issubset(out.columns):
        h = out["fn_height_median"].where(out["fn_height_median"] > 0)
        out["bmi_median"] = out["fn_weight_median"] / (h ** 2)

    if {"fn_weight_mean", "fn_height_mean"}.issubset(out.columns):
        hm = out["fn_height_mean"].where(out["fn_height_mean"] > 0)
        out["bmi_mean"] = out["fn_weight_mean"] / (hm ** 2)

    # Pulse pressure (mmHg)
    if {"fn_ta_systolic_median", "fn_ta_diastolic_median"}.issubset(out.columns):
        out["pulse_pressure_median"] = (
            out["fn_ta_systolic_median"] - out["fn_ta_diastolic_median"]
        )

    # Binary clinical & demographic indicators
    if "cs_sex" in out.columns:
        out["sex_male"] = (out["cs_sex"] == "M").astype(int)

    if "diabetes_mellitus_type_2" in out.columns:
        out["has_t2d"] = (out["diabetes_mellitus_type_2"] > 0).astype(int)

    if "essential_(primary)_hypertension" in out.columns:
        out["has_htn"] = (out["essential_(primary)_hypertension"] > 0).astype(int)

    if "disorders_of_lipoprotein_metabolism_and_other_lipidemias" in out.columns:
        out["has_dyslip"] = (
            out["disorders_of_lipoprotein_metabolism_and_other_lipidemias"] > 0
        ).astype(int)

    if "obesity" in out.columns:
        out["has_obesity_dx"] = (out["obesity"] > 0).astype(int)

    present_comps = [c for c in COMPLICATION_COLS if c in out.columns]
    if present_comps and "has_t2d" in out.columns:
        has_comp = (out[present_comps] > 0).any(axis=1)
        out["has_t2d_complication"] = (out["has_t2d"].eq(1) & has_comp).astype(int)
        out["t2d_group"] = pd.Categorical(
            np.select(
                [out["has_t2d"].eq(1) & has_comp, out["has_t2d"].eq(1)],
                ["T2D with complications", "T2D without complications"],
                default="Without T2D",
            ),
            categories=T2D_GROUP_ORDER,
            ordered=True,
        )

    # Medication exposure indicators (within window X)
    if "antidiabetics_count" in out.columns:
        out["has_antidiab"] = (out["antidiabetics_count"] > 0).astype(int)
    if "antihypertensives_count" in out.columns:
        out["has_antihyp"] = (out["antihypertensives_count"] > 0).astype(int)
    if "lipid_lowering_count" in out.columns:
        out["has_lipid_drug"] = (out["lipid_lowering_count"] > 0).astype(int)

    # Temporal helper
    if "x_start" in out.columns:
        out["x_start_year"] = pd.to_datetime(out["x_start"], errors="coerce").dt.year

    # Post-hoc 1-year outcome flags (strictly window Y — NEVER used as X predictors)
    future_present = [c for c in FUTURE_COMP_COLS if c in out.columns]
    if future_present:
        out["future_t2d_complication_y"] = (out[future_present] > 0).any(axis=1).astype(int)
    if "e11" in out.columns and "e119" in out.columns:
        out["future_any_e11_y"] = (
            (out[["e11", "e119"] + future_present] > 0).any(axis=1)
        ).astype(int)

    return out


def apply_plausibility_cleaning(
    df: pd.DataFrame,
    limits_df: pd.DataFrame,
    suffix: str = "_median",
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Replace physiologically implausible values with NaN without dropping patients.

    Uses the official literature extreme bounds in `limits.csv` plus the
    physiological consistency rule `Systolic BP > Diastolic BP`.
    """
    clean = df.copy()
    audit_rows = []

    for row in limits_df.itertuples():
        col = "bmi_median" if row.column == "bmi" else f"{row.column}{suffix}"
        if col not in clean.columns:
            continue
        s = clean[col]
        valid = s.notna()
        low, high, strict = row.extreme_low, row.extreme_high, bool(row.extreme_low_strict)

        bad_low = valid & ((s <= low) if strict else (s < low))
        bad_high = valid & (s > high)
        bad = bad_low | bad_high
        n_bad = int(bad.sum())

        if n_bad > 0:
            clean.loc[bad, col] = np.nan

        audit_rows.append(
            {
                "column": col,
                "clinical_name": row.name,
                "unit": row.unit,
                "valid_before": int(valid.sum()),
                "extreme_low": low,
                "extreme_high": high,
                "n_set_to_nan": n_bad,
                "pct_set_to_nan": round(100.0 * n_bad / max(int(valid.sum()), 1), 4),
            }
        )

    # Recompute BMI cleanly after weight/height plausibility cleaning
    if {"fn_weight_median", "fn_height_median"}.issubset(clean.columns):
        clean["bmi_median"] = clean["fn_weight_median"] / (clean["fn_height_median"] ** 2)
        bmi_row = limits_df.loc[limits_df["column"] == "bmi"]
        if not bmi_row.empty:
            lo = float(bmi_row["extreme_low"].iloc[0])
            hi = float(bmi_row["extreme_high"].iloc[0])
            bad_bmi = clean["bmi_median"].notna() & (
                (clean["bmi_median"] < lo) | (clean["bmi_median"] > hi)
            )
            clean.loc[bad_bmi, "bmi_median"] = np.nan

    # Physiological consistency check: Systolic BP must exceed Diastolic BP
    if {"fn_ta_systolic_median", "fn_ta_diastolic_median"}.issubset(clean.columns):
        bad_bp = (
            clean["fn_ta_systolic_median"].notna()
            & clean["fn_ta_diastolic_median"].notna()
            & (clean["fn_ta_systolic_median"] <= clean["fn_ta_diastolic_median"])
        )
        n_bad_bp = int(bad_bp.sum())
        if n_bad_bp > 0:
            clean.loc[bad_bp, ["fn_ta_systolic_median", "fn_ta_diastolic_median"]] = np.nan
        clean["pulse_pressure_median"] = (
            clean["fn_ta_systolic_median"] - clean["fn_ta_diastolic_median"]
        )
        audit_rows.append(
            {
                "column": "SBP <= DBP",
                "clinical_name": "Blood pressure consistency check",
                "unit": "mmHg",
                "valid_before": int(
                    (
                        df["fn_ta_systolic_median"].notna()
                        & df["fn_ta_diastolic_median"].notna()
                    ).sum()
                ),
                "extreme_low": np.nan,
                "extreme_high": np.nan,
                "n_set_to_nan": n_bad_bp,
                "pct_set_to_nan": round(
                    100.0
                    * n_bad_bp
                    / max(
                        int(
                            (
                                df["fn_ta_systolic_median"].notna()
                                & df["fn_ta_diastolic_median"].notna()
                            ).sum()
                        ),
                        1,
                    ),
                    4,
                ),
            }
        )

    # WHO BMI category after cleaning
    if "bmi_median" in clean.columns:
        clean["bmi_category"] = pd.cut(
            clean["bmi_median"],
            bins=[-np.inf, 18.5, 25.0, 30.0, np.inf],
            labels=["Underweight (<18.5)", "Normal (18.5-24.9)", "Overweight (25.0-29.9)", "Obesity (>=30.0)"],
            right=False,
        )

    return clean, pd.DataFrame(audit_rows)


def build_baseline_patient_cohort(active_clean_df: pd.DataFrame) -> pd.DataFrame:
    """Select the first active window per unique patient (baseline cohort).

    Guarantees 1 row = 1 independent patient (eliminating repeated-patient and
    sliding-window overlap bias), matching DiabetIA's Table 1 baseline definition.
    """
    baseline = (
        active_clean_df.sort_values(["cx_curp", "window"])
        .drop_duplicates(subset=["cx_curp"], keep="first")
        .reset_index(drop=True)
    )
    assert baseline["cx_curp"].is_unique, "Baseline cohort must have unique patients!"
    return baseline


def build_non_overlapping_paired_cohort(
    active_clean_df: pd.DataFrame,
    variables: Iterable[str],
) -> pd.DataFrame:
    """Build strictly non-overlapping (baseline vs follow-up) paired patient records.

    For each patient, pairs their first active window (`t0`) with their latest
    active window (`t1`) whose `x_start >= t0.x_end` (zero calendar overlap).
    """
    vars_list = list(variables)
    cols = ["cx_curp", "window", "x_start", "x_end", "age_at_wx", "has_t2d"] + vars_list
    sub = active_clean_df[cols].sort_values(["cx_curp", "window"]).copy()

    first = sub.drop_duplicates("cx_curp", keep="first").set_index("cx_curp")
    last = sub.drop_duplicates("cx_curp", keep="last").set_index("cx_curp")

    merged = first.join(last, lsuffix="_t0", rsuffix="_t1", how="inner")
    # Strict non-overlap condition: follow-up X starts on or after baseline X ends
    non_overlap = merged["x_start_t1"] >= merged["x_end_t0"]
    paired = merged.loc[non_overlap].reset_index()
    paired["followup_gap_years"] = (
        (paired["x_start_t1"] - paired["x_start_t0"]).dt.days / 365.25
    )
    return paired


def prepare_hba1c_regression_cohort(
    df: pd.DataFrame,
    target: str = "fn_hemoglobin_median",
    core_features: Iterable[str] = (
        "fn_fasting_glucose_median",
        "fn_triglycerides_median",
        "fn_cholesterol_median",
        "bmi_median",
        "fn_ta_systolic_median",
        "fn_ta_diastolic_median",
        "age_at_wx",
        "sex_male",
        "count_cx_w",
    ),
) -> Tuple[pd.DataFrame, dict]:
    """Construct clean complete-case T2D HbA1c regression cohort with documented transforms."""
    feat_list = list(core_features)
    extra_cols = [
        c
        for c in [
            "id",
            "cx_curp",
            "cs_sex",
            "careunit",
            "window",
            "x_start_year",
            "has_t2d",
            "has_htn",
            "has_dyslip",
            "has_antidiab",
            "antidiabetics_count",
            "antihypertensives_count",
            "t2d_group",
        ]
        if c in df.columns and c not in feat_list
    ]
    keep = list(dict.fromkeys(extra_cols + [target] + feat_list))

    n_input = len(df)
    has_target = df[target].notna()
    n_with_target = int(has_target.sum())
    has_fasting = has_target & df["fn_fasting_glucose_median"].notna()
    n_simple = int(has_fasting.sum())

    complete_mask = df[[target] + feat_list].notna().all(axis=1)
    cohort = df.loc[complete_mask, keep].copy().reset_index(drop=True)

    # Documented log1p transformation for right-skewed triglycerides (mg/dL)
    if "fn_triglycerides_median" in cohort.columns:
        cohort["log1p_triglycerides"] = np.log1p(cohort["fn_triglycerides_median"])
    if "count_cx_w" in cohort.columns:
        cohort["log1p_visits"] = np.log1p(cohort["count_cx_w"])

    flow = {
        "input_rows": n_input,
        "with_plausible_hba1c": n_with_target,
        "simple_regression_complete": n_simple,
        "multiple_regression_complete": len(cohort),
        "unique_patients_multiple": int(cohort["cx_curp"].nunique()) if "cx_curp" in cohort.columns else len(cohort),
        "pct_t2d": round(100.0 * float(cohort["has_t2d"].mean()), 2) if "has_t2d" in cohort.columns else np.nan,
    }
    return cohort, flow


def prepare_clustering_cohort(
    baseline_df: pd.DataFrame,
    feature_cols: Iterable[str] = (
        "age_at_wx",
        "bmi_median",
        "fn_ta_systolic_median",
        "fn_ta_diastolic_median",
        "in_glucose_median",
    ),
) -> Tuple[pd.DataFrame, dict]:
    """Construct patient-unique baseline cohort for unsupervised K-Means profiling."""
    feats = list(feature_cols)
    posthoc_cols = [
        c
        for c in [
            "cx_curp",
            "cs_sex",
            "sex_male",
            "careunit",
            "x_start_year",
            "count_cx_w",
            "has_t2d",
            "has_htn",
            "has_dyslip",
            "has_t2d_complication",
            "t2d_group",
            "has_antidiab",
            "has_antihyp",
            "future_any_e11_y",
            "future_t2d_complication_y",
            "e11",
        ]
        if c in baseline_df.columns and c not in feats
    ]
    mask = baseline_df[feats].notna().all(axis=1)
    cohort = baseline_df.loc[mask, posthoc_cols + feats].copy().reset_index(drop=True)
    assert cohort["cx_curp"].is_unique, "Clustering cohort must be strictly patient-unique!"

    flow = {
        "baseline_patients_total": len(baseline_df),
        "complete_clustering_patients": len(cohort),
        "pct_of_baseline": round(100.0 * len(cohort) / len(baseline_df), 2),
        "pct_t2d": round(100.0 * float(cohort["has_t2d"].mean()), 2),
        "pct_htn": round(100.0 * float(cohort["has_htn"].mean()), 2),
    }
    return cohort, flow
