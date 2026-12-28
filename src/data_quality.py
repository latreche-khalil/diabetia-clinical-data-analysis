"""Reusable clinical data quality auditing utilities for DiabetIA."""

from __future__ import annotations

from typing import Iterable, Optional

import numpy as np
import pandas as pd


def classify_variable_types(df: pd.DataFrame) -> pd.DataFrame:
    """Classify each column into datetime, binary, continuous numeric, or categorical."""
    rows = []
    for col in df.columns:
        s = df[col]
        n_unique = int(s.nunique(dropna=True))
        if pd.api.types.is_datetime64_any_dtype(s):
            vtype = "datetime"
        elif pd.api.types.is_numeric_dtype(s):
            uniq_vals = set(s.dropna().unique().tolist())
            if uniq_vals.issubset({0, 1, 0.0, 1.0}) and len(uniq_vals) <= 2:
                vtype = "binary_indicator"
            else:
                vtype = "numeric_continuous_or_count"
        else:
            vtype = "categorical_or_identifier"
        rows.append(
            {
                "column": col,
                "pandas_dtype": str(s.dtype),
                "semantic_type": vtype,
                "n_unique": n_unique,
                "missing_count": int(s.isna().sum()),
                "missing_pct": round(100.0 * float(s.isna().mean()), 2),
            }
        )
    return pd.DataFrame(rows)


def audit_plausibility(
    df: pd.DataFrame,
    limits_df: pd.DataFrame,
    suffix: str = "_median",
) -> pd.DataFrame:
    """Compare clinical measurements against official literature extreme bounds."""
    rows = []
    for row in limits_df.itertuples():
        col_name = "bmi_median" if row.column == "bmi" else f"{row.column}{suffix}"
        if col_name not in df.columns:
            continue
        s = df[col_name].dropna()
        if len(s) == 0:
            continue
        low = row.extreme_low
        high = row.extreme_high
        strict = bool(row.extreme_low_strict)

        below_mask = (s <= low) if strict else (s < low)
        above_mask = s > high
        n_below = int(below_mask.sum())
        n_above = int(above_mask.sum())
        n_out = n_below + n_above
        rows.append(
            {
                "group": row.group,
                "clinical_name": row.name,
                "column": col_name,
                "unit": row.unit,
                "n_recorded": int(len(s)),
                "recorded_pct": round(100.0 * len(s) / len(df), 2),
                "extreme_low": low,
                "extreme_high": high,
                "n_below_low": n_below,
                "n_above_high": n_above,
                "n_implausible": n_out,
                "implausible_pct": round(100.0 * n_out / len(s), 4),
                "obs_min": round(float(s.min()), 2),
                "obs_median": round(float(s.median()), 2),
                "obs_max": round(float(s.max()), 2),
            }
        )
    return pd.DataFrame(rows)


def analyze_window_overlap(df: pd.DataFrame) -> dict:
    """Quantify observation window lengths and consecutive patient window overlap."""
    needed = {"cx_curp", "window", "x_start", "x_end", "y_start", "y_end"}
    if not needed.issubset(df.columns):
        return {}

    sub = df[list(needed)].copy()
    for c in ["x_start", "x_end", "y_start", "y_end"]:
        sub[c] = pd.to_datetime(sub[c], errors="coerce")

    x_days = (sub["x_end"] - sub["x_start"]).dt.days
    y_days = (sub["y_end"] - sub["y_start"]).dt.days
    xy_gap = (sub["y_start"] - sub["x_end"]).dt.days

    sub = sub.sort_values(["cx_curp", "window"])
    same_pat = sub["cx_curp"] == sub["cx_curp"].shift(1)
    shift_days = (sub["x_start"] - sub["x_start"].shift(1)).dt.days[same_pat]
    x_overlap = (sub["x_end"].shift(1) - sub["x_start"]).dt.days[same_pat]
    prev_y_in_curr_x = (sub["y_end"].shift(1) - sub["x_start"]).dt.days[same_pat]

    return {
        "n_consecutive_pairs": int(same_pat.sum()),
        "x_window_days_median": float(x_days.median()),
        "y_window_days_median": float(y_days.median()),
        "xy_gap_days_median": float(xy_gap.median()),
        "consecutive_shift_days_median": float(shift_days.median()) if len(shift_days) else np.nan,
        "x_overlap_days_median": float(x_overlap.median()) if len(x_overlap) else np.nan,
        "pct_consecutive_with_x_overlap": round(100.0 * float((x_overlap > 0).mean()), 2) if len(x_overlap) else 0.0,
        "pct_consecutive_with_y_inside_next_x": round(100.0 * float((prev_y_in_curr_x > 0).mean()), 2) if len(prev_y_in_curr_x) else 0.0,
    }


def data_quality_report(
    df: pd.DataFrame,
    patient_col: str = "cx_curp",
    id_col: str = "id",
    limits_df: Optional[pd.DataFrame] = None,
) -> dict:
    """Generate a comprehensive, reusable clinical data quality report.

    Provides dimensions, missing value counts/percentages, duplicate checks,
    variable types, unique patient counts, `df.describe()`, plausibility checks,
    and automated clinical data quality warnings.
    """
    n_rows, n_cols = df.shape
    mem_mb = round(float(df.memory_usage(deep=True).sum()) / (1024**2), 2)

    # Missingness table
    miss_cnt = df.isna().sum()
    miss_pct = (100.0 * miss_cnt / n_rows).round(2)
    missing_table = pd.DataFrame(
        {
            "column": df.columns,
            "missing_count": miss_cnt.values,
            "missing_pct": miss_pct.values,
            "non_null_count": (n_rows - miss_cnt.values),
        }
    ).sort_values("missing_pct", ascending=False).reset_index(drop=True)

    # Duplicates
    exact_dups = int(df.duplicated().sum())
    dup_ids = int(df[id_col].duplicated().sum()) if id_col in df.columns else None

    # Patient multiplicity
    patient_summary = {}
    if patient_col in df.columns:
        pat_counts = df[patient_col].value_counts()
        patient_summary = {
            "unique_patients": int(len(pat_counts)),
            "patients_with_multiple_rows": int((pat_counts > 1).sum()),
            "pct_patients_multiple_rows": round(100.0 * float((pat_counts > 1).mean()), 2),
            "rows_from_multi_row_patients": int(pat_counts[pat_counts > 1].sum()),
            "mean_rows_per_patient": round(float(pat_counts.mean()), 3),
            "median_rows_per_patient": float(pat_counts.median()),
            "max_rows_per_patient": int(pat_counts.max()),
        }

    # Variable types & descriptive statistics
    var_types = classify_variable_types(df)
    num_df = df.select_dtypes(include=[np.number])
    describe_table = num_df.describe().T if not num_df.empty else pd.DataFrame()

    # Constant columns
    constant_cols = [
        c for c in df.columns if int(df[c].nunique(dropna=True)) <= 1
    ]

    # Plausibility & clinical consistency warnings
    plausibility_table = (
        audit_plausibility(df, limits_df) if limits_df is not None else pd.DataFrame()
    )

    warnings: list[str] = []
    if patient_summary.get("patients_with_multiple_rows", 0) > 0:
        warnings.append(
            f"REPEATED PATIENTS: {patient_summary['patients_with_multiple_rows']:,} "
            f"({patient_summary['pct_patients_multiple_rows']}%) patients appear in multiple rows "
            f"(max {patient_summary['max_rows_per_patient']} windows/patient). "
            "Do NOT treat rows as independent observations."
        )
    if "careunit" in df.columns and df["careunit"].isna().any():
        n_empty = int(df["careunit"].isna().sum())
        warnings.append(
            f"EMPTY OBSERVATION WINDOWS: {n_empty:,} rows ({100.0*n_empty/n_rows:.2f}%) "
            "have no recorded visits (careunit & count_cx_w are null) and zero measurements."
        )
    high_miss = missing_table[missing_table["missing_pct"] >= 50.0]
    if len(high_miss) > 0:
        warnings.append(
            f"HIGH MISSINGNESS (>=50%): {len(high_miss)} columns exceed 50% missingness "
            "(clinically indicated laboratory tests — likely MAR/MNAR; avoid blind imputation)."
        )
    if (
        "fn_ta_systolic_median" in df.columns
        and "fn_ta_diastolic_median" in df.columns
    ):
        sbp_le_dbp = int(
            (
                df["fn_ta_systolic_median"].notna()
                & df["fn_ta_diastolic_median"].notna()
                & (df["fn_ta_systolic_median"] <= df["fn_ta_diastolic_median"])
            ).sum()
        )
        if sbp_le_dbp > 0:
            warnings.append(
                f"PHYSIOLOGICAL INCONSISTENCY: {sbp_le_dbp:,} observations have Systolic BP <= Diastolic BP."
            )
    if "dx_year_e11" in df.columns and "x_end" in df.columns:
        x_end_yr = pd.to_datetime(df["x_end"], errors="coerce").dt.year
        fut_dx = int((df["dx_year_e11"].notna() & (df["dx_year_e11"] > x_end_yr)).sum())
        if fut_dx > 0:
            warnings.append(
                f"TEMPORAL LEAKAGE RISK: {fut_dx:,} rows have dx_year_e11 > year(x_end). "
                "Exclude dx_year_e11, dx_age_e11, last_cx, and years_cx from predictive features."
            )
    if len(constant_cols) > 0:
        warnings.append(
            f"CONSTANT COLUMNS: {len(constant_cols)} column(s) have <=1 unique non-null value: {constant_cols[:10]}"
        )

    return {
        "dimensions": {"n_rows": n_rows, "n_cols": n_cols, "memory_mb": mem_mb},
        "global_missing_pct": round(100.0 * float(df.isna().sum().sum()) / (n_rows * n_cols), 2),
        "exact_duplicate_rows": exact_dups,
        "duplicate_ids": dup_ids,
        "patient_summary": patient_summary,
        "variable_types": var_types,
        "missing_table": missing_table,
        "describe_table": describe_table,
        "constant_columns": constant_cols,
        "plausibility_table": plausibility_table,
        "warnings": warnings,
    }


def missingness_by_strata(
    df: pd.DataFrame,
    variables: Iterable[str],
    group_col: str,
) -> pd.DataFrame:
    """Compute availability (%) of selected clinical variables across strata."""
    vars_present = [v for v in variables if v in df.columns]
    return (
        df.groupby(group_col, observed=False)[vars_present]
        .apply(lambda g: g.notna().mean() * 100.0)
        .round(2)
    )
