"""Memory-efficient data loading and integrity verification for DiabetIA.

Streams `hk_database.csv` directly from the untouched ZIP archive using PyArrow
with explicit column types and column projection, preventing unnecessary disk
duplication and high RAM usage.
"""

from __future__ import annotations

import csv
import hashlib
import zipfile
from collections import Counter
from pathlib import Path
from typing import Iterable, Optional

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.csv as pv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_ZIP_PATH = Path(r"d:\Downloads\hk_database_17ago2023.zip")
CSV_MEMBER_NAME = "hk_database.csv"

OFFICIAL_CSV_SHA256 = (
    "64ca90e8f480592182855b08754d514540b800e8f4a4394d018ea4802328e98e"
)
OFFICIAL_DICT_SHA256 = (
    "17c6c5e0fcd3e67459711c933c612f90bfbd61d8601093fe23adf2a9ced288ba"
)

DATA_DICT_PATH = PROJECT_ROOT / "data" / "raw" / "docs" / "data_dictionary.xlsx"
LIMITS_PATH = PROJECT_ROOT / "data" / "raw" / "docs" / "limits.csv"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

STRING_COLUMNS = {
    "id",
    "cx_curp",
    "birthdate",
    "cs_sex",
    "careunit",
    "first_cx",
    "last_cx",
    "x_start",
    "x_end",
    "y_start",
    "y_end",
}

DATE_COLUMNS = [
    "birthdate",
    "first_cx",
    "last_cx",
    "x_start",
    "x_end",
    "y_start",
    "y_end",
]

# Curated Phase 1 column projection (69 clinical, demographic, diagnosis,
# medication, and outcome columns out of 520).
PHASE1_COLUMNS = [
    # Identifiers, demographics, and temporal window metadata (17)
    "id",
    "cx_curp",
    "birthdate",
    "cs_sex",
    "careunit",
    "first_cx",
    "last_cx",
    "count_cx_w",
    "years_cx",
    "window",
    "x_start",
    "x_end",
    "y_start",
    "y_end",
    "age_at_wx",
    "dx_year_e11",
    "dx_age_e11",
    # Major cardiometabolic & T2D complication diagnoses in window X (10)
    "diabetes_mellitus_type_2",
    "essential_(primary)_hypertension",
    "disorders_of_lipoprotein_metabolism_and_other_lipidemias",
    "obesity",
    "circulatory_system_diseases",
    "type_2_diabetes_mellitus_without_mention_of_complication",
    "type_2_diabetes_mellitus_with_renal_complications",
    "type_2_diabetes_mellitus_with_ophthalmic_complications",
    "type_2_diabetes_mellitus_with_neurological_complications",
    "type_2_diabetes_mellitus_with_peripheral_circulatory_complications",
    # Anthropometry & vital signs — median and mean within window X (14)
    "fn_weight_median",
    "fn_weight_mean",
    "fn_height_median",
    "fn_height_mean",
    "fn_ta_systolic_median",
    "fn_ta_systolic_mean",
    "fn_ta_diastolic_median",
    "fn_ta_diastolic_mean",
    "in_heart_rate_median",
    "in_heart_rate_mean",
    "in_respiratory_frequency_median",
    "fn_temperature_median",
    "fn_weight_count",
    "fn_ta_systolic_count",
    # Biochemical & glycemic labs — median and mean within window X (13)
    "in_glucose_median",
    "in_glucose_mean",
    "fn_fasting_glucose_median",
    "fn_fasting_glucose_mean",
    "fn_capillary_glucose_median",
    "fn_glycemia_median",
    "fn_hemoglobin_median",
    "fn_hemoglobin_mean",
    "fn_triglycerides_median",
    "fn_cholesterol_median",
    "fn_creatinine_median",
    "fn_urea_median",
    "fn_aurico_median",
    # Key cardiometabolic medication classes in window X (6)
    "antidiabetics_count",
    "antidiabetics_sum",
    "antihypertensives_count",
    "antihypertensives_sum",
    "lipid_lowering_count",
    "antiplatelets_count",
    # 1-year future outcome diagnoses in window Y (9 — used ONLY for post-hoc
    # audit and outcome characterization, NEVER as predictors of window X)
    "e11",
    "e112",
    "e113",
    "e114",
    "e115",
    "e117",
    "e119",
]


def verify_archive_integrity(
    zip_path: Path | str = DEFAULT_ZIP_PATH,
    member_name: str = CSV_MEMBER_NAME,
    expected_sha256: str = OFFICIAL_CSV_SHA256,
) -> dict:
    """Verify the untouched ZIP archive and compute the SHA-256 of the CSV inside."""
    zip_path = Path(zip_path)
    if not zip_path.exists():
        raise FileNotFoundError(f"Clinical archive not found: {zip_path}")

    hasher = hashlib.sha256()
    with zipfile.ZipFile(zip_path, "r") as zf:
        info = zf.getinfo(member_name)
        with zf.open(member_name, "r") as stream:
            while True:
                chunk = stream.read(8 * 1024 * 1024)
                if not chunk:
                    break
                hasher.update(chunk)

    digest = hasher.hexdigest()
    return {
        "zip_path": str(zip_path),
        "zip_size_mb": round(zip_path.stat().st_size / (1024**2), 2),
        "member_name": member_name,
        "uncompressed_size_mb": round(info.file_size / (1024**2), 2),
        "compressed_size_mb": round(info.compress_size / (1024**2), 2),
        "sha256": digest,
        "official_match": digest == expected_sha256,
    }


def load_data_dictionary(dict_path: Path | str = DATA_DICT_PATH) -> pd.DataFrame:
    """Load the official DiabetIA Excel data dictionary with forward-filled groups."""
    dict_path = Path(dict_path)
    df_dict = pd.read_excel(dict_path)
    df_dict["Group"] = df_dict["Group"].ffill()
    df_dict["Group_Clean"] = (
        df_dict["Group"].astype(str).str.replace(r"\s*\(\d+\)\s*$", "", regex=True)
    )
    return df_dict


def load_plausibility_limits(limits_path: Path | str = LIMITS_PATH) -> pd.DataFrame:
    """Load the official literature plausibility bounds (`limits.csv`)."""
    limits = pd.read_csv(limits_path, dtype={"refs": str})
    limits["extreme_low_strict"] = (
        limits["extreme_low_strict"].astype(str).str.upper() == "TRUE"
    )
    return limits


def audit_raw_schema_streaming(
    zip_path: Path | str = DEFAULT_ZIP_PATH,
    member_name: str = CSV_MEMBER_NAME,
) -> dict:
    """Stream all 520 columns via PyArrow to compute exact full-archive quality stats.

    Memory-efficient: processes 16 MB Arrow batches without holding the full
    876 MB × 520-column table in RAM.
    """
    zip_path = Path(zip_path)
    with zipfile.ZipFile(zip_path, "r") as zf:
        with zf.open(member_name, "r") as f:
            header_line = f.readline().decode("utf-8-sig", errors="replace")
            cols = next(csv.reader([header_line]))

    col_types = {
        c: (pa.string() if c in STRING_COLUMNS else pa.float64()) for c in cols
    }
    n_cols = len(cols)
    null_counts = np.zeros(n_cols, dtype=np.int64)
    col_min = np.full(n_cols, np.inf, dtype=np.float64)
    col_max = np.full(n_cols, -np.inf, dtype=np.float64)
    numeric_mask = np.array([c not in STRING_COLUMNS for c in cols], dtype=bool)

    total_rows = 0
    unique_ids: set[str] = set()
    dup_ids = 0
    patient_counts: Counter = Counter()
    row_hashes: set[int] = set()
    exact_dup_rows = 0

    with zipfile.ZipFile(zip_path, "r") as zf:
        with zf.open(member_name, "r") as f:
            reader = pv.open_csv(
                f,
                read_options=pv.ReadOptions(block_size=16 * 1024 * 1024),
                convert_options=pv.ConvertOptions(
                    column_types=col_types,
                    strings_can_be_null=True,
                    null_values=["", "NA", "NaN", "nan", "NULL", "null", "None"],
                ),
            )
            for batch in reader:
                n = batch.num_rows
                total_rows += n
                for i in range(n_cols):
                    null_counts[i] += batch.column(i).null_count

                df_b = batch.to_pandas()

                # Duplicate checks
                for val in df_b["id"]:
                    if val in unique_ids:
                        dup_ids += 1
                    else:
                        unique_ids.add(val)

                hashes = pd.util.hash_pandas_object(df_b, index=False).to_numpy()
                for hv in hashes:
                    hv_int = int(hv)
                    if hv_int in row_hashes:
                        exact_dup_rows += 1
                    else:
                        row_hashes.add(hv_int)

                patient_counts.update(df_b["cx_curp"].dropna().tolist())

                # Vectorized min/max across numeric columns in batch
                num_vals = df_b.loc[:, numeric_mask].to_numpy(dtype=np.float64, copy=False)
                valid_any = ~np.isnan(num_vals).all(axis=0)
                num_indices = np.where(numeric_mask)[0]
                if valid_any.any():
                    sub_vals = num_vals[:, valid_any]
                    sub_idx = num_indices[valid_any]
                    col_min[sub_idx] = np.minimum(col_min[sub_idx], np.nanmin(sub_vals, axis=0))
                    col_max[sub_idx] = np.maximum(col_max[sub_idx], np.nanmax(sub_vals, axis=0))

    miss_pct = 100.0 * null_counts / total_rows
    col_summary = pd.DataFrame(
        {
            "column": cols,
            "missing_count": null_counts,
            "missing_pct": np.round(miss_pct, 3),
            "is_numeric": numeric_mask,
            "min_val": np.where(np.isfinite(col_min), col_min, np.nan),
            "max_val": np.where(np.isfinite(col_max), col_max, np.nan),
        }
    )
    col_summary["is_constant_nonnull"] = (
        col_summary["is_numeric"]
        & col_summary["min_val"].notna()
        & (col_summary["min_val"] == col_summary["max_val"])
    )

    win_arr = np.array(list(patient_counts.values()), dtype=np.int64)
    return {
        "n_rows": int(total_rows),
        "n_cols": int(n_cols),
        "total_cells": int(total_rows * n_cols),
        "total_missing_cells": int(null_counts.sum()),
        "global_missing_pct": round(100.0 * float(null_counts.sum()) / (total_rows * n_cols), 3),
        "unique_ids": len(unique_ids),
        "duplicate_ids": int(dup_ids),
        "exact_duplicate_rows": int(exact_dup_rows),
        "unique_patients": len(patient_counts),
        "patients_with_multiple_windows": int((win_arr > 1).sum()),
        "pct_patients_multiple_windows": round(100.0 * float((win_arr > 1).mean()), 2),
        "rows_from_multi_window_patients": int(win_arr[win_arr > 1].sum()),
        "pct_rows_from_multi_window_patients": round(
            100.0 * float(win_arr[win_arr > 1].sum()) / total_rows, 2
        ),
        "windows_per_patient_mean": round(float(win_arr.mean()), 3),
        "windows_per_patient_median": float(np.median(win_arr)),
        "windows_per_patient_max": int(win_arr.max()),
        "n_constant_numeric_cols": int(col_summary["is_constant_nonnull"].sum()),
        "constant_numeric_cols": col_summary.loc[
            col_summary["is_constant_nonnull"], "column"
        ].tolist(),
        "column_summary": col_summary,
    }


def load_clinical_subset(
    zip_path: Path | str = DEFAULT_ZIP_PATH,
    columns: Optional[Iterable[str]] = None,
    parse_dates: bool = True,
    member_name: str = CSV_MEMBER_NAME,
) -> pd.DataFrame:
    """Load a memory-efficient projected subset of `hk_database.csv` from the ZIP."""
    zip_path = Path(zip_path)
    selected_cols = list(dict.fromkeys(columns if columns is not None else PHASE1_COLUMNS))
    col_types = {
        c: (pa.string() if c in STRING_COLUMNS else pa.float64()) for c in selected_cols
    }

    with zipfile.ZipFile(zip_path, "r") as zf:
        with zf.open(member_name, "r") as f:
            table = pv.read_csv(
                f,
                convert_options=pv.ConvertOptions(
                    include_columns=selected_cols,
                    column_types=col_types,
                    strings_can_be_null=True,
                    null_values=["", "NA", "NaN", "nan", "NULL", "null", "None"],
                ),
            )

    df = table.to_pandas()
    if parse_dates:
        for dcol in DATE_COLUMNS:
            if dcol in df.columns:
                df[dcol] = pd.to_datetime(df[dcol], errors="coerce")
    return df


def save_processed_datasets(
    baseline_df: pd.DataFrame,
    hba1c_df: pd.DataFrame,
    output_dir: Path | str = PROCESSED_DIR,
) -> dict[str, Path]:
    """Save compact, privacy-conscious processed cohorts to `data/processed/`.

    Drops raw `birthdate`, `first_cx`, and `last_cx` from exported CSV deliverables
    and replaces `cx_curp` with an anonymized sequential surrogate ID in shareable
    CSVs while retaining `cx_curp` internally in local Parquet caches for
    patient-aware validation.
    """
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    paths: dict[str, Path] = {}

    # Internal Parquet caches (fast reload for notebook & Phase 2 pipelines)
    bl_pq = out / "diabetia_baseline_patients.parquet"
    hb_pq = out / "diabetia_hba1c_baseline_cohort.parquet"
    baseline_df.to_parquet(bl_pq, index=False)
    hba1c_df.to_parquet(hb_pq, index=False)
    paths["baseline_parquet"] = bl_pq
    paths["hba1c_parquet"] = hb_pq

    # Academic deliverable CSVs (privacy-hardened: exact dates & cx_curp removed)
    sensitive_cols = ["id", "cx_curp", "birthdate", "first_cx", "last_cx", "x_start", "x_end", "y_start", "y_end"]
    bl_safe = baseline_df.drop(columns=[c for c in sensitive_cols if c in baseline_df.columns]).copy()
    bl_safe.insert(0, "anon_patient_idx", np.arange(1, len(bl_safe) + 1))

    hb_safe = hba1c_df.drop(columns=[c for c in sensitive_cols if c in hba1c_df.columns]).copy()
    hb_safe.insert(0, "anon_patient_idx", np.arange(1, len(hb_safe) + 1))

    bl_csv = out / "diabetia_baseline_clean_deidentified.csv"
    hb_csv = out / "diabetia_hba1c_regression_deidentified.csv"
    bl_safe.to_csv(bl_csv, index=False)
    hb_safe.to_csv(hb_csv, index=False)
    paths["baseline_csv"] = bl_csv
    paths["hba1c_csv"] = hb_csv

    return paths
