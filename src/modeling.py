"""Leakage-free Linear Regression and K-Means Clinical Profile Clustering."""

from __future__ import annotations

from typing import Iterable, Optional, Sequence

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    calinski_harabasz_score,
    davies_bouldin_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    silhouette_score,
)
from sklearn.model_selection import GroupKFold, KFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from statsmodels.stats.diagnostic import het_breuschpagan
from statsmodels.stats.outliers_influence import variance_inflation_factor

FEATURE_LABELS = {
    "fn_fasting_glucose_median": "Fasting Glucose (mg/dL)",
    "log1p_triglycerides": "log(1 + Triglycerides)",
    "fn_triglycerides_median": "Triglycerides (mg/dL)",
    "fn_cholesterol_median": "Total Cholesterol (mg/dL)",
    "bmi_median": "BMI (kg/m²)",
    "fn_ta_systolic_median": "Systolic BP (mmHg)",
    "fn_ta_diastolic_median": "Diastolic BP (mmHg)",
    "age_at_wx": "Age (years)",
    "sex_male": "Sex (Male = 1)",
    "count_cx_w": "Visit Count (window X)",
    "log1p_visits": "log(1 + Visit Count)",
    "antidiabetics_count": "Antidiabetic Prescriptions",
    "has_htn": "Hypertension Diagnosis",
    "in_glucose_median": "Blood Glucose (mg/dL)",
}


def _regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    return {
        "MAE": round(float(mean_absolute_error(y_true, y_pred)), 4),
        "RMSE": round(rmse, 4),
        "R2": round(float(r2_score(y_true, y_pred)), 4),
    }


def fit_simple_linear_regression(
    df: pd.DataFrame,
    feature: str = "fn_fasting_glucose_median",
    target: str = "fn_hemoglobin_median",
    test_size: float = 0.20,
    random_state: int = 42,
) -> dict:
    """Fit and validate Simple Linear Regression on a patient-unique cohort."""
    sub = df[[feature, target]].dropna().copy()
    X = sub[[feature]]
    y = sub[target]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )

    pipe = Pipeline([("model", LinearRegression())])
    pipe.fit(X_train, y_train)

    y_pred_train = pipe.predict(X_train)
    y_pred_test = pipe.predict(X_test)

    cv = KFold(n_splits=5, shuffle=True, random_state=random_state)
    cv_res = cross_validate(
        pipe,
        X,
        y,
        cv=cv,
        scoring={
            "mae": "neg_mean_absolute_error",
            "rmse": "neg_root_mean_squared_error",
            "r2": "r2",
        },
    )

    # Statsmodels OLS on training set for exact p-values & 95% CIs
    X_tr_sm = sm.add_constant(X_train)
    ols = sm.OLS(y_train, X_tr_sm).fit()
    ci = ols.conf_int()

    return {
        "n_total": len(sub),
        "n_train": len(X_train),
        "n_test": len(X_test),
        "feature": feature,
        "target": target,
        "intercept": float(ols.params["const"]),
        "slope": float(ols.params[feature]),
        "slope_95ci": (float(ci.loc[feature, 0]), float(ci.loc[feature, 1])),
        "slope_p_value": float(ols.pvalues[feature]),
        "train_metrics": _regression_metrics(y_train.to_numpy(), y_pred_train),
        "test_metrics": _regression_metrics(y_test.to_numpy(), y_pred_test),
        "cv5_metrics": {
            "MAE_mean": round(float(-cv_res["test_mae"].mean()), 4),
            "MAE_std": round(float(cv_res["test_mae"].std()), 4),
            "RMSE_mean": round(float(-cv_res["test_rmse"].mean()), 4),
            "RMSE_std": round(float(cv_res["test_rmse"].std()), 4),
            "R2_mean": round(float(cv_res["test_r2"].mean()), 4),
            "R2_std": round(float(cv_res["test_r2"].std()), 4),
        },
        "X_test": X_test,
        "y_test": y_test,
        "y_pred_test": y_pred_test,
        "ols_summary_table": pd.DataFrame(
            {
                "term": ols.params.index,
                "coef": ols.params.values.round(5),
                "std_err": ols.bse.values.round(5),
                "t_stat": ols.tvalues.values.round(3),
                "p_value": ols.pvalues.values,
                "ci_low": ci[0].values.round(5),
                "ci_high": ci[1].values.round(5),
            }
        ),
    }


def fit_multiple_linear_regression(
    df: pd.DataFrame,
    features: Sequence[str],
    target: str = "fn_hemoglobin_median",
    test_size: float = 0.20,
    random_state: int = 42,
) -> dict:
    """Fit and validate Multiple Linear Regression with VIF and residual diagnostics."""
    feat_list = list(features)
    sub = df[feat_list + [target]].dropna().copy()
    X = sub[feat_list]
    y = sub[target]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )

    # Leakage-free pipeline (scaling fitted strictly inside training data/folds)
    pipe = Pipeline([("scaler", StandardScaler()), ("model", LinearRegression())])
    pipe.fit(X_train, y_train)
    y_pred_train = pipe.predict(X_train)
    y_pred_test = pipe.predict(X_test)

    cv = KFold(n_splits=5, shuffle=True, random_state=random_state)
    cv_res = cross_validate(
        pipe,
        X,
        y,
        cv=cv,
        scoring={
            "mae": "neg_mean_absolute_error",
            "rmse": "neg_root_mean_squared_error",
            "r2": "r2",
        },
    )

    # Raw-unit OLS on training data for clinical coefficient interpretability
    X_tr_sm = sm.add_constant(X_train)
    ols_raw = sm.OLS(y_train, X_tr_sm).fit()
    ci = ols_raw.conf_int()

    # Standardized OLS on training data for standardized beta comparison
    scaler_tr = StandardScaler()
    X_tr_std = pd.DataFrame(
        scaler_tr.fit_transform(X_train), columns=feat_list, index=X_train.index
    )
    y_tr_std = (y_train - y_train.mean()) / y_train.std(ddof=0)
    ols_std = sm.OLS(y_tr_std, sm.add_constant(X_tr_std)).fit()

    # Multicollinearity VIF on training design matrix
    vif_vals = []
    X_tr_mat = X_tr_sm.to_numpy(dtype=float)
    for i, col in enumerate(X_tr_sm.columns):
        vif_vals.append(
            np.nan if col == "const" else round(float(variance_inflation_factor(X_tr_mat, i)), 3)
        )

    coef_table = pd.DataFrame(
        {
            "feature": ols_raw.params.index,
            "label": [FEATURE_LABELS.get(c, c) for c in ols_raw.params.index],
            "coef_raw": ols_raw.params.values.round(5),
            "std_err": ols_raw.bse.values.round(5),
            "std_beta": [
                0.0 if c == "const" else round(float(ols_std.params[c]), 4)
                for c in ols_raw.params.index
            ],
            "t_stat": ols_raw.tvalues.values.round(3),
            "p_value": ols_raw.pvalues.values,
            "ci_low": ci[0].values.round(5),
            "ci_high": ci[1].values.round(5),
            "vif": vif_vals,
        }
    )

    # Residual diagnostics on training & test residuals
    bp_lm, bp_p, _, _ = het_breuschpagan(ols_raw.resid, ols_raw.model.exog)
    test_resid = y_test.to_numpy() - y_pred_test
    jb_stat, jb_p = stats.jarque_bera(test_resid)

    return {
        "n_total": len(sub),
        "n_train": len(X_train),
        "n_test": len(X_test),
        "features": feat_list,
        "target": target,
        "train_metrics": _regression_metrics(y_train.to_numpy(), y_pred_train),
        "test_metrics": _regression_metrics(y_test.to_numpy(), y_pred_test),
        "train_adj_r2": round(float(ols_raw.rsquared_adj), 4),
        "f_stat": round(float(ols_raw.fvalue), 2),
        "f_pvalue": float(ols_raw.f_pvalue),
        "cv5_metrics": {
            "MAE_mean": round(float(-cv_res["test_mae"].mean()), 4),
            "MAE_std": round(float(cv_res["test_mae"].std()), 4),
            "RMSE_mean": round(float(-cv_res["test_rmse"].mean()), 4),
            "RMSE_std": round(float(cv_res["test_rmse"].std()), 4),
            "R2_mean": round(float(cv_res["test_r2"].mean()), 4),
            "R2_std": round(float(cv_res["test_r2"].std()), 4),
        },
        "diagnostics": {
            "max_vif": float(coef_table["vif"].dropna().max()),
            "breusch_pagan_lm": round(float(bp_lm), 2),
            "breusch_pagan_p": float(bp_p),
            "test_resid_skew": round(float(stats.skew(test_resid)), 3),
            "test_resid_kurtosis": round(float(stats.kurtosis(test_resid)), 3),
            "test_jarque_bera_p": float(jb_p),
        },
        "coef_table": coef_table,
        "X_test": X_test,
        "y_test": y_test,
        "y_pred_test": y_pred_test,
    }


def compare_patient_grouped_vs_naive_cv(
    multi_window_df: pd.DataFrame,
    features: Sequence[str],
    target: str = "fn_hemoglobin_median",
    patient_col: str = "cx_curp",
    random_state: int = 42,
) -> pd.DataFrame:
    """Compare Patient-Grouped 5-fold CV vs Naive Random 5-fold CV on multi-window data."""
    feat_list = list(features)
    sub = multi_window_df[[patient_col, target] + feat_list].dropna().copy()
    X = sub[feat_list]
    y = sub[target]
    groups = sub[patient_col]

    pipe = Pipeline([("scaler", StandardScaler()), ("model", LinearRegression())])
    scoring = {
        "mae": "neg_mean_absolute_error",
        "rmse": "neg_root_mean_squared_error",
        "r2": "r2",
    }

    gkf = GroupKFold(n_splits=5)
    g_res = cross_validate(pipe, X, y, groups=groups, cv=gkf, scoring=scoring)

    rkf = KFold(n_splits=5, shuffle=True, random_state=random_state)
    r_res = cross_validate(pipe, X, y, cv=rkf, scoring=scoring)

    return pd.DataFrame(
        [
            {
                "validation_strategy": "Patient-Grouped 5-Fold CV (GroupKFold — leakage-free)",
                "n_windows": len(sub),
                "n_unique_patients": int(groups.nunique()),
                "MAE": round(float(-g_res["test_mae"].mean()), 4),
                "RMSE": round(float(-g_res["test_rmse"].mean()), 4),
                "R2": round(float(g_res["test_r2"].mean()), 4),
            },
            {
                "validation_strategy": "Naive Row-Level 5-Fold CV (KFold — patient/window leakage)",
                "n_windows": len(sub),
                "n_unique_patients": int(groups.nunique()),
                "MAE": round(float(-r_res["test_mae"].mean()), 4),
                "RMSE": round(float(-r_res["test_rmse"].mean()), 4),
                "R2": round(float(r_res["test_r2"].mean()), 4),
            },
        ]
    )


# ---------------------------------------------------------------------------
# Personal Initiative: K-Means Unsupervised Clinical Profile Discovery
# ---------------------------------------------------------------------------

def _transform_cluster_matrix(
    df: pd.DataFrame,
    features: Sequence[str],
    log_features: Optional[Sequence[str]] = None,
) -> tuple[np.ndarray, StandardScaler]:
    X_work = df[list(features)].copy()
    if log_features:
        for col in log_features:
            if col in X_work.columns:
                X_work[col] = np.log1p(X_work[col])
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_work.to_numpy(dtype=float))
    return X_scaled, scaler


def evaluate_kmeans_range(
    df: pd.DataFrame,
    features: Sequence[str],
    log_features: Optional[Sequence[str]] = ("in_glucose_median", "bmi_median"),
    k_range: Iterable[int] = range(2, 9),
    random_state: int = 42,
    silhouette_sample_size: int = 5000,
) -> pd.DataFrame:
    """Evaluate K-Means across candidate K values via Elbow, Silhouette, CH & DB."""
    X_scaled, _ = _transform_cluster_matrix(df, features, log_features)
    X_sil = X_scaled.astype(np.float32)
    rows = []
    for k in k_range:
        km = KMeans(n_clusters=k, n_init=15, max_iter=300, random_state=random_state)
        labels = km.fit_predict(X_scaled)
        sil = float(
            silhouette_score(
                X_sil,
                labels,
                sample_size=min(silhouette_sample_size, len(X_sil)),
                random_state=random_state,
            )
        )
        ch = float(calinski_harabasz_score(X_scaled, labels))
        db = float(davies_bouldin_score(X_scaled, labels))
        rows.append(
            {
                "k": int(k),
                "inertia": round(float(km.inertia_), 1),
                "silhouette": round(sil, 4),
                "calinski_harabasz": round(ch, 1),
                "davies_bouldin": round(db, 4),
            }
        )
    return pd.DataFrame(rows)


def fit_final_kmeans(
    df: pd.DataFrame,
    features: Sequence[str],
    k: int = 4,
    log_features: Optional[Sequence[str]] = ("in_glucose_median", "bmi_median"),
    random_state: int = 42,
    silhouette_sample_size: int = 5000,
) -> dict:
    """Fit final K-Means model and produce clinical & post-hoc profile summaries."""
    feat_list = list(features)
    X_scaled, _ = _transform_cluster_matrix(df, feat_list, log_features)

    km = KMeans(n_clusters=k, n_init=20, max_iter=400, random_state=random_state)
    raw_labels = km.fit_predict(X_scaled)

    # Order clusters deterministically from lowest to highest mean blood glucose (or age)
    order_col = "in_glucose_median" if "in_glucose_median" in df.columns else feat_list[0]
    work = df.copy()
    work["_raw_cluster"] = raw_labels
    order = (
        work.groupby("_raw_cluster")[order_col]
        .median()
        .sort_values()
        .index.tolist()
    )
    remap = {old: new_idx + 1 for new_idx, old in enumerate(order)}
    work["cluster"] = work["_raw_cluster"].map(remap).astype(int)
    work.drop(columns=["_raw_cluster"], inplace=True)

    # Recompute standardized centroid z-scores in clean cluster order
    z_df = pd.DataFrame(X_scaled, columns=[FEATURE_LABELS.get(c, c) for c in feat_list])
    z_df["cluster"] = work["cluster"].values
    centroid_zscores = z_df.groupby("cluster").mean().round(2)
    centroid_zscores.index = [f"Cluster {c}" for c in centroid_zscores.index]

    # 2D PCA for visualization
    pca = PCA(n_components=2, random_state=random_state)
    coords = pca.fit_transform(X_scaled)
    pca_df = pd.DataFrame(
        {"PC1": coords[:, 0], "PC2": coords[:, 1], "cluster": work["cluster"].values}
    )

    sil = float(
        silhouette_score(
            X_scaled.astype(np.float32),
            work["cluster"].values,
            sample_size=min(silhouette_sample_size, len(X_scaled)),
            random_state=random_state,
        )
    )

    # Original-unit clinical profile summary (medians & IQRs)
    prof_rows = []
    posthoc_rows = []
    for cid, g in work.groupby("cluster"):
        row_p = {
            "cluster": int(cid),
            "n_patients": int(len(g)),
            "share_pct": round(100.0 * len(g) / len(work), 2),
        }
        for col in feat_list:
            lbl = FEATURE_LABELS.get(col, col)
            row_p[f"{lbl} [med (IQR)]"] = (
                f"{g[col].median():.1f} ({g[col].quantile(0.25):.1f}–{g[col].quantile(0.75):.1f})"
            )
        prof_rows.append(row_p)

        posthoc_rows.append(
            {
                "cluster": int(cid),
                "n_patients": int(len(g)),
                "share_pct": round(100.0 * len(g) / len(work), 2),
                "female_pct": round(100.0 * float((g["cs_sex"] == "F").mean()), 1) if "cs_sex" in g.columns else np.nan,
                "t2d_pct": round(100.0 * float(g["has_t2d"].mean()), 1) if "has_t2d" in g.columns else np.nan,
                "t2d_comp_pct": round(100.0 * float(g["has_t2d_complication"].mean()), 1) if "has_t2d_complication" in g.columns else np.nan,
                "htn_pct": round(100.0 * float(g["has_htn"].mean()), 1) if "has_htn" in g.columns else np.nan,
                "dyslip_pct": round(100.0 * float(g["has_dyslip"].mean()), 1) if "has_dyslip" in g.columns else np.nan,
                "antidiab_pct": round(100.0 * float(g["has_antidiab"].mean()), 1) if "has_antidiab" in g.columns else np.nan,
                "future_any_e11_pct": round(100.0 * float(g["future_any_e11_y"].mean()), 1) if "future_any_e11_y" in g.columns else np.nan,
                "future_t2d_comp_pct": round(100.0 * float(g["future_t2d_complication_y"].mean()), 1) if "future_t2d_complication_y" in g.columns else np.nan,
            }
        )

    return {
        "k": int(k),
        "n_patients": len(work),
        "inertia": round(float(km.inertia_), 1),
        "silhouette": round(sil, 4),
        "pca_explained_variance": pca.explained_variance_ratio_.tolist(),
        "pca_df": pca_df,
        "centroid_zscores": centroid_zscores,
        "profile_summary": pd.DataFrame(prof_rows),
        "posthoc_summary": pd.DataFrame(posthoc_rows),
        "clustered_df": work,
    }
