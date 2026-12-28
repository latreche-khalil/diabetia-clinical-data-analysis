"""Statistical hypothesis testing and analytical visualization utilities."""

from __future__ import annotations

from itertools import combinations
from pathlib import Path
from typing import Iterable, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats

# Consistent publication-ready visual styling
PALETTE_T2D = {
    "Without T2D": "#2B6CB0",
    "T2D without complications": "#DD6B20",
    "T2D with complications": "#C53030",
}
PALETTE_CLUSTERS = ["#1B4F72", "#2E86C1", "#28B463", "#D68910", "#C0392B", "#7D3C98"]


def configure_plot_style() -> None:
    """Apply clean academic Matplotlib/Seaborn aesthetics."""
    sns.set_theme(style="whitegrid", context="notebook", font_scale=1.05)
    plt.rcParams.update(
        {
            "figure.dpi": 130,
            "savefig.dpi": 200,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "legend.frameon": True,
            "legend.facecolor": "white",
            "legend.framealpha": 0.9,
        }
    )


def _format_p(p: float) -> str:
    if pd.isna(p):
        return "NaN"
    if p < 1e-300:
        return "< 1e-300"
    if p < 0.0001:
        return f"{p:.2e}"
    return f"{p:.4f}"


# ---------------------------------------------------------------------------
# 1. Statistical Hypothesis Testing Suite
# ---------------------------------------------------------------------------

def run_correlation_tests(
    df: pd.DataFrame,
    pairs: Sequence[Tuple[str, str, str]],
) -> pd.DataFrame:
    """Compute Pearson r and Spearman rho with p-values and 95% Fisher-z CI.

    Each element of `pairs` is `(col_x, col_y, clinical_label)`.
    """
    rows = []
    for col_x, col_y, label in pairs:
        sub = df[[col_x, col_y]].dropna()
        n = len(sub)
        if n < 10:
            continue
        r_p, p_p = stats.pearsonr(sub[col_x], sub[col_y])
        r_s, p_s = stats.spearmanr(sub[col_x], sub[col_y])
        # 95% CI for Pearson r via Fisher z-transform
        z = np.arctanh(np.clip(r_p, -0.999999, 0.999999))
        se = 1.0 / np.sqrt(max(n - 3, 1))
        ci_lo = float(np.tanh(z - 1.96 * se))
        ci_hi = float(np.tanh(z + 1.96 * se))

        rows.append(
            {
                "pair": label,
                "var_x": col_x,
                "var_y": col_y,
                "n": n,
                "pearson_r": round(float(r_p), 4),
                "pearson_95ci": f"[{ci_lo:.3f}, {ci_hi:.3f}]",
                "pearson_p": _format_p(float(p_p)),
                "spearman_rho": round(float(r_s), 4),
                "spearman_p": _format_p(float(p_s)),
            }
        )
    return pd.DataFrame(rows)


def run_chi_square_tests(
    df: pd.DataFrame,
    pairs: Sequence[Tuple[str, str, str]],
) -> pd.DataFrame:
    """Run Pearson Chi-square tests of independence with Cramer's V effect size."""
    rows = []
    for col_a, col_b, label in pairs:
        sub = df[[col_a, col_b]].dropna()
        ct = pd.crosstab(sub[col_a], sub[col_b])
        chi2, p_val, dof, _ = stats.chi2_contingency(ct)
        n = int(ct.to_numpy().sum())
        min_dim = min(ct.shape[0] - 1, ct.shape[1] - 1)
        cramers_v = float(np.sqrt(chi2 / (n * max(min_dim, 1))))
        if cramers_v < 0.10:
            mag = "Negligible/Small"
        elif cramers_v < 0.30:
            mag = "Small-to-Moderate"
        elif cramers_v < 0.50:
            mag = "Moderate-to-Large"
        else:
            mag = "Large"
        rows.append(
            {
                "test_label": label,
                "var_row": col_a,
                "var_col": col_b,
                "n": n,
                "chi2_stat": round(float(chi2), 2),
                "dof": int(dof),
                "p_value": _format_p(float(p_val)),
                "cramers_v": round(cramers_v, 4),
                "effect_magnitude": mag,
            }
        )
    return pd.DataFrame(rows)


def run_group_comparison_tests(
    df: pd.DataFrame,
    numeric_cols: Sequence[Tuple[str, str]],
    group_col: str = "t2d_group",
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Compare numeric clinical indicators across independent T2D strata.

    Computes both non-parametric Kruskal-Wallis H-test (with epsilon-squared
    effect size) and Welch's one-way ANOVA (robust to unequal variances), plus
    Bonferroni-corrected pairwise Mann-Whitney U post-hoc tests.
    """
    groups = [g for g in df[group_col].dropna().unique()]
    if hasattr(df[group_col], "cat"):
        groups = [g for g in df[group_col].cat.categories if g in groups]

    omnibus_rows = []
    posthoc_rows = []

    for col, label in numeric_cols:
        sub = df[[group_col, col]].dropna()
        arrays = [sub.loc[sub[group_col] == g, col].to_numpy() for g in groups]
        ns = [len(a) for a in arrays]
        if any(n < 10 for n in ns):
            continue

        N = sum(ns)
        k = len(arrays)
        h_stat, kw_p = stats.kruskal(*arrays)
        # Epsilon-squared effect size for Kruskal-Wallis: (H - k + 1) / (N - k)
        eps_sq = max(0.0, float((h_stat - k + 1) / max(N - k, 1)))

        # Welch's one-way ANOVA (does not assume equal variances)
        means = np.array([a.mean() for a in arrays])
        variances = np.array([a.var(ddof=1) for a in arrays])
        weights = np.array(ns) / np.maximum(variances, 1e-12)
        w_sum = weights.sum()
        grand_mean = (weights * means).sum() / w_sum
        num = ((weights * (means - grand_mean) ** 2).sum()) / (k - 1)
        term = np.sum(((1.0 - weights / w_sum) ** 2) / (np.array(ns) - 1))
        denom = 1.0 + (2.0 * (k - 2) / (k**2 - 1)) * term
        welch_f = float(num / denom)
        df2 = float((k**2 - 1) / (3.0 * term)) if term > 0 else float(N - k)
        welch_p = float(1.0 - stats.f.cdf(welch_f, k - 1, df2))

        med_strs = {
            f"median_{g}": f"{np.median(a):.1f} ({np.percentile(a, 25):.1f}-{np.percentile(a, 75):.1f})"
            for g, a in zip(groups, arrays)
        }
        omnibus_rows.append(
            {
                "variable": label,
                "column": col,
                "n_total": N,
                **med_strs,
                "kruskal_H": round(float(h_stat), 2),
                "kruskal_p": _format_p(float(kw_p)),
                "epsilon_sq": round(eps_sq, 4),
                "welch_F": round(welch_f, 2),
                "welch_p": _format_p(welch_p),
            }
        )

        # Pairwise Mann-Whitney U with Bonferroni correction
        pairs = list(combinations(zip(groups, arrays), 2))
        n_pairs = len(pairs)
        for (g1, a1), (g2, a2) in pairs:
            u_stat, p_raw = stats.mannwhitneyu(a1, a2, alternative="two-sided")
            p_bonf = min(1.0, float(p_raw) * n_pairs)
            # Rank-biserial correlation: r = 1 - 2U / (n1 * n2) (signed: med2 - med1 direction)
            rbc = float((2.0 * u_stat) / (len(a1) * len(a2)) - 1.0)
            posthoc_rows.append(
                {
                    "variable": label,
                    "group_1": g1,
                    "group_2": g2,
                    "median_1": round(float(np.median(a1)), 2),
                    "median_2": round(float(np.median(a2)), 2),
                    "diff_med_2_minus_1": round(float(np.median(a2) - np.median(a1)), 2),
                    "p_bonferroni": _format_p(p_bonf),
                    "rank_biserial_r": round(-rbc, 4),
                }
            )

    return pd.DataFrame(omnibus_rows), pd.DataFrame(posthoc_rows)


def run_paired_longitudinal_tests(
    paired_df: pd.DataFrame,
    variables: Sequence[Tuple[str, str]],
) -> pd.DataFrame:
    """Run Wilcoxon signed-rank paired tests on strictly non-overlapping windows."""
    rows = []
    for col, label in variables:
        c0, c1 = f"{col}_t0", f"{col}_t1"
        sub = paired_df[[c0, c1, "followup_gap_years"]].dropna()
        if len(sub) < 20:
            continue
        diff = sub[c1] - sub[c0]
        nonzero = diff[diff != 0]
        w_stat, p_val = stats.wilcoxon(sub[c0], sub[c1], zero_method="wilcox")
        # Matched-pairs rank-biserial effect size
        n_nz = len(nonzero)
        ranks = stats.rankdata(np.abs(nonzero))
        r_pos = float(ranks[nonzero > 0].sum())
        r_neg = float(ranks[nonzero < 0].sum())
        rbc = (r_pos - r_neg) / max(r_pos + r_neg, 1.0)

        rows.append(
            {
                "variable": label,
                "n_paired_patients": len(sub),
                "median_gap_years": round(float(sub["followup_gap_years"].median()), 1),
                "baseline_median": round(float(sub[c0].median()), 2),
                "followup_median": round(float(sub[c1].median()), 2),
                "median_change": round(float(diff.median()), 2),
                "mean_change": round(float(diff.mean()), 2),
                "wilcoxon_W": round(float(w_stat), 1),
                "p_value": _format_p(float(p_val)),
                "rank_biserial_r": round(float(rbc), 4),
            }
        )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 2. Analytical Visualizations (High-DPI Academic Figures)
# ---------------------------------------------------------------------------

def plot_window_and_patient_structure(
    active_df: pd.DataFrame,
    raw_df: pd.DataFrame,
    save_path: Optional[Path] = None,
) -> plt.Figure:
    """Figure 1: Repeated-patient multiplicity & care unit composition."""
    configure_plot_style()
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8))

    # Left: Distribution of observation windows per unique patient
    w_counts = raw_df.groupby("cx_curp")["window"].count().value_counts().sort_index()
    bars = axes[0].bar(w_counts.index, w_counts.values / 1000.0, color="#2B6CB0", edgecolor="white")
    axes[0].set_title("A. Repeated Observation Windows per Unique Patient (N = 137,131)")
    axes[0].set_xlabel("Number of 2-Year Sliding Windows per Patient")
    axes[0].set_ylabel("Number of Patients (Thousands)")
    axes[0].set_xticks(w_counts.index)
    for bar, val in zip(bars[:3], w_counts.values[:3]):
        axes[0].text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 1.2,
            f"{val:,}",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
        )
    axes[0].annotate(
        "71.9% of patients appear in\n2–15 overlapping windows\n(91.9% of all rows)",
        xy=(2.5, 42),
        xytext=(5.5, 44),
        fontsize=9.5,
        bbox=dict(boxstyle="round,pad=0.4", facecolor="#EDF2F7", edgecolor="#2B6CB0"),
        arrowprops=dict(arrowstyle="->", color="#2B6CB0"),
    )

    # Right: Baseline active patients by IMSS primary care unit and T2D status
    bl = (
        active_df.sort_values(["cx_curp", "window"])
        .drop_duplicates("cx_curp", keep="first")
    )
    ct = pd.crosstab(bl["careunit"], bl["t2d_group"])
    ct = ct.loc[ct.sum(axis=1).sort_values(ascending=True).index]
    bottom = np.zeros(len(ct))
    for grp in ct.columns:
        vals = ct[grp].values / 1000.0
        axes[1].barh(
            ct.index,
            vals,
            left=bottom,
            label=grp,
            color=PALETTE_T2D.get(grp, "#718096"),
            edgecolor="white",
        )
        bottom += vals
    axes[1].set_title("B. Baseline Adult Cohort by IMSS Care Unit & T2D Status (N = 136,674)")
    axes[1].set_xlabel("Unique Baseline Patients (Thousands)")
    axes[1].set_ylabel("IMSS Care Unit (Michoacán)")
    axes[1].legend(title="Baseline T2D Stratum", loc="lower right", fontsize=8.5)

    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, bbox_inches="tight")
    return fig


def plot_missingness_mechanisms(
    baseline_df: pd.DataFrame,
    save_path: Optional[Path] = None,
) -> plt.Figure:
    """Figure 2: Baseline availability (%) overall & by IMSS care unit (MNAR evidence)."""
    configure_plot_style()
    lab_map = {
        "bmi_median": "BMI (derived)",
        "fn_ta_systolic_median": "Systolic BP",
        "fn_temperature_median": "Temperature",
        "in_heart_rate_median": "Heart Rate",
        "in_glucose_median": "Blood Glucose (in_glucose)",
        "fn_cholesterol_median": "Total Cholesterol",
        "fn_fasting_glucose_median": "Fasting Glucose",
        "fn_triglycerides_median": "Triglycerides",
        "fn_glycemia_median": "Glycemia",
        "fn_creatinine_median": "Creatinine",
        "fn_aurico_median": "Uric Acid",
        "fn_hemoglobin_median": "HbA1c (%)",
        "fn_urea_median": "Urea",
    }
    cols = [c for c in lab_map if c in baseline_df.columns]
    avail = (baseline_df[cols].notna().mean() * 100.0).sort_values(ascending=True)
    avail.index = [lab_map[c] for c in avail.index]

    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.4), gridspec_kw={"width_ratios": [1.05, 1.25]})

    colors = ["#C53030" if v < 20 else ("#DD6B20" if v < 50 else "#2B6CB0") for v in avail.values]
    bars = axes[0].barh(avail.index, avail.values, color=colors, edgecolor="white")
    axes[0].set_xlim(0, 112)
    axes[0].set_title("A. Baseline Patient-Level Availability (N = 136,674)")
    axes[0].set_xlabel("Patients with Plausible Measurement (%)")
    for bar, val in zip(bars, avail.values):
        axes[0].text(val + 1.2, bar.get_y() + bar.get_height() / 2, f"{val:.1f}%", va="center", fontsize=8.5)

    # Right: Heatmap of lab availability (%) across care units
    lab_subset = [
        "in_glucose_median",
        "fn_cholesterol_median",
        "fn_fasting_glucose_median",
        "fn_triglycerides_median",
        "fn_glycemia_median",
        "fn_creatinine_median",
        "fn_hemoglobin_median",
    ]
    mat = (
        baseline_df.groupby("careunit")[lab_subset]
        .apply(lambda g: g.notna().mean() * 100.0)
    )
    mat.columns = [lab_map[c].replace(" (in_glucose)", "") for c in mat.columns]
    sns.heatmap(
        mat,
        annot=True,
        fmt=".1f",
        cmap="YlGnBu",
        linewidths=0.5,
        cbar_kws={"label": "Availability (%)"},
        ax=axes[1],
    )
    axes[1].set_title("B. Laboratory Recording Heterogeneity Across IMSS Care Units (%)")
    axes[1].set_xlabel("Laboratory Biomarker")
    axes[1].set_ylabel("Care Unit")
    axes[1].tick_params(axis="x", rotation=30)

    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, bbox_inches="tight")
    return fig


def plot_clinical_histograms(
    baseline_df: pd.DataFrame,
    save_path: Optional[Path] = None,
) -> plt.Figure:
    """Figure 3: Histograms & KDEs of 6 core clinical & biochemical variables."""
    configure_plot_style()
    specs = [
        ("age_at_wx", "Age at Baseline Window (years)", (18, 95), "#2B6CB0"),
        ("bmi_median", "Body Mass Index — BMI (kg/m²)", (14, 52), "#2F855A"),
        ("fn_ta_systolic_median", "Systolic Blood Pressure (mmHg)", (80, 185), "#B7791F"),
        ("in_glucose_median", "Blood Glucose — in_glucose (mg/dL)", (50, 350), "#DD6B20"),
        ("fn_fasting_glucose_median", "Fasting Glucose — T2D Module (mg/dL)", (55, 360), "#C53030"),
        ("fn_hemoglobin_median", "Hemoglobin HbA1c — T2D Module (%)", (4.0, 15.0), "#6B46C1"),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(14.5, 8.2))
    for ax, (col, title, xlim, color) in zip(axes.flat, specs):
        s = baseline_df[col].dropna()
        s_clip = s[(s >= xlim[0]) & (s <= xlim[1])]
        sns.histplot(s_clip, bins=38, kde=True, color=color, alpha=0.55, edgecolor="white", ax=ax)
        med = float(s.median())
        mean = float(s.mean())
        ax.axvline(med, color="#1A202C", linestyle="--", linewidth=1.6, label=f"Median: {med:.1f}")
        ax.axvline(mean, color="#E53E3E", linestyle=":", linewidth=1.6, label=f"Mean: {mean:.1f}")
        ax.set_title(f"{title}\n(n = {len(s):,})")
        ax.set_xlabel(title.split("—")[0].strip())
        ax.set_ylabel("Patient Count")
        ax.set_xlim(xlim)
        ax.legend(fontsize=8.5, loc="upper right")

    fig.suptitle(
        "Distributions of Key Baseline Clinical & Glycemic Indicators (Patient-Unique Cohort)",
        fontsize=13.5,
        fontweight="bold",
        y=1.01,
    )
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, bbox_inches="tight")
    return fig


def plot_boxplots_by_t2d(
    baseline_df: pd.DataFrame,
    save_path: Optional[Path] = None,
) -> plt.Figure:
    """Figure 4: Stratified boxplots comparing cardiometabolic markers across T2D groups."""
    configure_plot_style()
    specs = [
        ("age_at_wx", "Age (years)", (15, 98)),
        ("bmi_median", "BMI (kg/m²)", (14, 52)),
        ("fn_ta_systolic_median", "Systolic BP (mmHg)", (80, 190)),
        ("in_glucose_median", "Blood Glucose (mg/dL)", (50, 360)),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.6))
    for ax, (col, ylabel, ylim) in zip(axes.flat, specs):
        sub = baseline_df[["t2d_group", col]].dropna()
        sns.boxplot(
            data=sub,
            x="t2d_group",
            y=col,
            hue="t2d_group",
            palette=PALETTE_T2D,
            legend=False,
            width=0.52,
            fliersize=1.5,
            flierprops={"alpha": 0.2, "marker": "."},
            ax=ax,
        )
        ax.set_ylim(ylim)
        ax.set_xlabel("")
        ax.set_ylabel(ylabel)
        ax.set_title(f"{ylabel} by Baseline T2D Stratum (n = {len(sub):,})")
        ax.tick_params(axis="x", rotation=10)
        # Annotate group medians and means (reveals digit-preference effects such as SBP=120)
        for i, grp in enumerate(sub["t2d_group"].cat.categories):
            vals_g = sub.loc[sub["t2d_group"] == grp, col]
            med = float(vals_g.median())
            mean = float(vals_g.mean())
            ax.text(
                i,
                ylim[1] - 0.075 * (ylim[1] - ylim[0]),
                f"Med: {med:.1f}\nMean: {mean:.1f}",
                ha="center",
                fontsize=8.2,
                fontweight="bold",
                color="#1A202C",
                bbox=dict(boxstyle="round,pad=0.22", facecolor="white", alpha=0.88, edgecolor="#CBD5E0"),
            )

    fig.suptitle(
        "Cardiometabolic Disparities Across Baseline Type 2 Diabetes Strata (Kruskal-Wallis p < 1e-300)",
        fontsize=13.5,
        fontweight="bold",
        y=1.01,
    )
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, bbox_inches="tight")
    return fig


def plot_correlation_heatmap(
    baseline_df: pd.DataFrame,
    hba1c_df: pd.DataFrame,
    save_path: Optional[Path] = None,
) -> plt.Figure:
    """Figure 5: Dual Spearman correlation heatmaps (Full Cohort vs. T2D HbA1c Panel)."""
    configure_plot_style()
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 6.2))

    # Left: Full-cohort cardiometabolic indicators
    full_map = {
        "age_at_wx": "Age",
        "bmi_median": "BMI",
        "fn_ta_systolic_median": "Systolic BP",
        "fn_ta_diastolic_median": "Diastolic BP",
        "in_heart_rate_median": "Heart Rate",
        "in_glucose_median": "Blood Glucose",
        "count_cx_w": "Visit Count",
        "has_t2d": "T2D (dx)",
        "has_htn": "HTN (dx)",
    }
    corr_full = baseline_df[list(full_map.keys())].corr(method="spearman")
    corr_full.index = [full_map[c] for c in corr_full.index]
    corr_full.columns = [full_map[c] for c in corr_full.columns]
    mask_f = np.triu(np.ones_like(corr_full, dtype=bool), k=1)
    sns.heatmap(
        corr_full,
        mask=mask_f,
        annot=True,
        fmt=".2f",
        cmap="RdBu_r",
        center=0,
        vmin=-0.7,
        vmax=0.7,
        square=True,
        linewidths=0.5,
        cbar_kws={"shrink": 0.8, "label": "Spearman ρ"},
        ax=axes[0],
    )
    axes[0].set_title("A. Baseline Cohort Spearman Correlations (Pairwise, up to N = 136,674)")

    # Right: T2D HbA1c biochemical panel
    hb_map = {
        "fn_hemoglobin_median": "HbA1c (%)",
        "fn_fasting_glucose_median": "Fasting Glucose",
        "fn_triglycerides_median": "Triglycerides",
        "fn_cholesterol_median": "Total Chol.",
        "bmi_median": "BMI",
        "fn_ta_systolic_median": "Systolic BP",
        "fn_ta_diastolic_median": "Diastolic BP",
        "age_at_wx": "Age",
        "count_cx_w": "Visit Count",
    }
    corr_hb = hba1c_df[list(hb_map.keys())].corr(method="spearman")
    corr_hb.index = [hb_map[c] for c in corr_hb.index]
    corr_hb.columns = [hb_map[c] for c in corr_hb.columns]
    mask_h = np.triu(np.ones_like(corr_hb, dtype=bool), k=1)
    sns.heatmap(
        corr_hb,
        mask=mask_h,
        annot=True,
        fmt=".2f",
        cmap="RdBu_r",
        center=0,
        vmin=-0.7,
        vmax=0.7,
        square=True,
        linewidths=0.5,
        cbar_kws={"shrink": 0.8, "label": "Spearman ρ"},
        ax=axes[1],
    )
    axes[1].set_title(f"B. T2D HbA1c Biomarker Panel Spearman Correlations (N = {len(hba1c_df):,})")

    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, bbox_inches="tight")
    return fig


def plot_simple_regression(
    simple_res: dict,
    save_path: Optional[Path] = None,
) -> plt.Figure:
    """Figure 6: Simple Linear Regression — HbA1c (%) vs Fasting Glucose (mg/dL)."""
    configure_plot_style()
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2))

    X_test = simple_res["X_test"].iloc[:, 0].to_numpy()
    y_test = simple_res["y_test"].to_numpy()
    y_pred = simple_res["y_pred_test"]
    resid = y_test - y_pred

    # Left: Test-set scatter & OLS line
    axes[0].scatter(X_test, y_test, alpha=0.35, s=22, color="#2B6CB0", edgecolors="none", label="Held-out test patients")
    x_grid = np.linspace(np.percentile(X_test, 0.5), np.percentile(X_test, 99.5), 200)
    slope = simple_res["slope"]
    intercept = simple_res["intercept"]
    axes[0].plot(x_grid, intercept + slope * x_grid, color="#C53030", linewidth=2.3, label=f"OLS: HbA1c = {intercept:.2f} + {slope:.4f} × FG")
    axes[0].set_xlim(40, min(420, np.percentile(X_test, 99.8)))
    axes[0].set_ylim(3.5, 16.5)
    axes[0].set_xlabel("Fasting Glucose (mg/dL)")
    axes[0].set_ylabel("Hemoglobin HbA1c (%)")
    axes[0].set_title(
        f"A. Simple Linear Regression (Held-Out Test n = {len(y_test):,})\n"
        f"Test R² = {simple_res['test_metrics']['R2']:.3f} | RMSE = {simple_res['test_metrics']['RMSE']:.2f}% | MAE = {simple_res['test_metrics']['MAE']:.2f}%"
    )
    axes[0].legend(loc="upper left", fontsize=9)

    # Right: Residuals vs Fitted
    axes[1].scatter(y_pred, resid, alpha=0.35, s=22, color="#DD6B20", edgecolors="none")
    axes[1].axhline(0, color="#1A202C", linestyle="--", linewidth=1.4)
    axes[1].set_xlabel("Predicted HbA1c (%)")
    axes[1].set_ylabel("Residuals (Observed − Predicted, %)")
    axes[1].set_title("B. Residual Diagnostics (Held-Out Test Set)")
    axes[1].set_xlim(4.5, min(14.0, np.percentile(y_pred, 99.5)))

    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, bbox_inches="tight")
    return fig


def plot_multiple_regression_diagnostics(
    mult_res: dict,
    save_path: Optional[Path] = None,
) -> plt.Figure:
    """Figure 7: Multiple Linear Regression — Actual vs Predicted, Standardized Betas & Q-Q."""
    configure_plot_style()
    fig, axes = plt.subplots(1, 3, figsize=(16.0, 4.9))

    y_test = mult_res["y_test"].to_numpy()
    y_pred = mult_res["y_pred_test"]
    resid = y_test - y_pred

    # Panel A: Observed vs Predicted
    axes[0].scatter(y_pred, y_test, alpha=0.35, s=20, color="#2B6CB0", edgecolors="none")
    lo, hi = 4.0, 15.0
    axes[0].plot([lo, hi], [lo, hi], color="#C53030", linestyle="--", linewidth=1.8, label="Perfect fit (y = x)")
    axes[0].set_xlim(lo, hi)
    axes[0].set_ylim(lo, hi)
    axes[0].set_xlabel("Predicted HbA1c (%)")
    axes[0].set_ylabel("Observed HbA1c (%)")
    axes[0].set_title(
        f"A. Observed vs. Predicted (Test n = {len(y_test):,})\n"
        f"Test R² = {mult_res['test_metrics']['R2']:.3f} | RMSE = {mult_res['test_metrics']['RMSE']:.2f}%"
    )
    axes[0].legend(loc="upper left", fontsize=8.5)

    # Panel B: Standardized beta coefficients
    coef_df = mult_res["coef_table"].copy()
    coef_df = coef_df[coef_df["feature"] != "const"].sort_values("std_beta")
    colors = ["#C53030" if v > 0 else "#2B6CB0" for v in coef_df["std_beta"]]
    axes[1].barh(coef_df["label"], coef_df["std_beta"], color=colors, edgecolor="white")
    axes[1].axvline(0, color="#1A202C", linewidth=1.0)
    axes[1].set_xlabel("Standardized Coefficient (β, per 1 SD)")
    axes[1].set_title("B. Standardized Predictor Effects (Training OLS)")

    # Panel C: Residual Q-Q plot
    (osm, osr), (slope, intercept, _) = stats.probplot(resid, dist="norm")
    axes[2].scatter(osm, osr, s=14, alpha=0.5, color="#6B46C1", edgecolors="none")
    axes[2].plot(osm, slope * osm + intercept, color="#C53030", linewidth=1.8)
    axes[2].set_xlabel("Theoretical Normal Quantiles")
    axes[2].set_ylabel("Ordered Test Residuals (%)")
    axes[2].set_title("C. Normal Q-Q Plot of Held-Out Residuals")

    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, bbox_inches="tight")
    return fig


def plot_clustering_selection_and_pca(
    k_metrics_df: pd.DataFrame,
    cluster_res: dict,
    save_path: Optional[Path] = None,
) -> plt.Figure:
    """Figure 8: Personal Initiative — Elbow Method, Silhouette Score, and 2D PCA Clusters."""
    configure_plot_style()
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.9))
    best_k = cluster_res["k"]

    # Panel A: Elbow curve
    axes[0].plot(k_metrics_df["k"], k_metrics_df["inertia"] / 1000.0, marker="o", linewidth=2.2, color="#2B6CB0")
    axes[0].axvline(best_k, color="#C53030", linestyle="--", linewidth=1.5, label=f"Selected K = {best_k}")
    axes[0].set_xlabel("Number of Clusters (K)")
    axes[0].set_ylabel("Within-Cluster Sum of Squares (×10³)")
    axes[0].set_title("A. Elbow Method (Inertia vs. K)")
    axes[0].set_xticks(k_metrics_df["k"])
    axes[0].legend()

    # Panel B: Silhouette Score
    axes[1].plot(k_metrics_df["k"], k_metrics_df["silhouette"], marker="s", linewidth=2.2, color="#2F855A")
    axes[1].axvline(best_k, color="#C53030", linestyle="--", linewidth=1.5, label=f"Selected K = {best_k}")
    axes[1].set_xlabel("Number of Clusters (K)")
    axes[1].set_ylabel("Mean Silhouette Score")
    axes[1].set_title("B. Silhouette Score Across Candidate K")
    axes[1].set_xticks(k_metrics_df["k"])
    axes[1].legend()

    # Panel C: 2D PCA projection (subsampled cleanly for visual clarity)
    pca_df = cluster_res["pca_df"]
    rng = np.random.default_rng(42)
    if len(pca_df) > 8000:
        idx = rng.choice(len(pca_df), size=8000, replace=False)
        plot_df = pca_df.iloc[idx]
    else:
        plot_df = pca_df

    for cid in sorted(pca_df["cluster"].unique()):
        sub = plot_df[plot_df["cluster"] == cid]
        axes[2].scatter(
            sub["PC1"],
            sub["PC2"],
            s=10,
            alpha=0.35,
            color=PALETTE_CLUSTERS[cid % len(PALETTE_CLUSTERS)],
            label=f"Cluster {cid} (n={int((pca_df['cluster']==cid).sum()):,})",
            edgecolors="none",
        )
    evr = cluster_res["pca_explained_variance"]
    axes[2].set_xlabel(f"PC1 ({evr[0]*100:.1f}% variance)")
    axes[2].set_ylabel(f"PC2 ({evr[1]*100:.1f}% variance)")
    axes[2].set_title(f"C. K-Means Profiles in PCA Space (K = {best_k}, N = {len(pca_df):,})")
    axes[2].legend(markerscale=2.2, fontsize=8.5, loc="upper right")

    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, bbox_inches="tight")
    return fig


def plot_cluster_clinical_profiles(
    cluster_res: dict,
    save_path: Optional[Path] = None,
) -> plt.Figure:
    """Figure 9: Standardized cluster centroid heatmap & post-hoc clinical outcome rates."""
    configure_plot_style()
    fig, axes = plt.subplots(1, 2, figsize=(14.8, 5.2), gridspec_kw={"width_ratios": [1.15, 1.15]})

    # Left: Standardized z-score profile heatmap
    z_df = cluster_res["centroid_zscores"].copy()
    sns.heatmap(
        z_df,
        annot=True,
        fmt="+.2f",
        cmap="RdBu_r",
        center=0,
        vmin=-1.5,
        vmax=1.5,
        linewidths=0.6,
        cbar_kws={"label": "Standardized Centroid (z-score)"},
        ax=axes[0],
    )
    axes[0].set_title("A. Standardized Cardiometabolic Profile by Cluster (z-scores)")
    axes[0].set_xlabel("Clustering Feature (Purely Physiological)")
    axes[0].set_ylabel("Unsupervised Statistical Cluster")
    axes[0].tick_params(axis="y", rotation=0)
    axes[0].tick_params(axis="x", rotation=22)

    # Right: Post-hoc clinical condition & 1-year outcome prevalence (NOT used in K-Means)
    post = cluster_res["posthoc_summary"]
    metrics = ["t2d_pct", "htn_pct", "dyslip_pct", "future_t2d_comp_pct"]
    labels = ["Baseline T2D (%)", "Baseline HTN (%)", "Baseline Dyslipidemia (%)", "1-Yr T2D Complications (%)"]
    x = np.arange(len(post))
    width = 0.19
    bar_colors = ["#C53030", "#DD6B20", "#2B6CB0", "#6B46C1"]
    for i, (m, lbl, col) in enumerate(zip(metrics, labels, bar_colors)):
        axes[1].bar(x + (i - 1.5) * width, post[m].values, width=width, label=lbl, color=col, edgecolor="white")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels([f"Cluster {c}\n(n={n:,})" for c, n in zip(post["cluster"], post["n_patients"])])
    axes[1].set_ylabel("Prevalence / 1-Year Rate (%)")
    axes[1].set_title("B. Post-Hoc Clinical Burden & 1-Year Outcomes (External Validation)")
    axes[1].legend(fontsize=8.5, loc="upper left")

    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, bbox_inches="tight")
    return fig
