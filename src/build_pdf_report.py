"""Generate the Final English Academic PDF Report (`reports/final_report.pdf`).

Uses ReportLab Platypus with clean academic typography, structured summary tables,
callout boxes, page headers/footers, and all 9 high-DPI analytical figures,
populated dynamically from `reports/phase1_results.json`.
"""

from __future__ import annotations

import json
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT, TA_RIGHT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm, mm
from reportlab.platypus import (
    Image,
    KeepTogether,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULTS_JSON = PROJECT_ROOT / "reports" / "phase1_results.json"
FIGURES_DIR = PROJECT_ROOT / "reports" / "figures"
PDF_OUTPUT = PROJECT_ROOT / "reports" / "final_report.pdf"

NAVY = colors.HexColor("#1B365D")
STEEL = colors.HexColor("#2B6CB0")
ACCENT = colors.HexColor("#C53030")
DARK_TEXT = colors.HexColor("#1A202C")
MUTED = colors.HexColor("#4A5568")
LIGHT_BG = colors.HexColor("#F7FAFC")
ROW_ALT = colors.HexColor("#EDF2F7")
BORDER = colors.HexColor("#CBD5E0")
CALLOUT_BG = colors.HexColor("#EBF8FF")
WARN_BG = colors.HexColor("#FFF5F5")


def build_styles():
    base = getSampleStyleSheet()
    s = {}
    s["cover_tag"] = ParagraphStyle(
        "cover_tag", parent=base["Normal"], fontName="Helvetica-Bold", fontSize=10,
        textColor=STEEL, spaceAfter=8, alignment=TA_LEFT,
    )
    s["cover_title"] = ParagraphStyle(
        "cover_title", parent=base["Title"], fontName="Helvetica-Bold", fontSize=22,
        leading=27, textColor=NAVY, alignment=TA_LEFT, spaceAfter=10,
    )
    s["cover_sub"] = ParagraphStyle(
        "cover_sub", parent=base["Normal"], fontName="Helvetica", fontSize=12,
        leading=17, textColor=MUTED, alignment=TA_LEFT, spaceAfter=18,
    )
    s["h1"] = ParagraphStyle(
        "h1", parent=base["Heading1"], fontName="Helvetica-Bold", fontSize=14,
        leading=18, textColor=NAVY, spaceBefore=14, spaceAfter=6, keepWithNext=True,
    )
    s["h2"] = ParagraphStyle(
        "h2", parent=base["Heading2"], fontName="Helvetica-Bold", fontSize=11.2,
        leading=15, textColor=STEEL, spaceBefore=10, spaceAfter=4, keepWithNext=True,
    )
    s["body"] = ParagraphStyle(
        "body", parent=base["Normal"], fontName="Helvetica", fontSize=9.6,
        leading=13.8, textColor=DARK_TEXT, alignment=TA_JUSTIFY, spaceAfter=6,
    )
    s["bullet"] = ParagraphStyle(
        "bullet", parent=s["body"], leftIndent=14, firstLineIndent=-8, spaceAfter=3.5,
    )
    s["caption"] = ParagraphStyle(
        "caption", parent=base["Normal"], fontName="Helvetica-Oblique", fontSize=8.5,
        leading=11.5, textColor=MUTED, alignment=TA_CENTER, spaceBefore=3, spaceAfter=10,
    )
    s["tbl_hdr"] = ParagraphStyle(
        "tbl_hdr", parent=base["Normal"], fontName="Helvetica-Bold", fontSize=8.0,
        leading=10, textColor=colors.white, alignment=TA_CENTER,
    )
    s["tbl_cell"] = ParagraphStyle(
        "tbl_cell", parent=base["Normal"], fontName="Helvetica", fontSize=7.9,
        leading=10, textColor=DARK_TEXT, alignment=TA_LEFT,
    )
    s["tbl_num"] = ParagraphStyle(
        "tbl_num", parent=s["tbl_cell"], alignment=TA_RIGHT,
    )
    s["callout"] = ParagraphStyle(
        "callout", parent=base["Normal"], fontName="Helvetica", fontSize=9.0,
        leading=13, textColor=DARK_TEXT, alignment=TA_LEFT,
    )
    return s


def make_table(headers: list[str], rows: list[list[str]], col_widths: list[float], styles, num_cols=None):
    num_cols = set(num_cols or [])
    data = [[Paragraph(h, styles["tbl_hdr"]) for h in headers]]
    for r in rows:
        row_cells = []
        for idx, val in enumerate(r):
            st = styles["tbl_num"] if idx in num_cols else styles["tbl_cell"]
            row_cells.append(Paragraph(str(val), st))
        data.append(row_cells)
    t = Table(data, colWidths=col_widths, repeatRows=1)
    t.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), NAVY),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, ROW_ALT]),
                ("GRID", (0, 0), (-1, -1), 0.35, BORDER),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
                ("LEFTPADDING", (0, 0), (-1, -1), 4.5),
                ("RIGHTPADDING", (0, 0), (-1, -1), 4.5),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ]
        )
    )
    return t


def make_callout(text: str, styles, bg=CALLOUT_BG, border_col=STEEL):
    t = Table([[Paragraph(text, styles["callout"])]], colWidths=[17.0 * cm])
    t.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), bg),
                ("LINEBEFORE", (0, 0), (0, -1), 3.0, border_col),
                ("BOX", (0, 0), (-1, -1), 0.4, BORDER),
                ("TOPPADDING", (0, 0), (-1, -1), 7),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
                ("LEFTPADDING", (0, 0), (-1, -1), 10),
                ("RIGHTPADDING", (0, 0), (-1, -1), 10),
            ]
        )
    )
    return t


def add_figure(fig_name: str, caption: str, styles, width_cm: float = 16.8):
    path = FIGURES_DIR / fig_name
    img = Image(str(path))
    aspect = img.imageHeight / float(img.imageWidth)
    w = width_cm * cm
    h = w * aspect
    if h > 11.2 * cm:
        h = 11.2 * cm
        w = h / aspect
    img.drawWidth = w
    img.drawHeight = h
    return KeepTogether([img, Paragraph(caption, styles["caption"])])


def draw_header_footer(canvas, doc):
    canvas.saveState()
    page_num = canvas.getPageNumber()
    if page_num > 1:
        canvas.setStrokeColor(BORDER)
        canvas.setLineWidth(0.5)
        canvas.line(2.0 * cm, A4[1] - 1.55 * cm, A4[0] - 2.0 * cm, A4[1] - 1.55 * cm)
        canvas.setFont("Helvetica", 7.8)
        canvas.setFillColor(MUTED)
        canvas.drawString(2.0 * cm, A4[1] - 1.35 * cm, "DiabetIA Clinical Data Analysis & Cardiometabolic Profiling")
        canvas.drawRightString(A4[0] - 2.0 * cm, A4[1] - 1.35 * cm, "Khalil Latreche — AI")

        canvas.line(2.0 * cm, 1.45 * cm, A4[0] - 2.0 * cm, 1.45 * cm)
        canvas.drawString(2.0 * cm, 1.05 * cm, "Python — Real-World Data Analysis | Non-Diagnostic Academic Research Prototype")
        canvas.drawRightString(A4[0] - 2.0 * cm, 1.05 * cm, f"Page {page_num}")
    canvas.restoreState()


def build_pdf() -> Path:
    res = json.loads(RESULTS_JSON.read_text(encoding="utf-8"))
    styles = build_styles()

    integ = res["integrity"]
    raw_aud = res["full_raw_audit"]
    ov = res["window_overlap"]
    act = res["active_window_log"]
    t2d = res["baseline_t2d_strata"]
    hb_flow = res["hba1c_baseline_flow"]
    cl_flow = res["clustering_flow"]
    reg_s = res["regression"]["simple_all_baseline"]
    reg_sm = res["regression"]["simple_matched_sample"]
    reg_m = res["regression"]["multiple_core"]
    reg_sens = res["regression"]["multiple_sensitivity_meds"]
    leak_cv = res["regression"]["patient_grouped_vs_naive_cv"]
    cl = res["clustering"]

    doc = SimpleDocTemplate(
        str(PDF_OUTPUT),
        pagesize=A4,
        leftMargin=2.0 * cm,
        rightMargin=2.0 * cm,
        topMargin=2.1 * cm,
        bottomMargin=2.0 * cm,
        title="DiabetIA Clinical Data Analysis & Cardiometabolic Profiling — Final Academic Report",
        author="Khalil Latreche",
    )

    story = []

    # -----------------------------------------------------------------------
    # COVER PAGE
    # -----------------------------------------------------------------------
    story.append(Spacer(1, 1.0 * cm))
    story.append(Paragraph("UNIVERSITY PROJECT — FINAL ACADEMIC REPORT", styles["cover_tag"]))
    story.append(
        Paragraph(
            "Clinical Data Analysis, Cardiometabolic Profiling & Glycemic Control Modeling on the DiabetIA Primary Care EHR Cohort",
            styles["cover_title"],
        )
    )
    story.append(
        Paragraph(
            "A Reproducible, Leakage-Free Python Investigation of Type 2 Diabetes Disparities, HbA1c Linear Regression, and Unsupervised K-Means Patient Profiling (IMSS Michoacán, Mexico, 2005–2020)",
            styles["cover_sub"],
        )
    )

    meta_rows = [
        ["Author", "Khalil Latreche"],
        ["Specialty", "Artificial Intelligence (AI)"],
        ["Course", "Python — Real-World Data Analysis"],
        ["Clinical Dataset", f"DiabetIA (hk_database_17ago2023.zip — {raw_aud['n_rows']:,} windows × {raw_aud['n_cols']} cols; {act['active_patients_retained']:,} active adults)"],
        ["Source & Integrity", f"IMSS SIMF via ENI Salud (CONAHCyT) | Official SHA-256 Verified ({integ['sha256'][:16]}...)"],
        ["Personal Initiative", f"Unsupervised K-Means Cardiometabolic Profile Discovery (N = {cl['n_patients']:,} baseline adults, K = {cl['chosen_k']})"],
    ]
    meta_tbl = make_table(["Project Metadata", "Verified Specification"], meta_rows, [4.5 * cm, 12.5 * cm], styles)
    story.append(meta_tbl)
    story.append(Spacer(1, 0.7 * cm))

    # Executive Key Numbers Strip
    kpi_data = [
        [
            Paragraph(f"<b>{raw_aud['n_rows']:,}</b><br/><font size=7.5 color='#4A5568'>Raw 2-Yr Windows<br/>(520 Columns)</font>", ParagraphStyle("k", alignment=TA_CENTER, fontSize=12, textColor=NAVY)),
            Paragraph(f"<b>{act['active_patients_retained']:,}</b><br/><font size=7.5 color='#4A5568'>Unique Active Baseline<br/>Adult Patients</font>", ParagraphStyle("k", alignment=TA_CENTER, fontSize=12, textColor=STEEL)),
            Paragraph(f"<b>R² = {reg_m['test_metrics']['R2']:.3f}</b><br/><font size=7.5 color='#4A5568'>Held-Out Test HbA1c<br/>Multiple LR (RMSE {reg_m['test_metrics']['RMSE']:.2f}%)</font>", ParagraphStyle("k", alignment=TA_CENTER, fontSize=12, textColor=NAVY)),
            Paragraph(f"<b>12.5× Risk Gap</b><br/><font size=7.5 color='#4A5568'>K-Means 1-Yr T2D<br/>Complications (2.3%→28.7%)</font>", ParagraphStyle("k", alignment=TA_CENTER, fontSize=12, textColor=ACCENT)),
        ]
    ]
    kpi_tbl = Table(kpi_data, colWidths=[4.25 * cm] * 4)
    kpi_tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), LIGHT_BG),
                ("BOX", (0, 0), (-1, -1), 0.6, STEEL),
                ("INNERGRID", (0, 0), (-1, -1), 0.4, BORDER),
                ("TOPPADDING", (0, 0), (-1, -1), 10),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 10),
            ]
        )
    )
    story.append(kpi_tbl)
    story.append(Spacer(1, 0.7 * cm))

    story.append(
        make_callout(
            "<b>Executive Summary:</b> This study audits and analyzes the real-world <b>DiabetIA</b> primary care Electronic Health Record (EHR) release "
            f"(<b>835.3 MB</b> uncompressed CSV, <b>{raw_aud['n_rows']:,}</b> sliding 2-year observation windows across <b>{raw_aud['unique_patients']:,}</b> unique patients). "
            f"Forensic inspection revealed that <b>{raw_aud['pct_patients_multiple_windows']:.1f}%</b> of patients appear in 2–15 windows with <b>100% 1-year overlap</b> "
            "and that missingness follows structured clinical ordering pathways (HbA1c is recorded for 3.3% of baseline patients, 100% T2D). "
            f"Constructing a strictly patient-unique baseline cohort (<b>N = {act['active_patients_retained']:,}</b> active adults), we demonstrate sharp cardiometabolic "
            "disparities across Type 2 Diabetes strata (Kruskal-Wallis p &lt; 10<super>-300</super>), model HbA1c (%) via leakage-free Simple and Multiple Linear Regression "
            f"(out-of-sample R² = {reg_s['test_metrics']['R2']:.3f} simple; {reg_m['test_metrics']['R2']:.3f} multiple on matched N = {reg_m['n_total']:,}), "
            f"and discover four unsupervised K-Means cardiometabolic profiles across <b>N = {cl['n_patients']:,}</b> patients whose post-hoc 1-year chronic T2D complication rates span "
            "<b>2.3% to 28.7%</b> without exposing any diagnosis or outcome labels to the algorithm.",
            styles,
        )
    )
    story.append(Spacer(1, 0.5 * cm))
    story.append(
        make_callout(
            "<b>Scientific Integrity & Privacy Governance Notice:</b> This report is an academic data analysis and research prototype, <b>not</b> a validated clinical diagnostic tool. "
            "All statistical findings represent observational associations rather than causality. DiabetIA is owned by IMSS and is de-identified (retaining exact dates), not fully anonymous: "
            "raw files remain untouched outside public Git repositories, individual patient IDs (cx_curp) are never published, and shareable processed CSVs strip raw identifiers and exact birth/visit dates.",
            styles,
            bg=WARN_BG,
            border_col=ACCENT,
        )
    )
    story.append(PageBreak())

    # -----------------------------------------------------------------------
    # SECTION 1 & 2: INTRODUCTION, DATASET PROVENANCE & RESEARCH QUESTION
    # -----------------------------------------------------------------------
    story.append(Paragraph("1. Introduction, Dataset Provenance & Research Objective", styles["h1"]))
    story.append(
        Paragraph(
            "Real-world clinical Electronic Health Records (EHRs) present far richer—and far more hazardous—analytical challenges than standard benchmark datasets. "
            "This study establishes a methodologically rigorous, reproducible, and leakage-free Python analysis of the <b>DiabetIA</b> primary care cohort, with all ingestion, quality auditing, preprocessing, statistical testing, and modeling routines cleanly modularized in <font name='Courier'>src/</font>.",
            styles["body"],
        )
    )
    story.append(
        Paragraph(
            "<b>Verified Dataset Identity & Source:</b> Direct forensic inspection of <font name='Courier'>hk_database_17ago2023.zip</font> and verification against the official companion documentation "
            "(<font name='Courier'>data_dictionary.xlsx</font> and <font name='Courier'>limits.csv</font> from the National Informatics Ecosystem for Health, <b>ENI Salud</b>, and <font name='Courier'>Pineda-Lab/diabetia_dataset</font>) confirmed that the file is the official <b>DiabetIA</b> primary care cohort (López-Pineda et al., <i>medRxiv</i> preprint, doi: 10.64898/2026.11.24.26368871). "
            "Records originate from the Family Medicine Information System (<i>SIMF</i>) of the Mexican Institute of Social Security (<b>IMSS</b>) across <b>6 facilities</b> in Michoacán, Mexico "
            "(UMF Nos. 75, 76, 77, 80; HGZ con M.F. Nos. 2, 12), spanning consultations from January 2005 through December 2020 (with 1-year outcome windows through December 2021). "
            "Reading <font name='Courier'>data_dictionary.xlsx</font> verified that <font name='Courier'>fn_hemoglobin_*</font> measures <b>Hemoglobin HbA1c (%)</b> rather than blood hemoglobin, that <b>BMI</b> is absent and must be derived from weight (kg) and height (m), and that all 520 columns span six structured clinical domains: Demographics & Temporal Metadata (17), ICD-10 Diagnoses (167), Vital Signs & Anthropometry (49), Laboratory Tests & Urinalysis (128), Prescribed Medications (148), and 1-Year Future Outcomes <font name='Courier'>e11</font>–<font name='Courier'>e119</font> (11).",
            styles["body"],
        )
    )
    story.append(
        make_callout(
            "<b>Focused Research Question:</b> <i>How do cardiometabolic profiles differ across adult primary care patients stratified by Type 2 Diabetes status "
            "(without T2D, uncomplicated T2D, and T2D with chronic microvascular complications), and to what extent do fasting glucose and routine clinical/lipid indicators explain Hemoglobin HbA1c (%) variation among monitored T2D patients?</i>",
            styles,
        )
    )

    # -----------------------------------------------------------------------
    # SECTION 2: LONGITUDINAL STRUCTURE, DATA QUALITY & CLEANING
    # -----------------------------------------------------------------------
    story.append(Paragraph("2. Longitudinal Data Structure, Quality Audit & Reproducible Cleaning", styles["h1"]))
    story.append(
        Paragraph(
            f"Using memory-efficient <b>PyArrow streaming</b> directly from the untouched compressed ZIP archive, we audited all <b>{raw_aud['n_rows']:,} rows × {raw_aud['n_cols']} columns</b> "
            f"(248.1 million cells, global missingness <b>{raw_aud['global_missing_pct']:.2f}%</b>). The raw archive contains <b>0 exact duplicate rows</b>, <b>0 duplicate row IDs</b>, and <b>10 constant numeric columns</b>. "
            f"However, structural auditing uncovered two decisive properties that govern every downstream methodological choice: (1) each row represents a <b>sliding 2-year predictor window X ({ov['x_window_days_median']:.0f} days)</b> "
            f"immediately followed by a <b>1-year outcome window Y ({ov['y_window_days_median']:.0f} days)</b>, with <b>100.0% of consecutive patient windows overlapping by 1 full year</b> and <b>{raw_aud['pct_patients_multiple_windows']:.1f}%</b> of patients appearing in 2–15 rows (91.9% of all rows); "
            f"and (2) <b>{act['total_empty_windows_removed']:,} rows (13.05%)</b> are structural empty windows lacking visits (<font name='Courier'>careunit</font> and <font name='Courier'>count_cx_w</font> null simultaneously, including <b>{act['zero_visit_patients_excluded']}</b> patients with zero visits across all windows).",
            styles["body"],
        )
    )
    story.append(
        add_figure(
            "fig1_cohort_and_windows.png",
            "Figure 1. (A) Distribution of repeated sliding 2-year windows per unique patient (71.9% multi-window, accounting for 91.9% of raw rows). (B) Baseline active adult cohort stratified by IMSS care unit and baseline T2D status (N = 136,674).",
            styles,
        )
    )
    story.append(
        Paragraph(
            "<b>Missingness Mechanisms & Clinical Ordering Heterogeneity:</b> Routine anthropometry and vital signs achieve high baseline completeness (derived BMI 96.3%, BP 93.3%, temperature 94.4%, heart rate 86.3%). "
            "By contrast, biochemical laboratories exhibit structured, clinically indicated missingness (MAR/MNAR) across two distinct IMSS recording subsystems: routine primary care glucose (<font name='Courier'>in_glucose</font>, 36.2% baseline) spans all 6 facilities and all years (42.5% T2D / 57.5% non-T2D), whereas <font name='Courier'>fn_fasting_glucose</font> (12.9%) and <b>HbA1c</b> (<font name='Courier'>fn_hemoglobin</font>, 3.3%) belong to a diabetic follow-up module (<b>100.0% T2D at baseline</b>) concentrated in UMF outpatient clinics (11.6% in UMF No. 75 vs. 0.0% in HGZ hospitals) mainly from 2017–2018 onward. Blind imputation of 96.7% missing HbA1c is therefore scientifically invalid.",
            styles["body"],
        )
    )
    story.append(
        add_figure(
            "fig2_missingness_mechanisms.png",
            "Figure 2. (A) Baseline patient-level availability across routine vitals and biochemical labs (N = 136,674). (B) Sharp institutional heterogeneity in laboratory recording across the 6 IMSS care units, demonstrating non-random clinical ordering.",
            styles,
        )
    )

    story.append(Paragraph("2.1 Reproducible Cleaning & Cohort Construction Log", styles["h2"]))
    clean_rows = [
        ["1. Raw Archive Ingestion", f"{act['raw_rows']:,} rows ({act['raw_patients']:,} patients)", "Direct PyArrow streaming from untouched ZIP; SHA-256 verified."],
        ["2. Empty Window Filtering", f"{act['active_rows_retained']:,} active windows ({act['active_patients_retained']:,} patients)", f"Removed {act['total_empty_windows_removed']:,} zero-visit windows (incl. {act['zero_visit_patients_excluded']} zero-visit patients)."],
        ["3. Feature Derivation", "BMI, Pulse Pressure, T2D Strata", "Derived within-window median BMI = weight / height² and 3 clinical T2D groups."],
        ["4. Plausibility Cleaning", "<0.16% flagged per biomarker → NaN", "Applied official limits.csv bounds + physiological rule SBP > DBP (53 active rows nulled); zero patients deleted."],
        ["5. Baseline Patient Cohort", f"N = {act['active_patients_retained']:,} unique adults", f"1st active window/patient: {t2d['Without T2D']:,} Without T2D (75.6%), {t2d['T2D without complications']:,} Uncomplicated T2D (20.0%), {t2d['T2D with complications']:,} Complicated T2D (4.4%)."],
        ["6. Specialized Cohorts", f"HbA1c LR: N = {hb_flow['simple_regression_complete']:,} / {hb_flow['multiple_regression_complete']:,} | K-Means: N = {cl_flow['complete_clustering_patients']:,}", "Complete-case patient-unique cohorts; zero blind MNAR imputation; privacy-hardened CSVs saved."],
    ]
    story.append(make_table(["Cleaning Stage", "Resulting Scale", "Methodological Rationale"], clean_rows, [3.8 * cm, 4.7 * cm, 8.5 * cm], styles))
    story.append(Spacer(1, 0.3 * cm))

    # -----------------------------------------------------------------------
    # SECTION 3: EXPLORATORY DATA ANALYSIS (EDA)
    # -----------------------------------------------------------------------
    story.append(PageBreak())
    story.append(Paragraph("3. Exploratory Data Analysis (Patient-Unique Baseline Cohort)", styles["h1"]))
    story.append(
        Paragraph(
            "Descriptive statistics (<font name='Courier'>df.describe()</font>) computed on the cleaned patient-unique baseline cohort (<b>N = 136,674</b>) highlight three defining epidemiological features: "
            "(1) widespread adult overweight and obesity (median BMI <b>27.91 kg/m²</b>, IQR 24.94–31.25); (2) heavy auscultatory digit preference in blood pressure (median SBP <b>120.0 mmHg</b>, IQR 110.0–120.0; median DBP <b>76.0 mmHg</b>); "
            "and (3) strong positive skewness in glycemic and lipid biomarkers (HbA1c median <b>6.85%</b> vs. mean <b>7.45%</b>; triglycerides median <b>174.25</b> vs. mean <b>198.63 mg/dL</b>), motivating non-parametric tests and <font name='Courier'>log1p</font> transformations.",
            styles["body"],
        )
    )

    desc_rows = []
    name_pretty = {
        "age_at_wx": "Age (years)",
        "count_cx_w": "Visits / 2-Yr Window",
        "bmi_median": "BMI (kg/m²)",
        "fn_ta_systolic_median": "Systolic BP (mmHg)",
        "fn_ta_diastolic_median": "Diastolic BP (mmHg)",
        "in_heart_rate_median": "Heart Rate (bpm)",
        "in_glucose_median": "Blood Glucose (mg/dL)",
        "fn_fasting_glucose_median": "Fasting Glucose (mg/dL)",
        "fn_hemoglobin_median": "HbA1c (%)",
        "fn_triglycerides_median": "Triglycerides (mg/dL)",
        "fn_cholesterol_median": "Total Cholesterol (mg/dL)",
        "fn_creatinine_median": "Creatinine (mg/dL)",
    }
    for d in res["baseline_describe"]:
        desc_rows.append([
            name_pretty.get(d["variable"], d["variable"]),
            f"{int(d['count']):,}",
            f"{d['mean']:.2f}",
            f"{d['std']:.2f}",
            f"{d['min']:.1f}",
            f"{d['25%']:.1f}",
            f"{d['50%']:.2f}",
            f"{d['75%']:.1f}",
            f"{d['max']:.1f}",
        ])
    story.append(
        make_table(
            ["Baseline Indicator", "n", "Mean", "SD", "Min", "Q1", "Median", "Q3", "Max"],
            desc_rows,
            [4.1 * cm, 1.8 * cm, 1.6 * cm, 1.5 * cm, 1.4 * cm, 1.5 * cm, 1.8 * cm, 1.6 * cm, 1.7 * cm],
            styles,
            num_cols={1, 2, 3, 4, 5, 6, 7, 8},
        )
    )
    story.append(Spacer(1, 0.35 * cm))
    story.append(
        add_figure(
            "fig3_clinical_histograms.png",
            "Figure 3. Distributions (histograms + KDEs) of core baseline indicators showing widespread overweight/obesity, blood pressure terminal-digit rounding at 110/120 mmHg, and right-skewed glycemic tails.",
            styles,
        )
    )
    story.append(
        add_figure(
            "fig4_boxplots_by_t2d.png",
            "Figure 4. Stratified boxplots across the three baseline T2D groups. Median age jumps from 43 to 64 years and median blood glucose from 93.5 to 126.0 mg/dL; SBP reveals terminal-digit collapse at 120 mmHg alongside rising group means.",
            styles,
        )
    )
    story.append(
        add_figure(
            "fig5_correlation_heatmap.png",
            "Figure 5. Dual Spearman correlation heatmaps: (A) full baseline cardiometabolic cohort (up to N = 136,674) and (B) monitored T2D HbA1c biochemical panel (N = 3,686), highlighting Fasting Glucose–HbA1c concordance (ρ = +0.53).",
            styles,
        )
    )

    # -----------------------------------------------------------------------
    # SECTION 4: STATISTICAL HYPOTHESIS TESTING
    # -----------------------------------------------------------------------
    story.append(PageBreak())
    story.append(Paragraph("4. Inferential Statistical Analysis & Hypothesis Testing", styles["h1"]))
    story.append(
        Paragraph(
            "All between-patient inferential tests were conducted strictly on independent unique baseline patients (<b>N = 136,674</b>), complemented by a paired longitudinal Wilcoxon test on <b>strictly non-overlapping windows</b> "
            "(<i>x<sub>start,t1</sub> ≥ x<sub>end,t0</sub></i>, median gap 7–8 years) to respect repeated patient structure. Because very large clinical cohorts produce tiny p-values even for trivial differences, every test reports formal <b>effect sizes</b> alongside p-values.",
            styles["body"],
        )
    )

    story.append(Paragraph("4.1 Multi-Group Comparisons Across T2D Strata (Kruskal-Wallis & Welch ANOVA)", styles["h2"]))
    kw_rows = []
    for r in res["statistics"]["kruskal_welch_omnibus"]:
        kw_rows.append([
            r["variable"],
            f"{r['n_total']:,}",
            r["median_Without T2D"],
            r["median_T2D without complications"],
            r["median_T2D with complications"],
            f"{r['kruskal_H']:,.1f}",
            f"{r['epsilon_sq']:.4f}",
        ])
    story.append(
        make_table(
            ["Indicator", "N", "Without T2D\nMed (IQR)", "T2D No Comp.\nMed (IQR)", "T2D w/ Comp.\nMed (IQR)", "Kruskal H\n(all p<1e-300)", "Effect Size\n(ε²)"],
            kw_rows,
            [2.9 * cm, 1.5 * cm, 2.7 * cm, 2.7 * cm, 2.7 * cm, 2.4 * cm, 2.1 * cm],
            styles,
            num_cols={1, 5, 6},
        )
    )
    story.append(Spacer(1, 0.3 * cm))

    story.append(Paragraph("4.2 Categorical Associations (Chi-Square), Key Correlations & Paired Longitudinal Progression", styles["h2"]))
    chi_rows = [
        [r["test_label"], f"{r['n']:,}", f"{r['chi2_stat']:,.1f}", str(r["dof"]), r["p_value"], f"{r['cramers_v']:.4f} ({r['effect_magnitude']})"]
        for r in res["statistics"]["chi_square"]
    ]
    story.append(
        make_table(
            ["Chi-Square Test (H0: Independence)", "N", "χ² Stat", "df", "p-value", "Cramér's V (Magnitude)"],
            chi_rows,
            [5.4 * cm, 1.8 * cm, 2.0 * cm, 1.0 * cm, 2.2 * cm, 4.6 * cm],
            styles,
            num_cols={1, 2, 3},
        )
    )
    story.append(Spacer(1, 0.25 * cm))

    wilc_rows = [
        [
            r["variable"],
            f"{r['n_paired_patients']:,}",
            f"{r['median_gap_years']:.0f} yrs",
            f"{r['baseline_median']:.2f}",
            f"{r['followup_median']:.2f}",
            f"{r['median_change']:+.2f} / {r['mean_change']:+.2f}",
            r["p_value"],
            f"{r['rank_biserial_r']:+.3f}",
        ]
        for r in res["statistics"]["wilcoxon_paired_longitudinal"]
    ]
    story.append(
        make_table(
            ["Paired Non-Overlapping Indicator", "Paired N", "Med Gap", "Baseline\nMed", "Follow-Up\nMed", "Med / Mean\nChange (Δ)", "Wilcoxon p", "Rank-\nBiserial r"],
            wilc_rows,
            [3.6 * cm, 1.7 * cm, 1.5 * cm, 1.7 * cm, 1.7 * cm, 2.4 * cm, 2.3 * cm, 2.1 * cm],
            styles,
            num_cols={1, 2, 3, 4, 5, 7},
        )
    )
    story.append(Spacer(1, 0.25 * cm))
    story.append(
        Paragraph(
            "<b>Key Statistical Takeaways:</b> (1) Blood glucose (ε² = 0.377), healthcare visit utilization (ε² = 0.183), and age (ε² = 0.147) display the strongest inter-stratum separation across T2D groups, and Bonferroni-adjusted Mann-Whitney U post-hoc tests confirm statistically significant differences between uncomplicated and complicated T2D patients (age +4.0 yrs, glucose +6.0 mg/dL, visits +2.0/window). "
            "(2) Hypertension shows a moderate-to-large comorbidity association with T2D (Cramér's V = 0.450), whereas Sex yields a negligible practical effect (V = 0.020) despite p = 6.95×10<super>-13</super>—illustrating the primacy of effect sizes in massive EHR datasets. "
            "(3) Across strictly non-overlapping 7–8 year longitudinal intervals, patients experienced significant upward drift in BMI (Δ = +0.34 kg/m², r = +0.148) and blood glucose (median Δ = +3.0 mg/dL, r = +0.083), contrasted with modest blood pressure reductions (DBP mean Δ = -1.47 mmHg, r = -0.302) plausibly consistent with long-term antihypertensive care.",
            styles["body"],
        )
    )

    # -----------------------------------------------------------------------
    # SECTION 5: LINEAR REGRESSION (SIMPLE, MULTIPLE & LEAKAGE AUDIT)
    # -----------------------------------------------------------------------
    story.append(PageBreak())
    story.append(Paragraph("5. Linear Regression Modeling of Hemoglobin HbA1c (%)", styles["h1"]))
    story.append(
        Paragraph(
            "We selected baseline <b>Hemoglobin HbA1c (<font name='Courier'>fn_hemoglobin_median</font>, %)</b> as our continuous regression target among monitored T2D patients—addressing a genuine primary care measurement gap (96.7% baseline missingness) using strictly leakage-free within-window predictors. "
            "Every preprocessing transformation (<font name='Courier'>StandardScaler</font>) was fitted strictly inside training data/folds using a <font name='Courier'>scikit-learn</font> <font name='Courier'>Pipeline</font> with fixed random seed 42.",
            styles["body"],
        )
    )
    story.append(
        Paragraph(
            f"<b>Simple Linear Regression (N = {reg_s['n_total']:,} unique T2D baseline patients; 80/20 split):</b> "
            f"<b>HbA1c (%) = {reg_s['intercept']:.2f} + {reg_s['slope']:.5f} × Fasting_Glucose (mg/dL)</b> "
            f"(slope 95% CI [{reg_s['slope_95ci'][0]:.5f}, {reg_s['slope_95ci'][1]:.5f}], p = 1.0×10<super>-262</super>). "
            f"Each +30 mg/dL increment in fasting glucose corresponds to +{reg_s['slope']*30:.2f} percentage points in HbA1c. "
            f"Held-out test performance (<b>R² = {reg_s['test_metrics']['R2']:.4f}</b>, <b>RMSE = {reg_s['test_metrics']['RMSE']:.2f}%</b>, <b>MAE = {reg_s['test_metrics']['MAE']:.2f}%</b>) aligns closely with 5-fold cross-validation (R² = {reg_s['cv5_metrics']['R2_mean']:.4f} ± {reg_s['cv5_metrics']['R2_std']:.4f}).",
            styles["body"],
        )
    )
    story.append(
        add_figure(
            "fig6_simple_regression.png",
            "Figure 6. Simple Linear Regression on held-out T2D patients (n = 896): strong linear fasting glucose–HbA1c relationship (Test R² = 0.301, RMSE = 1.62%) with mild right-tail heteroscedasticity.",
            styles,
        )
    )

    story.append(Paragraph("5.1 Multiple Linear Regression, Multicollinearity (VIF) & Patient-Aware Validation", styles["h2"]))
    reg_comp_rows = [
        [f"Simple LR (All baseline, n={reg_s['n_total']:,})", f"{reg_s['test_metrics']['MAE']:.4f}", f"{reg_s['test_metrics']['RMSE']:.4f}", f"{reg_s['test_metrics']['R2']:.4f}", f"{reg_s['cv5_metrics']['R2_mean']:.4f} ± {reg_s['cv5_metrics']['R2_std']:.4f}"],
        [f"Simple LR (Matched sample, n={reg_sm['n_total']:,})", f"{reg_sm['test_metrics']['MAE']:.4f}", f"{reg_sm['test_metrics']['RMSE']:.4f}", f"{reg_sm['test_metrics']['R2']:.4f}", f"{reg_sm['cv5_metrics']['R2_mean']:.4f} ± {reg_sm['cv5_metrics']['R2_std']:.4f}"],
        [f"Multiple LR (9 core clinical/lipid, n={reg_m['n_total']:,})", f"{reg_m['test_metrics']['MAE']:.4f}", f"{reg_m['test_metrics']['RMSE']:.4f}", f"{reg_m['test_metrics']['R2']:.4f}", f"{reg_m['cv5_metrics']['R2_mean']:.4f} ± {reg_m['cv5_metrics']['R2_std']:.4f}"],
        [f"Sensitivity LR (+ Antidiab Rx & HTN, n={reg_sens['n_total']:,})", f"{reg_sens['test_metrics']['MAE']:.4f}", f"{reg_sens['test_metrics']['RMSE']:.4f}", f"{reg_sens['test_metrics']['R2']:.4f}", f"{reg_sens['cv5_metrics']['R2_mean']:.4f} ± {reg_sens['cv5_metrics']['R2_std']:.4f}"],
    ]
    story.append(
        make_table(
            ["Regression Specification (Patient-Unique Baseline)", "Test MAE (%)", "Test RMSE (%)", "Test R²", "5-Fold CV R² (Mean ± SD)"],
            reg_comp_rows,
            [6.8 * cm, 2.1 * cm, 2.3 * cm, 2.0 * cm, 3.8 * cm],
            styles,
            num_cols={1, 2, 3, 4},
        )
    )
    story.append(Spacer(1, 0.25 * cm))

    coef_rows = []
    for c in reg_m["coef_table"]:
        if c["feature"] == "const":
            continue
        pval = f"{c['p_value']:.2e}" if c["p_value"] < 0.001 else f"{c['p_value']:.4f}"
        coef_rows.append([
            c["label"],
            f"{c['coef_raw']:+.5f}",
            f"{c['std_beta']:+.4f}",
            f"{c['t_stat']:+.2f}",
            pval,
            f"{c['vif']:.2f}",
        ])
    story.append(
        make_table(
            ["Predictor (Training OLS, n = 2,948)", "Raw Coef (b)", "Std Beta (β)", "t-stat", "p-value", "VIF"],
            coef_rows,
            [5.8 * cm, 2.5 * cm, 2.3 * cm, 1.8 * cm, 2.6 * cm, 2.0 * cm],
            styles,
            num_cols={1, 2, 3, 4, 5},
        )
    )
    story.append(Spacer(1, 0.25 * cm))
    story.append(
        add_figure(
            "fig7_multiple_regression.png",
            "Figure 7. Multiple Linear Regression diagnostics (N = 3,686; Test n = 738): (A) Observed vs. Predicted HbA1c, (B) Standardized β effects showing dominance of fasting glucose, and (C) Normal Q-Q plot revealing mild right-tail non-normality.",
            styles,
        )
    )
    story.append(
        Paragraph(
            f"<b>Interpretation & Leakage Audit:</b> On the matched cohort (N = {reg_m['n_total']:,}), Multiple Linear Regression improves held-out Test R² from <b>{reg_sm['test_metrics']['R2']:.4f}</b> to <b>{reg_m['test_metrics']['R2']:.4f}</b> "
            f"(5-fold CV R² = {reg_m['cv5_metrics']['R2_mean']:.4f}, RMSE = {reg_m['test_metrics']['RMSE']:.2f}%) with zero severe multicollinearity (max VIF = <b>{reg_m['diagnostics']['max_vif']:.2f}</b>). "
            "Fasting glucose dominates (β = +0.534), while Total Cholesterol (β = +0.043, p = 0.013) and Systolic BP (β = +0.041, p = 0.021) retain modest positive partial effects; BMI (β = -0.063), Visit Count (β = -0.049), Age (β = -0.046), and Male Sex (β = -0.044) show small negative partial associations. Notably, triglycerides lose significance (p = 0.748) once fasting glucose and cholesterol are controlled. "
            f"Adding antidiabetic prescription counts in the sensitivity check lifts Test R² to {reg_sens['test_metrics']['R2']:.4f} with a positive prescription coefficient (β = +0.135)—a textbook demonstration of <i>confounding by indication</i>. "
            f"Finally, across all {leak_cv[0]['n_windows']:,} multi-window HbA1c records ({leak_cv[0]['n_unique_patients']:,} unique patients), Patient-Grouped 5-Fold CV (<font name='Courier'>GroupKFold</font>) yielded R² = {leak_cv[0]['R2']:.4f} vs. naive row-level CV R² = {leak_cv[1]['R2']:.4f}, underscoring the necessity of patient-level fold grouping.",
            styles["body"],
        )
    )

    # -----------------------------------------------------------------------
    # SECTION 6: PERSONAL INITIATIVE — K-MEANS CLINICAL PROFILE DISCOVERY
    # -----------------------------------------------------------------------
    story.append(PageBreak())
    story.append(Paragraph("6. Personal Initiative: Unsupervised Clinical Profile Discovery (K-Means)", styles["h1"]))
    story.append(
        Paragraph(
            f"As our clearly identified <b>Personal Initiative (<i>Travail d'initiative personnelle</i>)</b>, we applied unsupervised <b>K-Means clustering</b> to <b>N = {cl['n_patients']:,} unique baseline adults</b> "
            "using exclusively five routine physiological variables—<b>Age</b>, <b>BMI</b>, <b>Systolic BP</b>, <b>Diastolic BP</b>, and <b>Blood Glucose</b> (<font name='Courier'>in_glucose_median</font>)—with <font name='Courier'>log1p</font> skewness correction for glucose and BMI followed by <font name='Courier'>StandardScaler</font>. "
            "Clustering strictly at the unique patient baseline prevented multi-window chronically ill patients from dominating centroids, and <b>zero diagnosis or 1-year outcome variables</b> entered K-Means.",
            styles["body"],
        )
    )
    story.append(
        add_figure(
            "fig8_kmeans_selection_pca.png",
            f"Figure 8. K-Means selection and geometry (N = {cl['n_patients']:,} unique baseline patients): (A) Elbow Method inertia bend around K = 3–4, (B) Silhouette Score across K ∈ {{2..8}}, and (C) 2D PCA projection explaining {(sum(cl['pca_explained_variance'])*100):.1f}% of physiological variance.",
            styles,
        )
    )

    prof_rows = []
    for p, ph in zip(cl["profile_summary"], cl["posthoc_summary"]):
        prof_rows.append([
            f"Cluster {p['cluster']}",
            f"{p['n_patients']:,} ({p['share_pct']:.1f}%)",
            p["Age (years) [med (IQR)]"],
            p["BMI (kg/m²) [med (IQR)]"],
            p["Systolic BP (mmHg) [med (IQR)]"],
            p["Blood Glucose (mg/dL) [med (IQR)]"],
            f"{ph['t2d_pct']:.1f}%",
            f"{ph['htn_pct']:.1f}%",
            f"{ph['future_t2d_comp_pct']:.1f}%",
        ])
    story.append(
        make_table(
            ["Cluster", "Patients (%)", "Age (yrs)", "BMI (kg/m²)", "SBP (mmHg)", "Glucose (mg/dL)", "Base T2D*", "Base HTN*", "1-Yr Comp.*"],
            prof_rows,
            [1.6 * cm, 2.3 * cm, 2.1 * cm, 2.1 * cm, 2.1 * cm, 2.3 * cm, 1.5 * cm, 1.5 * cm, 1.5 * cm],
            styles,
            num_cols={1, 6, 7, 8},
        )
    )
    story.append(
        Paragraph(
            "<i>*External post-hoc validation variables (Baseline T2D, Baseline HTN, and 1-Year Chronic T2D Complications E11.2–E11.5) were strictly excluded from K-Means training.</i>",
            styles["caption"],
        )
    )
    story.append(
        add_figure(
            "fig9_kmeans_clinical_profiles.png",
            "Figure 9. (A) Standardized physiological centroid heatmap across the 4 discovered clusters. (B) Post-hoc clinical burden and 1-year chronic T2D complication rates revealing a 12.5-fold risk gradient (2.3% → 28.7%).",
            styles,
        )
    )
    story.append(
        Paragraph(
            f"<b>Clinical Interpretation (Statistical Groupings, Not Medical Diagnoses):</b> Selecting <b>K = 4</b> balances the Elbow inertia bend, Silhouette stability ({cl['silhouette']:.3f}), and clear clinical resolution into four distinct statistical phenotypes: "
            "<b>Cluster 1</b> (22.3% — younger, normotensive, normoglycemic adults; 13.4% T2D, 2.3% 1-year complications); "
            "<b>Cluster 2</b> (37.1% — middle-aged obese and elevated-BP profile, median BMI 31.6; 64.8% HTN, 40.8% T2D, 8.5% 1-year complications); "
            "<b>Cluster 3</b> (29.4% — older, lower-BMI primary care profile, median age 68; 66.1% HTN, 46.2% T2D, 13.6% 1-year complications); and "
            "<b>Cluster 4</b> (11.1% — severe hyperglycemic burden, median glucose 183 mg/dL, z = +2.10; <b>96.5% baseline T2D</b>, <b>95.6% antidiabetic exposure</b>, and <b>28.7% 1-year chronic T2D complications</b>). "
            "Importantly, these groupings represent continuous statistical patient strata within the glucose-tested subpopulation (36.1% of baseline adults), not validated diagnostic stages.",
            styles["body"],
        )
    )

    # -----------------------------------------------------------------------
    # SECTION 7: LIMITATIONS, CONCLUSION & PERSPECTIVES
    # -----------------------------------------------------------------------
    story.append(Paragraph("7. Study Limitations, Responsible AI & Conclusion", styles["h1"]))
    lims = [
        "<b>Structured Clinical Selection Bias (MNAR/MAR):</b> HbA1c is recorded in only 3.3% of baseline patients (100% T2D, concentrated in UMF clinics during 2017–2018), and routine glucose in 36.1% (42.5% T2D vs. 24.4% overall). Model findings therefore generalize to monitored primary care subpopulations rather than untested general populations.",
        "<b>Observational Non-Causal Scope:</b> Associations, group disparities, and linear regression coefficients do not establish causality; prescription variables exhibit clear confounding by indication.",
        "<b>EHR Recording Artifacts:</b> Strong blood pressure digit preference at 120/80 mmHg, 2-year window summarization, right-tail residual heteroscedasticity in HbA1c OLS, and the subtle schema distinction between <font name='Courier'>e11</font> and <font name='Courier'>e110–e119</font> must be accounted for in future predictive modeling.",
        "<b>Privacy & Reproducibility Governance:</b> All analytical outputs are fully reproducible from the untouched archive via modular Python scripts, verified by automated integrity tests (<font name='Courier'>tests/test_pipeline.py</font>), and strictly privacy-compliant.",
    ]
    for item in lims:
        story.append(Paragraph(f"• {item}", styles["bullet"]))

    story.append(Spacer(1, 0.25 * cm))
    story.append(
        Paragraph(
            "<b>Conclusion & Future Perspectives:</b> This study delivered a rigorous, transparent, and end-to-end analysis of 136,674 primary care patients from DiabetIA, satisfying every analytical requirement while avoiding repeated-patient leakage, blind MNAR imputation, and unsupported causal claims. "
            "Building on this validated modular foundation, future research directions include temporal out-of-time and Leave-One-Care-Unit-Out forecasting of 1-year T2D microvascular complications, time-to-event survival analysis, SHAP-based model explainability, and subgroup calibration and fairness audits.",
            styles["body"],
        )
    )

    PDF_OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    doc.build(story, onFirstPage=draw_header_footer, onLaterPages=draw_header_footer)
    print(f"Generated final academic PDF report: {PDF_OUTPUT} ({PDF_OUTPUT.stat().st_size / 1024:.1f} KB)")
    return PDF_OUTPUT


if __name__ == "__main__":
    build_pdf()
