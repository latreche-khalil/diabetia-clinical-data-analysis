# Real-World Clinical Data Analysis — DiabetIA Longitudinal Primary Care EHR

**Student:** Khalil Latreche  
**Specialty:** Artificial Intelligence (`AI`)  
**Course:** Python — Real-World Data Analysis  

> **Academic Disclaimer:** This project is an educational data science study built for university coursework. It is **not** a clinical diagnostic tool and makes no causal or medical claims.

---

## 1. Dataset Source & Overview

- **Dataset Source:** National Informatics Ecosystem for Health (*ENI Salud*, CONAHCyT/SECIHTI — Official Open-Access Repository): <https://repositorio-salud.conacyt.mx/jspui/handle/1000/296>
- **Dataset Identity:** **DiabetIA** — *A Longitudinal Electronic Health Record Dataset for Diabetes Research from Mexico* (López-Pineda et al., *medRxiv* preprint, `doi:10.64898/2026.11.24.26368871`).
- **Clinical Setting:** Family Medicine Information System (*SIMF*) of the **Mexican Institute of Social Security (IMSS)** across 6 primary care facilities in Michoacán, Mexico (`2005–2020`).
- **Scale & Verification:** `hk_database_17ago2023.zip` → `hk_database.csv` (**835.3 MB** uncompressed; **477,036** sliding 2-year observation windows × **520** columns across **137,131** unique adults; **136,674** active adults with ≥ 1 consultation). Verified against the official ENI Salud SHA-256 checksum (`64ca90e8...`) and official companion documentation ([`data/raw/docs/data_dictionary.xlsx`](data/raw/docs/data_dictionary.xlsx) and [`data/raw/docs/limits.csv`](data/raw/docs/limits.csv)).
- **Privacy & Governance:** DiabetIA is de-identified rather than fully anonymous (exact birth and consultation dates exist in the raw file). Consistent with IMSS data governance, raw ZIP/CSV files and patient-level data exports are **excluded from this public repository** (`.gitignore`).

---

## 2. Deliverables Included

| Deliverable | Path | Description |
|---|---|---|
| **Jupyter Notebook** | [`notebooks/LatrecheKhalil_AI.ipynb`](notebooks/LatrecheKhalil_AI.ipynb) | Complete, executed 16-section English notebook with data quality auditing, cleaning, EDA, hypothesis testing, simple & multiple linear regression, and Personal Initiative K-Means clustering. |
| **Final PDF Report** | [`reports/final_report.pdf`](reports/final_report.pdf) | Polished 10-page academic report synthesizing methodology, figures, statistical tables, and interpretations. |
| **Analytical Figures** | [`reports/figures/`](reports/figures/) | 9 high-DPI analytical visualizations (cohort windows, missingness mechanisms, histograms, boxplots, correlation heatmap, regression diagnostics, and K-Means profiles). |
| **Modular Python Code** | [`src/`](src/) | Reusable data loading, quality reporting (`data_quality_report`), cleaning, statistical testing, modeling, and reporting modules. |
| **Automated Tests** | [`tests/test_pipeline.py`](tests/test_pipeline.py) | Automated verification checks for archive checksums, patient uniqueness, plausibility bounds, and privacy constraints. |

---

## 3. Summary of Key Verified Findings

| Analytical Component | Cohort & Design | Key Verified Result |
|---|---|---|
| **Data Quality & Overlap Audit** | Full `477,036 × 520` archive (PyArrow streaming) | `0` exact duplicate rows; `71.9%` of patients span `2–15` overlapping 2-year windows (`100%` 1-year overlap); `62,266` empty windows cleanly excluded. |
| **Exploratory & Group Analysis** | Patient-unique baseline (`N = 136,674` active adults) | `75.6%` Without T2D, `20.0%` T2D without complications, `4.4%` T2D with chronic complications; significant gradients in glucose ($\varepsilon^2 = 0.377$), visits ($\varepsilon^2 = 0.183$), age ($\varepsilon^2 = 0.147$), and hypertension (Cramér's $V = 0.450$). |
| **Longitudinal Paired Analysis** | Strictly non-overlapping windows (median `7–8 yr` gap) | Significant increases in BMI ($\Delta = +0.34\text{ kg/m}^2$, $r = +0.148$) and blood glucose (median $\Delta = +3.0\text{ mg/dL}$, $r = +0.083$) under long-term follow-up. |
| **Simple Linear Regression** | Baseline T2D HbA1c ~ Fasting Glucose (`N = 4,480`) | Held-out Test **$R^2 = 0.3007$**, **RMSE = 1.62%**, **MAE = 1.19%** (5-fold CV $R^2 = 0.2864 \pm 0.0104$). |
| **Multiple Linear Regression** | Baseline T2D HbA1c ~ 9 clinical/lipid predictors (`N = 3,686`) | Held-out Test **$R^2 = 0.2888$** (vs. `0.2656` matched Simple LR), **RMSE = 1.58%**, **MAE = 1.15%**, max VIF = `1.34`; patient-grouped vs. naive CV leakage audit included. |
| **Personal Initiative Work (K-Means)** | 5 routine physiological indicators (`N = 49,390`, $K = 4$) | Unsupervised clusters (zero diagnosis labels used) stratified post-hoc **1-year T2D complication rates from `2.3%` → `8.5%` → `13.6%` → `28.7%`** (`12.5×` separation). |

---

## 4. Repository Structure

```text
.
├── data/
│   └── raw/
│       ├── README_RAW_DATA.md           # ENI Salud data provenance & SHA-256 checksums
│       └── docs/                        # Official data_dictionary.xlsx & limits.csv
├── notebooks/
│   └── LatrecheKhalil_AI.ipynb          # Executed English academic Jupyter Notebook
├── reports/
│   ├── figures/                         # 9 high-DPI analytical PNG figures
│   ├── phase1_results.json              # Machine-readable verified metrics summary
│   └── final_report.pdf                 # Final academic PDF report
├── src/
│   ├── data_loader.py                   # Memory-efficient PyArrow ZIP streaming
│   ├── data_quality.py                  # Reusable data_quality_report(df)
│   ├── preprocessing.py                 # Plausibility bounds, baseline & paired cohorts
│   ├── analysis.py                      # Statistical tests & visualizations
│   ├── modeling.py                      # Simple/Multiple LR & K-Means clustering
│   ├── run_phase1_pipeline.py           # End-to-end reproducible pipeline runner
│   ├── build_notebook.py                # Notebook generator
│   └── build_pdf_report.py              # ReportLab PDF report builder
├── tests/
│   └── test_pipeline.py                 # Automated integrity & privacy verification
├── requirements.txt
├── .gitignore
└── README.md
```

---

## 5. How to Reproduce Locally

1. Download the official open-access `hk_database_17ago2023.zip` archive from ENI Salud (<https://repositorio-salud.conacyt.mx/jspui/handle/1000/296>) and place it in `data/raw/hk_database_17ago2023.zip` (or update `DEFAULT_ZIP_PATH` in `src/data_loader.py`).
2. Install dependencies and run the pipeline (Python 3.12+):

```bash
pip install -r requirements.txt
python src/run_phase1_pipeline.py
python tests/test_pipeline.py
jupyter nbconvert --to notebook --execute --inplace notebooks/LatrecheKhalil_AI.ipynb
python src/build_pdf_report.py
```
