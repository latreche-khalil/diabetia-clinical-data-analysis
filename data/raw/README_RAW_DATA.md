# Raw Clinical Data — DiabetIA (IMSS Michoacán, Mexico)

## Data Provenance & Governance
- **Dataset:** DiabetIA (`hk_database_17ago2023.zip` → `hk_database.csv`, 477,036 rows × 520 columns, 875.9 MB uncompressed).
- **Source:** Family Medicine Information System (*SIMF*), Mexican Institute of Social Security (**IMSS**), Michoacán, Mexico (2005–2020).
- **Official Public Repository (Open Access, No Registration):** National Informatics Ecosystem for Health (*ENI Salud*, CONAHCyT/SECIHTI):
  <https://repositorio-salud.conacyt.mx/jspui/handle/1000/296>
- **Reference Preprint:** López-Pineda A, Tripp J, Santana-Quinteros D, Flores-Garrido M, García-Velázquez LM, Figueroa-Mora KM, Gómez-García A, Alvarez-Aguilar C. *DiabetIA: A Longitudinal Electronic Health Record Dataset for Diabetes Research from Mexico.* medRxiv (2026). doi: `10.64898/2026.11.24.26368871`.
- **Official Checksums (SHA-256):**
  - `hk_database.csv`: `64ca90e8f480592182855b08754d514540b800e8f4a4394d018ea4802328e98e`
  - `docs/data_dictionary.xlsx`: `17c6c5e0fcd3e67459711c933c612f90bfbd61d8601093fe23adf2a9ced288ba`

## Privacy & Storage Policy
1. The original archive (`d:\Downloads\hk_database_17ago2023.zip`) is **read directly via streaming** and is **never modified or duplicated** inside this repository.
2. DiabetIA is **de-identified, not fully anonymous** (exact dates of birth and visits are present). Per IMSS / Pineda Lab governance rules, **never commit raw CSV/ZIP files to a public GitHub repository**, never attempt re-identification, and never publish individual patient IDs (`cx_curp`).
3. Official technical documentation (`docs/data_dictionary.xlsx` and `docs/limits.csv`) is stored in `data/raw/docs/` for reproducible schema and plausibility validation.
