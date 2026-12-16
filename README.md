# Pricing at the Ceiling — replication code

Code for "Pricing at the Ceiling: Loan Prices, a Binding Rate Cap and What Public Loan Records Leave Out".

## Data (not redistributed here; all public)

| File | Source | Size (bytes) | SHA-256 |
|---|---|---:|---|
| `FOIA_7a_FY2000_FY2009_asof_260630.csv` | SBA 7(a) FOIA, https://data.sba.gov/dataset/7a-504-foia | 318,425,094 | `66674e18a700fbba0378c25118c291ac2759784a550c643cab5747eced763d6a` |
| `FOIA_7a_FY2010_FY2019_asof_260630.csv` | same | 255,101,999 | `01a3e2c7988a6f4052e53f218a309feb2ec2fe42887bebdc0fa94ac8b1024ade` |
| `dprime.csv` | FRED series DPRIME (downloaded 2026-09) | 297,740 | `d65066a2c753b88b510912f19bd56eef7349fc1e4314df0645d97e4463457173` |
| `2020_Gaz_zcta_national.txt` | U.S. Census 2020 Gazetteer, ZCTA file | 6,662,135 | `036421adec9bdd8fdbf51dd39a6464617246547f32a32936a7b9ddb45bbfb3c9` |

SBA replaces its FOIA files every quarter. Later releases update loan statuses, so results from a later release will differ slightly. The fingerprints identify the release used in the paper (as of 30 June 2026).

FDIC total assets are downloaded at run time from the FDIC BankFind API (and cached locally as `fdic_assets_2008_2018.parquet`).

Place the data in `~/sba_data`, or set the environment variable `SBA_DIR`.

## Environment

Python 3.11; pandas 2.2+, numpy, scipy, scikit-learn, xgboost, matplotlib.

## Order of execution

| Script | Produces |
|---|---|
| `00_fetch_sba.sh all` | Downloads the SBA files |
| `07_residual_spread.py` | Exploratory loan-level sample construction |
| `09_rate_cap.py` | Ceilings, `at_cap`, practical ceiling definition |
| `38_paperB_round3_clean.py` | All main-text tables (Tables 1–6, excluding post-origination `TermInMonths`), PPML robustness, maturity-updating diagnostic (Table A4), and leakage-free Online Appendix (Tables A1–A3) |
| `39_paperB_figures.py` | Figure 1 (spread distribution and within-lender-year default gradient) |

Earlier exploratory and round-1/round-2 scripts (`08_bootstrap_and_decile.py`, `10_cap_informativeness.py`, `28_paperB_extensions.py`, `32_paperB_more_robustness.py`, `35_paperB_review_round1.py`, `36_paperB_rate_gradient.py`, `37_paperB_M3_size_within_cap.py`) are retained in `scripts/` for provenance; `38_paperB_round3_clean.py` supersedes them for all published tables after removing post-origination `TermInMonths` and product-proxy variables.

Comments in earlier scripts are in Chinese; `38_paperB_round3_clean.py` and `39_paperB_figures.py` are documented in English.

## Licence

Code: MIT. SBA data are U.S. Government Works.
