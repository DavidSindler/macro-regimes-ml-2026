# Data sources and frozen snapshots

The paper uses monthly U.S. macroeconomic data over January 1970–December 2025.
Observations are latest-vintage values, not real-time release vintages. Frozen
source files are included so the core and extension exercises can reproduce the
same underlying observations without live APIs or credentials.

## Core data

All series were obtained through Federal Reserve Economic Data (FRED),
Federal Reserve Bank of St. Louis. The download manifest in raw/download_manifest.json
records each source URL, original retrieval date and observation coverage.
The download script is scripts/00_download_data.py.

| Series | Meaning | Source |
|---|---|---|
| CPIAUCSL | CPI for all urban consumers, seasonally adjusted | https://fred.stlouisfed.org/series/CPIAUCSL |
| UNRATE | Civilian unemployment rate | https://fred.stlouisfed.org/series/UNRATE |
| INDPRO | Industrial production index | https://fred.stlouisfed.org/series/INDPRO |
| FEDFUNDS | Effective federal funds rate | https://fred.stlouisfed.org/series/FEDFUNDS |
| GS10 | 10-year Treasury constant maturity rate | https://fred.stlouisfed.org/series/GS10 |
| TB3MS | 3-month Treasury bill rate | https://fred.stlouisfed.org/series/TB3MS |
| T10Y2Y | Alternative 10-year minus 2-year spread | https://fred.stlouisfed.org/series/T10Y2Y |
| USREC | NBER-coded recession indicator | https://fred.stlouisfed.org/series/USREC |

Raw window: 1969–2025, including the presample needed for lagged growth rates.
See the individual series pages and FRED terms: https://fred.stlouisfed.org/legal/
and https://fred.stlouisfed.org/terms-of-use . Original data providers retain their
applicable rights and terms.

## Extension data

- U.S. Bureau of Labor Statistics, CES0000000001 (total nonfarm payroll employment,
  seasonally adjusted): https://data.bls.gov/timeseries/CES0000000001 .
  Provider policy: https://www.bls.gov/opub/copyright-information.htm .
- Federal Reserve Bank of Chicago, National Financial Conditions Index (NFCI):
  https://www.chicagofed.org/research/data/nfci/current-data .
  Provider legal notices: https://www.chicagofed.org/utilities/legal-notices .

The two series' frozen files, hash-verified provenance metadata and original
provider response files are in raw_expanded/. Housing starts, permits and
initial claims were attempted but unavailable; none is used in the paper's three
forecasting feature sets. No other series was substituted.

The student's teaching assistant confirmed use for this coursework, as reported
by the student. Follow the teaching team's directions concerning repository
distribution; source attribution and provider terms are the authoritative data
documentation. This repository does not assert that the providers have separately
granted unrestricted republication rights.

## Reproduction

Run python main.py from any working directory (use an absolute path to main.py
when outside the repository). Stages 00 and 09 use archived snapshots offline
by default. Stage 01 rebuilds core features and targets; Stage 09 rebuilds the
expanded panel. The files under processed/ are also retained as the original
paper-vintage snapshots. Changes in package versions may produce insignificant
floating-point differences even when raw inputs are identical. The saved empirical
results in output/ correspond to the paper's original analysis.
