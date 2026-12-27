# Macroeconomic Regimes and U.S. Recession Forecasting

**David Sindler — HEC Lausanne, Advanced Data Analytics, Autumn 2026**

## Research question

Can unsupervised macroeconomic regime representations provide incremental
predictive information about U.S. recession onsets over the next six or twelve
months, beyond conventional interest-rate indicators? Monthly U.S. macroeconomic
data span January 1970–December 2025. All-origin recession forecasts are evaluated
from 1990; industrial-production volatility is the secondary prediction exercise.

## Project deliverables

- [Research paper (PDF)](report/ADA_macroeconomic_regimes_paper.pdf)
- [Presentation recording (MP4)](video/video.mp4)
- [Editable SIAM LaTeX source and report assets](report/)
- [Data sources and documentation](data/README.md)
- [AI assistance declaration](AI_USAGE.md)
- [Reproducibility checks](REPRODUCIBILITY.md)

## Installation and full reproduction

No Mac-specific environment or absolute local path is needed. The repository
includes frozen data to avoid downloading revised observations. Use Python 3.12
and install the tested portable package versions:

    python -m venv .venv

Activate the environment on macOS/Linux with:

    source .venv/bin/activate

Or on Windows PowerShell with:

    .venv\Scripts\Activate.ps1

Then, in any terminal with the environment activated:

    python -m pip install -r requirements.txt
    python main.py

The pipeline executes all stages 00–15 in order, validates the frozen source files
and rebuilds processed data, estimates and paper tables/figures. It fails immediately
if a stage fails. It uses the running Python interpreter, portable paths relative
to the project root, single-thread numerical libraries and noninteractive plotting.
The full run involves thousands of model refits; allow tens of minutes (runtime depends on the CPU). No API keys or GPU are required.

For a quick installation check, run the data validation and descriptive stages:

    python main.py --from-stage 0 --to-stage 5

For example, rebuild only the paper tables/figures after the original estimates
are present:

    python main.py --from-stage 15 --to-stage 15

Run a specific stage with the same arguments (e.g., --from-stage 9 --to-stage 9).
Earlier required outputs must exist. Do not mix partial re-estimation with saved
results from a different data vintage or software environment.

## Original and portable environments

The original empirical analysis was conducted on a MacBook Air using Python 3.14.
The included output tables are the original estimates underlying the report.
The original software versions, including scikit-learn 1.10.0, are recorded in
[requirements-original.txt](requirements-original.txt). Cross-platform
reproduction checks were conducted on Linux using Python 3.12.16 and the
portable package versions in [requirements.txt](requirements.txt).
The scope, numerical comparisons and limitations of these checks are documented
in [REPRODUCIBILITY.md](REPRODUCIBILITY.md). A single uninterrupted run of all
stages in the portable environment has not been independently verified, nor
has the portable environment been tested in Nuvolos.
Different numerical-library versions can change tiny floating-point values,
cluster label order, and potentially estimation results; see REPRODUCIBILITY.md
for the actual comparison. To match the original environment, try
requirements-original.txt with Python 3.14 where those releases are available.

The default offline run never requests live data. The optional Stage 00 download
can retrieve a newer vintage; first install requirements-download.txt and run
the acquisition script without --offline. Do this only for a new research
exercise, not to recreate the paper's archived results. Stage 09 can optionally
collect missing direct-provider sources without --offline, but might require
provider credentials and manual data acquisition. They are not needed for the paper.

## Repository layout

    main.py                   # sequential reproducibility runner
    scripts/                  # individually runnable stages 00–15 + shared helper
    data/raw/                 # archived FRED snapshots and manifest
    data/raw_expanded/        # archived BLS and Chicago Fed inputs and provenance
    data/processed/           # prepared monthly panels
    output/core/tables/       # Stages 02–08 diagnostics, forecasts and metrics
    output/core/figures/      # Stages 02–08 plots
    output/extension/         # Stages 09–14 tables, audits, forecasts and figures
    report/                   # compiled paper, editable LaTeX, generated assets
    video/                    # final presentation recording or link

The original review ZIP files and obsolete Stage 10 v1 are not included. Stage 10
v2 is the version actually used by the paper. Smoke-test output, if explicitly
requested through individual scripts, goes under output/smoke/; it is not evidence.

## Stages

| Stage | Role |
|---|---|
| 00 | Validate frozen core data; optional live acquisition |
| 01 | Monthly preparation, feature transformations and target construction |
| 02 | Exploratory statistics and visualizations |
| 03 | Descriptive PCA |
| 04 | Descriptive k-means and Gaussian mixture comparison |
| 05 | Regime interpretation, persistence and transitions |
| 06 | Initial six-/twelve-month recession forecasts |
| 07 | Forecast specification and sample robustness |
| 08 | Future industrial-production volatility |
| 09 | Additional source coverage and momentum/financial features |
| 10 | Matched-sample extended classifier comparison (v2) |
| 11 | Dynamic GMM posterior features |
| 12 | Paired block bootstrap, HAC and episode sensitivity |
| 13 | Curated figures and case studies |
| 14 | Incremental value of nonpolicy regime representations |
| 15 | Generate LaTeX tables and copy selected report figures |

## Interpretation

Full-sample descriptive clusters are never used directly in forecasts. The
forecast fits use chronological training windows, lagged inputs and matured
forward outcomes. The main recession comparison concerns an onset within the
next six or twelve months. There are only four separate evaluation-period
onset episodes; overlapping labels, retrospective dates and latest-vintage
observations limit inference. The paper distinguishes descriptive usefulness
from incremental predictive value; the latter does not consistently improve
upon rate-based benchmarks.

