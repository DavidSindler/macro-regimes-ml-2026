# Reproducibility check — 26 December 2026

## Scope and environment

The submitted output tables and figures are the original paper-vintage files,
not replacements from the cross-platform validation. The 170 retained output files and all raw and processed data observations
were checked byte-for-byte against the supplied project archive. A subsequent
redownload on 27 December 2026 changed only the retrieval timestamps in the
FRED download manifest; all eight source CSV files, the expanded data, the
processed data and the empirical outputs remained identical. The Mac virtual environment, obsolete
Stage 10 v1, duplicate review archives, caches and Finder metadata were removed.
No empirical specification, target definition or model-selection grid was changed.

The portability check used Linux, Python 3.12.16 and the versions in
requirements.txt. Code was invoked using main.py from outside the repository
(`/tmp`) so it could not depend on the student's working directory. Stages 00–06
were rebuilt with no processed data or output folders present. Stages 08–09
were run from the regenerated core inputs; stages 11–15 were also tested from
the archived dependencies. A separate local Git commit and clone with
core.autocrlf=true successfully preserved the original provider CSV bytes and
ran stages 00 and 15. No external GitHub repository was created in this check.

## Checks completed

| Check | Result |
|---|---|
| 00–06, clean rebuild | Completed, no error |
| 07, eight-specification smoke test | Completed, no error |
| 08, full volatility forecasting | Completed, no error |
| 09, offline expanded-data preparation | Completed, no error; 672 monthly rows |
| 10, tuning and three-origin smoke run | Completed, no error |
| 11, full dynamic forecasting using archived Stage 10 dependencies | Completed, no error |
| 12, full uncertainty analysis using archived forecasts | Completed, no error |
| 13, full case studies and curated figures using archived forecasts | Completed, no error |
| 14, full incremental forecasting using archived Stage 11 dependencies | Completed, no error |
| 15, paper table and figure assets from original results | Completed, exact match to the prior manuscript assets |
| LaTeX compilation of the updated paper | Completed, 12-page PDF |

## Numerical comparisons

The core PCA eigenvalues match to about 1.3e-15. All descriptive cluster
profiles match after accounting for arbitrary cluster-ID permutation; the
primary six-cluster PCA/k-means profiles also retain their original ordering.
Stage 06 recession metrics match within approximately 3.2e-15, and Stage 08
volatility metrics within 3.4e-15. The expanded monthly panel and all coverage
and sample counts match (maximum numeric difference about 7.1e-15).

Full Stage 12 point estimates and bootstrap intervals recomputed from archived
predictions match to approximately 2.1e-12 and 3.0e-14 respectively. The main
Stage 13 recession table matches exactly. Stage 15 regenerates the same six
LaTeX numeric tables and three selected figure PDFs from saved estimates.

All 540 smoke-test probability records across Stages 10, 11 and 14 matched
original forecast keys. Selected Stage 10 tuning parameters were identical.
Stage 10 non-forest probabilities, Stage 11 probabilities and Stage 14
probabilities differ by less than 2e-14 on these dates. The Stage 10 random
forest has a small software-version-dependent difference (maximum absolute
probability difference 0.002535 in the smoke sample). The random forest is not
one of the principal regime or rate-benchmark models in the paper.

Full Stage 11 re-estimation matched all 19,458 original probabilities (maximum
absolute difference 4.57e-12); metrics match within 1.94e-13. Full Stage 14
re-estimation matched all 37,224 original probabilities (maximum absolute
difference 1.37e-12); Brier scores match within 3.41e-15, bootstrap interval
endpoints within 4.14e-14. All six regenerated manuscript tables are byte-identical
to the original manuscript tables when using the re-estimated Stage 14 results.

## Limits

The long full forecasting and robustness runs involve many thousands of
estimator refits and should be allowed tens of minutes on a regular CPU.
At packaging time, the long full Stage 07 and Stage 10 validation runs had not
finished; both completed their smoke tests successfully. Thus a single uninterrupted
full 00–15 run was not independently verified in this environment. Smoke tests
verify the code paths and input/output contract, not all empirical forecasts;
they are not research evidence. The original paper estimates remain
in the repository. The original package versions are separately recorded in
requirements-original.txt; their cross-platform installation has not been tested.
For exact report replication, compare re-estimated tables with the archived
ones before changing the paper; library version differences may affect estimates.

The GitHub repository was published on 27 December 2026 and includes the paper,
source code, archived data, empirical outputs and presentation recording. The
portable Python 3.12 environment was independently tested on Linux; its
installation in Nuvolos, macOS and Windows has not been independently verified.
The original empirical analysis was conducted on a MacBook Air using Python
3.14. The project has no Mac-specific required paths or executables.
