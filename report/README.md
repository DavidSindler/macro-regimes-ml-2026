# Research paper

The compiled PDF is ADA_macroeconomic_regimes_paper.pdf. The LaTeX source is main.tex,
using the unmodified official SIAM class and bibliography style; the complete original
distribution is included for its licence notices. The paper's tables and figures are
generated using scripts/15_generate_paper_tables.py.

From the project root, run python main.py --from-stage 15 --to-stage 15 to regenerate
the paper's table fragments and selected figure copies from saved results.

For local recompilation, use a standard TeX Live installation with SIAM's required
packages (including algorithms, amsmath, ntheorem, cleveref, graphicx, booktabs,
hyperref) and run latexmk -pdf -interaction=nonstopmode main.tex in this report folder.
Alternatively, upload the report directory contents to Overleaf, choose main.tex,
select pdfLaTeX, and recompile.

Do not change the paper's reported numerical results simply because of package-specific
rounding differences. Compare any re-estimated outputs against the original,
documented estimates first.
