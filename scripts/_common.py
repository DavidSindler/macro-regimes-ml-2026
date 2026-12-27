# AI assistance: ChatGPT (OpenAI) assisted with initial code drafts,
# revisions, debugging, and readability. See AI_USAGE.md for details.
"""Shared portable project paths and regularization compatibility helpers.

The helper preserves the original logistic regression grids and solver choices.
"""
from pathlib import Path
import inspect
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parents[1]
CORE = ROOT / "output" / "core"
CORE_TABLES = CORE / "tables"
CORE_FIGURES = CORE / "figures"

def extension_dir(root=ROOT, smoke=False):
    """Keep normal extensions together; diagnostic smoke runs are separate."""
    return Path(root) / "output" / ("smoke" if smoke else "extension")

def make_logistic(c, ratio, solver, max_iter, seed, tol=1e-4):
    """Use equivalent inverse-penalty strength on the old and new sklearn APIs."""
    pars = inspect.signature(LogisticRegression).parameters
    kwargs = dict(solver=solver, max_iter=max_iter, tol=tol, random_state=seed)
    if "alpha" in pars:
        kwargs.update(alpha=1.0/c, l1_ratio=ratio)
    elif "penalty" in pars and pars["penalty"].default != "deprecated":
        kwargs.update(C=c, penalty="elasticnet" if ratio else "l2")
        if ratio:
            kwargs["l1_ratio"] = ratio
    else:
        kwargs.update(C=c, l1_ratio=ratio)
    return LogisticRegression(**kwargs)
