# AI assistance: ChatGPT (OpenAI) assisted with initial code drafts,
# revisions, debugging, and readability. See AI_USAGE.md for details.
"""Stage 06: expanding-window recession-onset forecasting.
Uses latest-vintage data, a one-month predictor lag, and retrospective recession
dating: a pseudo-out-of-sample exercise, not a fully real-time forecast.
Run: python scripts/06_recession_prediction.py
"""
from pathlib import Path
import json
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture
from _common import make_logistic
from sklearn.metrics import (silhouette_score, roc_auc_score,
                             average_precision_score, brier_score_loss,
                             log_loss, precision_score, recall_score)
from sklearn.exceptions import ConvergenceWarning
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
FEATURES = ["inflation_yoy", "unemployment", "industrial_production_yoy",
            "fed_funds_rate", "yield_spread"]
HORIZONS = (6, 12)
FIRST_FORECAST = pd.Timestamp("1990-01-01")
SEED = 42
C = 1.0                         # fixed L2 regularization, not test-tuned
WARNING_THRESHOLD = 0.20        # illustrative fixed threshold, not optimized
MAX_K = 8
MODEL_NAMES = ["historical_frequency", "yield_spread", "macro",
               "kmeans_only", "gmm_only", "macro_kmeans", "macro_gmm"]
DISPLAY = {
    "historical_frequency": "Historical frequency", "yield_spread": "Yield spread",
    "macro": "Five indicators", "kmeans_only": "K-means only",
    "gmm_only": "GMM only", "macro_kmeans": "Indicators + K-means",
    "macro_gmm": "Indicators + GMM"
}

def load_data():
    d = pd.read_csv(ROOT / "data/processed/macro_monthly.csv",
                    parse_dates=["date"]).set_index("date").sort_index()
    expected = pd.date_range("1970-01-01", "2025-12-01", freq="MS")
    if not d.index.equals(expected):
        raise ValueError("Expected uninterrupted 1970–2025 monthly calendar.")
    if not d.recession.isin([0, 1]).all():
        raise ValueError("Invalid recession status.")
    for h in HORIZONS:
        cols = [d.recession_onset.shift(-j) for j in range(1, h + 1)]
        future = pd.concat(cols, axis=1)
        expected_y = future.max(axis=1).where(
            future.notna().all(axis=1) & d.recession.eq(0))
        if not np.allclose(expected_y, d[f"recession_next_{h}m"], equal_nan=True):
            raise ValueError(f"Incorrect target for {h}-month horizon.")
    # Shift on the complete calendar, BEFORE excluding ineligible observations.
    # At end of month t, use month t-1 indicators, allowing a publication lag.
    x = d[FEATURES].shift(1)
    if np.isinf(x.to_numpy()).any():
        raise ValueError("Non-finite feature values.")
    return d, x

def transforms(unlabelled):
    scaler = StandardScaler().fit(unlabelled)
    z = scaler.transform(unlabelled)
    pca = PCA(n_components=0.80, svd_solver="full").fit(z)
    return scaler, pca, pca.transform(z)

def make_kmeans(k):
    return KMeans(n_clusters=k, n_init=20, random_state=SEED)

def make_gmm(k):
    # Diagonal covariance reduces parameter count in small early windows.
    return GaussianMixture(n_components=k, covariance_type="diag",
                           reg_covar=1e-5, n_init=5,
                           max_iter=500, random_state=SEED)

def initial_selection(x, h):
    # The latest complete training target ends no later than t-1.
    cutoff = FIRST_FORECAST - pd.DateOffset(months=h + 1)
    initial = x.loc[:cutoff].dropna()
    _, _, pcs = transforms(initial)
    rows = []
    for k in range(2, MAX_K + 1):
        km = make_kmeans(k).fit(pcs)
        labels = km.labels_
        km_valid = len(np.unique(labels)) == k
        rows.append({"horizon": h, "algorithm": "kmeans", "k": k,
                     "criterion": "silhouette", "value": silhouette_score(pcs, labels)
                     if km_valid else np.nan, "valid": km_valid,
                     "initial_cutoff": cutoff.date().isoformat(),
                     "initial_rows": len(initial)})
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            gm = make_gmm(k).fit(pcs)
        rows.append({"horizon": h, "algorithm": "gmm", "k": k,
                     "criterion": "BIC", "value": gm.bic(pcs),
                     "valid": bool(gm.converged_ and len(np.unique(gm.predict(pcs))) == k),
                     "initial_cutoff": cutoff.date().isoformat(), "initial_rows": len(initial)})
    tab = pd.DataFrame(rows)
    km = tab[(tab.algorithm == "kmeans") & tab.valid]
    gm = tab[(tab.algorithm == "gmm") & tab.valid]
    if km.empty or gm.empty:
        raise RuntimeError("No valid initial clustering specification.")
    return (int(km.loc[km.value.idxmax(), "k"]),
            int(gm.loc[gm.value.idxmin(), "k"]), tab)

def fit_logistic(train, y, test):
    model = make_logistic(C, 0.0, "lbfgs", 2000, SEED)
    model.fit(train, y)
    return float(model.predict_proba(test)[0, 1])

def forecast_horizon(d, x, h):
    target = d[f"recession_next_{h}m"]
    k_km, k_gm, selection = initial_selection(x, h)
    records, diagnostics = [], []
    complete = x.notna().all(axis=1)
    eligible = complete & target.notna()
    origins = d.index[eligible & (d.index >= FIRST_FORECAST)]
    print(f"{h}m: {len(origins)} test origins; initial-only k-means k={k_km}, GMM k={k_gm}", flush=True)
    for count, t in enumerate(origins, 1):
        cutoff = t - pd.DateOffset(months=h + 1)
        # All unsupervised fits use historical complete features through cutoff,
        # including recession months; supervised fits use mature expansion labels.
        historical = x.loc[:cutoff].dropna()
        train_mask = eligible & (d.index <= cutoff)
        train_x = x.loc[train_mask]
        y = target.loc[train_mask].astype(int).to_numpy()
        if len(np.unique(y)) != 2:
            raise RuntimeError(f"Training has one class at {t}, horizon {h}")
        scaler, pca, historical_pc = transforms(historical)
        train_z = scaler.transform(train_x)
        test_z = scaler.transform(x.loc[[t]])
        train_pc, test_pc = pca.transform(train_z), pca.transform(test_z)
        km = make_kmeans(k_km).fit(historical_pc)
        gm = make_gmm(k_gm).fit(historical_pc)
        if not gm.converged_:
            raise RuntimeError(f"GMM failed to converge at {t}, horizon {h}")
        # Full one-hot/probability vectors with L2 penalty. Retaining all levels
        # makes regularization symmetric under arbitrary cluster relabelling.
        train_km = np.eye(k_km)[km.predict(train_pc)]
        test_km = np.eye(k_km)[km.predict(test_pc)]
        train_gm, test_gm = gm.predict_proba(train_pc), gm.predict_proba(test_pc)
        feature_sets = {
            "yield_spread": (train_z[:, [-1]], test_z[:, [-1]]),
            "macro": (train_z, test_z),
            "kmeans_only": (train_km, test_km),
            "gmm_only": (train_gm, test_gm),
            "macro_kmeans": (np.column_stack((train_z, train_km)),
                             np.column_stack((test_z, test_km))),
            "macro_gmm": (np.column_stack((train_z, train_gm)),
                          np.column_stack((test_z, test_gm)))
        }
        probs = {"historical_frequency": float(y.mean())}
        probs.update({name: fit_logistic(a, y, b)
                      for name, (a, b) in feature_sets.items()})
        for name in MODEL_NAMES:
            records.append({"date": t, "horizon": h, "model": name,
                            "actual": int(target.loc[t]), "probability": probs[name]})
        diagnostics.append({"date": t, "horizon": h,
            "predictor_month": t - pd.DateOffset(months=1),
            "training_origin_cutoff": cutoff,
            "last_training_target_end": train_x.index.max() + pd.DateOffset(months=h),
            "training_rows": len(y), "training_positive": int(y.sum()),
            "unsupervised_rows": len(historical),
            "pca_components": pca.n_components_, "kmeans_k": k_km,
            "gmm_k": k_gm, "gmm_converged": bool(gm.converged_),
            "gmm_hard_clusters_used": len(np.unique(gm.predict(historical_pc)))})
        if count % 60 == 0:
            print(f"  {h}m: {count}/{len(origins)} forecast origins completed", flush=True)
    return pd.DataFrame(records), pd.DataFrame(diagnostics), selection

def evaluate(predictions, d):
    metric_rows, episodes, calibration = [], [], []
    for (h, model), group in predictions.groupby(["horizon", "model"], sort=False):
        y = group.actual.to_numpy()
        p = group.probability.to_numpy()
        warning = p >= WARNING_THRESHOLD
        metric_rows.append({"horizon": h, "model": model, "n": len(y),
            "positive": int(y.sum()), "positive_share": float(y.mean()),
            "brier": brier_score_loss(y, p), "log_loss": log_loss(y, p, labels=[0, 1]),
            "roc_auc": roc_auc_score(y, p), "average_precision": average_precision_score(y, p),
            "precision_at_020": precision_score(y, warning, zero_division=0),
            "recall_at_020": recall_score(y, warning, zero_division=0),
            "false_alarm_rate_at_020": float(warning[y == 0].mean()),
            "warning_months": int(warning.sum())})
        for onset in d.index[d.recession_onset.eq(1)]:
            window = group[group.date.ge(onset - pd.DateOffset(months=int(h))) &
                           group.date.lt(onset) & group.actual.eq(1)]
            if window.empty:
                continue
            warned = window[window.probability.ge(WARNING_THRESHOLD)]
            first_warning = warned.date.min() if not warned.empty else pd.NaT
            lead = ((onset.year - first_warning.year) * 12 + onset.month - first_warning.month
                    if pd.notna(first_warning) else np.nan)
            episodes.append({"horizon": h, "model": model, "onset": onset,
                "available_lead_months": len(window), "peak_probability": float(window.probability.max()),
                "detected_at_020": not warned.empty, "first_warning": first_warning,
                "first_warning_lead_months": lead})
        # Reliability table using fixed bins; sparse bins should be interpreted cautiously.
        bins = pd.cut(p, bins=np.linspace(0, 1, 6), include_lowest=True)
        for label, grp in group.assign(bin=bins).groupby("bin", observed=True):
            calibration.append({"horizon": h, "model": model, "bin": str(label),
                "n": len(grp), "mean_probability": grp.probability.mean(),
                "observed_share": grp.actual.mean()})
    metrics = pd.DataFrame(metric_rows)
    for h in HORIZONS:
        base = metrics.loc[(metrics.horizon == h) & (metrics.model == "historical_frequency"), "brier"].iloc[0]
        macro = metrics.loc[(metrics.horizon == h) & (metrics.model == "macro"), "brier"].iloc[0]
        mask = metrics.horizon.eq(h)
        metrics.loc[mask, "brier_skill_vs_frequency"] = 1 - metrics.loc[mask, "brier"] / base
        metrics.loc[mask, "brier_gain_vs_macro"] = macro - metrics.loc[mask, "brier"]
    episode_table = pd.DataFrame(episodes)
    event_summary = episode_table.groupby(["horizon", "model"]).detected_at_020.agg(
        episodes_tested="size", episodes_detected="sum").reset_index()
    metrics = metrics.merge(event_summary, on=["horizon", "model"], validate="one_to_one")
    return metrics, episode_table, pd.DataFrame(calibration)

def plot_results(predictions, metrics, d, figures):
    def save(fig, name):
        fig.tight_layout()
        for ext in ("png", "pdf"):
            fig.savefig(figures / f"prediction_{name}.{ext}", dpi=200, bbox_inches="tight")
        plt.close(fig)
    fig, axes = plt.subplots(2, 1, figsize=(12, 7), sharex=True)
    shown = ["yield_spread", "macro", "macro_kmeans", "macro_gmm"]
    for ax, h in zip(axes, HORIZONS):
        rows = predictions[predictions.horizon.eq(h)]
        for model in shown:
            s = rows[rows.model.eq(model)].set_index("date").probability
            s = s.reindex(d.index[d.index >= FIRST_FORECAST])
            ax.plot(s.index, s, lw=1.15, label=DISPLAY[model])
        for onset in d.index[d.recession_onset.eq(1) & (d.index >= FIRST_FORECAST)]:
            ax.axvspan(onset - pd.DateOffset(months=h), onset, color="gray", alpha=.13, lw=0)
            ax.axvline(onset, color="gray", lw=.65, alpha=.7)
        ax.axhline(WARNING_THRESHOLD, color="gray", ls=":", lw=.8)
        ax.set(title=f"{h}-month recession-onset risk", ylabel="Probability", ylim=(0, 1))
        ax.legend(ncol=2, fontsize=8, loc="upper right")
    save(fig, "probabilities")
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    for ax, metric in zip(axes.flat, ["brier", "log_loss", "roc_auc", "average_precision"]):
        wide = metrics.pivot(index="model", columns="horizon", values=metric).reindex(MODEL_NAMES)
        wide.index = [DISPLAY[m] for m in wide.index]
        wide.plot.barh(ax=ax, width=.75)
        ax.set_title(metric.replace("_", " ").title())
        ax.set_ylabel("")
        ax.invert_yaxis()
        ax.legend(title="Months", fontsize=8)
    save(fig, "metrics")

def main():
    tables, figures = ROOT / "output/core/tables", ROOT / "output/core/figures"
    for folder in (tables, figures):
        folder.mkdir(parents=True, exist_ok=True)
    d, x = load_data()
    preds, diagnostics, selection = [], [], []
    with threadpool_limits(limits=1):
        for h in HORIZONS:
            p, a, s = forecast_horizon(d, x, h)
            preds.append(p); diagnostics.append(a); selection.append(s)
    predictions = pd.concat(preds, ignore_index=True)
    audit = pd.concat(diagnostics, ignore_index=True)
    if not (audit.last_training_target_end < audit.date).all():
        raise AssertionError("Training labels overlap forecast origin.")
    if not (audit.predictor_month < audit.date).all():
        raise AssertionError("Predictor lag failed.")
    if predictions.probability.isna().any() or not predictions.probability.between(0,1).all():
        raise AssertionError("Invalid forecast probabilities.")
    per_origin = predictions.groupby(["date", "horizon"]).model.nunique()
    if not per_origin.eq(len(MODEL_NAMES)).all():
        raise AssertionError("Models must share forecast dates.")
    metrics, episodes, calibration = evaluate(predictions, d)
    for name, frame in [("probabilities", predictions), ("metrics", metrics),
                        ("training_audit", audit), ("initial_selection", pd.concat(selection, ignore_index=True)),
                        ("episodes", episodes), ("calibration", calibration)]:
        frame.to_csv(tables / f"prediction_{name}.csv", index=False, date_format="%Y-%m-%d")
    report = {
        "sample": "1970–2025", "first_forecast": FIRST_FORECAST.date().isoformat(),
        "horizons_months": list(HORIZONS), "predictor_lag_months": 1,
        "training_target_end_rule": "strictly before forecast origin",
        "model_selection": "k selected once per horizon on initial historical features only; PCA 80% refit per origin",
        "gmm_covariance": "diagonal", "logistic_C": C, "warning_threshold": WARNING_THRESHOLD,
        "forecast_design": "monthly expanding window; same eligible dates for every model within horizon",
        "limitations": ["Latest-vintage data; actual release/revision timing is not reproduced.",
                        "Expansion eligibility and USREC labels use retrospective dating.",
                        "Overlapping targets and few independent recessions; no independent-month significance claim.",
                        "Threshold is illustrative and not optimized; test comparisons are exploratory."],
        "metrics": json.loads(metrics.to_json(orient="records"))
    }
    (tables / "prediction_report.json").write_text(json.dumps(report, indent=2) + "\n")
    plot_results(predictions, metrics, d, figures)
    print(metrics[["horizon", "model", "n", "positive", "brier", "log_loss", "roc_auc",
                   "average_precision", "episodes_tested", "episodes_detected"]].round(4).to_string(index=False))
    print("Stage 06 complete.")

if __name__ == "__main__":
    main()
