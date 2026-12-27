# AI assistance: ChatGPT (OpenAI) assisted with initial code drafts,
# revisions, debugging, and readability. See AI_USAGE.md for details.
"""Stage 07: sensitivity of pseudo-out-of-sample recession forecasts.

Requires Stage 01 and Stage 06 outputs, not the descriptive cluster assignments.
Run: python scripts/07_robustness.py
Optional quick software check: python scripts/07_robustness.py --smoke
The smoke check deliberately subsamples test dates and is NOT research evidence.
"""
from pathlib import Path
import argparse
import importlib.util
import json
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from _common import make_logistic
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score, average_precision_score
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "output/core/tables"
FIGURES = ROOT / "output/core/figures"
HORIZONS = (6, 12)
FEATURES = ["inflation_yoy", "unemployment", "industrial_production_yoy",
            "fed_funds_rate", "yield_spread"]
SEED = 42
C = 1.0
MODELS = ["historical_frequency", "yield_spread", "macro",
          "kmeans_only", "gmm_only", "macro_kmeans", "macro_gmm"]
# One change at a time, except matched shorter sample/spread pair.
# Baseline k is frozen from Stage 06's initial-data selection, never selected
# on later recession outcomes. Fixed k alternatives are sensitivity exercises.
SCENARIOS = {
    "fixed_k4": dict(km=4, gm=4),
    "fixed_k6": dict(km=6, gm=6),
    "no_pca": dict(pca=False),
    "full_covariance": dict(covariance="full"),
    "lag3": dict(lag=3),
    "start1977_10y3m": dict(start="1977-01-01"),
    "start1977_10y2y": dict(start="1977-01-01", spread="yield_spread_10y2y"),
    "quadratic_macro": dict(quadratic=True),
}
DISPLAY = {
    "stage06": "Original",
    "fixed_k4": "Fixed k=4",
    "fixed_k6": "Fixed k=6",
    "no_pca": "No PCA",
    "full_covariance": "Full GMM covariance",
    "lag3": "3-month predictor lag",
    "start1977_10y3m": "1977 start, 10y–3m",
    "start1977_10y2y": "1977 start, 10y–2y",
    "quadratic_macro": "Quadratic logistic",
}
# Newer scikit-learn builds accept alpha instead of C. On older releases C
# is the inverse penalty strength. Keep the same L2 strength on both APIs.
def probability(train, y, test):
    model = make_logistic(C, 0.0, "lbfgs", 2000, SEED).fit(train, y)
    return float(model.predict_proba(test)[0, 1])


def load_inputs():
    # Reuse Stage 06's calendar and target validation.
    stage06 = ROOT / "scripts/06_recession_prediction.py"
    if not stage06.exists():
        raise FileNotFoundError("Place 06_recession_prediction.py in scripts first.")
    spec = importlib.util.spec_from_file_location("stage06", stage06)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    d, _ = module.load_data()
    ref = pd.read_csv(TABLES / "prediction_probabilities.csv", parse_dates=["date"])
    audit = pd.read_csv(TABLES / "prediction_training_audit.csv", parse_dates=["date"])
    if ref.duplicated(["horizon", "date", "model"]).any():
        raise ValueError("Duplicate reference forecasts.")
    if not ref.groupby(["horizon", "date"]).model.nunique().eq(len(MODELS)).all():
        raise ValueError("Incomplete Stage 06 forecast panel.")
    if set(ref.model) != set(MODELS):
        raise ValueError("Unexpected Stage 06 model names.")
    if not ref.probability.between(0, 1).all():
        raise ValueError("Invalid Stage 06 probabilities.")
    if set(ref.horizon) != set(HORIZONS):
        raise ValueError("Unexpected Stage 06 horizons.")
    for h in HORIZONS:
        y = d[f"recession_next_{h}m"]
        r = ref.loc[ref.horizon.eq(h)]
        if not np.array_equal(y.reindex(r.date).to_numpy(), r.actual.to_numpy()):
            raise ValueError(f"Stage 06 outcomes do not match data: {h}m.")
    choices = {}
    for h, grp in audit.groupby("horizon"):
        if grp.kmeans_k.nunique() != 1 or grp.gmm_k.nunique() != 1:
            raise ValueError("Expected fixed initial-training cluster counts.")
        choices[int(h)] = (int(grp.kmeans_k.iloc[0]), int(grp.gmm_k.iloc[0]))
    return d, ref, choices

def make_features(d, cfg):
    f = d[FEATURES].copy()
    f["yield_spread"] = d[cfg.get("spread", "yield_spread")]
    start = pd.Timestamp(cfg.get("start", "1970-01-01"))
    # Apply sample restriction and lag on the unbroken monthly calendar.
    return f.loc[start:].shift(cfg.get("lag", 1)).reindex(d.index)

def scores_for_model(history, train, test, cfg):
    scaler = StandardScaler().fit(history)
    hz, tz, ez = scaler.transform(history), scaler.transform(train), scaler.transform(test)
    if not cfg.get("pca", True):
        return tz, ez, hz, tz, ez, hz.shape[1]
    pca = PCA(n_components=.80, svd_solver="full").fit(hz)
    return (tz, ez, pca.transform(hz), pca.transform(tz),
            pca.transform(ez), int(pca.n_components_))

def forecast_scenario(d, ref, choices, name, cfg, smoke=False):
    x = make_features(d, cfg)
    complete = x.notna().all(axis=1)
    records, checks = [], []
    for h in HORIZONS:
        y_all = d[f"recession_next_{h}m"]
        eligible = complete & y_all.notna()
        # Only evaluate the original Stage 06 dates (common reference).
        base_dates = pd.DatetimeIndex(ref.loc[ref.horizon.eq(h), "date"].unique()).sort_values()
        origins = base_dates[eligible.reindex(base_dates).to_numpy()]
        if smoke:
            # Include a few positive dates only to exercise metric calculations.
            # Never use smoke outputs in the report.
            positive = origins[y_all.loc[origins].eq(1).to_numpy()]
            origins = origins[::60].union(positive[::6]).sort_values()
        k_km = cfg.get("km", choices[h][0])
        k_gm = cfg.get("gm", choices[h][1])
        print(f"{name}, {h}m: {len(origins)} dates, k-means={k_km}, GMM={k_gm}", flush=True)
        for i, t in enumerate(origins, 1):
            cutoff = t - pd.DateOffset(months=h + 1)
            history = x.loc[:cutoff].dropna()
            train = x.loc[eligible & (x.index <= cutoff)]
            test = x.loc[[t]]
            y = y_all.loc[train.index].astype(int).to_numpy()
            if len(np.unique(y)) != 2:
                raise RuntimeError(f"No two-class training sample: {name}, {h}m, {t:%Y-%m}.")
            if train.index.max() + pd.DateOffset(months=h) >= t:
                raise AssertionError("Training outcome overlaps forecast origin.")
            tz, ez, hz, hp_train, hp_test, n_pc = scores_for_model(history, train, test, cfg)
            if cfg.get("quadratic"):
                poly = PolynomialFeatures(degree=2, include_bias=False)
                q_train = poly.fit_transform(tz)
                q_test = poly.transform(ez)
                q_scaler = StandardScaler().fit(q_train)
                probs = {"quadratic_macro": probability(q_scaler.transform(q_train), y,
                                                       q_scaler.transform(q_test))}
                gm_converged = None
                gm_used = None
            else:
                km = KMeans(n_clusters=k_km, n_init=20, random_state=SEED).fit(hz)
                gm = GaussianMixture(n_components=k_gm,
                                    covariance_type=cfg.get("covariance", "diag"),
                                    reg_covar=1e-5, n_init=5, max_iter=500,
                                    random_state=SEED).fit(hz)
                gm_converged = bool(gm.converged_)
                if not gm_converged:
                    raise RuntimeError(f"GMM not converged: {name}, {h}m, {t:%Y-%m}.")
                gm_used = int(len(np.unique(gm.predict(hz))))
                kd, ke = np.eye(k_km)[km.predict(hp_train)], np.eye(k_km)[km.predict(hp_test)]
                gd, ge = gm.predict_proba(hp_train), gm.predict_proba(hp_test)
                sets = {"yield_spread": (tz[:, [-1]], ez[:, [-1]]),
                        "macro": (tz, ez),
                        "kmeans_only": (kd, ke),
                        "gmm_only": (gd, ge),
                        "macro_kmeans": (np.column_stack((tz, kd)), np.column_stack((ez, ke))),
                        "macro_gmm": (np.column_stack((tz, gd)), np.column_stack((ez, ge)))}
                probs = {"historical_frequency": float(y.mean())}
                probs.update({m: probability(a, y, b) for m, (a, b) in sets.items()})
            for m, p in probs.items():
                records.append(dict(scenario=name, horizon=h, date=t, model=m,
                                    actual=int(y_all.loc[t]), probability=p))
            checks.append(dict(scenario=name,horizon=h,date=t,train_rows=len(y),
                               train_positives=int(y.sum()),unsupervised_rows=len(history),
                               train_last_target_end=train.index.max()+pd.DateOffset(months=h),
                               predictor_month=t-pd.DateOffset(months=cfg.get("lag",1)),
                               pca_dimensions=n_pc,kmeans_k=k_km,gmm_k=k_gm,
                               gmm_converged=gm_converged,gmm_hard_clusters_used=gm_used))
            if i % 100 == 0:
                print(f"  {i}/{len(origins)}", flush=True)
    return pd.DataFrame(records), pd.DataFrame(checks)

def metrics(g):
    y = g.actual.to_numpy(); p = g.probability.to_numpy()
    two_classes = len(np.unique(y)) == 2
    return dict(n=len(y),positive=int(y.sum()),brier=brier_score_loss(y,p),
                log_loss=log_loss(y,p,labels=[0,1]),
                roc_auc=roc_auc_score(y,p) if two_classes else np.nan,
                average_precision=average_precision_score(y,p) if two_classes else np.nan)

def compare(predictions, reference):
    rows = []
    for (scenario,h,model),g in predictions.groupby(["scenario","horizon","model"],sort=False):
        r_model = model if model in MODELS else "macro"
        r = reference.loc[(reference.horizon==h)&(reference.model==r_model),
                          ["date","actual","probability"]]
        match = g.merge(r,on="date",suffixes=("","_ref"),validate="one_to_one")
        if len(match)!=len(g) or not match.actual.eq(match.actual_ref).all():
            raise AssertionError("Unmatched forecast dates or outcomes.")
        rm = metrics(match[["actual_ref","probability_ref"]].rename(
                            columns={"actual_ref":"actual","probability_ref":"probability"}))
        mm = metrics(g)
        rows.append(dict(scenario=scenario,horizon=h,model=model,reference_model=r_model,
                         **mm,reference_brier=rm["brier"],
                         reference_log_loss=rm["log_loss"],
                         reference_roc_auc=rm["roc_auc"],
                         reference_average_precision=rm["average_precision"],
                         brier_change_vs_stage06=mm["brier"]-rm["brier"]))
    return pd.DataFrame(rows)

def within_scenario(predictions, reference):
    # Compare regime models with the same scenario's macro model, date by date.
    rows=[]
    for (scenario,h), g in predictions.groupby(["scenario","horizon"],sort=False):
        gmacro=g[g.model.eq("macro")]
        if gmacro.empty:
            gmacro=reference[(reference.horizon==h)&(reference.model=="macro")]
        for m in ["gmm_only","kmeans_only","macro_gmm","macro_kmeans","quadratic_macro"]:
            sub=g[g.model.eq(m)]
            if sub.empty: continue
            j=sub.merge(gmacro[["date","actual","probability"]],on="date",suffixes=("","_macro"))
            if len(j)!=len(sub) or not j.actual.eq(j.actual_macro).all():
                raise AssertionError("Within-scenario comparison has unmatched dates.")
            a=metrics(j)
            b=metrics(j[["actual_macro","probability_macro"]].rename(
                         columns={"actual_macro":"actual","probability_macro":"probability"}))
            rows.append(dict(scenario=scenario,horizon=h,model=m,**a,
                             macro_brier=b["brier"],macro_average_precision=b["average_precision"],
                             brier_gain_vs_macro=b["brier"]-a["brier"],
                             ap_gain_vs_macro=a["average_precision"]-b["average_precision"]))
    return pd.DataFrame(rows)

def episode_sensitivity(reference,d):
    # Re-score original predictions; no model retraining or tuning.
    rows=[]
    for h,grp in reference.groupby("horizon"):
        dates=pd.DatetimeIndex(grp.date.unique())
        events=d.index[d.recession_onset.eq(1)&(d.index>=dates.min())&
                       (d.index<=dates.max()+pd.DateOffset(months=int(h)))]
        filters={"all":pd.Series(True,index=grp.index),
                 "exclude_2019_2021":~grp.date.between("2019-01-01","2021-12-01")}
        for event in events:
            filters[f"exclude_pre_{event:%Y-%m}"]=~(
                grp.date.ge(event-pd.DateOffset(months=int(h)))&grp.date.lt(event))
        for label,mask in filters.items():
            for model,g in grp.loc[mask].groupby("model"):
                rows.append(dict(horizon=h,subset=label,model=model,**metrics(g)))
    return pd.DataFrame(rows)

def matched_spread_comparison(p):
    rows=[]
    for (h,m),g in p[p.scenario.eq("start1977_10y2y")].groupby(["horizon","model"]):
        other=p[(p.scenario=="start1977_10y3m")&(p.horizon==h)&(p.model==m)]
        j=g.merge(other[["date","actual","probability"]],on="date",suffixes=("","_3m"))
        if j.empty or not j.actual.eq(j.actual_3m).all(): continue
        a=metrics(j); b=metrics(j[["actual_3m","probability_3m"]].rename(
            columns={"actual_3m":"actual","probability_3m":"probability"}))
        rows.append(dict(horizon=h,model=m,n=len(j),brier_10y2y=a["brier"],
                         brier_10y3m=b["brier"],brier_change_2y_minus_3m=a["brier"]-b["brier"],
                         auc_10y2y=a["roc_auc"],auc_10y3m=b["roc_auc"]))
    return pd.DataFrame(rows)

def plots(within,episodes,folder):
    def save(fig,name):
        fig.tight_layout()
        for ext in ["png","pdf"]:
            fig.savefig(folder/f"robustness_{name}.{ext}",dpi=200,bbox_inches="tight")
        plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(12,5),sharey=True)
    for ax,h in zip(axes,HORIZONS):
        s=within[(within.horizon==h)&within.model.isin(["gmm_only","macro_gmm"])]
        w=s.pivot(index="scenario",columns="model",values="brier_gain_vs_macro").reindex(
            [x for x in DISPLAY if x in s.scenario.unique()])
        w.index=[DISPLAY[x] for x in w.index]
        w.plot.barh(ax=ax); ax.axvline(0,color="black",lw=.8)
        ax.set(title=f"{h}-month horizon",xlabel="Brier gain vs same-scenario macro model",ylabel="")
        ax.legend(["GMM only","Macro + GMM"],fontsize=8)
    save(fig,"gmm_gain")
    fig,axes=plt.subplots(1,2,figsize=(12,5),sharey=True)
    for ax,h in zip(axes,HORIZONS):
        e=episodes[(episodes.horizon==h)&episodes.model.isin(["macro","gmm_only","yield_spread"])]
        w=e.pivot(index="subset",columns="model",values="brier")
        w=w.reindex(["all"]+[x for x in w.index if x!="all"])
        w.plot.barh(ax=ax);ax.set(title=f"{h}-month horizon",xlabel="Brier score",ylabel="")
        ax.legend(fontsize=8)
    save(fig,"episode_sensitivity")

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke",action="store_true",help="Small software test; not research evidence.")
    args=parser.parse_args()
    tdir=ROOT/"output/smoke/core/tables" if args.smoke else TABLES
    fdir=ROOT/"output/smoke/core/figures" if args.smoke else FIGURES
    tdir.mkdir(parents=True,exist_ok=True);fdir.mkdir(parents=True,exist_ok=True)
    d,ref,choices=load_inputs()
    predictions=[];checks=[]
    with threadpool_limits(limits=1):
        for name,cfg in SCENARIOS.items():
            p,a=forecast_scenario(d,ref,choices,name,cfg,args.smoke)
            predictions.append(p);checks.append(a)
    p=pd.concat(predictions,ignore_index=True);a=pd.concat(checks,ignore_index=True)
    if p.duplicated(["scenario","horizon","date","model"]).any() or not p.probability.between(0,1).all():
        raise AssertionError("Invalid sensitivity forecasts.")
    if not (a.train_last_target_end<a.date).all() or not (a.predictor_month<a.date).all():
        raise AssertionError("Chronological audit failed.")
    base=ref.assign(scenario="stage06")
    combined=pd.concat([base,p],ignore_index=True)
    comparison=compare(combined,ref)
    within=within_scenario(combined,ref)
    episodes=episode_sensitivity(ref,d)
    spread=matched_spread_comparison(p)
    for name,frame in [("probabilities",p),("training_audit",a),("metrics",comparison),
                       ("within_scenario",within),("episode_sensitivity",episodes),
                       ("spread_comparison",spread)]:
        frame.to_csv(tdir/f"robustness_{name}.csv",index=False,date_format="%Y-%m-%d")
    report={"smoke_test":args.smoke,"scenarios":SCENARIOS,"initial_cluster_counts":choices,
            "notes":["All variants maintain Stage 06 outcome definition and conservative training cutoff.",
                     "Brier gain within scenario = macro Brier minus alternative Brier; positive means improvement.",
                     "Comparisons with Stage 06 use exactly the same eligible dates for each variant.",
                     "Spread comparison uses matched 1977 start and forecast dates; GS10–TB3MS quotation conventions differ.",
                     "Episode exclusions re-score existing predictions, not refit models; overlapping dates and few events limit inference.",
                     "Sensitivity checks were designed after viewing Stage 06; exploratory, not independent confirmation.",
                     "Smoke outputs are partial and must not be used as evidence."],
            "within_scenario":json.loads(within.to_json(orient="records"))}
    (tdir/"robustness_report.json").write_text(json.dumps(report,indent=2)+"\n")
    plots(within,episodes,fdir)
    print(within[["scenario","horizon","model","n","brier","macro_brier","brier_gain_vs_macro"]].round(4).to_string(index=False))
    print("Stage 07 "+("SMOKE TEST ONLY" if args.smoke else "complete")+".",flush=True)

if __name__=="__main__":
    main()
