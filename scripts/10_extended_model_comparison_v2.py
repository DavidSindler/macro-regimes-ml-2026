# AI assistance: ChatGPT (OpenAI) assisted with initial code drafts,
# revisions, debugging, and readability. See AI_USAGE.md for details.
"""Stage 10 (v2: scikit-learn compatibility): matched-sample recession-onset forecast comparison (all origins).

Inputs: data/processed/macro_monthly_expanded.csv (Stage 09).
Default: show coverage and evaluation design without fitting any models.
After confirming data-source permissions:
    python scripts/10_extended_model_comparison_v2.py --run --data-use-confirmed
Optional after obtaining the remaining three direct-provider series:
    ... --include-full
Outputs are separate from Stages 00–09. No network access.

Models use a one-month observation lag and mature training labels. This remains
latest-vintage pseudo-out-of-sample evaluation, not a fully real-time backtest.
The entire extension is exploratory because earlier test results informed it.
"""
import argparse
import hashlib
import itertools
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (average_precision_score, brier_score_loss,
                             log_loss, roc_auc_score)
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from _common import extension_dir, make_logistic as shared_make_logistic
ROOT = Path(__file__).resolve().parents[1]
SEED = 42
HORIZONS = (6, 12)
FIRST = pd.Timestamp("1990-01-01")
VALID_FIRST = pd.Timestamp("1980-01-01")
LAG = 1
K = 4
BASE = ["inflation_yoy", "unemployment", "industrial_production_yoy",
        "fed_funds_rate", "yield_spread"]
MOM = BASE + ["unemployment_change_3m", "fed_funds_change_3m", "ip_growth_3m_ann"]
RICH = MOM + ["payroll_growth_yoy", "nfci"]
FULL = RICH + ["housing_starts_growth_yoy", "building_permits_growth_yoy",
               "initial_claims_growth_yoy"]
COMMON_MODELS = ("historical_frequency", "yield_spread_logit")
GROUP_MODELS = ("macro_logit", "elastic_net", "pca_logit", "kmeans_only",
                "gmm_only", "macro_gmm", "random_forest")
THRESHOLD = .20  # illustrative predeclared warning threshold; not test tuned

def jwrite(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")

def dstr(t):
    return str(pd.Timestamp(t).date())

def load(root, include_full):
    path = root/"data/processed/macro_monthly_expanded.csv"
    d = pd.read_csv(path, parse_dates=["date"]).set_index("date").sort_index()
    expected = pd.date_range("1970-01-01", "2025-12-01", freq="MS", name="date")
    if not d.index.equals(expected):
        raise ValueError("Stage 09 calendar must be uninterrupted Jan 1970 through Dec 2025.")
    groups = {"original_5": BASE, "momentum_8": MOM, "macro_financial_10": RICH}
    if include_full:
        groups["full_13"] = FULL
    cols = list(groups.values())[-1]
    if not set(cols + ["recession", "recession_onset"]).issubset(d.columns):
        raise ValueError("Stage 09 features missing. Run Stage 09 first.")
    if not d.recession.isin([0,1]).all() or not d.recession_onset.dropna().isin([0,1]).all():
        raise ValueError("Recession/onset indicator must be binary.")
    x = d[cols].shift(LAG)
    if np.isinf(x.to_numpy(dtype=float)).any():
        raise ValueError("Infinite predictors.")
    common = x.notna().all(axis=1)
    if common.sum()<180:
        raise ValueError("Too few complete matched lagged rows for requested features. "
                         "If using --include-full, collect all three remaining sources first.")
    targets = {}
    for h in HORIZONS:
        y = pd.to_numeric(d[f"recession_onset_next_{h}m_all"],errors="raise")
        forward = pd.concat([d.recession_onset.shift(-j) for j in range(1,h+1)],axis=1)
        expected_y = forward.max(axis=1).where(forward.notna().all(axis=1))
        if not np.allclose(y.to_numpy(dtype=float),expected_y.to_numpy(dtype=float),equal_nan=True):
            raise ValueError(f"Stage 09 all-origin target {h}m does not match reconstructed labels.")
        targets[h]=y
    return d,x,common,targets,groups,path

def eligible_origins(x,common,y):
    return x.index[common & y.notna() & (x.index>=FIRST)]

def training_idx(x,common,y,t,h):
    # At origin t, available inputs end at t-1; use training labels whose entire
    # future h-month window ended no later than t-1. Retrospective NBER coding
    # may still be announced later: explicitly not a real-time claims.
    cut = t-pd.DateOffset(months=h+LAG)
    return x.index[common & y.notna() & (x.index<=cut)]

def unsupervised_idx(x,common,t):
    # Do not include the current prediction row even in unsupervised fitting.
    return x.index[common & (x.index<t)]

def make_logistic(c, ratio, solver, max_iter, tol=1e-4):
    """Same C-grid on old/new sklearn APIs, using alpha=1/C when supported."""
    return shared_make_logistic(c, ratio, solver, max_iter, SEED, tol)

def logistic(train,y,test):
    fit = make_logistic(c=1.,ratio=0.,max_iter=2000,solver="lbfgs")
    fit.fit(train,y)
    if fit.n_iter_.max() >= fit.max_iter:
        raise RuntimeError("Logistic regression failed to converge.")
    return fit.predict_proba(test)[:,1]

def elastic_model(c,ratio):
    return make_logistic(c=c,ratio=ratio,solver="saga",max_iter=10000,tol=1e-4)

def rf_model(depth,leaf):
    return RandomForestClassifier(n_estimators=100,max_depth=depth,min_samples_leaf=leaf,
                                  max_features="sqrt",random_state=SEED,n_jobs=1)

def fit_prob(est,tr,y,te):
    est.fit(tr,y)
    if hasattr(est,"n_iter_") and np.asarray(est.n_iter_).max()>=est.max_iter:
        raise RuntimeError("Regularized logistic regression failed to converge.")
    return est.predict_proba(te)[:,1]

def tune(x,common,y,h,cols,name):
    """Fixed pre-1990 time split; validation labels must mature by 1989-12."""
    tr=training_idx(x,common,y,VALID_FIRST,h)
    val=x.index[common & y.notna() & (x.index>=VALID_FIRST)
                & (x.index<=FIRST-pd.DateOffset(months=h+LAG))]
    past=unsupervised_idx(x,common,VALID_FIRST)
    if len(tr)<60 or len(val)<24 or y.loc[tr].nunique()!=2 or y.loc[val].nunique()!=2:
        raise ValueError(f"Pre-1990 tuning split lacks observations/classes for {name}, horizon {h}.")
    scaler=StandardScaler().fit(x.loc[past,cols])
    ztr=scaler.transform(x.loc[tr,cols]); zval=scaler.transform(x.loc[val,cols])
    yt=y.loc[tr].astype(int).to_numpy(); yv=y.loc[val].astype(int).to_numpy()
    results=[]
    specs=[("elastic_net",{"C":c,"l1_ratio":l},
            lambda c=c,l=l: elastic_model(c,l))
           for c,l in itertools.product((.1,1.,10.),(.25,.5,.75))]
    specs += [("random_forest",{"max_depth":depth,"min_samples_leaf":leaf},
               lambda depth=depth,leaf=leaf: rf_model(depth,leaf))
              for depth,leaf in itertools.product((2,3,4),(20,10))]
    chosen={}
    for model,params,make in specs:
        pr=fit_prob(make(),ztr,yt,zval)
        score=float(brier_score_loss(yv,pr))
        row=dict(feature_set=name,horizon=h,model=model,parameters=json.dumps(params),
                 validation_brier=score,train_rows=len(tr),validation_rows=len(val),
                 training_last_origin=dstr(tr.max()),training_last_target_end=dstr(tr.max()+pd.DateOffset(months=h)),
                 validation_first_origin=dstr(val.min()),validation_last_origin=dstr(val.max()),
                 validation_last_target_end=dstr(val.max()+pd.DateOffset(months=h)),
                 selected=False)
        results.append(row)
        if model not in chosen or score < chosen[model][0]-1e-12:
            chosen[model]=(score,params,len(results)-1)
    for _,(_,_,idx) in chosen.items():
        results[idx]["selected"]=True
    return {m:r[1] for m,r in chosen.items()},results

def representation(x,common,t,cols):
    past=unsupervised_idx(x,common,t)
    if len(past)<100:
        raise ValueError("Insufficient historical rows for PCA and clustering.")
    scaler=StandardScaler().fit(x.loc[past,cols])
    hist=scaler.transform(x.loc[past,cols])
    # PCA and clusters trained only on lagged input rows strictly before origin t.
    pca=PCA(n_components=.80,svd_solver="full")
    hp=pca.fit_transform(hist)
    current=scaler.transform(x.loc[[t],cols])
    cp=pca.transform(current)
    km=KMeans(n_clusters=K,n_init=20,random_state=SEED).fit(hp)
    gm=GaussianMixture(n_components=K,covariance_type="diag",reg_covar=1e-5,
                       n_init=5,max_iter=500,random_state=SEED).fit(hp)
    if not gm.converged_ or len(set(km.labels_))!=K:
        raise RuntimeError(f"Clustering failed at {dstr(t)} for {len(cols)}-feature model.")
    hk=np.eye(K)[km.labels_]; ck=np.eye(K)[km.predict(cp)]
    hg=gm.predict_proba(hp); cg=gm.predict_proba(cp)
    return {"past":past,"hist":hist,"current":current,"hp":hp,"cp":cp,
            "hk":hk,"ck":ck,"hg":hg,"cg":cg,"n_pc":pca.n_components_,
            "pca_share":float(pca.explained_variance_ratio_.sum()),
            "gmm_converged":bool(gm.converged_)}

def save_predictions(rows,date,h,name,model,p,y):
    if not np.isfinite(p) or not 0<=p<=1:
        raise ValueError("Invalid probability.")
    rows.append(dict(date=dstr(date),horizon=h,feature_set=name,model=model,
                     actual=int(y),probability=float(p)))

def run(d,x,common,targets,groups,smoke):
    tuned={}; selection=[]; predictions=[]; audit=[]
    for h,y in targets.items():
        for name,cols in groups.items():
            pars,rows=tune(x,common,y,h,cols,name)
            tuned[(h,name)]=pars
            selection.extend(rows)
            print(f"Tuned {name}, {h}m on pre-1990 only: {pars}",flush=True)
    by_h={h:eligible_origins(x,common,y) for h,y in targets.items()}
    if smoke:
        # Internal software testing only; subset explicitly marked not research evidence.
        by_h={h:ix[:3] for h,ix in by_h.items()}
    origins=sorted(set().union(*[set(ix) for ix in by_h.values()]))
    origin_sets={h:set(ix) for h,ix in by_h.items()}
    for n,t in enumerate(origins,1):
        for h,y in targets.items():
            if t not in origin_sets[h]:
                continue
            tr=training_idx(x,common,y,t,h)
            yt=y.loc[tr].astype(int).to_numpy()
            if np.unique(yt).size!=2:
                raise ValueError(f"Training labels lack both classes at {dstr(t)}, horizon {h}.")
            p=float(yt.mean())
            save_predictions(predictions,t,h,"common","historical_frequency",p,y.loc[t])
            # Yield-only predictor fit on exactly the same labelled training origins.
            ss=StandardScaler().fit(x.loc[tr,["yield_spread"]])
            p=logistic(ss.transform(x.loc[tr,["yield_spread"]]),yt,
                       ss.transform(x.loc[[t],["yield_spread"]]))[0]
            save_predictions(predictions,t,h,"common","yield_spread_logit",p,y.loc[t])
        for name,cols in groups.items():
            r=representation(x,common,t,cols)
            for h,y in targets.items():
                if t not in origin_sets[h]:
                    continue
                tr=training_idx(x,common,y,t,h)
                yt=y.loc[tr].astype(int).to_numpy()
                ii=r["past"].get_indexer(tr)
                if (ii<0).any():
                    raise AssertionError("Training row missing from historical representation.")
                raw=r["hist"][ii]; test=r["current"]
                par=tuned[(h,name)]
                e=par["elastic_net"]; f=par["random_forest"]
                models={
                    "macro_logit":logistic(raw,yt,test),
                    "elastic_net":fit_prob(elastic_model(e["C"],e["l1_ratio"]),raw,yt,test),
                    "pca_logit":logistic(r["hp"][ii],yt,r["cp"]),
                    "kmeans_only":logistic(r["hk"][ii],yt,r["ck"]),
                    "gmm_only":logistic(r["hg"][ii],yt,r["cg"]),
                    "macro_gmm":logistic(np.c_[raw,r["hg"][ii]],yt,np.c_[test,r["cg"]]),
                    "random_forest":fit_prob(rf_model(f["max_depth"],f["min_samples_leaf"]),raw,yt,test),
                }
                for m,pr in models.items():
                    save_predictions(predictions,t,h,name,m,pr[0],y.loc[t])
                audit.append(dict(date=dstr(t),horizon=h,feature_set=name,
                    predictor_month=dstr(t-pd.DateOffset(months=LAG)),
                    training_last_origin=dstr(tr.max()),
                    training_last_target_end=dstr(tr.max()+pd.DateOffset(months=h)),
                    unsupervised_last_origin=dstr(r["past"].max()),
                    unsupervised_last_predictor_month=dstr(r["past"].max()-pd.DateOffset(months=LAG)),
                    training_rows=len(tr),training_positives=int(yt.sum()),
                    unsupervised_rows=len(r["past"]),pca_components=r["n_pc"],
                    pca_explained_share=r["pca_share"],gmm_converged=r["gmm_converged"]))
        if n==1 or n%12==0 or n==len(origins):
            print(f"Forecast origins completed: {n}/{len(origins)} ({dstr(t)})",flush=True)
    return pd.DataFrame(predictions),pd.DataFrame(audit),pd.DataFrame(selection),by_h

def evaluate(p):
    rows=[]
    for (h,g,m),s in p.groupby(["horizon","feature_set","model"]):
        y=s.actual.to_numpy(); prob=s.probability.to_numpy()
        if len(np.unique(y))<2:  # software smoke may have only positive/negative outcomes.
            auc=ap=np.nan
        else:
            auc=roc_auc_score(y,prob); ap=average_precision_score(y,prob)
        warn=prob>=THRESHOLD; pos=y==1; neg=~pos
        rows.append(dict(horizon=h,feature_set=g,model=m,n=len(y),positive=int(pos.sum()),
            brier=brier_score_loss(y,prob),log_loss=log_loss(y,prob,labels=[0,1]),
            roc_auc=auc,average_precision=ap,predicted_mean=prob.mean(),actual_share=y.mean(),
            warnings_at_020=int(warn.sum()),precision_at_020=pos[warn].mean() if warn.any() else np.nan,
            recall_at_020=warn[pos].mean() if pos.any() else np.nan,
            false_alarm_rate_at_020=warn[neg].mean() if neg.any() else np.nan))
    m=pd.DataFrame(rows)
    freq=m[m.model.eq("historical_frequency")].set_index("horizon").brier
    spread=m[m.model.eq("yield_spread_logit")].set_index("horizon").brier
    macro=m[(m.feature_set=="original_5")&(m.model=="macro_logit")].set_index("horizon").brier
    m["brier_skill_vs_frequency"]=1-m.brier/m.horizon.map(freq)
    m["brier_gain_vs_yield"]=m.horizon.map(spread)-m.brier
    m["brier_gain_vs_original_macro"]=m.horizon.map(macro)-m.brier
    within=m[m.model.eq("macro_logit")].set_index(["horizon","feature_set"]).brier
    m["brier_gain_vs_same_set_macro"]=[within.get((h,g),np.nan)-v for h,g,v in zip(m.horizon,m.feature_set,m.brier)]
    return m.sort_values(["horizon","brier"]).reset_index(drop=True)

def validate(p,a,sel,groups,by_h):
    if p.duplicated(["date","horizon","feature_set","model"]).any():
        raise AssertionError("Duplicate forecast.")
    if not p.probability.between(0,1).all():
        raise AssertionError("Invalid probability range.")
    expected={("common",m) for m in COMMON_MODELS} | {(g,m) for g in groups for m in GROUP_MODELS}
    for h,ix in by_h.items():
        q=p[p.horizon.eq(h)]
        for t,block in q.groupby("date"):
            if set(zip(block.feature_set,block.model))!=expected or block.actual.nunique()!=1:
                raise AssertionError("Models not matched on target/forecast date.")
        if set(q.date)!=set(map(dstr,ix)):
            raise AssertionError("Missing or unexpected forecast date.")
    if a.duplicated(["date","horizon","feature_set"]).any():
        raise AssertionError("Duplicate audit row.")
    for _,r in a.iterrows():
        if not (r.training_last_target_end<=r.predictor_month<r.date
                and r.unsupervised_last_origin<r.date
                and r.unsupervised_last_predictor_month<r.predictor_month
                and r.gmm_converged):
            raise AssertionError("Chronological/convergence audit failed.")
    if not (pd.to_datetime(sel.validation_last_target_end)<FIRST).all():
        raise AssertionError("Validation uses evaluation-period target.")
    if not (sel.training_last_target_end<sel.validation_first_origin).all():
        raise AssertionError("Validation training target overlaps validation.")

def plots(metrics,pred,folder):
    def save(fig,name):
        fig.tight_layout()
        for ext in ("png","pdf"):
            fig.savefig(folder/f"stage10_{name}.{ext}",dpi=200,bbox_inches="tight")
        plt.close(fig)
    # Model comparisons: same rows and same target, each horizon shown separately.
    for h in HORIZONS:
        q=metrics[metrics.horizon.eq(h)]
        fig,ax=plt.subplots(figsize=(11,6))
        pivot=q[q.feature_set.ne("common")].pivot(index="model",columns="feature_set",values="brier")
        pivot.plot.barh(ax=ax)
        for label,linestyle in [("historical_frequency",":"),("yield_spread_logit","--")]:
            ax.axvline(q.loc[q.model.eq(label),"brier"].iloc[0],color="black",linestyle=linestyle,label=label)
        ax.set(xlabel="Brier score (lower is better)",title=f"Matched-sample {h}-month recession-onset forecasts")
        ax.legend(fontsize=8);save(fig,f"comparison_{h}m")
    # Selected, predetermined comparisons (not cherry-picked best model).
    fig,axes=plt.subplots(2,1,figsize=(12,7),sharex=True)
    for ax,h in zip(axes,HORIZONS):
        q=pred[pred.horizon.eq(h)]
        for group,model in [("common","yield_spread_logit"),("original_5","macro_logit"),
                            ("macro_financial_10","macro_logit"),("macro_financial_10","gmm_only"),
                            ("macro_financial_10","elastic_net")]:
            s=q[q.feature_set.eq(group)&q.model.eq(model)].copy()
            ax.plot(pd.to_datetime(s.date),s.probability,label=f"{group}: {model}",lw=1)
        base=q[q.model.eq("historical_frequency")]
        ax.fill_between(pd.to_datetime(base.date),0,1,where=base.actual.eq(1).to_numpy(),
                        alpha=.13,color="gray",label="Onset within horizon")
        ax.set(ylabel="Probability",title=f"{h}-month onset forecast")
        ax.set_ylim(0,1)
    axes[0].legend(fontsize=7,ncol=2);save(fig,"probabilities")

def main():
    parser=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root",type=Path,default=ROOT)
    parser.add_argument("--run",action="store_true",help="Fit the full comparison; default only audits coverage.")
    parser.add_argument("--data-use-confirmed",action="store_true",help="Confirm appropriate permissions have been resolved.")
    parser.add_argument("--include-full",action="store_true",help="Compare 13 features too, only if missing source data obtained.")
    parser.add_argument("--smoke",action="store_true",help="Software-only check with three origins; never research evidence.")
    args=parser.parse_args()
    root=args.root.resolve()
    d,x,common,targets,groups,path=load(root,args.include_full)
    source_hash=hashlib.sha256(path.read_bytes()).hexdigest()
    print("Feature sets:",{g:len(v) for g,v in groups.items()})
    print(f"Matched lagged-input rows: {common.sum()}, first {dstr(x.index[common].min())}")
    for h,y in targets.items():
        ix=eligible_origins(x,common,y)
        print(f"{h}m: {len(ix)} matched evaluation origins, {int(y.loc[ix].sum())} positive labels")
    if not args.run:
        print("PLAN ONLY: no models fitted. Read data-use note before running.")
        return
    if not args.data_use_confirmed:
        parser.error("Resolve original FRED and direct-source data-use permissions before estimation.")
    start=time.monotonic()
    with threadpool_limits(limits=1):
        p,a,s,by_h=run(d,x,common,targets,groups,args.smoke)
    validate(p,a,s,groups,by_h)
    metrics=evaluate(p)
    suffix="_smoke" if args.smoke else ("_full13" if args.include_full else "")
    folder=extension_dir(root, args.smoke)
    folder.mkdir(parents=True,exist_ok=True)
    for name,df in [("probabilities",p),("training_audit",a),("tuning",s),("metrics",metrics)]:
        df.to_csv(folder/f"stage10_{name}.csv",index=False)
    if not args.smoke:
        plots(metrics,p,folder)
    jwrite(folder/"stage10_report.json",{
        "smoke_test":args.smoke,"input_sha256":source_hash,"feature_sets":groups,
        "forecast_start":dstr(FIRST),"validation_start":dstr(VALID_FIRST),
        "predictor_lag_months":LAG,"target":"Any onset in t+1,...,t+h; all origins, not expansion-conditional",
        "forecast_counts":{str(h):len(ix) for h,ix in by_h.items()},
        "kmeans_and_gmm_clusters":K,"pca_variance_threshold":.8,
        "fixed_logistic_C":1,"sklearn_version":sklearn.__version__,
        "regularization_api":"alpha=1/C when supported; otherwise original C grid",
        "tuning":"Pre-1990 fixed chronological training/validation split (1980+ validation); Brier selection of Elastic Net and random forest; parameters fixed throughout 1990+ evaluation.",
        "matched_samples":True,"chronological_checks_passed":True,
        "seconds":round(time.monotonic()-start,1),
        "limitations":["Latest-vintage inputs and retrospective NBER dates: pseudo-out-of-sample.",
                       "One-month release-lag approximation, not release-specific.",
                       "Only four post-1990 independent episodes; overlapping forecast windows.",
                       "New extension informed by previously observed results: exploratory, not untouched confirmation.",
                       "Four clusters, 80% PCA and logistic C fixed to limit search; no test-tuning.",
                       "Regime features are fitted inside each forecast origin, no full-sample labels.",
                       "NFCI incorporates revised data and an estimated historical index.",
                       "Stage 10 all-origin target differs from expansion-conditional Stage 06."],
        "note":"Include data-use clearance and AI assistance in final documentation. Smoke outputs are never research evidence."})
    assert hashlib.sha256(path.read_bytes()).hexdigest()==source_hash
    print(metrics[["horizon","feature_set","model","brier","roc_auc","average_precision"]].round(4).to_string(index=False))
    print("SMOKE ONLY — not research evidence." if args.smoke else "Stage 10 finished.")
    print("Output:", folder)

if __name__=="__main__":
    main()
