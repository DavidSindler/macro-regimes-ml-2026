# AI assistance: ChatGPT (OpenAI) assisted with initial code drafts,
# revisions, debugging, and readability. See AI_USAGE.md for details.
"""Stage 14 — Incremental recession forecasting value beyond the yield curve.

From the project root (place the script in scripts/):
    python scripts/14_incremental_regime_forecasting.py
    python scripts/14_incremental_regime_forecasting.py --run --data-use-confirmed

Default mode only validates coverage and the matching Stage 11 evaluation
sample. Estimation requires the explicit run/data-use flags.
No network access or new data. No test-based parameter selection.

Research question: does a regime representation estimated without the yield
spread, federal funds rate, or its change add information to a conventional
yield-spread + policy-rate forecast? Historical-vintage release information is
not available, so this is exploratory pseudo-out-of-sample evaluation.

The stronger benchmark is motivated by Wright (2006), "The Yield Curve and
Predicting Recessions", FEDS 2006-07. This is a logistic-onset forecasting
application, NOT an exact replication of Wright's probit specifications.
"""
import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.metrics import (average_precision_score, brier_score_loss,
                             log_loss, roc_auc_score)
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from _common import extension_dir, make_logistic
ROOT = Path(__file__).resolve().parents[1]
SEED = 42
HORIZONS = (6, 12)
FIRST = pd.Timestamp("1990-01-01")
LAG = 1
BLOCKS = (6, 12, 24, 36)
EPS = 1e-15
BASE = ["inflation_yoy", "unemployment", "industrial_production_yoy",
        "fed_funds_rate", "yield_spread"]
MOM = BASE + ["unemployment_change_3m", "fed_funds_change_3m", "ip_growth_3m_ann"]
RICH = MOM + ["payroll_growth_yoy", "nfci"]
RATES = ["yield_spread", "fed_funds_rate"]
RATE_MOMENTUM = RATES + ["fed_funds_change_3m", "unemployment_change_3m", "ip_growth_3m_ann"]
NONPOLICY = ["inflation_yoy", "unemployment", "industrial_production_yoy",
             "unemployment_change_3m", "ip_growth_3m_ann"]
REGIME_LAGS = (1, 3)

# Main specification plus fixed sensitivity designs; do not choose the best
# test score or present these choices as unobserved, confirmatory validation.
SCENARIOS = {
    "expanding_k4": (None, 4),
    "rolling20_k4": (240, 4),
    "expanding_k3": (None, 3),
    "expanding_k5": (None, 5),
}
MODELS = (
    "historical_frequency", "yield_only", "yield_policy", "yield_policy_momentum",
    "raw_macro_8", "gmm_nonpolicy_static", "gmm_nonpolicy_dynamic",
    "yield_policy_gmm", "yield_policy_gmm_dynamic",
    "yield_policy_momentum_gmm", "yield_policy_momentum_gmm_dynamic",
)
PAIRS = (
    ("historical_frequency", "yield_policy"),
    ("yield_only", "yield_policy"),
    ("yield_policy", "yield_policy_momentum"),
    ("yield_policy", "gmm_nonpolicy_static"),
    ("yield_policy", "yield_policy_gmm"),       # central incremental comparison
    ("yield_policy", "yield_policy_gmm_dynamic"),
    ("yield_policy_gmm", "yield_policy_gmm_dynamic"),
    ("yield_policy_momentum", "yield_policy_momentum_gmm"),
    ("yield_policy_momentum", "yield_policy_momentum_gmm_dynamic"),
    ("yield_policy_momentum_gmm", "yield_policy_momentum_gmm_dynamic"),
    ("raw_macro_8", "yield_policy_gmm"),
    ("raw_macro_8", "yield_policy_momentum_gmm"),
)
KEYS = ["scenario", "horizon", "baseline", "alternative", "loss"]


def ds(date):
    return str(pd.Timestamp(date).date())


def logistic(train, target, test):
    # Reuse the Stage 10 v2 sklearn compatibility pattern (ChatGPT-assisted);
    # earlier regularization was C=1, implemented as alpha=1/C when supported.
    fit = make_logistic(1.0, 0.0, "lbfgs", 3000, SEED).fit(train, target)
    if np.max(fit.n_iter_) >= fit.max_iter:
        raise RuntimeError("Logistic regression failed to converge.")
    p = float(fit.predict_proba(test)[0,1])
    if not np.isfinite(p) or not 0 <= p <= 1:
        raise ValueError("Invalid logistic forecast.")
    return p


def load(root, smoke):
    path = root/"data/processed/macro_monthly_expanded.csv"
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path}. Run Stage 09 first.")
    raw = path.read_bytes()
    source_hash = hashlib.sha256(raw).hexdigest()
    d = pd.read_csv(path,parse_dates=["date"]).set_index("date").sort_index()
    expected = pd.date_range("1970-01-01","2025-12-01",freq="MS",name="date")
    if not d.index.equals(expected):
        raise ValueError("Stage 09 must contain the complete monthly calendar 1970–2025.")
    if not set(RICH+["recession","recession_onset"]).issubset(d.columns):
        raise ValueError("Required Stage 09 fields missing.")
    if not d.recession.isin([0,1]).all() or not d.recession_onset.dropna().isin([0,1]).all():
        raise ValueError("Invalid recession indicators.")
    x = d[RICH].shift(LAG)
    if np.isinf(x.to_numpy(dtype=float)).any():
        raise ValueError("Infinite predictors.")
    # Keep the Stage 11 complete-ten-variable mask for apples-to-apples dates,
    # even though Stage 14 models use only the eight-variable family.
    common = x.notna().all(axis=1)
    dyn = common.copy()
    for j in (1, 2, 3):
        dyn &= common.shift(j,fill_value=False)
    targets = {}
    for h in HORIZONS:
        y = pd.to_numeric(d[f"recession_onset_next_{h}m_all"],errors="raise")
        forward = pd.concat([d.recession_onset.shift(-j) for j in range(1,h+1)],axis=1)
        reconstructed = forward.max(axis=1).where(forward.notna().all(axis=1))
        if not np.allclose(y.to_numpy(dtype=float),reconstructed.to_numpy(dtype=float),equal_nan=True):
            raise ValueError(f"{h}m target does not match reconstructed future onset labels.")
        targets[h] = y
    folder = extension_dir(root, smoke)
    if not (folder/"stage11_report.json").is_file():
        raise FileNotFoundError("Run and retain Stage 11 outputs first.")
    report = json.loads((folder/"stage11_report.json").read_text())
    if report["input_sha256"]!=source_hash or report["smoke_test"]!=smoke:
        raise ValueError("Stage 11 report does not match data or smoke/full mode.")
    if not report.get("chronological_checks_passed") or not report.get("matched_labelled_training_and_evaluation"):
        raise ValueError("Stage 11 audit did not pass.")
    if report.get("predictor_lag_months")!=LAG or report.get("feature_sets")!={"original_5":BASE,"momentum_8":MOM,"macro_financial_10":RICH}:
        raise ValueError("Unexpected Stage 11 feature/lag specification.")
    reference_bytes=(folder/"stage11_probabilities.csv").read_bytes()
    ref=pd.read_csv(folder/"stage11_probabilities.csv",parse_dates=["date"])
    if ref.duplicated(["date","horizon","feature_set","model"]).any() or not ref.probability.between(0,1).all():
        raise ValueError("Invalid Stage 11 forecasts.")
    by_h={}
    for h,y in targets.items():
        old_dates=x.index[common & y.notna() & (x.index>=FIRST)]
        if smoke:
            old_dates=old_dates[:3]
        ix=old_dates[dyn.loc[old_dates].to_numpy()]
        p=ref[ref.horizon.eq(h)]
        if set(p.date)!=set(ix) or len(ix)!=report["forecast_counts"][str(h)]:
            raise ValueError(f"Stage 11 evaluation dates differ at {h}m.")
        actual=p.groupby("date").actual.first().sort_index()
        if (p.groupby("date").actual.nunique()!=1).any() or not (actual.to_numpy()==y.loc[ix].to_numpy()).all():
            raise ValueError("Stage 11 evaluation labels differ.")
        if not ix.equals(pd.date_range(ix[0],ix[-1],freq="MS",name=ix.name)):
            raise ValueError("Non-contiguous evaluation origins; block bootstrap must account for gaps.")
        by_h[h]=ix
    return d,x,common,dyn,targets,by_h,ref,source_hash,hashlib.sha256(reference_bytes).hexdigest()


def training_dates(x,common,dyn,targets,t,window,active):
    # A rolling window is defined in calendar months of forecast origins.
    # Require the full 3-month lag history inside that window for ALL models,
    # including the static and conventional benchmarks.
    floor=x.index.min() if window is None else t-pd.DateOffset(months=window)
    past=x.index[common & (x.index>=floor) & (x.index<t)]
    if len(past)<100:
        raise ValueError(f"Insufficient past inputs at {t}.")
    dates={}
    for h in active:
        y=targets[h]
        cutoff=t-pd.DateOffset(months=h+LAG)
        idx=x.index[dyn & y.notna() & (x.index>=floor+pd.DateOffset(months=3)) & (x.index<=cutoff)]
        yt=y.loc[idx].astype(int).to_numpy()
        if len(idx)<100 or len(np.unique(yt))!=2:
            raise ValueError(f"Insufficient labelled history/classes at {t}, {h}m.")
        if idx.max()+pd.DateOffset(months=h)>t-pd.DateOffset(months=LAG):
            raise AssertionError("Training label maturity violation.")
        if not idx.isin(past).all() or not (idx-pd.DateOffset(months=3)).isin(past).all():
            raise AssertionError("Training dynamic inputs outside the estimation window.")
        dates[h]=(idx,yt)
    return floor,past,dates


def representations(x,past,t,floor,k):
    # Only strictly past lagged inputs fit scaler, PCA and GMM. The current row
    # is transformed by that same model. PCA/GMM use no direct term-spread or
    # policy-rate level/change features. Rows can still covary economically with rates.
    if not (past.max()<t and past.min()>=floor):
        raise AssertionError("Unsupervised fit exceeds information set.")
    cal=x.index[(x.index>=floor)&(x.index<=t)]
    dates=past.append(pd.DatetimeIndex([t]))
    scaler=StandardScaler().fit(x.loc[past,MOM])
    z=pd.DataFrame(scaler.transform(x.loc[dates,MOM]),index=dates,columns=MOM)
    hist=z.loc[past,NONPOLICY].to_numpy()
    pca=PCA(n_components=.80,svd_solver="full")
    hp=pca.fit_transform(hist)
    current=pca.transform(z.loc[[t],NONPOLICY].to_numpy())
    kwargs=dict(n_components=k,covariance_type="diag",reg_covar=1e-5,
                n_init=5,max_iter=500,random_state=SEED)
    gm=GaussianMixture(**kwargs).fit(hp)
    retried=False
    if not gm.converged_:
        # Fixed convergence-only retry, never triggered by predictive scores.
        kwargs["max_iter"]=2000
        gm=GaussianMixture(**kwargs).fit(hp)
        retried=True
    if not gm.converged_:
        raise RuntimeError(f"GMM failed to converge at {ds(t)}, k={k}.")
    q=np.vstack([gm.predict_proba(hp),gm.predict_proba(current)])
    if not np.allclose(q.sum(axis=1),1) or not np.isfinite(q).all() or (q<0).any():
        raise AssertionError("Invalid GMM posterior probabilities.")
    q=pd.DataFrame(q,index=dates,columns=[f"q{j}" for j in range(k)]).reindex(cal)
    z=z.reindex(cal)
    # Differences are on the full monthly calendar. The same fitted component
    # labels are used for all dates at origin t, avoiding label-switch jumps.
    qdyn=pd.concat([q]+[(q-q.shift(j)).add_suffix(f"_delta{j}") for j in REGIME_LAGS],axis=1)
    models={
        "yield_only":z[["yield_spread"]],
        "yield_policy":z[RATES],
        "yield_policy_momentum":z[RATE_MOMENTUM],
        "raw_macro_8":z[MOM],
        "gmm_nonpolicy_static":q,
        "gmm_nonpolicy_dynamic":qdyn,
        "yield_policy_gmm":pd.concat([z[RATES],q],axis=1),
        "yield_policy_gmm_dynamic":pd.concat([z[RATES],qdyn],axis=1),
        "yield_policy_momentum_gmm":pd.concat([z[RATE_MOMENTUM],q],axis=1),
        "yield_policy_momentum_gmm_dynamic":pd.concat([z[RATE_MOMENTUM],qdyn],axis=1),
    }
    meta=dict(pca_components=int(pca.n_components_),pca_explained_share=float(pca.explained_variance_ratio_.sum()),
              gmm_converged=bool(gm.converged_),gmm_retry=retried)
    return models,meta


def run(x,common,dyn,targets,by_h,scenarios):
    rows=[]; audit=[]
    dates=sorted(set().union(*(set(v) for v in by_h.values())))
    horizon_dates={h:set(ix) for h,ix in by_h.items()}
    for scenario,(window,k) in scenarios.items():
        for i,t in enumerate(dates,1):
            active=[h for h in HORIZONS if t in horizon_dates[h]]
            floor,past,train=training_dates(x,common,dyn,targets,t,window,active)
            frames,meta=representations(x,past,t,floor,k)
            for h in active:
                idx,yt=train[h]
                y=targets[h]
                pred={"historical_frequency":float(yt.mean())}
                for model,frame in frames.items():
                    a=frame.loc[idx].to_numpy(dtype=float)
                    b=frame.loc[[t]].to_numpy(dtype=float)
                    if not np.isfinite(a).all() or not np.isfinite(b).all():
                        raise AssertionError(f"Missing model features: {scenario}, {model}, {t}.")
                    pred[model]=logistic(a,yt,b)
                for model,p in pred.items():
                    rows.append(dict(scenario=scenario,date=ds(t),horizon=h,model=model,
                                     actual=int(y.loc[t]),probability=p))
                audit.append(dict(scenario=scenario,date=ds(t),horizon=h,clusters=k,
                     training_window_months="expanding" if window is None else window,
                     window_first_origin=ds(floor),predictor_month=ds(t-pd.DateOffset(months=LAG)),
                     oldest_dynamic_predictor_month=ds(t-pd.DateOffset(months=LAG+max(REGIME_LAGS))),
                     unsupervised_first_origin=ds(past.min()),unsupervised_last_origin=ds(past.max()),
                     unsupervised_last_predictor_month=ds(past.max()-pd.DateOffset(months=LAG)),
                     training_first_origin=ds(idx.min()),training_last_origin=ds(idx.max()),
                     training_last_target_end=ds(idx.max()+pd.DateOffset(months=h)),training_rows=len(idx),
                     training_positives=int(yt.sum()),unsupervised_rows=len(past),**meta))
            if i==1 or i%24==0 or i==len(dates):
                print(f"{scenario}: {i}/{len(dates)} forecast origins ({ds(t)})",flush=True)
    return pd.DataFrame(rows),pd.DataFrame(audit)


def validate(p,a,targets,by_h,scenarios):
    if p.duplicated(["scenario","date","horizon","model"]).any() or not p.probability.between(0,1).all():
        raise AssertionError("Duplicate or invalid forecasts.")
    if a.duplicated(["scenario","date","horizon"]).any():
        raise AssertionError("Duplicate training audit.")
    if len(a)!=len(scenarios)*sum(map(len,by_h.values())):
        raise AssertionError("Incomplete training audits.")
    for scenario in scenarios:
        for h,ix in by_h.items():
            s=p[(p.scenario==scenario)&(p.horizon==h)]
            if set(s.date)!=set(map(ds,ix)):
                raise AssertionError("Unexpected evaluation dates.")
            for date,b in s.groupby("date"):
                if set(b.model)!=set(MODELS) or not b.actual.eq(targets[h].loc[pd.Timestamp(date)]).all():
                    raise AssertionError("Model or label comparison not matched.")
    for _,r in a.iterrows():
        if not (r.training_last_target_end<=r.predictor_month<r.date
                and r.unsupervised_last_predictor_month<r.predictor_month
                and r.unsupervised_last_origin<r.date and r.gmm_converged):
            raise AssertionError("Chronological/convergence audit failed.")
        if pd.Timestamp(r.training_first_origin)-pd.DateOffset(months=3)<pd.Timestamp(r.window_first_origin):
            raise AssertionError("Training features reach outside the chosen window.")


def metrics(p):
    rows=[]
    for (scenario,h,m),s in p.groupby(["scenario","horizon","model"]):
        y=s.actual.to_numpy(); prob=s.probability.to_numpy()
        two_classes=np.unique(y).size==2
        row=dict(scenario=scenario,horizon=h,model=m,n=len(y),positive=int(y.sum()),
                 brier=brier_score_loss(y,prob),log_loss=log_loss(y,prob,labels=[0,1]),
                 roc_auc=roc_auc_score(y,prob) if two_classes else np.nan,
                 average_precision=average_precision_score(y,prob) if two_classes else np.nan,
                 mean_forecast=prob.mean(),observed_share=y.mean())
        for threshold,tag in [(0.10,"010"),(0.20,"020")]:
            alarm=prob>=threshold; pos=y==1; neg=~pos
            row[f"warnings_at_{tag}"]=int(alarm.sum())
            row[f"precision_at_{tag}"]=float(pos[alarm].mean()) if alarm.any() else np.nan
            row[f"recall_at_{tag}"]=float(alarm[pos].mean()) if pos.any() else np.nan
            row[f"false_positive_rate_at_{tag}"]=float(alarm[neg].mean()) if neg.any() else np.nan
        rows.append(row)
    m=pd.DataFrame(rows)
    b=m[m.model.eq("yield_policy")].set_index(["scenario","horizon"]).brier
    m["brier_gain_vs_yield_policy"]=[b.loc[(s,h)]-v for s,h,v in zip(m.scenario,m.horizon,m.brier)]
    return m.sort_values(["scenario","horizon","brier"]).reset_index(drop=True)


def loss(y,p,kind):
    if kind=="brier": return (y-p)**2
    p=np.clip(p,EPS,1-EPS)
    return -y*np.log(p)-(1-y)*np.log(1-p)


def circular_weights(n,block,reps,rng):
    # Shared moving-block method from Stage 12, adapted here and attributed.
    k=int(np.ceil(n/block))
    starts=rng.integers(0,n,size=(reps,k))
    indices=((starts[:,:,None]+np.arange(block))%n).reshape(reps,-1)[:,:n]
    counts=np.zeros((reps,n),dtype=float)
    np.add.at(counts,(np.arange(reps)[:,None],indices),1.0/n)
    if not np.allclose(counts.sum(axis=1),1):
        raise AssertionError("Invalid bootstrap weights.")
    return counts


def paired(p,reps,smoke):
    all_points=[]; all_ci=[]; monthly=[]
    for h in HORIZONS:
        meta=[]; gains=[]
        for scenario in SCENARIOS:
            q=p[(p.horizon==h)&(p.scenario==scenario)]
            w=q.pivot(index="date",columns="model",values="probability").sort_index()
            y=q.groupby("date").actual.first().loc[w.index].to_numpy()
            for b,a in PAIRS:
                pb=w[b].to_numpy(); pa=w[a].to_numpy()
                for kind in ("brier","log_loss"):
                    lb=loss(y,pb,kind); la=loss(y,pa,kind); g=lb-la
                    row=dict(scenario=scenario,horizon=h,baseline=b,alternative=a,loss=kind,
                             n=len(y),positive=int(y.sum()),baseline_loss=float(lb.mean()),
                             alternative_loss=float(la.mean()),mean_gain=float(g.mean()))
                    meta.append(row); gains.append(g)
                    if kind=="brier":
                        monthly.extend(dict(scenario=scenario,horizon=h,baseline=b,alternative=a,date=t,
                                            actual=int(y[i]),baseline_probability=pb[i],
                                            alternative_probability=pa[i],brier_gain=g[i])
                                       for i,t in enumerate(w.index))
        m=pd.DataFrame(meta); g=np.array(gains).T
        all_points.append(m)
        if smoke:
            continue
        rng=np.random.default_rng(SEED+h)
        for block in BLOCKS:
            draw=circular_weights(len(g),block,reps,rng)@g
            low,high=np.quantile(draw,[.025,.975],axis=0)
            q=m[KEYS+["n","positive","mean_gain"]].copy()
            q["block_months"]=block; q["primary_block"]=block==2*h
            q["replications"]=reps; q["ci_low"]=low; q["ci_high"]=high
            q["positive_draw_share"]=(draw>0).mean(axis=0)
            all_ci.append(q)
    ci=pd.concat(all_ci,ignore_index=True) if all_ci else pd.DataFrame(columns=KEYS+["n","positive","mean_gain","block_months","primary_block","replications","ci_low","ci_high","positive_draw_share"])
    return pd.concat(all_points,ignore_index=True),ci,pd.DataFrame(monthly)


def warning_window_sensitivity(monthly):
    # Descriptive, not a refit: remove only the target-positive warning window
    # for one coded onset, preserving all other evaluation months.
    rows=[]
    for (scenario,h,b,a),s in monthly.groupby(["scenario","horizon","baseline","alternative"]):
        q=s.sort_values("date").reset_index(drop=True)
        pos=q.actual.to_numpy()==1
        starts=np.flatnonzero(pos&~np.r_[False,pos[:-1]])
        ends=np.flatnonzero(pos&~np.r_[pos[1:],False])
        for i,j in zip(starts,ends):
            if j==len(q)-1 or j-i+1>h or (j-i+1<h and i!=0):
                raise ValueError("Incomplete or overlapping positive warning windows.")
            onset=pd.Timestamp(q.loc[j,"date"])+pd.DateOffset(months=1)
            use=np.ones(len(q),dtype=bool); use[i:j+1]=False
            rows.append(dict(scenario=scenario,horizon=h,baseline=b,alternative=a,
                             omitted_coded_onset=onset.strftime("%Y-%m"),
                             removed_origins=int((~use).sum()),remaining_origins=int(use.sum()),
                             full_gain=q.brier_gain.mean(),gain_without_window=q.loc[use,"brier_gain"].mean()))
    return pd.DataFrame(rows)


def prior_reference(ref):
    sel=ref[((ref.feature_set=="common")&ref.model.isin(["historical_frequency","yield_spread_logit"]))|
            ((ref.feature_set=="momentum_8")&ref.model.isin(["macro_logit","gmm_only","gmm_dynamic","gmm_dynamic_state"]))]
    rows=[]
    for (h,g,m),s in sel.groupby(["horizon","feature_set","model"]):
        y=s.actual.to_numpy();p=s.probability.to_numpy()
        two=np.unique(y).size==2
        rows.append(dict(horizon=h,feature_set=g,model=m,n=len(y),positive=int(y.sum()),
                         brier=brier_score_loss(y,p),log_loss=log_loss(y,p,labels=[0,1]),
                         roc_auc=roc_auc_score(y,p) if two else np.nan,
                         average_precision=average_precision_score(y,p) if two else np.nan))
    return pd.DataFrame(rows)


def plots(m,ci,folder):
    labels={"yield_only":"Yield spread","yield_policy":"Yield + policy rate",
            "yield_policy_momentum":"Rates + momentum","raw_macro_8":"Raw macro 8",
            "gmm_nonpolicy_static":"Non-policy GMM","yield_policy_gmm":"Rates + GMM",
            "yield_policy_gmm_dynamic":"Rates + dynamic GMM",
            "yield_policy_momentum_gmm":"Rates/momentum + GMM",
            "yield_policy_momentum_gmm_dynamic":"Rates/momentum + dynamic GMM"}
    names=list(labels)
    fig,axes=plt.subplots(1,2,figsize=(10.5,4.7),sharey=True)
    for h,ax in zip(HORIZONS,axes):
        q=m[(m.horizon==h)&m.scenario.eq("expanding_k4")].set_index("model").loc[names]
        colors=["#2474a6" if "gmm" in n else "#a0a9b2" for n in names]
        ax.barh(range(len(names)),q.brier,color=colors)
        ax.axvline(q.loc["yield_policy","brier"],color="#333",ls="--",lw=1,label="Yield + policy benchmark")
        ax.set_yticks(range(len(names)),[labels[n] for n in names])
        ax.set_xlabel("Brier score (lower is better)"); ax.set_title(f"{h}-month horizon")
        ax.grid(axis="x",alpha=.2)
    axes[0].invert_yaxis(); axes[1].legend(frameon=False,fontsize=8)
    fig.suptitle("Incremental forecasting models: expanding-window, four-cluster design")
    fig.tight_layout()
    for ext in ("pdf","png"):
        fig.savefig(folder/f"stage14_main_comparison.{ext}",dpi=190,bbox_inches="tight")
    plt.close(fig)
    if ci.empty: return
    specs=[("yield_policy","yield_policy_gmm","Rates + static GMM"),
           ("yield_policy","yield_policy_gmm_dynamic","Rates + dynamic GMM"),
           ("yield_policy_momentum","yield_policy_momentum_gmm","Rates/momentum + GMM"),
           ("yield_policy_momentum","yield_policy_momentum_gmm_dynamic","Rates/momentum + dynamic GMM")]
    fig,axes=plt.subplots(2,2,figsize=(10.5,6.8),sharey=True)
    scenario_names=["expanding k=4","rolling 20y k=4","expanding k=3","expanding k=5"]
    for ax,(base,alt,label) in zip(axes.ravel(),specs):
        v=ci[(ci.loss=="brier")&(ci.baseline==base)&(ci.alternative==alt)&ci.primary_block]
        for j,h in enumerate(HORIZONS):
            q=v[v.horizon.eq(h)].set_index("scenario").loc[list(SCENARIOS)]
            pos=np.arange(len(q))+(j-.5)*.24
            color=["#24639c","#c87922"][j]
            ax.hlines(pos,q.ci_low,q.ci_high,color=color,lw=2)
            ax.scatter(q.mean_gain,pos,s=22,color=color,label=f"{h} months",zorder=3)
        ax.axvline(0,color="gray",lw=1,ls="--"); ax.set_yticks(range(4),scenario_names)
        ax.set_title(label); ax.set_xlabel("Paired Brier gain (>0 favors hybrid)")
        ax.grid(axis="x",alpha=.15)
    axes[0,0].invert_yaxis(); axes[0,1].legend(frameon=False,fontsize=8)
    fig.suptitle("Sensitivity across fixed window and cluster-count choices\n95% paired circular-block bootstrap intervals (exploratory)")
    fig.tight_layout()
    for ext in ("pdf","png"):
        fig.savefig(folder/f"stage14_incremental_robustness.{ext}",dpi=190,bbox_inches="tight")
    plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root",type=Path,default=ROOT)
    parser.add_argument("--run",action="store_true",help="Estimate models; default validates data only.")
    parser.add_argument("--data-use-confirmed",action="store_true",help="Confirm source permissions were resolved.")
    parser.add_argument("--smoke",action="store_true",help="Software-only check with Stage 11 smoke data.")
    parser.add_argument("--replications",type=int,default=5000)
    args=parser.parse_args()
    if args.replications<1000:
        parser.error("Use at least 1,000 resamples.")
    root=args.root.resolve()
    d,x,common,dyn,targets,by_h,ref,source_hash,ref_hash=load(root,args.smoke)
    print("Non-policy regime features:",NONPOLICY)
    print("Matched Stage 11 complete lagged input rows:",int(common.sum()))
    print("Complete current + previous three months:",int(dyn.sum()))
    for h,ix in by_h.items():
        print(f"{h}m: {len(ix)} matched evaluation dates, {int(targets[h].loc[ix].sum())} positive origins")
    # Dry-run chronological eligibility at every origin/configuration; no fit.
    for scenario,(window,k) in SCENARIOS.items():
        for t in sorted(set().union(*(set(ix) for ix in by_h.values()))):
            active=[h for h in HORIZONS if t in by_h[h]]
            training_dates(x,common,dyn,targets,t,window,active)
    print("All chronological training windows have sufficient rows and both label classes.")
    if not args.run:
        print("PLAN ONLY: no models estimated. Review data-source permissions before estimation.")
        return
    if not args.data_use_confirmed:
        parser.error("Resolve original and direct-source data-use permissions before estimation.")
    start=time.monotonic()
    with threadpool_limits(limits=1):
        p,a=run(x,common,dyn,targets,by_h,SCENARIOS)
        validate(p,a,targets,by_h,SCENARIOS)
        m=metrics(p)
        points,ci,monthly=paired(p,args.replications,args.smoke)
    if not np.allclose(points.mean_gain,points.baseline_loss-points.alternative_loss):
        raise AssertionError("Loss gains inconsistent.")
    if not ci.empty and not (ci.ci_low<=ci.ci_high).all():
        raise AssertionError("Invalid bootstrap intervals.")
    omit=warning_window_sensitivity(monthly) if not args.smoke else pd.DataFrame()
    suffix="_smoke" if args.smoke else ""
    folder=extension_dir(root, args.smoke); folder.mkdir(parents=True,exist_ok=True)
    for name,obj in [("probabilities",p),("training_audit",a),("metrics",m),
                     ("paired_summary",points),("bootstrap_intervals",ci),
                     ("paired_brier_losses",monthly),("leave_one_warning_window_out",omit),
                     ("stage11_reference_metrics",prior_reference(ref))]:
        obj.to_csv(folder/f"stage14_{name}.csv",index=False)
    plots(m,ci,folder)
    report={
        "smoke_test":args.smoke,"input_sha256":source_hash,"stage11_predictions_sha256":ref_hash,
        "sklearn_version":sklearn.__version__,
        "forecast_counts":{str(h):len(ix) for h,ix in by_h.items()},
        "primary_design":"expanding_k4","sensitivity_designs":SCENARIOS,
        "primary_comparison":"yield_policy_gmm vs yield_policy, both horizons. Dynamic and momentum-augmented comparisons are secondary.",
        "benchmark_motivation":"Wright (2006), The Yield Curve and Predicting Recessions, FEDS 2006-07. Logistic onset-target application, not an exact probit replication.",
        "term_spread_definition":"GS10 minus TB3MS (Stage 01), percentage points",
        "benchmark_variables":RATES,"stronger_momentum_benchmark":RATE_MOMENTUM,
        "nonpolicy_regime_features":NONPOLICY,"raw_macro_comparator":MOM,
        "matching":"All Stage 11 evaluation origins retained; common complete-ten-input mask plus 3 consecutive prior complete lagged origins; all specifications within each scenario use identical labelled training rows.",
        "regime_construction":"StandardScaler/PCA (80% variance)/diagonal GMM fit on strictly past lagged observations inside chosen window. Posterior differences computed under same fitted GMM over full calendar, avoiding label-switching across forecast origins.",
        "predictor_lag_months":LAG,"target":"Any coded recession onset in months t+1,...,t+h; all origins",
        "training_labels":"Full forward target window finishes no later than t-1; rolling training rows also need all dynamic inputs inside 240-month estimation window.",
        "fixed_logistic_C":1,"fixed_pca_variance":.8,"regime_change_lags":list(REGIME_LAGS),
        "bootstrap":"Paired circular-block resampling of existing monthly losses; no refit. 95% marginal percentile intervals, sensitivity 6/12/24/36 months, primary 2*h.",
        "bootstrap_replications":0 if args.smoke else args.replications,
        "chronological_checks_passed":True,
        "limitations":["Latest-vintage inputs and retrospective NBER-coded onset labels, not fully real-time.",
                       "Overlapping horizons, only four independent post-1990 onset episodes, approximate block-bootstrap inference.",
                       "Exploratory extension informed by previous results, not an untouched confirmatory test; intervals not multiple-comparison adjusted.",
                       "The regime inputs exclude direct rate variables but remain economically correlated with them; no causal or statistical independence claim.",
                       "The momentum benchmark and GMM share unemployment/IP momentum inputs: incremental value means nonlinear representation beyond those raw predictors, not new independent observations.",
                       "Rolling-window and cluster-count sensitivities are fixed, not selected on observed forecast scores.",
                       "Stage 11 reference uses its own training specification; primary incremental tests are always within Stage 14 scenario.",
                       "User is responsible for data-provider permissions; this script does not independently verify them."],
        "seconds":round(time.monotonic()-start,1)
    }
    (folder/"stage14_report.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    if hashlib.sha256((root/"data/processed/macro_monthly_expanded.csv").read_bytes()).hexdigest()!=source_hash:
        raise AssertionError("Input file changed.")
    if not args.smoke:
        print(ci[(ci.scenario=="expanding_k4")&(ci.loss=="brier")&ci.primary_block&
                 ci.baseline.isin(["yield_policy","yield_policy_momentum"])][
                 ["horizon","baseline","alternative","mean_gain","ci_low","ci_high"]].round(6).to_string(index=False))
    print("SMOKE ONLY — not research evidence." if args.smoke else "Stage 14 finished.")
    print("Output:", folder)


if __name__=="__main__":
    main()
