# AI assistance: ChatGPT (OpenAI) assisted with initial code drafts,
# revisions, debugging, and readability. See AI_USAGE.md for details.
"""Stage 13 — Historical recession case studies and curated paper figures.

    python scripts/13_case_studies_and_figures.py

Requires output/core/tables (Stages 03–08) and output/extension (Stages 10–12). Optional ZIP arguments accept previously produced archives.
Reads existing estimates ONLY: no new data download, model fitting, or test-based
threshold selection. Full-sample descriptive regimes are kept separate from
the pseudo-out-of-sample forecasts (different cluster counts and feature sets).
"""
import argparse
import hashlib
import io
import json
from pathlib import Path
import zipfile

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.patches import Patch
from matplotlib.ticker import PercentFormatter

ROOT = Path(__file__).resolve().parents[1]
H = (6,12)
THRESHOLDS = (.10,.20,.30)
MAIN_GROUP = "momentum_8"
MODELS = [
    ("common","historical_frequency","Historical frequency"),
    ("common","yield_spread_logit","Yield spread"),
    (MAIN_GROUP,"macro_logit","Macro logistic"),
    (MAIN_GROUP,"gmm_only","Static GMM"),
    (MAIN_GROUP,"gmm_dynamic","Dynamic GMM"),
    (MAIN_GROUP,"gmm_dynamic_state","Extended dynamic GMM"),
]
PLOT_MODELS = [m for m in MODELS if m[1] in ("yield_spread_logit","gmm_only","gmm_dynamic","gmm_dynamic_state")]
COLORS = {"historical_frequency":"#9a9a9a","yield_spread_logit":"#424b56",
          "macro_logit":"#82739b","gmm_only":"#24639c","gmm_dynamic":"#168076",
          "gmm_dynamic_state":"#c87922"}
LINESTYLES = {"yield_spread_logit":"--","gmm_only":"-","gmm_dynamic":"-.",
              "gmm_dynamic_state":"-"}
FEATURES=["inflation_yoy","unemployment","industrial_production_yoy","fed_funds_rate","yield_spread"]
FEATURE_LABELS=["CPI inflation","Unemployment","IP growth","Federal funds rate","Yield spread"]
GROUP_LABELS={"original_5":"Original 5","momentum_8":"Momentum 8","macro_financial_10":"Macro-financial 10"}
REGIME_COLORS=["#4b85aa","#d1923a","#b85145","#72a99d","#785c91","#6b9652"]
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,
                     "axes.spines.top":False,"axes.spines.right":False,
                     "pdf.fonttype":42,"ps.fonttype":42})


def content(root,relative,archive=None):
    if archive:
        with zipfile.ZipFile(archive) as z:
            key = Path(relative).as_posix()
            if key not in z.namelist():
                file = Path(key).name
                key = f"output/tables/{file}" if "/core/" in key else f"output/{file.split(chr(95))[0]}/{file}"
            return z.read(key)
    p=root/relative
    if not p.is_file():
        raise FileNotFoundError(f"Missing {p}. Keep all earlier output folders.")
    return p.read_bytes()


def table(root,relative,archive=None,**kwargs):
    return pd.read_csv(io.BytesIO(content(root,relative,archive)),**kwargs)


def stage_path(n,name):
    return f"output/extension/stage{n}_{name}"


def early_path(name):
    return f"output/core/tables/{name}"


def read_forecasts(root,n,archive):
    raw=content(root,stage_path(n,"probabilities.csv"),archive)
    p=pd.read_csv(io.BytesIO(raw),parse_dates=["date"])
    m=table(root,stage_path(n,"metrics.csv"),archive)
    report=json.loads(content(root,stage_path(n,"report.json"),archive))
    if report.get("smoke_test") is not False or not report.get("chronological_checks_passed"):
        raise ValueError(f"Stage {n} is not a validated full forecast run.")
    if not p.probability.between(0,1).all() or not p.actual.isin([0,1]).all():
        raise ValueError("Invalid forecast data.")
    if p.duplicated(["date","horizon","feature_set","model"]).any():
        raise ValueError("Duplicate forecasts.")
    for (h,t),b in p.groupby(["horizon","date"]):
        if len(b)!=23 or b.actual.nunique()!=1:
            raise ValueError(f"Unmatched forecast rows {n}, {h}, {t}.")
    p2=p.assign(brier=(p.probability-p.actual)**2)
    check=p2.groupby(["horizon","feature_set","model"]).brier.mean().reset_index().merge(
        m[["horizon","feature_set","model","brier"]],on=["horizon","feature_set","model"],
        suffixes=("_recomputed","_reported"),validate="one_to_one")
    if len(check)!=len(m) or not np.allclose(check.brier_recomputed,check.brier_reported,atol=1e-10):
        raise ValueError("Reported and recomputed Brier scores differ.")
    return p,m,report,hashlib.sha256(raw).hexdigest()


def targets(p,h):
    return p[p.horizon.eq(h)].groupby("date").actual.first().sort_index().astype(int)


def windows(y,h):
    dates=y.index
    if not dates.equals(pd.date_range(dates[0],dates[-1],freq="MS",name=dates.name)):
        raise ValueError("Forecast origins are not a complete monthly calendar.")
    pos=y.to_numpy()==1
    starts=np.flatnonzero(pos&~np.r_[False,pos[:-1]])
    ends=np.flatnonzero(pos&~np.r_[pos[1:],False])
    result={}
    for i,j in zip(starts,ends):
        count=j-i+1
        if j==len(y)-1 or count>h or (count<h and i!=0):
            raise ValueError("Onset windows overlap or cannot be individually recovered.")
        onset=dates[j]+pd.DateOffset(months=1)
        result[onset]=dates[i:j+1]
    return result


def lead(onset,date):
    return (onset.year-date.year)*12+onset.month-date.month


def select(p,h,g,m):
    return p[(p.horizon==h)&(p.feature_set==g)&(p.model==m)].set_index("date").sort_index()


def case_studies(p):
    cases=[]; warnings=[]; paths=[]; windows_by_h={}
    for h in H:
        y=targets(p,h)
        events=windows(y,h); windows_by_h[h]=events
        for g,m,label in MODELS:
            s=select(p,h,g,m)
            if not s.actual.equals(y.rename("actual")):
                raise ValueError("Mismatched model sample.")
            for onset,ix in events.items():
                q=s.loc[ix]
                for t,r in s.loc[(s.index>=onset-pd.DateOffset(months=18))&(s.index<onset)].iterrows():
                    paths.append(dict(horizon=h,onset=onset.strftime("%Y-%m"),feature_set=g,
                                      model=m,model_label=label,date=t.strftime("%Y-%m"),
                                      months_before_onset=lead(onset,t),in_warning_window=t in ix,
                                      probability=r.probability,actual=r.actual))
                for threshold in THRESHOLDS:
                    seen=q[q.probability>=threshold]
                    first=seen.index.min() if len(seen) else pd.NaT
                    row=dict(horizon=h,onset=onset.strftime("%Y-%m"),feature_set=g,model=m,model_label=label,
                             threshold=threshold,warning_window_n=len(ix),left_censored=len(ix)<h,
                             first_observed_origin=ix[0].strftime("%Y-%m"),mean_probability=q.probability.mean(),
                             max_probability=q.probability.max(),months_above_threshold=len(seen),
                             event_hit=bool(len(seen)),first_warning=first.strftime("%Y-%m") if len(seen) else "",
                             lead_months=lead(onset,first) if len(seen) else np.nan)
                    for k in (1,3,6,12):
                        date=onset-pd.DateOffset(months=k)
                        row[f"probability_{k}m_before"]=q.loc[date,"probability"] if date in ix else np.nan
                    cases.append(row)
            for threshold in THRESHOLDS:
                alarm=s.probability>=threshold; actual=s.actual.eq(1)
                tp=int((alarm&actual).sum()); fp=int((alarm&~actual).sum())
                tn=int((~alarm&~actual).sum()); fn=int((~alarm&actual).sum())
                hit=[bool(alarm.loc[ix].any()) for ix in events.values()]
                leads=[lead(onset,alarm.loc[ix][alarm.loc[ix]].index[0])
                       for (onset,ix),yes in zip(events.items(),hit) if yes]
                # False alarms are forecast-origin months, not distinct recessions.
                warnings.append(dict(horizon=h,feature_set=g,model=m,model_label=label,threshold=threshold,
                                     n=len(s),positive_origins=int(actual.sum()),negative_origins=int((~actual).sum()),
                                     warning_months=tp+fp,true_positive_months=tp,false_positive_months=fp,
                                     true_negative_months=tn,false_negative_months=fn,
                                     precision=tp/(tp+fp) if tp+fp else np.nan,recall=tp/(tp+fn),
                                     false_positive_rate=fp/(fp+tn),events_detected=int(sum(hit)),
                                     events_total=len(events),mean_lead_detected_months=np.mean(leads) if leads else np.nan))
    return pd.DataFrame(cases),pd.DataFrame(warnings),pd.DataFrame(paths),windows_by_h


def savefig(fig,folder,name):
    for ext in ("pdf","png"):
        fig.savefig(folder/f"{name}.{ext}",dpi=200,bbox_inches="tight")
    plt.close(fig)


def descriptive(root,archive,folder):
    pca=table(root,early_path("pca_variance.csv"),archive,index_col=0)
    loads=table(root,early_path("pca_loadings.csv"),archive,index_col=0)
    scaling=table(root,early_path("pca_scaling.csv"),archive,index_col=0)
    profiles=table(root,early_path("clustering_profiles.csv"),archive)
    rr=json.loads(content(root,early_path("regime_report.json"),archive))
    model=rr["main_model"]; labels={int(k):v for k,v in rr["labels"].items()}
    r=profiles[profiles.model.eq(model)].sort_values("cluster").copy()
    if model!="kmeans_pca_k6" or set(r.cluster)!=set(labels) or not np.isclose(r.months.sum(),671):
        raise ValueError("Descriptive model changed; inspect Stage 05 profiles and labels.")
    r.insert(2,"economic_label",r.cluster.map(labels))
    if not np.allclose(pca.explained_ratio.sum(),1):
        raise ValueError("Invalid PCA variance report.")
    r.to_csv(folder/"stage13_descriptive_regimes.csv",index=False)
    pca.to_csv(folder/"stage13_pca_variance.csv")
    loads.to_csv(folder/"stage13_pca_loadings.csv")
    # Color loadings and label each cell. The PCA correlation loadings are
    # descriptive full-sample, not the expanding-origin transformations.
    fig,ax=plt.subplots(figsize=(6.3,3.8))
    mat=loads.loc[FEATURES,["PC1","PC2","PC3"]].to_numpy()
    im=ax.imshow(mat,cmap="RdBu_r",vmin=-1,vmax=1,aspect="auto")
    for i in range(len(FEATURES)):
        for j in range(3):
            ax.text(j,i,f"{mat[i,j]:+.2f}",ha="center",va="center",
                    color="white" if abs(mat[i,j])>.65 else "#222")
    ax.set_yticks(range(5),FEATURE_LABELS)
    ax.set_xticks(range(3),[f"PC{i+1}\n{100*pca.iloc[i].explained_ratio:.1f}%" for i in range(3)])
    ax.set_title(f"Full-sample PCA: first three components explain {100*pca.iloc[2].cumulative_ratio:.1f}%")
    fig.colorbar(im,ax=ax,label="Loading",shrink=.75)
    fig.tight_layout(); savefig(fig,folder,"fig01_pca_loadings")
    raw=r[FEATURES].to_numpy()
    z=(raw-scaling.loc[FEATURES,"mean"].to_numpy())/scaling.loc[FEATURES,"scale"].to_numpy()
    bound=max(2.5,float(np.max(np.abs(z))))
    fig,ax=plt.subplots(figsize=(9.1,4.2))
    im=ax.imshow(z,cmap="RdBu_r",norm=TwoSlopeNorm(vmin=-bound,vcenter=0,vmax=bound),aspect="auto")
    for i in range(len(r)):
        for j in range(len(FEATURES)):
            ax.text(j,i,f"{raw[i,j]:.1f}",ha="center",va="center",
                    color="white" if abs(z[i,j])>.65*bound else "#222")
    ax.set_yticks(range(len(r)),[f"{a}  (n={n})" for a,n in zip(r.economic_label,r.months)])
    ax.set_xticks(range(5),["CPI\ninflation","Unemployment","IP\ngrowth","Fed funds\nrate","Yield\nspread"])
    ax.set_title("Six descriptive U.S. macroeconomic regimes, 1970–2025")
    fig.colorbar(im,ax=ax,label="Mean relative to full-sample mean (SD)",shrink=.8)
    ax.set_xlabel("Cell values: rates/growth in %, yield spread in percentage points")
    fig.tight_layout(); savefig(fig,folder,"fig02_regime_profiles")
    assign=table(root,early_path("clustering_assignments.csv"),archive,parse_dates=["date"])
    if len(assign)!=int(r.months.sum()) or assign.date.duplicated().any():
        raise ValueError("Unexpected descriptive assignments.")
    # Month cells, missing months blank; no impression of predictive labels.
    start=assign.date.min(); end=assign.date.max()
    arr=assign.set_index("date")[model].reindex(pd.date_range(start,end,freq="MS"))
    from matplotlib.colors import ListedColormap,BoundaryNorm
    fig,ax=plt.subplots(figsize=(10.2,2.1))
    ax.imshow(np.ma.masked_invalid(arr.to_numpy(dtype=float)[None,:]),aspect="auto",
              interpolation="nearest",cmap=ListedColormap(REGIME_COLORS),
              norm=BoundaryNorm(np.arange(-.5,6.5),6))
    ticks=[i for i,t in enumerate(arr.index) if t.month==1 and t.year%10==0]
    ax.set_xticks(ticks,[str(arr.index[i].year) for i in ticks])
    ax.set_yticks([]); ax.set_title("Full-sample k-means regime chronology (descriptive only)")
    ax.legend(handles=[Patch(facecolor=REGIME_COLORS[i],label=labels[i]) for i in range(6)],
              ncol=3,loc="upper center",bbox_to_anchor=(.5,-.35),frameon=False,fontsize=8)
    fig.subplots_adjust(bottom=.35); savefig(fig,folder,"fig03_regime_timeline")


def model_comparison(m10,m11,folder):
    # Stage 10: isolates feature-set choice; stage 11: identical dynamic training
    # subsample. Do not mix their slightly different training-row sets.
    m10.to_csv(folder/"stage13_stage10_full_results.csv",index=False)
    m11.to_csv(folder/"stage13_stage11_full_results.csv",index=False)
    sel=[(g,m,label) for g,m,label in MODELS]
    rows=[]
    for h in H:
        for g,m,label in sel:
            d=m11[(m11.horizon==h)&(m11.feature_set==g)&(m11.model==m)].iloc[0].to_dict()
            d["model_label"]=label; rows.append(d)
    pd.DataFrame(rows).to_csv(folder/"stage13_main_recession_results.csv",index=False)
    fig,axes=plt.subplots(1,2,figsize=(10,3.8),sharey=True)
    order=["macro_logit","elastic_net","pca_logit","kmeans_only","gmm_only","random_forest"]
    tick=["Macro logit","Elastic net","PCA logit","K-means","GMM","Random forest"]
    for h,ax in zip(H,axes):
        q=m10[(m10.horizon==h)&m10.feature_set.ne("common")]
        for i,(g,label) in enumerate(GROUP_LABELS.items()):
            v=q[q.feature_set.eq(g)].set_index("model").loc[order,"brier"]
            ax.barh(np.arange(len(order))+(i-1)*.24,v,height=.23,label=label,
                    color=["#a2b9cb","#24639c","#8a9984"][i])
        yield_score=m10[(m10.horizon==h)&(m10.feature_set=="common")&
                         (m10.model=="yield_spread_logit")].brier.iloc[0]
        ax.axvline(yield_score,color="#424b56",ls="--",lw=1.2,label="Yield spread")
        ax.set_yticks(range(len(order)),tick)
        ax.set_title(f"{h}-month horizon"); ax.set_xlabel("Brier score (lower is better)")
        ax.grid(axis="x",alpha=.2)
    axes[0].invert_yaxis()
    handles,labels=axes[1].get_legend_handles_labels()
    fig.legend(handles,labels,ncol=4,loc="lower center",frameon=False,fontsize=8)
    fig.suptitle("Expanded feature sets and recession forecast accuracy (Stage 10)")
    fig.tight_layout(rect=(0,.08,1,.95)); savefig(fig,folder,"fig04_model_comparison")


def episode_figures(paths,folder):
    for h in H:
        s=paths[(paths.horizon==h)&paths.model.isin([x[1] for x in PLOT_MODELS])]
        onsets=sorted(s.onset.unique())
        fig,axes=plt.subplots(2,2,figsize=(9.8,6.4),sharex=True,sharey=True)
        for ax,onset in zip(axes.ravel(),onsets):
            sub=s[s.onset.eq(onset)]
            ax.axvspan(-h-.25,-.75,color="#e1e9ee",alpha=.8,label="Target-positive warning window")
            ax.axhline(.2,color="#888",ls=":",lw=1.2,label="20% illustrative threshold")
            for g,m,label in PLOT_MODELS:
                q=sub[(sub.feature_set==g)&(sub.model==m)].sort_values("months_before_onset",ascending=False)
                ax.plot(-q.months_before_onset,q.probability,color=COLORS[m],
                        ls=LINESTYLES[m],lw=1.8,label=label)
            ax.set_title(f"Coded onset: {onset}"+(" (truncated history)" if onset=="1990-08" else ""))
            ax.set_xlim(-18,-1); ax.set_xticks([-18,-12,-6,-1])
            ax.set_ylim(0,1)
            ax.yaxis.set_major_formatter(PercentFormatter(1))
            ax.grid(axis="y",alpha=.15)
        for ax in axes[:,0]: ax.set_ylabel("Predicted onset probability")
        for ax in axes[1,:]: ax.set_xlabel("Months relative to coded onset")
        handles,labels=axes[0,0].get_legend_handles_labels()
        fig.legend(handles,labels,loc="lower center",ncol=3,fontsize=8,frameon=False)
        fig.suptitle(f"{h}-month forecasts before each recession onset (Stage 11)")
        fig.tight_layout(rect=(0,.10,1,.95)); savefig(fig,folder,f"fig05_case_studies_{h}m")


def uncertainty(boot,folder):
    b=boot[(boot.stage==11)&(boot.feature_set==MAIN_GROUP)&(boot.loss=="brier")&boot.primary_block]
    specs=[("historical_frequency","gmm_only","Static GMM vs frequency"),
           ("yield_spread_logit","gmm_only","Static GMM vs yield spread"),
           ("macro_logit","gmm_only","Static GMM vs macro logit"),
           ("gmm_only","gmm_dynamic","Dynamic vs static GMM"),
           ("gmm_only","gmm_dynamic_state","Extended vs static GMM")]
    fig,axes=plt.subplots(1,2,figsize=(10.2,4.1),sharey=True)
    for h,ax in zip(H,axes):
        for i,(m,a,label) in enumerate(specs):
            r=b[(b.horizon==h)&(b.baseline==m)&(b.alternative==a)].iloc[0]
            ax.plot([r.ci_low,r.ci_high],[i,i],color="#4b85aa",lw=2.2)
            ax.scatter(r.observed_gain,i,color="#234f72",s=30,zorder=3)
        ax.axvline(0,color="#777",ls="--",lw=1)
        ax.set_yticks(range(len(specs)),[x[2] for x in specs])
        ax.set_title(f"{h}-month horizon ({2*h}-month blocks)")
        ax.set_xlabel("Paired Brier gain (>0 favors alternative)")
        ax.grid(axis="x",alpha=.15)
    axes[0].invert_yaxis(); fig.suptitle("Exploratory 95% block-bootstrap intervals (Stage 12)")
    fig.tight_layout(); savefig(fig,folder,"fig06_uncertainty")


def calibration(cal,folder):
    fig,axes=plt.subplots(1,2,figsize=(8.7,4.3),sharex=True,sharey=True)
    for h,ax in zip(H,axes):
        ax.plot([0,1],[0,1],color="#999",lw=1,ls="--")
        for g,m,label in PLOT_MODELS:
            if m=="gmm_dynamic": continue
            q=cal[(cal.horizon==h)&(cal.feature_set==g)&(cal.model==m)&(cal.n>0)]
            ax.plot(q.mean_forecast,q.observed_share,color=COLORS[m],lw=1.3,alpha=.8,label=label)
            ax.scatter(q.mean_forecast,q.observed_share,s=15+1.5*np.sqrt(q.n)*5,color=COLORS[m],alpha=.85)
        ax.set_title(f"{h}-month horizon"); ax.set_xlim(0,1); ax.set_ylim(0,1)
        ax.xaxis.set_major_formatter(PercentFormatter(1)); ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.set_xlabel("Mean predicted probability"); ax.grid(alpha=.15)
    axes[0].set_ylabel("Observed event share")
    axes[1].legend(frameon=False,fontsize=8,loc="upper left")
    fig.suptitle("Fixed-bin forecast calibration (marker size reflects sample size)")
    fig.tight_layout(); savefig(fig,folder,"fig07_calibration")


def volatility(root,archive,folder):
    v=table(root,early_path("volatility_metrics.csv"),archive)
    s=table(root,early_path("volatility_sensitivity.csv"),archive)
    r=json.loads(content(root,early_path("volatility_report.json"),archive))
    v.to_csv(folder/"stage13_volatility_results.csv",index=False)
    s.to_csv(folder/"stage13_volatility_sensitivity.csv",index=False)
    names=["volatility_ar","kmeans_only","gmm_only","macro","macro_vol","macro_vol_kmeans","macro_vol_gmm"]
    names2=["Volatility AR","K-means only","GMM only","Macro","Macro + volatility",
            "Macro + vol. + k-means","Macro + vol. + GMM"]
    fig,ax=plt.subplots(figsize=(8,4.35))
    for i,h in enumerate(H):
        q=v[v.horizon.eq(h)].set_index("model").loc[names]
        ax.barh(np.arange(len(names))+(i-.5)*.37,q.oos_r2_vs_historical_mean,
                height=.34,color=["#24639c","#d39b54"][i],label=f"{h} months")
    ax.axvline(0,color="#777",lw=1)
    ax.set_yticks(range(len(names)),names2); ax.invert_yaxis()
    ax.xaxis.set_major_formatter(PercentFormatter(1))
    ax.set_xlabel("Out-of-sample R² vs expanding historical mean")
    ax.set_title("Industrial production volatility forecasts (Stage 08)")
    ax.legend(frameon=False); ax.grid(axis="x",alpha=.15)
    fig.tight_layout(); savefig(fig,folder,"fig08_volatility")
    return r["target"]


def main():
    parser=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root",type=Path,default=ROOT)
    parser.add_argument("--early-zip",type=Path)
    parser.add_argument("--stage10-zip",type=Path)
    parser.add_argument("--stage11-zip",type=Path)
    parser.add_argument("--stage12-zip",type=Path)
    a=parser.parse_args(); root=a.root.resolve()
    p10,m10,r10,h10=read_forecasts(root,10,a.stage10_zip)
    p11,m11,r11,h11=read_forecasts(root,11,a.stage11_zip)
    rep=json.loads(content(root,stage_path(12,"report.json"),a.stage12_zip))
    if (rep["stage10_predictions_sha256"]!=h10 or rep["stage11_predictions_sha256"]!=h11 or
        rep["underlying_input_sha256"]!=r10["input_sha256"] or r10["input_sha256"]!=r11["input_sha256"] or
        not rep["paired_forecast_samples_verified"]):
        raise ValueError("Stage 10/11/12 input hashes or matched-sample audit disagree.")
    for h in H:
        if not targets(p10,h).equals(targets(p11,h)):
            raise ValueError("Mismatched evaluation targets.")
    cases,alarms,paths,events=case_studies(p11)
    assert [t.strftime("%Y-%m") for t in events[6]]==rep["coded_onset_windows"]
    assert [t.strftime("%Y-%m") for t in events[12]]==rep["coded_onset_windows"]
    assert (alarms.warning_months==alarms.true_positive_months+alarms.false_positive_months).all()
    assert (alarms.n==alarms.true_positive_months+alarms.false_positive_months+
            alarms.true_negative_months+alarms.false_negative_months).all()
    boot=table(root,stage_path(12,"bootstrap_intervals.csv"),a.stage12_zip)
    cal=table(root,stage_path(12,"calibration_bins.csv"),a.stage12_zip)
    if not (boot.ci_low<=boot.ci_high).all():
        raise ValueError("Invalid uncertainty intervals.")
    folder=root/"output/extension"; folder.mkdir(parents=True,exist_ok=True)
    cases.to_csv(folder/"stage13_episode_warnings.csv",index=False)
    alarms.to_csv(folder/"stage13_threshold_metrics.csv",index=False)
    paths.to_csv(folder/"stage13_episode_forecast_paths.csv",index=False)
    descriptive(root,a.early_zip,folder)
    model_comparison(m10,m11,folder)
    episode_figures(paths,folder); uncertainty(boot,folder); calibration(cal,folder)
    vol_target=volatility(root,a.early_zip,folder)
    manifest=[
        ("fig01_pca_loadings","Descriptive PCA","Main text / appendix","Stage 03"),
        ("fig02_regime_profiles","Six economic regime profiles","Main text","Stages 04–05"),
        ("fig03_regime_timeline","Full-sample regime chronology","Appendix","Stages 04–05"),
        ("fig04_model_comparison","Matched-sample model and feature-set comparison","Main text","Stage 10"),
        ("fig05_case_studies_6m","Six-month probabilities before the four onsets","Appendix","Stage 11"),
        ("fig05_case_studies_12m","Twelve-month probabilities before the four onsets","Main text","Stage 11"),
        ("fig06_uncertainty","Paired block-bootstrap intervals","Main text","Stage 12"),
        ("fig07_calibration","Reliability by fixed probability bins","Appendix","Stage 12"),
        ("fig08_volatility","Industrial production volatility: out-of-sample R²","Main text / appendix","Stage 08")]
    pd.DataFrame(manifest,columns=["filename_stem","description","suggested_placement","source_stage"]).to_csv(
        folder/"stage13_figure_manifest.csv",index=False)
    report={
        "stage10_predictions_sha256":h10,"stage11_predictions_sha256":h11,
        "stage12_input_sha256":rep["underlying_input_sha256"],"matched_samples_verified":True,
        "main_feature_set":MAIN_GROUP,"thresholds":list(THRESHOLDS),"illustrative_primary_threshold":.20,
        "onset_definition":"Coded first recession month inferred as month immediately after the final positive target origin in each disjoint warning window. Not necessarily the NBER peak month.",
        "coded_onsets":rep["coded_onset_windows"],
        "warning_definition":"First forecast origin inside the t+h positive warning window whose probability is at least threshold. Lead measured to coded onset; no threshold optimized. 1990 history is truncated.",
        "false_alarm_definition":"Origin-month above threshold with no coded recession onset within next h months. Not the number of distinct alarm episodes.",
        "volatility_target":vol_target,
        "descriptive_vs_forecast":"Full-sample five-variable six-cluster k-means profiles are descriptive only; Stage 10/11 use four clusters fitted on past lagged inputs (different representations/feature sets).",
        "limitations":["Six-month and twelve-month probabilities are different target events.",
                      "No re-estimation, causal claim, or confirmatory threshold selection.",
                      "Only four onset episodes; forecast windows overlap and the 1990 12-month window is left-censored.",
                      "Latest-vintage pseudo-out-of-sample forecasts; historical data revisions and release timing approximations remain.",
                      "Marginal exploratory bootstrap intervals are not multiple-testing adjusted.",
                      "Post-processing existing estimates does not verify original data-use permission."],
        "figures":len(manifest)}
    (folder/"stage13_report.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    cols=["horizon","model_label","events_detected","warning_months","false_positive_months","precision","recall"]
    print(alarms[alarms.threshold.eq(.20)][cols].round(4).to_string(index=False))
    print("Stage 13 finished:", folder)


if __name__=="__main__":
    main()
