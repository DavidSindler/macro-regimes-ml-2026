# AI assistance: ChatGPT (OpenAI) assisted with initial code drafts,
# revisions, debugging, and readability. See AI_USAGE.md for details.
"""Stage 12 — Forecast uncertainty and sensitivity to individual recession windows.

Run from the existing project root:
    python scripts/12_forecast_uncertainty.py

Inputs: Stage 10 v2 and Stage 11 forecast outputs (no re-estimation, new data
download or model selection). Optional --stage10-zip/--stage11-zip accept the
review archives instead of the extracted output directories.

Positive loss gain = lower loss for the alternative forecast.
Paired circular moving-block bootstrap on the ordered forecast origins; same
sampled monthly blocks for every model comparison. Primary block size is 2*h,
with sensitivity to 6, 12, 24 and 36 months. Percentile intervals are descriptive,
conditional on the existing forecast path; four independent recession episodes,
structural change and post-selection limit formal statistical inference.
"""
import argparse
import hashlib
import io
import json
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
GROUPS = ("original_5", "momentum_8", "macro_financial_10")
HORIZONS = (6, 12)
BLOCKS = (6, 12, 24, 36)
SEED = 42
STAGE10_MODELS = ("macro_logit", "elastic_net", "pca_logit", "kmeans_only",
                  "gmm_only", "macro_gmm", "random_forest")
STAGE11_MODELS = ("macro_logit", "macro_dynamic", "gmm_only", "gmm_dynamic",
                  "gmm_dynamic_state", "macro_gmm", "macro_gmm_dynamic")
COMMON_MODELS = ("historical_frequency", "yield_spread_logit")
# (baseline group, baseline model, alternative model); 'same' is the feature set
# under examination, 'common' supplies the identical benchmark for all groups.
COMPARISONS = {
    10: (
        ("common", "historical_frequency", "gmm_only"),
        ("common", "yield_spread_logit", "gmm_only"),
        ("same", "macro_logit", "gmm_only"),
        ("same", "pca_logit", "gmm_only"),
        ("same", "kmeans_only", "gmm_only"),
        ("same", "elastic_net", "gmm_only"),
        ("same", "random_forest", "gmm_only"),
    ),
    11: (
        ("common", "historical_frequency", "gmm_only"),
        ("common", "yield_spread_logit", "gmm_only"),
        ("same", "macro_logit", "gmm_only"),
        ("same", "gmm_only", "gmm_dynamic"),
        ("same", "gmm_only", "gmm_dynamic_state"),
        ("same", "gmm_dynamic", "gmm_dynamic_state"),
        ("same", "macro_logit", "macro_dynamic"),
        ("same", "macro_gmm", "macro_gmm_dynamic"),
        ("same", "macro_dynamic", "macro_gmm_dynamic"),
        ("common", "yield_spread_logit", "gmm_dynamic_state"),
    ),
}
KEY = ["stage", "horizon", "feature_set", "baseline_group",
       "baseline", "alternative", "loss"]
EPS = 1e-15


def bytes_from(root, stage, name, archive=None):
    filename = f"stage{stage}_{name}"
    relative = Path("output")/"extension"/filename
    if archive is None:
        p = root/relative
        if not p.is_file():
            raise FileNotFoundError(f"Missing {p}; run the preceding stage or supply its review ZIP.")
        return p.read_bytes()
    with zipfile.ZipFile(archive) as z:
        # Old review archives remain readable if explicitly supplied.
        key = relative.as_posix()
        return z.read(key if key in z.namelist() else f"output/stage{stage}/{filename}")


def load(root, stage, archive):
    rep = json.loads(bytes_from(root,stage,"report.json",archive))
    raw = bytes_from(root,stage,"probabilities.csv",archive)
    p = pd.read_csv(io.BytesIO(raw),parse_dates=["date"])
    if rep.get("smoke_test") is not False:
        raise ValueError(f"Stage {stage} is not a full empirical run.")
    if not rep.get("chronological_checks_passed"):
        raise ValueError(f"Stage {stage} chronological audit did not pass.")
    if set(rep["feature_sets"])!=set(GROUPS) or rep["predictor_lag_months"]!=1:
        raise ValueError(f"Unexpected Stage {stage} design.")
    expected = {(g,m) for g in GROUPS for m in (STAGE10_MODELS if stage==10 else STAGE11_MODELS)}
    expected |= {("common",m) for m in COMMON_MODELS}
    if set(p.horizon)!=set(HORIZONS) or not p.actual.isin([0,1]).all() or not p.probability.between(0,1).all():
        raise ValueError("Invalid prediction data.")
    if p.duplicated(["date","horizon","feature_set","model"]).any():
        raise ValueError("Duplicate predictions.")
    for (h,t),b in p.groupby(["horizon","date"]):
        if set(zip(b.feature_set,b.model))!=expected or b.actual.nunique()!=1:
            raise ValueError(f"Forecasts not matched: {stage}, {h}, {t}.")
    for h in HORIZONS:
        dates = pd.DatetimeIndex(p.loc[p.horizon.eq(h),"date"].unique()).sort_values()
        if not dates.equals(pd.date_range(dates[0],dates[-1],freq="MS")):
            raise ValueError("Non-contiguous monthly forecast origins; block bootstrap would be invalid.")
        if len(dates)!=rep["forecast_counts"][str(h)]:
            raise ValueError("Report/forecast count mismatch.")
    return p,rep,hashlib.sha256(raw).hexdigest()


def label_series(p,h):
    return p[p.horizon.eq(h)].groupby("date").actual.first().sort_index().astype(int)


def losses(y,p):
    clipped=np.clip(p,EPS,1-EPS)
    return {"brier": (y-p)**2,
            "log_loss": -y*np.log(clipped)-(1-y)*np.log(1-clipped)}


def specifications(pred,h):
    """Build paired loss series for all declared comparisons, ordered by date."""
    meta, gains, baselines, alternatives = [],[],[],[]
    for stage,p in pred.items():
        s=p[p.horizon.eq(h)]
        y=label_series(p,h)
        wide=s.pivot(index="date",columns=["feature_set","model"],values="probability").loc[y.index]
        for group in GROUPS:
            for rule,b,a in COMPARISONS[stage]:
                bg=group if rule=="same" else "common"
                pb=wide[(bg,b)].to_numpy(); pa=wide[(group,a)].to_numpy()
                lb=losses(y.to_numpy(),pb); la=losses(y.to_numpy(),pa)
                for loss in ("brier","log_loss"):
                    meta.append(dict(stage=stage,horizon=h,feature_set=group,
                                     baseline_group=bg,baseline=b,alternative=a,loss=loss))
                    baselines.append(lb[loss]); alternatives.append(la[loss])
                    gains.append(lb[loss]-la[loss])
    return pd.DataFrame(meta),np.array(gains).T,np.array(baselines).T,np.array(alternatives).T


def circular_weights(n,block,reps,rng):
    # Every month has equal marginal probability. Circular wrap avoids the edge
    # weighting bias of a noncircular moving-block bootstrap. The sample end to
    # beginning join is a resampling assumption, not an actual temporal link.
    k=int(np.ceil(n/block))
    starts=rng.integers(0,n,size=(reps,k))
    indices=((starts[:,:,None]+np.arange(block))%n).reshape(reps,-1)[:,:n]
    weights=np.zeros((reps,n),dtype=float)
    np.add.at(weights,(np.arange(reps)[:,None],indices),1.0/n)
    if not np.allclose(weights.sum(axis=1),1.0):
        raise AssertionError("Invalid bootstrap weighting.")
    return weights


def intervals(meta,gain,h,reps):
    n=len(gain)
    rng=np.random.default_rng(SEED+h)
    out=[]
    for block in BLOCKS:
        if block>=n:
            raise ValueError("Block size exceeds sample size.")
        weights=circular_weights(n,block,reps,rng)
        draw=weights@gain
        quantile=np.quantile(draw,[.025,.5,.975],axis=0)
        z=meta.copy()
        z["n"]=n; z["block_months"]=block; z["primary_block"]=block==2*h
        z["replications"]=reps; z["observed_gain"]=gain.mean(axis=0)
        z["ci_low"]=quantile[0]; z["bootstrap_median"]=quantile[1]; z["ci_high"]=quantile[2]
        z["positive_draw_share"]=(draw>0).mean(axis=0)
        z["interval_excludes_zero"]=(z.ci_low>0)|(z.ci_high<0)
        out.append(z)
    return pd.concat(out,ignore_index=True)


def hac_intervals(meta,gain,h):
    # Newey-West/Bartlett long-run variance of the loss differential.
    # This is an asymptotic normal sensitivity interval, not a formal DM test.
    n=len(gain)
    centered=gain-gain.mean(axis=0)
    rows=[]
    for lag in (h-1,2*h-1):
        v=(centered*centered).sum(axis=0)/n
        for j in range(1,lag+1):
            gamma=(centered[j:]*centered[:-j]).sum(axis=0)/n
            v+=2*(1-j/(lag+1))*gamma
        se=np.sqrt(np.maximum(v,0)/n)
        r=meta.copy()
        r["n"]=n; r["hac_lags"]=lag; r["gain"]=gain.mean(axis=0)
        r["hac_se"]=se; r["ci_low"]=r.gain-1.959963984540054*se
        r["ci_high"]=r.gain+1.959963984540054*se
        rows.append(r)
    return pd.concat(rows,ignore_index=True)


def episode_masks(y,h):
    """Infer distinct *coded onset* dates from consecutive positive target runs.

    Each onset produces positive forecast origins ending the month before onset.
    Requires isolated non-overlapping warning windows and observed trailing zeros.
    First window may be left censored (1990 starts within a 12-month warning).
    No attempt to infer actual peak dates or recession lengths.
    """
    dates=y.index
    positive=y.to_numpy()==1
    starts=np.flatnonzero(positive & ~np.r_[False,positive[:-1]])
    ends=np.flatnonzero(positive & ~np.r_[positive[1:],False])
    windows=[]
    for first,last in zip(starts,ends):
        count=last-first+1
        if last==len(y)-1 or count>h or (count<h and first!=0):
            raise ValueError("Positive windows cannot be separately identified; check onset labels.")
        onset=dates[last]+pd.DateOffset(months=1)
        mask=np.zeros(len(y),dtype=bool)
        mask[first:last+1]=True
        windows.append((onset.strftime("%Y-%m"),mask,first==0 and count<h))
    return windows


def episode_sensitivity(meta,gain,base,alt,y,h,windows):
    breakdown=[]; omit=[]
    masks=windows+[("no_onset_in_horizon",y.to_numpy()==0,False)]
    for name,mask,truncated in masks:
        r=meta.copy(); r["window"]=name; r["n"]=int(mask.sum())
        r["first_origin"]=y.index[mask][0].strftime("%Y-%m")
        r["last_origin"]=y.index[mask][-1].strftime("%Y-%m")
        r["left_censored"]=truncated
        r["mean_baseline_loss"]=base[mask].mean(axis=0)
        r["mean_alternative_loss"]=alt[mask].mean(axis=0)
        r["mean_gain"]=gain[mask].mean(axis=0)
        r["contribution_to_full_sample_gain"]=gain[mask].sum(axis=0)/len(y)
        breakdown.append(r)
    for name,mask,truncated in windows:
        keep=~mask
        r=meta.copy(); r["omitted_onset_window"]=name
        r["removed_origins"]=int(mask.sum()); r["remaining_origins"]=int(keep.sum())
        r["remaining_positive_origins"]=int(y.to_numpy()[keep].sum())
        r["full_sample_gain"]=gain.mean(axis=0)
        r["gain_without_window"]=gain[keep].mean(axis=0)
        r["gain_change"]=r.gain_without_window-r.full_sample_gain
        omit.append(r)
    return pd.concat(breakdown,ignore_index=True),pd.concat(omit,ignore_index=True)


def forecast_calibration(p):
    # Fixed bins, not sample-optimized. Empty bins kept with count zero.
    bins=np.array([0.,.05,.10,.20,.40,.60,1.000000001])
    selected=[("common","historical_frequency"),("common","yield_spread_logit"),
              ("momentum_8","macro_logit"),("momentum_8","gmm_only"),
              ("momentum_8","gmm_dynamic"),("momentum_8","gmm_dynamic_state")]
    rows=[]
    for h in HORIZONS:
        for g,m in selected:
            s=p[(p.horizon==h)&(p.feature_set==g)&(p.model==m)]
            idx=np.searchsorted(bins,s.probability.to_numpy(),side="right")-1
            for i in range(len(bins)-1):
                q=s.iloc[np.flatnonzero(idx==i)]
                rows.append(dict(horizon=h,feature_set=g,model=m,bin_left=bins[i],
                    bin_right=min(bins[i+1],1.),n=len(q),mean_forecast=q.probability.mean(),
                    observed_share=q.actual.mean(),positive=int(q.actual.sum())))
    return pd.DataFrame(rows)


def figures(boot,omit,folder):
    # Main Stage 11 eight-variable questions. Intervals use chosen 2*h block.
    specs=[("yield_spread_logit","gmm_only","GMM vs yield spread"),
           ("macro_logit","gmm_only","GMM vs macro logit"),
           ("gmm_only","gmm_dynamic","Dynamic vs static GMM"),
           ("gmm_only","gmm_dynamic_state","Extended vs static GMM")]
    b=boot[(boot.stage==11)&(boot.feature_set=="momentum_8")&
           (boot.loss=="brier")&boot.primary_block]
    fig,axes=plt.subplots(1,2,figsize=(11,4.1),sharey=True)
    for h,ax in zip(HORIZONS,axes):
        for i,(base,alt,label) in enumerate(specs):
            r=b[(b.horizon==h)&(b.baseline==base)&(b.alternative==alt)].iloc[0]
            ax.plot([r.ci_low,r.ci_high],[i,i],color="#46789b",lw=2)
            ax.scatter(r.observed_gain,i,color="#14394f",s=35,zorder=3)
        ax.axvline(0,color="gray",ls="--",lw=1)
        ax.set_yticks(range(len(specs)),[q[2] for q in specs])
        ax.set_title(f"{h}-month horizon ({2*h}m blocks)")
        ax.set_xlabel("Brier score gain (positive = improvement)")
        ax.grid(axis="x",alpha=.2)
    axes[0].invert_yaxis()
    fig.suptitle("Paired forecast gains and 95% block-bootstrap intervals")
    fig.tight_layout()
    for ext in ("png","pdf"):
        fig.savefig(folder/f"stage12_bootstrap_intervals.{ext}",dpi=180,bbox_inches="tight")
    plt.close(fig)
    s=omit[(omit.stage==11)&(omit.feature_set=="momentum_8")&(omit.loss=="brier")&
           (omit.baseline=="gmm_only")&(omit.alternative=="gmm_dynamic")]
    fig,ax=plt.subplots(figsize=(8,4.2))
    names=["Full sample"]+sorted(s.omitted_onset_window.unique())
    for i,h in enumerate(HORIZONS):
        q=s[s.horizon==h].set_index("omitted_onset_window")
        vals=[q.full_sample_gain.iloc[0]]+[q.loc[n,"gain_without_window"] for n in names[1:]]
        ax.barh(np.arange(len(names))+(i-.5)*.34,vals,height=.32,label=f"{h} months")
    ax.axvline(0,color="gray",lw=1)
    ax.set_yticks(range(len(names)),["Full sample"]+[f"Omit warning window: {n}" for n in names[1:]])
    ax.invert_yaxis(); ax.legend(frameon=False)
    ax.set_xlabel("Brier score gain: dynamic vs static GMM")
    ax.set_title("Sensitivity to excluding individual recession warning windows")
    ax.grid(axis="x",alpha=.2)
    fig.tight_layout()
    for ext in ("png","pdf"):
        fig.savefig(folder/f"stage12_episode_sensitivity.{ext}",dpi=180,bbox_inches="tight")
    plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root",type=Path,default=ROOT)
    parser.add_argument("--stage10-zip",type=Path)
    parser.add_argument("--stage11-zip",type=Path)
    parser.add_argument("--replications",type=int,default=5000)
    parser.add_argument("--plan",action="store_true",help="Validate forecasts only.")
    args=parser.parse_args()
    if args.replications<1000:
        parser.error("Use at least 1,000 resamples for stable percentile estimation.")
    start=time.monotonic(); root=args.root.resolve()
    p10,r10,h10=load(root,10,args.stage10_zip); p11,r11,h11=load(root,11,args.stage11_zip)
    if r10["input_sha256"]!=r11["input_sha256"]:
        raise ValueError("Stage 10/11 input dataset hashes differ.")
    pred={10:p10,11:p11}
    wins={}
    for h in HORIZONS:
        y=label_series(p11,h)
        if not y.equals(label_series(p10,h)):
            raise ValueError("Stage 10/11 outcomes or evaluation dates differ.")
        w=episode_masks(y,h)
        wins[h]=w
        print(f"{h}m: {len(y)} origins, {int(y.sum())} positive origins; coded onset windows {[n for n,_,_ in w]}")
    if [x[0] for x in wins[6]]!=[x[0] for x in wins[12]]:
        raise ValueError("Coded onset windows not aligned across horizons.")
    if args.plan:
        print("PLAN ONLY: forecast data and matched samples validated.")
        return
    all_b=[]; all_h=[]; all_s=[]; all_m=[]; all_e=[]
    with threadpool_limits(limits=1):
        for h in HORIZONS:
            meta,gain,base,alt=specifications(pred,h)
            y=label_series(p11,h)
            point=meta.copy(); point["n"]=len(y); point["positive"]=int(y.sum())
            point["baseline_mean_loss"]=base.mean(axis=0); point["alternative_mean_loss"]=alt.mean(axis=0)
            point["mean_gain"]=gain.mean(axis=0)
            point["relative_gain_pct"]=100*point.mean_gain/point.baseline_mean_loss
            all_m.append(point)
            all_b.append(intervals(meta,gain,h,args.replications))
            all_h.append(hac_intervals(meta,gain,h))
            e,s=episode_sensitivity(meta,gain,base,alt,y,h,wins[h])
            all_e.append(e); all_s.append(s)
            print(f"{h}m: completed {len(meta)} paired comparisons (including both losses).",flush=True)
    metrics=pd.concat(all_m,ignore_index=True); boot=pd.concat(all_b,ignore_index=True)
    hac=pd.concat(all_h,ignore_index=True); episode=pd.concat(all_e,ignore_index=True)
    omit=pd.concat(all_s,ignore_index=True); cal=forecast_calibration(p11)
    assert np.allclose(metrics.mean_gain,metrics.baseline_mean_loss-metrics.alternative_mean_loss)
    recon=episode.groupby(KEY,as_index=False).contribution_to_full_sample_gain.sum()
    check=metrics.merge(recon,on=KEY,validate="one_to_one")
    assert len(check)==len(metrics) and np.allclose(check.mean_gain,check.contribution_to_full_sample_gain)
    assert (boot.ci_low<=boot.ci_high).all()
    folder=root/"output/extension"; folder.mkdir(parents=True,exist_ok=True)
    for name,df in (("point_estimates",metrics),("bootstrap_intervals",boot),
                    ("hac_intervals",hac),("episode_contributions",episode),
                    ("leave_one_warning_window_out",omit),("calibration_bins",cal)):
        df.to_csv(folder/f"stage12_{name}.csv",index=False)
    figures(boot,omit,folder)
    report={
        "stage10_predictions_sha256":h10,"stage11_predictions_sha256":h11,
        "underlying_input_sha256":r10["input_sha256"],"paired_forecast_samples_verified":True,
        "refitted_models":False,"replications":args.replications,"seed":SEED,
        "primary_block_months":{"6":12,"12":24},"sensitivity_block_months":list(BLOCKS),
        "bootstrap":"Circular moving-block resampling of paired monthly forecast losses; equal marginal weights, 95% percentile intervals. Conditional on supplied forecast paths; resampling does not retrain models.",
        "hac":"Newey-West/Bartlett long-run variance; asymptotic normal 95% sensitivity intervals at h-1 and 2h-1 lags. Not a formal Diebold-Mariano test.",
        "gain_definition":"Baseline loss minus alternative loss. Positive gain favors alternative.",
        "coded_onset_windows":[n for n,_,_ in wins[6]],
        "episode_sensitivity":"Remove only positive target origins belonging to one coded onset warning window; keep all other dates and existing forecasts (no retraining). 1990 12m window is left-censored.",
        "calibration":"Fixed probability bins on existing Stage 11 forecasts. Sparse positive counts; descriptive.",
        "limitations":["Only four separate recession warning windows; forecast labels overlap.",
                       "Block bootstrap and HAC rely on approximate dependence/stability assumptions; structural breaks and rare events weaken inference.",
                       "All intervals are marginal, exploratory and not adjusted for multiple comparisons.",
                       "Feature/model selection was informed by prior results; no untouched confirmatory set.",
                       "Latest-vintage inputs and retrospective labels; not true real-time.",
                       "No new model estimation or data download; this stage does not verify data-source permissions."],
        "seconds":round(time.monotonic()-start,1)
    }
    (folder/"stage12_report.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    key=boot[(boot.stage==11)&(boot.feature_set=="momentum_8")&
             (boot.loss=="brier")&boot.primary_block]
    print(key[["horizon","baseline","alternative","observed_gain","ci_low","ci_high"]].round(6).to_string(index=False))
    print("Output:", folder)


if __name__=="__main__":
    main()
