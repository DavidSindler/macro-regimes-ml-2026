# AI assistance: ChatGPT (OpenAI) assisted with initial code drafts,
# revisions, debugging, and readability. See AI_USAGE.md for details.
"""Stage 11 — Do changing probabilities of macroeconomic regimes add predictive value?

Reuses Stage 10 v2's loading, chronological estimation, PCA/GMM and logistic code.
Place both scripts in scripts/. Requires the Stage 09 data and Stage 10 v2 output.

    python scripts/11_dynamic_regime_forecasting.py                  # coverage only
    python scripts/11_dynamic_regime_forecasting.py --run --data-use-confirmed

The main comparison is GMM probabilities + 1- and 3-month changes versus
static GMM probabilities, on identical labelled training rows and test dates.
All specifications are frozen for this exploratory follow-up. No test tuning.
"""
import argparse
import hashlib
import importlib.util
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from _common import extension_dir
ROOT = Path(__file__).resolve().parents[1]
GROUP_MODELS = ("macro_logit", "macro_dynamic", "gmm_only", "gmm_dynamic",
                "gmm_dynamic_state", "macro_gmm", "macro_gmm_dynamic")
COMMON_MODELS = ("historical_frequency", "yield_spread_logit")
PAIRS = (("gmm_only", "gmm_dynamic"),
         ("gmm_only", "gmm_dynamic_state"),
         ("macro_logit", "macro_dynamic"),
         ("macro_gmm", "macro_gmm_dynamic"),
         ("macro_dynamic", "macro_gmm_dynamic"),
         ("macro_logit", "gmm_dynamic"))
LAGS = (1, 3)
DURATION_CAP = 12


def load_stage10(root):
    # Reuse the earlier attributed generated implementation, not a second version
    # of the clustering or chronology. Prefer the colocated v2 script.
    names = [Path(__file__).resolve().with_name("10_extended_model_comparison_v2.py"),
             root/"scripts"/"10_extended_model_comparison_v2.py"]
    for path in names:
        if path.is_file():
            spec = importlib.util.spec_from_file_location("ada_stage10_v2", path)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            return module, path
    raise FileNotFoundError("Place 10_extended_model_comparison_v2.py beside this script in scripts/.")


def dynamic_eligibility(common):
    # Calendar shifts, not shifts on a compressed list of complete months.
    # Require the entire previous three-origin history for comparable duration.
    valid = common.copy()
    for lag in (1, 2, 3):
        valid &= common.shift(lag, fill_value=False)
    return valid


def reference(stage, root, source_hash, targets, x, common, dynamic, groups, smoke):
    folder = extension_dir(root, smoke)
    report_path = folder/"stage10_report.json"
    if not report_path.is_file():
        raise FileNotFoundError(f"Missing {report_path}; keep Stage 10 v2 outputs first.")
    report = json.loads(report_path.read_text())
    if report["input_sha256"] != source_hash or report["smoke_test"] != smoke:
        raise ValueError("Stage 10 report and current data/mode do not match.")
    if report["feature_sets"] != groups or report["predictor_lag_months"] != stage.LAG:
        raise ValueError("Stage 10 feature sets or lag differ; rerun standard Stage 10 v2.")
    p = pd.read_csv(folder/"stage10_probabilities.csv", parse_dates=["date"])
    if p.duplicated(["date", "horizon", "feature_set", "model"]).any():
        raise ValueError("Duplicate reference predictions.")
    expected = {(g,m) for g in groups for m in stage.GROUP_MODELS}
    expected |= {("common",m) for m in stage.COMMON_MODELS}
    if not p.probability.between(0,1).all():
        raise ValueError("Invalid reference probabilities.")
    by_h = {}
    keep = []
    for h,y in targets.items():
        old = stage.eligible_origins(x,common,y)
        if smoke:
            old = old[:3]
        q = p[p.horizon.eq(h)]
        if set(q.date) != set(old):
            raise ValueError(f"Reference dates differ from reconstructed Stage 10 at {h}m.")
        for t, block in q.groupby("date"):
            if set(zip(block.feature_set,block.model)) != expected or not block.actual.eq(y.loc[t]).all():
                raise ValueError(f"Reference model or outcome mismatch at {t}, {h}m.")
        ix = old[dynamic.loc[old].to_numpy()]
        if not len(ix):
            raise ValueError(f"No matched dynamic evaluation dates at {h}m.")
        by_h[h] = ix
        keep.append(q[q.date.isin(ix)])
    ref = pd.concat(keep, ignore_index=True)
    ref["date"] = ref.date.dt.strftime("%Y-%m-%d")
    return by_h, ref


def design(r, calendar, t, k):
    # All historical and current probabilities use ONE GMM fitted at origin t.
    # This avoids artificial changes from label switching across GMM refits.
    dates = r["past"].append(pd.DatetimeIndex([t]))
    px = pd.DataFrame(np.vstack([r["hg"],r["cg"]]), index=dates,
                      columns=[f"q{i}" for i in range(k)]).reindex(calendar)
    zx = pd.DataFrame(np.vstack([r["hist"],r["current"]]), index=dates).reindex(calendar)
    q = px.to_numpy()
    observed = np.isfinite(q).all(axis=1)
    if not np.allclose(q[observed].sum(axis=1),1) or (q[observed]<0).any():
        raise AssertionError("Invalid GMM posterior.")
    entropy = np.full(len(q), np.nan)
    qq = q[observed]
    entropy[observed] = -(qq*np.log(np.clip(qq,1e-15,1))).sum(axis=1)/np.log(k)
    duration = np.full(len(q), np.nan)
    last = -1
    run = 0
    for i, good in enumerate(observed):
        if not good:
            last,run = -1,0
            continue
        label = int(np.argmax(q[i]))
        run = run+1 if label==last else 1
        duration[i] = min(run,DURATION_CAP)/DURATION_CAP
        last=label
    dq = [px-px.shift(lag) for lag in LAGS]
    dz = [zx-zx.shift(lag) for lag in LAGS]
    qdyn = pd.concat([px]+dq, axis=1)
    zdyn = pd.concat([zx]+dz, axis=1)
    state = pd.DataFrame({"entropy":entropy,"duration_capped":duration},index=calendar)
    qstate = pd.concat([qdyn,state],axis=1)
    models = {
        "macro_logit": zx,
        "macro_dynamic": zdyn,
        "gmm_only": px,
        "gmm_dynamic": qdyn,
        "gmm_dynamic_state": qstate,
        "macro_gmm": pd.concat([zx,px],axis=1),
        "macro_gmm_dynamic": pd.concat([zx,qdyn],axis=1),
    }
    # Column names aside, features are positional within each fit; no regime
    # number is tracked across dates. Save only permutation-invariant signals.
    signal = dict(entropy=float(state.loc[t,"entropy"]),
                  duration_capped_months=int(round(state.loc[t,"duration_capped"]*DURATION_CAP)),
                  probability_change_1m=float(.5*np.abs(dq[0].loc[t]).sum()),
                  probability_change_3m=float(.5*np.abs(dq[1].loc[t]).sum()),
                  max_regime_probability=float(px.loc[t].max()))
    return models,signal


def run(stage,x,common,dynamic,targets,groups,by_h):
    predictions,audits,signals = [],[],[]
    all_dates = sorted(set().union(*(set(ix) for ix in by_h.values())))
    horizon_dates = {h:set(ix) for h,ix in by_h.items()}
    for n,t in enumerate(all_dates,1):
        active = [h for h in targets if t in horizon_dates[h]]
        train = {}
        for h in active:
            y = targets[h]
            idx = stage.training_idx(x,dynamic,y,t,h)
            yt = y.loc[idx].astype(int).to_numpy()
            if len(idx)<100 or len(np.unique(yt))!=2:
                raise ValueError(f"Insufficient training labels at {t}, {h}m.")
            train[h]=(idx,yt)
            ss=StandardScaler().fit(x.loc[idx,["yield_spread"]])
            p=stage.logistic(ss.transform(x.loc[idx,["yield_spread"]]),yt,
                             ss.transform(x.loc[[t],["yield_spread"]]))[0]
            stage.save_predictions(predictions,t,h,"common","historical_frequency",yt.mean(),y.loc[t])
            stage.save_predictions(predictions,t,h,"common","yield_spread_logit",p,y.loc[t])
        for name,cols in groups.items():
            r=stage.representation(x,common,t,cols)
            # Unsupervised estimation uses all eligible past input rows, the
            # identical representation as Stage 10, not the current period.
            models,signal=design(r,x.index[x.index<=t],t,stage.K)
            signals.append(dict(date=stage.dstr(t),feature_set=name,**signal))
            for h in active:
                idx,yt=train[h]
                y=targets[h]
                for model,features in models.items():
                    a=features.loc[idx].to_numpy(dtype=float)
                    b=features.loc[[t]].to_numpy(dtype=float)
                    if not np.isfinite(a).all() or not np.isfinite(b).all():
                        raise AssertionError(f"Unexpected missing dynamic feature: {model}, {t}.")
                    p=stage.logistic(a,yt,b)[0]
                    stage.save_predictions(predictions,t,h,name,model,p,y.loc[t])
                last_target = idx.max()+pd.DateOffset(months=h)
                predictor = t-pd.DateOffset(months=stage.LAG)
                past = r["past"].max()
                if not (last_target<=predictor<t and past<t and r["gmm_converged"]):
                    raise AssertionError("Chronological/convergence audit failed.")
                audits.append(dict(date=stage.dstr(t),horizon=h,feature_set=name,
                    predictor_month=stage.dstr(predictor),
                    oldest_dynamic_predictor_month=stage.dstr(predictor-pd.DateOffset(months=max(LAGS))),
                    training_last_origin=stage.dstr(idx.max()),training_last_target_end=stage.dstr(last_target),
                    unsupervised_last_origin=stage.dstr(past),
                    unsupervised_last_predictor_month=stage.dstr(past-pd.DateOffset(months=stage.LAG)),
                    training_rows=len(idx),training_positives=int(yt.sum()),
                    unsupervised_rows=len(r["past"]),pca_components=r["n_pc"],
                    pca_explained_share=r["pca_share"],gmm_converged=r["gmm_converged"]))
        if n==1 or n%12==0 or n==len(all_dates):
            print(f"Forecast origins completed: {n}/{len(all_dates)} ({stage.dstr(t)})",flush=True)
    return pd.DataFrame(predictions),pd.DataFrame(audits),pd.DataFrame(signals)


def validate(stage,p,a,signals,by_h,groups,ref):
    if p.duplicated(["date","horizon","feature_set","model"]).any() or not p.probability.between(0,1).all():
        raise AssertionError("Invalid/duplicate prediction.")
    expected={(g,m) for g in groups for m in GROUP_MODELS}|{("common",m) for m in COMMON_MODELS}
    for h,ix in by_h.items():
        q=p[p.horizon.eq(h)]
        if set(q.date)!=set(map(stage.dstr,ix)):
            raise AssertionError("Missing or unexpected forecast date.")
        for _,block in q.groupby("date"):
            if set(zip(block.feature_set,block.model))!=expected or block.actual.nunique()!=1:
                raise AssertionError("Models not matched at forecast origin.")
    if len(a)!=len(groups)*sum(map(len,by_h.values())) or a.duplicated(["date","horizon","feature_set"]).any():
        raise AssertionError("Missing or duplicate audits.")
    if (a.groupby(["date","horizon"]).training_rows.nunique()!=1).any():
        raise AssertionError("Training sample differs across feature sets.")
    for _,r in a.iterrows():
        if not (r.training_last_target_end<=r.predictor_month<r.date
                and r.unsupervised_last_origin<r.date and r.gmm_converged):
            raise AssertionError("Audit failed.")
    actual=p.groupby(["date","horizon"]).actual.first().sort_index()
    old=ref.groupby(["date","horizon"]).actual.first().sort_index()
    if not actual.equals(old):
        raise AssertionError("Stage 10/11 outcomes do not align.")
    if signals.duplicated(["date","feature_set"]).any():
        raise AssertionError("Duplicate regime signals.")


def paired_losses(p):
    rows = []
    for (h,g),s in p[p.feature_set.ne("common")].groupby(["horizon","feature_set"]):
        wide=s.pivot(index="date",columns="model",values="probability")
        y=s.groupby("date").actual.first().loc[wide.index].to_numpy()
        for static,dynamic in PAIRS:
            base=wide[static].to_numpy(); new=wide[dynamic].to_numpy()
            loss0=(y-base)**2; loss1=(y-new)**2
            eps=1e-15
            def ll(prob):
                prob=np.clip(prob,eps,1-eps)
                return -y*np.log(prob)-(1-y)*np.log(1-prob)
            for i,t in enumerate(wide.index):
                rows.append(dict(date=t,horizon=h,feature_set=g,baseline=static,
                    alternative=dynamic,actual=int(y[i]),baseline_probability=base[i],
                    alternative_probability=new[i],brier_gain=loss0[i]-loss1[i],
                    log_loss_gain=ll(base)[i]-ll(new)[i]))
    return pd.DataFrame(rows)


def plots(metrics,signals,d,folder):
    pairs=[("gmm_only","gmm_dynamic"),("gmm_only","gmm_dynamic_state"),
           ("macro_logit","macro_dynamic"),("macro_gmm","macro_gmm_dynamic")]
    groups=list(signals.feature_set.unique())
    fig,axes=plt.subplots(1,2,figsize=(11,4.7),sharey=True)
    labels=["GMM + changes","GMM + changes/state","Macro + changes","Macro/GMM + regime changes"]
    for ax,h in zip(axes,(6,12)):
        sel=metrics[metrics.horizon.eq(h)].set_index(["feature_set","model"])
        ypos=np.arange(len(pairs))
        for i,g in enumerate(groups):
            gain=[sel.loc[(g,a),"brier"]-sel.loc[(g,b),"brier"] for a,b in pairs]
            ax.barh(ypos+(i-1)*.23,gain,height=.22,label=g.replace("_"," "))
        ax.axvline(0,color="#555555",lw=.8)
        ax.set_title(f"{h}-month horizon")
        ax.set_yticks(ypos,labels)
        ax.set_xlabel("Brier score gain (positive = improvement)")
        ax.grid(axis="x",alpha=.2)
    axes[0].invert_yaxis()
    axes[1].legend(frameon=False,fontsize=8)
    fig.suptitle("Incremental forecasting value of regime dynamics")
    fig.tight_layout()
    for ext in ("png","pdf"):
        fig.savefig(folder/f"stage11_brier_gains.{ext}",dpi=180,bbox_inches="tight")
    plt.close(fig)
    s=signals[signals.feature_set.eq("momentum_8")].copy()
    s["date"]=pd.to_datetime(s.date)
    s=s.set_index("date").sort_index()
    fig,axes=plt.subplots(2,1,figsize=(11,5.6),sharex=True)
    for ax,col,label in zip(axes,["probability_change_3m","entropy"],
                            ["3-month probability shift (total variation)","Normalized regime uncertainty"]):
        ax.plot(s.index,s[col],color="#24577a",lw=1)
        ax.set_ylabel(label,fontsize=9)
        ax.set_ylim(-.03,1.03)
        for t in d.index[d.recession.eq(1)&(d.index>=s.index.min())&(d.index<=s.index.max())]:
            ax.axvspan(t,t+pd.DateOffset(months=1),color="#a9a9a9",alpha=.25,lw=0)
        ax.grid(alpha=.15)
    axes[0].set_title("Regime dynamics: eight-variable model (gray = recession)")
    fig.tight_layout()
    for ext in ("png","pdf"):
        fig.savefig(folder/f"stage11_regime_signals.{ext}",dpi=180,bbox_inches="tight")
    plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root",type=Path,default=ROOT)
    parser.add_argument("--run",action="store_true")
    parser.add_argument("--data-use-confirmed",action="store_true")
    parser.add_argument("--smoke",action="store_true",help="Software-only three-origin test; not research evidence.")
    args=parser.parse_args()
    root=args.root.resolve()
    stage,module_path=load_stage10(root)
    d,x,common,targets,groups,path=stage.load(root,False)
    source_hash=hashlib.sha256(path.read_bytes()).hexdigest()
    dyn=dynamic_eligibility(common)
    by_h,ref=reference(stage,root,source_hash,targets,x,common,dyn,groups,args.smoke)
    print(f"Static complete lagged rows: {common.sum()}; dynamic complete rows: {dyn.sum()}")
    for h,ix in by_h.items():
        print(f"{h}m: {len(ix)} matched evaluation origins, {int(targets[h].loc[ix].sum())} positives")
    if not args.run:
        print("PLAN ONLY: no estimation. Stage 10 reference and data match.")
        return
    if not args.data_use_confirmed:
        parser.error("Resolve original and direct-source data-use permissions before estimation.")
    start=time.monotonic()
    with threadpool_limits(limits=1):
        p,a,signals=run(stage,x,common,dyn,targets,groups,by_h)
    validate(stage,p,a,signals,by_h,groups,ref)
    metrics=stage.evaluate(p)
    stat=metrics[metrics.model.eq("gmm_only")].set_index(["horizon","feature_set"]).brier
    metrics["brier_gain_vs_static_gmm"]=[stat.get((h,g),np.nan)-v for h,g,v in zip(metrics.horizon,metrics.feature_set,metrics.brier)]
    pairs=paired_losses(p)
    summary=pairs.groupby(["horizon","feature_set","baseline","alternative"],as_index=False).agg(
        n=("actual","size"),positive=("actual","sum"),mean_brier_gain=("brier_gain","mean"),
        mean_log_loss_gain=("log_loss_gain","mean"))
    ref_metrics=stage.evaluate(ref)
    suffix="_smoke" if args.smoke else ""
    folder=extension_dir(root, args.smoke)
    folder.mkdir(parents=True,exist_ok=True)
    for name,obj in [("probabilities",p),("training_audit",a),("regime_signals",signals),
                     ("metrics",metrics),("paired_losses",pairs),("paired_summary",summary),
                     ("stage10_aligned_metrics",ref_metrics)]:
        obj.to_csv(folder/f"stage11_{name}.csv",index=False)
    if not args.smoke:
        plots(metrics,signals,d,folder)
    stage.jwrite(folder/"stage11_report.json",{
        "smoke_test":args.smoke,"input_sha256":source_hash,
        "stage10_dependency":module_path.name,"stage10_script_sha256":hashlib.sha256(module_path.read_bytes()).hexdigest(),
        "sklearn_version":sklearn.__version__,"feature_sets":groups,
        "primary_comparison":"gmm_dynamic vs gmm_only, momentum_8 emphasized after Stage 10; both horizons and all three sets reported",
        "target":"Any recession onset in t+1,...,t+h; all origins",
        "forecast_counts":{str(h):len(ix) for h,ix in by_h.items()},
        "predictor_lag_months":stage.LAG,"probability_change_lags_months":list(LAGS),
        "fixed_GMM_clusters":stage.K,"pca_variance_threshold":.8,"fixed_logistic_C":1,
        "duration_cap_months":DURATION_CAP,"matched_labelled_training_and_evaluation":True,
        "chronological_checks_passed":True,
        "design":"At every origin t, estimate scaler, PCA and GMM from common lagged rows strictly before t; compute q(t), q(t-1), q(t-3) under that same fitted GMM. Compute changes on full calendar; all model training rows require three consecutive previous complete origins. Raw momentum comparator uses changes in standardized raw macro variables; no across-refit component labels.",
        "reference":"Stage 10 aligned evaluation dates only; Stage 10 labelled training rows can differ, so use Stage 11 static models for incremental comparisons.",
        "limitations":["Latest-vintage inputs and retrospective recession labels: pseudo-out-of-sample, not real-time.",
                       "Overlapping forecast windows and only a few independent recession episodes.",
                       "Exploratory extension after earlier results; no untouched confirmatory sample.",
                       "Posterior probabilities reflect fitted GMM components, not recession probabilities until logistic mapping.",
                       "Duration is capped at 12 and resets at gaps; current features use a one-month release-lag approximation.",
                       "Stage 11 does not independently verify data-use clearance."],
        "seconds":round(time.monotonic()-start,1)})
    if hashlib.sha256(path.read_bytes()).hexdigest()!=source_hash:
        raise AssertionError("Input file changed.")
    print(summary[summary.baseline.eq("gmm_only")].round(5).to_string(index=False))
    print("SMOKE ONLY — not research evidence." if args.smoke else "Stage 11 finished.")
    print("Output:", folder)


if __name__=="__main__":
    main()
