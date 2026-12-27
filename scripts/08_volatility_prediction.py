# AI assistance: ChatGPT (OpenAI) assisted with initial code drafts,
# revisions, debugging, and readability. See AI_USAGE.md for details.
"""Stage 08: predict future annualized industrial production growth volatility.

Uses an expanding monthly pseudo-out-of-sample evaluation, 1990–2025.
No full-sample PCA scores/regimes and no future observed volatility as predictors.
Run: python scripts/08_volatility_prediction.py
"""
from pathlib import Path
import importlib.util
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error, mean_absolute_error
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "output/core/tables"
FIGURES = ROOT / "output/core/figures"
FEATURES = ["inflation_yoy", "unemployment", "industrial_production_yoy",
            "fed_funds_rate", "yield_spread"]
HORIZONS = (6, 12)
FIRST_FORECAST = pd.Timestamp("1990-01-01")
SEED = 42
RIDGE_ALPHA = 1.0
MODELS = ["historical_mean", "volatility_persistence", "volatility_ar",
          "macro", "kmeans_only", "gmm_only", "macro_kmeans", "macro_gmm",
          "macro_vol", "macro_vol_kmeans", "macro_vol_gmm"]
DISPLAY = {
    "historical_mean": "Historical mean", "volatility_persistence": "Past volatility",
    "volatility_ar": "Ridge: past volatility", "macro": "Five indicators",
    "kmeans_only": "K-means only", "gmm_only": "GMM only",
    "macro_kmeans": "Macro + K-means", "macro_gmm": "Macro + GMM",
    "macro_vol": "Macro + past volatility",
    "macro_vol_kmeans": "Macro + past vol + K-means",
    "macro_vol_gmm": "Macro + past vol + GMM",
}

def load_data():
    path = ROOT / "data/processed/macro_monthly.csv"
    d = pd.read_csv(path, parse_dates=["date"]).set_index("date").sort_index()
    if not d.index.equals(pd.date_range("1970-01-01","2025-12-01",freq="MS")):
        raise ValueError("Expected uninterrupted 1970–2025 monthly calendar.")
    if not d.recession.isin([0,1]).all():
        raise ValueError("Invalid recession status.")
    growth = d.industrial_production_mom
    for h in HORIZONS:
        # Validate Stage 01 targets using the exact definition and future window.
        future = pd.concat([growth.shift(-j) for j in range(1,h+1)],axis=1)
        expected = (future.std(axis=1,ddof=0)*np.sqrt(12)).where(future.notna().all(axis=1))
        actual = d[f"ip_volatility_next_{h}m"]
        if not np.allclose(expected,actual,equal_nan=True,rtol=1e-10,atol=1e-10):
            raise ValueError(f"{h}m volatility target does not match future growth observations.")
        if (actual.dropna()<0).any():
            raise ValueError("Negative realized volatility.")
    # Use Stage 06's cluster counts, which were selected on the initial
    # historical data using unsupervised metrics, not forecast outcomes.
    audit = pd.read_csv(TABLES/"prediction_training_audit.csv")
    choices={}
    for h in HORIZONS:
        a=audit.loc[audit.horizon.eq(h)]
        if a.kmeans_k.nunique()!=1 or a.gmm_k.nunique()!=1:
            raise ValueError("Stage 06 must contain fixed initial-training cluster counts.")
        choices[h]=(int(a.kmeans_k.iloc[0]),int(a.gmm_k.iloc[0]))
    return d,choices

def ridge_forecast(train, y, test):
    model=Ridge(alpha=RIDGE_ALPHA,fit_intercept=True).fit(train,y)
    # The target is a nonnegative standard deviation. Clip negative forecasts
    # to zero, record the raw forecast, and evaluate the constrained forecast.
    return float(model.predict(test)[0])

def forecast_horizon(d, choices, h):
    # At origin t, the latest allowed observation is t-1. Past volatility
    # spans h observed growth rates ending t-1; future target spans t+1..t+h.
    x=d[FEATURES].shift(1)
    past_vol=d.industrial_production_mom.rolling(h,min_periods=h).std(ddof=0).shift(1)*np.sqrt(12)
    target=d[f"ip_volatility_next_{h}m"]
    if np.isinf(x.to_numpy()).any() or np.isinf(past_vol).any():
        raise ValueError("Infinite predictors.")
    complete=x.notna().all(axis=1) & past_vol.notna()
    eligible=complete & target.notna()
    origins=d.index[eligible & (d.index>=FIRST_FORECAST)]
    k_km,k_gm=choices[h]
    rows=[];audit=[]
    print(f"{h}m: {len(origins)} test origins; K-means k={k_km}; GMM k={k_gm}",flush=True)
    for count,t in enumerate(origins,1):
        # A training origin tau's target uses observations through tau+h.
        # Require tau+h <= t-1, just as in Stage 06.
        cutoff=t-pd.DateOffset(months=h+1)
        historical=x.loc[:cutoff].dropna()
        train_idx=d.index[eligible & (d.index<=cutoff)]
        train=x.loc[train_idx];test=x.loc[[t]]
        y=target.loc[train_idx].to_numpy(dtype=float)
        if len(y)<60: raise RuntimeError(f"Insufficient training months at {t:%Y-%m}.")
        last_target_end=train_idx.max()+pd.DateOffset(months=h)
        if last_target_end>=t:
            raise AssertionError("Training label extends to forecast origin.")
        scaler=StandardScaler().fit(historical)
        hz=scaler.transform(historical);tz=scaler.transform(train);ez=scaler.transform(test)
        pca=PCA(n_components=.80,svd_solver="full").fit(hz)
        hp=pca.transform(hz);tp=pca.transform(tz);ep=pca.transform(ez)
        km=KMeans(n_clusters=k_km,n_init=20,random_state=SEED).fit(hp)
        gm=GaussianMixture(n_components=k_gm,covariance_type="diag",reg_covar=1e-5,
                           n_init=5,max_iter=500,random_state=SEED).fit(hp)
        if not gm.converged_:
            raise RuntimeError(f"GMM failed to converge at {t:%Y-%m}, {h}m.")
        kd,ke=np.eye(k_km)[km.predict(tp)],np.eye(k_km)[km.predict(ep)]
        gd,ge=gm.predict_proba(tp),gm.predict_proba(ep)
        v_train=past_vol.loc[train_idx].to_numpy().reshape(-1,1)
        v_test=past_vol.loc[[t]].to_numpy().reshape(-1,1)
        vscale=StandardScaler().fit(v_train)
        vz,ve=vscale.transform(v_train),vscale.transform(v_test)
        macro_v=np.column_stack((tz,vz)); macro_ve=np.column_stack((ez,ve))
        sets={
            "volatility_ar":(vz,ve),
            "macro":(tz,ez),
            "kmeans_only":(kd,ke),
            "gmm_only":(gd,ge),
            "macro_kmeans":(np.column_stack((tz,kd)),np.column_stack((ez,ke))),
            "macro_gmm":(np.column_stack((tz,gd)),np.column_stack((ez,ge))),
            "macro_vol":(macro_v,macro_ve),
            "macro_vol_kmeans":(np.column_stack((macro_v,kd)),np.column_stack((macro_ve,ke))),
            "macro_vol_gmm":(np.column_stack((macro_v,gd)),np.column_stack((macro_ve,ge))),
        }
        preds={"historical_mean":float(y.mean()),"volatility_persistence":float(past_vol.loc[t])}
        preds.update({m:ridge_forecast(a,y,b) for m,(a,b) in sets.items()})
        for m in MODELS:
            raw=preds[m]
            rows.append(dict(date=t,horizon=h,model=m,actual=float(target.loc[t]),
                             prediction=max(raw,0.0),raw_prediction=raw,
                             clipped=bool(raw<0),recession_at_origin=int(d.loc[t,"recession"])))
        audit.append(dict(date=t,horizon=h,predictor_month=t-pd.DateOffset(months=1),
                          past_volatility_start=t-pd.DateOffset(months=h),
                          past_volatility_end=t-pd.DateOffset(months=1),
                          training_origin_cutoff=cutoff,last_training_target_end=last_target_end,
                          training_rows=len(y),unsupervised_rows=len(historical),
                          pca_components=pca.n_components_,kmeans_k=k_km,gmm_k=k_gm,
                          gmm_converged=bool(gm.converged_),
                          gmm_hard_clusters_used=len(np.unique(gm.predict(hp)))))
        if count%100==0:print(f"  {count}/{len(origins)} forecast origins completed",flush=True)
    return pd.DataFrame(rows),pd.DataFrame(audit)

def calculate_metrics(g):
    y=g.actual.to_numpy();p=g.prediction.to_numpy()
    return dict(n=len(g),rmse=float(np.sqrt(mean_squared_error(y,p))),
                mae=float(mean_absolute_error(y,p)),
                bias=float(np.mean(p-y)),actual_mean=float(np.mean(y)),
                prediction_mean=float(np.mean(p)),
                correlation=float(np.corrcoef(y,p)[0,1]) if len(y)>1 and np.std(y)>0 and np.std(p)>0 else np.nan,
                n_clipped=int(g.clipped.sum()))

def evaluate(predictions):
    rows=[]; sensitivities=[]
    for h,group in predictions.groupby("horizon",sort=True):
        base=group[group.model.eq("historical_mean")]
        macro=group[group.model.eq("macro")]
        strong=group[group.model.eq("macro_vol")]
        ref_mse=mean_squared_error(base.actual,base.prediction)
        macro_rmse=np.sqrt(mean_squared_error(macro.actual,macro.prediction))
        strong_rmse=np.sqrt(mean_squared_error(strong.actual,strong.prediction))
        for model in MODELS:
            g=group[group.model.eq(model)]
            m=calculate_metrics(g)
            rows.append(dict(horizon=h,model=model,**m,
                             oos_r2_vs_historical_mean=1-m["rmse"]**2/ref_mse,
                             rmse_gain_vs_macro=macro_rmse-m["rmse"],
                             rmse_gain_vs_macro_vol=strong_rmse-m["rmse"]))
        # Re-score original forecasts, do not refit or optimize. The first
        # exclusion removes any forward window intersecting Mar–May 2020.
        start=group.date+pd.DateOffset(months=1)
        end=group.date+pd.DateOffset(months=int(h))
        overlap=(start<=pd.Timestamp("2020-05-01"))&(end>=pd.Timestamp("2020-03-01"))
        filters={"all":pd.Series(True,index=group.index),
                 "exclude_target_overlap_mar_may2020":~overlap,
                 "exclude_origins_2019_2021":~group.date.between("2019-01-01","2021-12-01"),
                 "pre_covid_targets":end<pd.Timestamp("2020-03-01")}
        for label,mask in filters.items():
            subset=group.loc[mask]
            baseline=subset[subset.model.eq("macro_vol")]
            strong_sub_rmse=np.sqrt(mean_squared_error(baseline.actual,baseline.prediction))
            for m,g in subset.groupby("model"):
                stats=calculate_metrics(g)
                sensitivities.append(dict(horizon=h,subset=label,model=m,**stats,
                    rmse_gain_vs_macro_vol=strong_sub_rmse-stats["rmse"]))
    return pd.DataFrame(rows),pd.DataFrame(sensitivities)

def figures(predictions,metrics,sensitivity):
    def save(fig,name):
        fig.tight_layout()
        for ext in ("png","pdf"):
            fig.savefig(FIGURES/f"volatility_{name}.{ext}",dpi=200,bbox_inches="tight")
        plt.close(fig)
    fig,axes=plt.subplots(2,1,figsize=(12,7),sharex=True)
    for ax,h in zip(axes,HORIZONS):
        rows=predictions[predictions.horizon.eq(h)]
        actual=rows[rows.model.eq("historical_mean")]
        ax.plot(actual.date,actual.actual,color="black",lw=1.5,label="Realized future volatility")
        for model in ("volatility_persistence","macro_vol","gmm_only","macro_vol_gmm"):
            g=rows[rows.model.eq(model)]
            ax.plot(g.date,g.prediction,lw=1,alpha=.85,label=DISPLAY[model])
        ax.set(title=f"{h}-month forecast horizon",ylabel="Annualized volatility (%)")
        ax.legend(ncol=2,fontsize=8)
    save(fig,"predictions")
    fig,axes=plt.subplots(1,2,figsize=(12,6),sharey=True)
    for ax,metric in zip(axes,("rmse","mae")):
        w=metrics.pivot(index="model",columns="horizon",values=metric).reindex(MODELS)
        w.index=[DISPLAY[m] for m in w.index]
        w.plot.barh(ax=ax);ax.invert_yaxis();ax.set(title=metric.upper(),ylabel="",
                                                  xlabel="Annualized percentage points")
        ax.legend(title="Months",fontsize=8)
    save(fig,"metrics")
    fig,axes=plt.subplots(1,2,figsize=(12,5),sharey=True)
    for ax,h in zip(axes,HORIZONS):
        s=sensitivity[(sensitivity.horizon.eq(h))&sensitivity.model.isin(
            ["gmm_only","macro_vol","macro_vol_gmm","volatility_persistence"])]
        w=s.pivot(index="subset",columns="model",values="rmse")
        w=w.reindex(["all","exclude_target_overlap_mar_may2020","exclude_origins_2019_2021","pre_covid_targets"])
        w.index=["All","Exclude Mar–May 2020 target overlap","Exclude 2019–2021 origins","Pre-COVID target windows"]
        w.columns=[DISPLAY[c] for c in w.columns];w.plot.barh(ax=ax)
        ax.invert_yaxis();ax.set(title=f"{h} months",xlabel="RMSE (pp)",ylabel="");ax.legend(fontsize=7)
    save(fig,"sensitivity")

def main():
    for folder in (TABLES,FIGURES):folder.mkdir(parents=True,exist_ok=True)
    d,choices=load_data()
    predictions=[];checks=[]
    with threadpool_limits(limits=1):
        for h in HORIZONS:
            p,a=forecast_horizon(d,choices,h)
            predictions.append(p);checks.append(a)
    p=pd.concat(predictions,ignore_index=True);a=pd.concat(checks,ignore_index=True)
    if p.duplicated(["date","horizon","model"]).any() or not p.groupby(["date","horizon"]).model.nunique().eq(len(MODELS)).all():
        raise AssertionError("Models must be compared on the same eligible dates.")
    if not np.isfinite(p.prediction).all() or not p.prediction.ge(0).all():
        raise AssertionError("Invalid volatility prediction.")
    if not (a.last_training_target_end<a.date).all() or not (a.predictor_month<a.date).all():
        raise AssertionError("Chronological audit failed.")
    metrics,sensitivity=evaluate(p)
    for name,data in [("predictions",p),("training_audit",a),("metrics",metrics),
                      ("sensitivity",sensitivity)]:
        data.to_csv(TABLES/f"volatility_{name}.csv",index=False,date_format="%Y-%m-%d")
    report={"target":"Annualized population SD of monthly IP log percentage growth over t+1,...,t+h.",
            "past_volatility":"Same measure on months t-h,...,t-1.",
            "first_forecast":"1990-01-01","horizons_months":list(HORIZONS),
            "ridge_alpha":RIDGE_ALPHA,"initial_only_cluster_counts":choices,
            "pca_variance_threshold":.8,"gmm_covariance":"diag",
            "notes":["All months, including origins in recession, are eligible if features and future volatility are observed.",
                     "One-month predictor lag, strict cutoff for training labels, train-only transformations.",
                     "Negative level forecasts constrained to zero and recorded explicitly.",
                     "Out-of-sample R2 uses the expanding historical mean forecast as reference, not the test-sample mean.",
                     "Primary incremental comparison: macro_vol_gmm and macro_vol_kmeans against macro_vol.",
                     "Latest-vintage FRED data, overlapping target windows, fixed parameters; exploratory pseudo-out-of-sample comparison.",
                     "COVID sensitivity re-scores existing forecasts rather than refitting."],
            "metrics":json.loads(metrics.to_json(orient="records")),
            "sensitivity":json.loads(sensitivity.to_json(orient="records"))}
    (TABLES/"volatility_report.json").write_text(json.dumps(report,indent=2)+"\n")
    figures(p,metrics,sensitivity)
    print(metrics[["horizon","model","n","rmse","mae","oos_r2_vs_historical_mean",
                   "rmse_gain_vs_macro_vol"]].round(4).to_string(index=False))
    print("Stage 08 complete.",flush=True)

if __name__=="__main__":
    main()
