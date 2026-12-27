# AI assistance: ChatGPT (OpenAI) assisted with initial code drafts,
# revisions, debugging, and readability. See AI_USAGE.md for details.
"""Generate manuscript table fragments and copy archived figures.
No external code snippets used.
Reads only existing project output, never raw data or fitted estimators.
Run: python scripts/15_generate_paper_tables.py
"""
import argparse
from pathlib import Path
import shutil
import pandas as pd

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[1])
    p.add_argument('--report-dir', type=Path, default=Path(__file__).resolve().parents[1]/'report')
    a = p.parse_args()
    o = a.root / 'output' / 'extension'
    r = a.report_dir
    (r/'tables').mkdir(parents=True, exist_ok=True)
    (r/'figures').mkdir(parents=True, exist_ok=True)
    def read(rel): return pd.read_csv(o/rel)
    def one(df, **filters):
        for k,v in filters.items(): df=df[df[k]==v]
        if len(df)!=1: raise ValueError(f'Expected unique row for {filters}, got {len(df)}')
        return df.iloc[0]
    def tab(name, caption, alignment, headers, rows, note=None):
        bs=chr(92)
        lines=[r'\begin{table}[tbp]',r'\caption{'+caption+'}',r'\label{tab:'+name+'}',r'\centering',r'\small',r'\setlength{\tabcolsep}{4pt}',r'\begin{tabular}{'+alignment+'}',r'\toprule',' & '.join(headers)+' '+bs*2,r'\midrule']
        lines+=[' & '.join(map(str,row))+' '+bs*2 for row in rows]
        lines += [r'\bottomrule',r'\end{tabular}']
        if note: lines += [r'\par\smallskip\parbox{0.97\linewidth}{\footnotesize '+note+'}']
        lines += [r'\end{table}','']
        (r/'tables'/f'{name}.tex').write_text('\n'.join(lines), encoding='utf-8')
    f=lambda x,n=4: f'{x:.{n}f}'
    d=read('stage13_descriptive_regimes.csv')
    rows=[]
    for _,v in d.sort_values('cluster').iterrows():
        rows.append([v.economic_label,str(v.months)]+[f(v[c],2) for c in ('inflation_yoy','unemployment','industrial_production_yoy','fed_funds_rate','yield_spread')]+[f(100*v.recession_share,1)])
    tab('regimes','Full-sample six-cluster k-means profiles (PCA space).','lrrrrrrr',['Regime','Months','CPI','U','IP','FFR','Spread','Rec.'],rows,'CPI and IP are year-on-year growth (percent); U and FFR are percent; spread is percentage points; Rec. is the percent of months classified as recession by USREC. Labels are interpretive.')
    models=[('historical_frequency','Historical frequency'),('yield_spread_logit','Yield-spread logit'),('macro_logit','Raw macro (8)'),('gmm_only','Static GMM'),('gmm_dynamic','Dynamic GMM'),('gmm_dynamic_state','Dynamic + state')]
    d=read('stage13_main_recession_results.csv')
    rows=[[label]+[f(one(d,model=m,horizon=h)[c]) for h in (6,12) for c in ('brier','roc_auc','average_precision')] for m,label in models]
    tab('main','Matched all-origin recession forecasts: momentum feature set (Stage 11).','lrrrrrr',['Model','BS (6)','AUC (6)','AP (6)','BS (12)','AUC (12)','AP (12)'],rows,'BS: Brier score (lower is better). AUC: ROC area; AP: average precision (higher is better). Six months: 426 forecasts, 24 positive. Twelve months: 420 forecasts, 43 positive.')
    d=read('stage13_stage10_full_results.csv')
    rows=[[label]+[f(one(d,model='gmm_only',feature_set=m,horizon=h)[c]) for h in (6,12) for c in ('brier','roc_auc','average_precision')] for m,label in [('original_5','Original 5'),('momentum_8','Momentum 8'),('macro_financial_10','Macro-financial 10')]]
    tab('features','Static mixture forecasts under alternative input sets (Stage 10).','lrrrrrr',['Inputs','BS (6)','AUC (6)','AP (6)','BS (12)','AUC (12)','AP (12)'],rows,'All three feature sets are evaluated on identical dates; Stage 10 differs slightly from the dynamic-stage training mask.')
    d=read('stage14_metrics.csv')
    models=[('historical_frequency','Historical frequency'),('yield_only','Yield only'),('yield_policy','Yield + policy rate'),('gmm_nonpolicy_static','Nonpolicy GMM only'),('yield_policy_gmm','Yield + policy + GMM'),('yield_policy_gmm_dynamic','Yield + policy + dynamic GMM'),('yield_policy_momentum','Rate + raw momentum'),('yield_policy_momentum_gmm','Rate + momentum + GMM')]
    rows=[[label]+[f(one(d,scenario='expanding_k4',horizon=h,model=m)[c]) for h in (6,12) for c in ('brier','roc_auc')] for m,label in models]
    tab('incremental','Incremental forecasting exercise: rate variables outside the regime representation.','lrrrr',['Model','BS (6)','AUC (6)','BS (12)','AUC (12)'],rows,'All models use the same Stage 14 expanding-window, four-cluster design and identical labelled training and test dates.')
    d=read('stage14_bootstrap_intervals.csv')
    rows=[]
    for sc,l in [('expanding_k4','Expanding, 4'),('rolling20_k4','Rolling 20 years, 4'),('expanding_k3','Expanding, 3'),('expanding_k5','Expanding, 5')]:
        row=[l]
        for h in (6,12):
            z=one(d,scenario=sc,horizon=h,baseline='yield_policy',alternative='yield_policy_gmm',loss='brier',block_months=2*h)
            row += [f(z.mean_gain,5),f'[{f(z.ci_low,5)}, {f(z.ci_high,5)}]']
        rows.append(row)
    tab('robust','Paired Brier gains from adding nonpolicy mixture probabilities to rate benchmark.','lrrrr',['Design',r'$\Delta$ (6)','95\\% interval (6)',r'$\Delta$ (12)','95\\% interval (12)'],rows,'Positive gain means lower Brier loss with the GMM. Circular blocks of length twice the horizon, 5,000 draws; marginal intervals conditional on the fitted forecasts.')
    d=read('stage13_volatility_results.csv')
    rows=[[label]+[f(one(d,model=m,horizon=h)[c],3) for h in (6,12) for c in ('rmse','mae')] for m,label in [('historical_mean','Historical mean'),('volatility_ar','Volatility AR'),('kmeans_only','K-means only'),('gmm_only','GMM only'),('macro_vol','Macro + past volatility'),('macro_vol_kmeans','Macro + volatility + k-means'),('macro_vol_gmm','Macro + volatility + GMM')]]
    tab('volatility','Industrial-production volatility forecasts (annualized percentage points).','lrrrr',['Model','RMSE (6)','MAE (6)','RMSE (12)','MAE (12)'],rows,'Models are compared on the same calendar forecast dates within each horizon. Lower scores are better.')
    for file in ('fig02_regime_profiles.pdf','fig05_case_studies_12m.pdf','fig06_uncertainty.pdf'):
        shutil.copy2(o/file,r/'figures'/file)
if __name__=='__main__': main()
