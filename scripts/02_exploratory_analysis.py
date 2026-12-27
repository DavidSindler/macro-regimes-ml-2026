# AI assistance: ChatGPT (OpenAI) assisted with initial code drafts,
# revisions, debugging, and readability. See AI_USAGE.md for details.
"""Stage 02: descriptive analysis only.
Run from the project root: python scripts/02_exploratory_analysis.py
Full-sample descriptive statistics must not be used to fit forecasting models.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

ROOT = Path(__file__).resolve().parents[1]
FEATURES = ['inflation_yoy','unemployment','industrial_production_yoy','fed_funds_rate','yield_spread']
LABELS = ['CPI inflation (%)','Unemployment (%)','Industrial production growth (%)','Federal funds rate (%)','10y–3m spread (pp)']
HORIZONS = [6,12]

def main():
    figures = ROOT / 'output/core/figures'
    tables = ROOT / 'output/core/tables'
    for folder in (figures,tables): folder.mkdir(parents=True,exist_ok=True)
    df = pd.read_csv(ROOT / 'data/processed/macro_monthly.csv', parse_dates=['date']).set_index('date').sort_index()
    assert df.index.equals(pd.date_range('1970-01-01','2025-12-01',freq='MS')), 'Unexpected monthly calendar'
    assert df.recession.isin([0,1]).all()
    complete = df[FEATURES].dropna()
    assert np.isfinite(complete.to_numpy()).all()
    onset = df.recession.eq(1) & df.recession.shift().eq(0)
    # The first sample month may have a transition from the pre-sample month.
    onset.iloc[0] = bool(df.recession_onset.iloc[0] == 1)
    assert onset.equals(df.recession_onset.eq(1)), 'Onset mismatch'
    target_rows=[]
    for h in HORIZONS:
        future = pd.concat([onset.shift(-j) for j in range(1,h+1)],axis=1)
        expected = future.max(axis=1).astype(float).where(future.notna().all(axis=1) & df.recession.eq(0))
        actual = df[f'recession_next_{h}m']
        assert np.allclose(expected,actual,equal_nan=True), f'Target mismatch: {h} months'
        eligible = actual.loc[complete.index].dropna()
        target_rows.append({'horizon_months':h,'eligible':len(eligible),'positive':int(eligible.sum()),'negative':int((eligible==0).sum()),'positive_share':float(eligible.mean())})
    stats = df[FEATURES].describe().T
    stats['missing'] = df[FEATURES].isna().sum()
    stats.to_csv(tables/'eda_descriptive_statistics.csv')
    complete.corr().to_csv(tables/'eda_correlation.csv')
    pd.DataFrame(target_rows).to_csv(tables/'eda_target_balance.csv',index=False)
    df.groupby('recession')[FEATURES].agg(['count','mean','std']).to_csv(tables/'eda_recession_comparison.csv')
    df[FEATURES].isna().sum().rename('missing').to_csv(tables/'eda_missing_values.csv')
    sns.set_theme(style='whitegrid',context='paper')
    def save(fig,name):
        fig.tight_layout()
        for ext in ['png','pdf']: fig.savefig(figures/f'eda_{name}.{ext}',dpi=220,bbox_inches='tight')
        plt.close(fig)
    fig,axes=plt.subplots(5,1,figsize=(10,10),sharex=True)
    for ax,col,label in zip(axes,FEATURES,LABELS):
        ax.plot(df.index,df[col],lw=1.2)
        for date in df.index[df.recession.eq(1)]:
            ax.axvspan(date,date+pd.offsets.MonthBegin(1),color='gray',alpha=.16,lw=0)
        ax.axhline(0,color='gray',lw=.5)
        ax.set_ylabel(label)
    axes[0].set_title('US macroeconomic indicators, 1970–2025 (gray: recession)')
    save(fig,'time_series')
    fig,axes=plt.subplots(3,2,figsize=(10,8))
    for ax,col,label in zip(axes.flat,FEATURES,LABELS):
        ax.hist(df[col].dropna(),bins=25,edgecolor='white')
        ax.set_xlabel(label)
    axes.flat[-1].set_visible(False)
    save(fig,'distributions')
    fig,ax=plt.subplots(figsize=(8,6))
    corr=complete.corr(); corr.index=LABELS; corr.columns=LABELS
    sns.heatmap(corr,annot=True,fmt='.2f',vmin=-1,vmax=1,cmap='vlag',square=True,ax=ax)
    ax.set_title('Pearson correlations (complete cases)')
    save(fig,'correlation')
    fig,axes=plt.subplots(3,2,figsize=(10,8))
    for ax,col,label in zip(axes.flat,FEATURES,LABELS):
        ax.boxplot([df.loc[df.recession.eq(r),col].dropna() for r in [0,1]],positions=[0,1])
        ax.set_xticks([0,1],['Expansion','Recession']); ax.set_xlabel(''); ax.set_ylabel(label)
    axes.flat[-1].set_visible(False)
    save(fig,'recession_comparison')
    fig,ax=plt.subplots(figsize=(6,4))
    balance=pd.DataFrame(target_rows).set_index('horizon_months')[['negative','positive']]
    balance.plot.bar(stacked=True,ax=ax,rot=0)
    ax.set(xlabel='Forecast horizon (months)',ylabel='Eligible observations',title='Recession-onset target balance')
    save(fig,'target_balance')
    report={'months':len(df),'complete_feature_months':len(complete),'missing_feature_dates':{c:df.index[df[c].isna()].strftime('%Y-%m-%d').tolist() for c in FEATURES},'recession_months':int(df.recession.sum()),'onset_dates':df.index[onset].strftime('%Y-%m-%d').tolist(),'targets':target_rows,'correlations':complete.corr().to_dict(),'main_spread':'GS10 minus TB3MS','alternative_spread_complete_months':int(df.yield_spread_10y2y.notna().sum()),'note':'Full-sample descriptive analysis only; no model fitting or imputation.'}
    (tables/'eda_report.json').write_text(json.dumps(report,indent=2))
    print(stats.round(3).to_string()); print(pd.DataFrame(target_rows).to_string(index=False)); print('Stage 02 complete:',figures,tables)

if __name__ == '__main__':
    main()
