# AI assistance: ChatGPT (OpenAI) assisted with initial code drafts,
# revisions, debugging, and readability. See AI_USAGE.md for details.
"""Descriptive regime dynamics.
Full-sample assignments are not valid inputs for out-of-sample forecasts.
"""
from pathlib import Path
import json
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1]
T=ROOT/'output/core/tables'; F=ROOT/'output/core/figures'
MODELS=['kmeans_pca_k6','kmeans_pca_k4','kmeans_raw_k6','gmm_raw_k6','gmm_pca_k6']
NAMES=['Normal conditions','Inflationary tightening','Inflationary contraction','Accommodative conditions','Low-inflation contraction','Strong growth']
def main():
    F.mkdir(parents=True,exist_ok=True)
    d=pd.read_csv(ROOT/'data/processed/macro_monthly.csv',parse_dates=['date']).set_index('date').sort_index()
    a=pd.read_csv(T/'clustering_assignments.csv',parse_dates=['date']).set_index('date').sort_index()
    if not d.index.is_unique or not a.index.is_unique or not a.index.equals(d.index[d.features_complete]):
        raise ValueError('Assignment dates do not match complete feature months')
    a=a.reindex(d.index)
    transitions=[]; runs=[]; decades=[]; episodes=[]; summary=[]
    for m in MODELS:
        s=a[m]; k=int(m.split('k')[-1]); ids=list(range(k))
        if set(s.dropna().unique())!=set(ids): raise ValueError(m+' unexpected labels')
        valid=s.notna() & s.shift().notna()
        counts=pd.crosstab(s.shift()[valid],s[valid]).reindex(index=ids,columns=ids,fill_value=0)
        probs=counts.div(counts.sum(axis=1).replace(0,np.nan),axis=0)
        for i in ids:
            for j in ids: transitions.append(dict(model=m,origin=i,destination=j,count=int(counts.loc[i,j]),probability=probs.loc[i,j]))
        groups=(s.ne(s.shift()) | s.isna()).cumsum()
        for _,r in s.dropna().groupby(groups):
            runs.append(dict(model=m,cluster=int(r.iloc[0]),start=str(r.index[0].date()),end=str(r.index[-1].date()),months=len(r)))
        for decade,g in s.groupby(s.index.year//10*10):
            for i in ids: decades.append(dict(model=m,decade=int(decade),cluster=i,months=int(g.eq(i).sum()),share=float(g.eq(i).sum()/g.notna().sum())))
        for date in d.index[d.recession_onset.eq(1)]:
            for lag in [-12,-6,-3,-1,0,1,3,6,12]:
                t=date+pd.DateOffset(months=lag)
                if t in s.index: episodes.append(dict(model=m,onset=str(date.date()),relative_month=lag,date=str(t.date()),cluster=s.loc[t]))
        summary.append(dict(model=m,adjacent_pairs=int(valid.sum()),switches=int((s[valid]!=s.shift()[valid]).sum()),persistence=float(np.trace(counts)/counts.values.sum())))
    for name,rows in [('transitions',transitions),('spells',runs),('decades',decades),('episodes',episodes),('summary',summary)]:
        pd.DataFrame(rows).to_csv(T/f'regime_{name}.csv',index=False)
    pd.DataFrame(runs).groupby(['model','cluster']).months.agg(['count','mean','median','max']).to_csv(T/'regime_duration.csv')
    def save(fig,name):
        fig.tight_layout()
        for ext in ['png','pdf']: fig.savefig(F/f'regime_{name}.{ext}',dpi=200,bbox_inches='tight')
        plt.close(fig)
    m=MODELS[0]; s=a[m]
    fig,ax=plt.subplots(figsize=(13,4))
    for i in range(6):
        ix=s.index[s.eq(i)]; ax.scatter(ix,np.full(len(ix),i),s=9,label=NAMES[i])
    for t in d.index[d.recession.eq(1)]: ax.axvspan(t,t+pd.offsets.MonthBegin(),alpha=.12,color='gray',lw=0)
    ax.set_yticks(range(6),NAMES); ax.set_title('Monthly regimes (gray: recession)'); save(fig,'timeline')
    p=pd.DataFrame(transitions); mat=p[p.model.eq(m)].pivot(index='origin',columns='destination',values='probability')
    fig,ax=plt.subplots(figsize=(7,6)); im=ax.imshow(mat,vmin=0,vmax=1,cmap='Blues'); fig.colorbar(im,ax=ax)
    for i in range(6):
        for j in range(6): ax.text(j,i,f'{mat.iloc[i,j]:.2f}',ha='center',va='center',color='white' if mat.iloc[i,j]>.6 else 'black')
    ax.set(xlabel='Next regime',ylabel='Current regime',title='One-month transition probabilities'); ax.set_xticks(range(6)); ax.set_yticks(range(6)); save(fig,'transitions')
    dec=pd.DataFrame(decades); wide=dec[dec.model.eq(m)].pivot(index='decade',columns='cluster',values='share'); wide.columns=NAMES
    fig,ax=plt.subplots(figsize=(10,5)); wide.plot.bar(stacked=True,ax=ax); ax.set(ylabel='Share of complete months',title='Regime composition by decade'); ax.legend(loc='center left',bbox_to_anchor=(1,0.5)); save(fig,'decades')
    (T/'regime_report.json').write_text(json.dumps({'models':summary,'main_model':m,'labels':dict(enumerate(NAMES)),'note':'Labels based on uploaded stage 04 profiles; verify after any refit. Missing months break spells and transitions. Full-sample descriptive only.'},indent=2))
    print(pd.DataFrame(summary).to_string(index=False))
if __name__=='__main__': main()
