# AI assistance: ChatGPT (OpenAI) assisted with initial code drafts,
# revisions, debugging, and readability. See AI_USAGE.md for details.
"""Stage 03: descriptive PCA.
Full-sample PCA is descriptive only; refit all transforms inside forecast training windows.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

ROOT = Path(__file__).resolve().parents[1]
FEATURES = ['inflation_yoy','unemployment','industrial_production_yoy','fed_funds_rate','yield_spread']
LABELS = ['Inflation','Unemployment','IP growth','Fed funds','Yield spread']

def main():
    tables = ROOT/'output/core/tables'; figures = ROOT/'output/core/figures'
    for p in (tables, figures): p.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(ROOT/'data/processed/macro_monthly.csv', parse_dates=['date']).set_index('date').sort_index()
    if not df.index.equals(pd.date_range('1970-01-01','2025-12-01',freq='MS')):
        raise ValueError('Unexpected monthly calendar')
    x = df[FEATURES].dropna()
    if not np.isfinite(x.to_numpy()).all() or (x.std()==0).any(): raise ValueError('Invalid features')
    scaler = StandardScaler(); z = scaler.fit_transform(x)
    model = PCA(svd_solver='full'); scores = model.fit_transform(z)
    # Fix arbitrary signs by making the largest absolute coefficient positive.
    signs = np.sign(model.components_[np.arange(len(FEATURES)),np.abs(model.components_).argmax(axis=1)])
    components = model.components_ * signs[:,None]; scores *= signs
    pcs = [f'PC{i+1}' for i in range(len(FEATURES))]
    ratio = model.explained_variance_ratio_; cumulative = ratio.cumsum()
    k = int(np.searchsorted(cumulative,.8)+1)
    variance = pd.DataFrame({'eigenvalue':model.explained_variance_,'explained_ratio':ratio,'cumulative_ratio':cumulative},index=pcs)
    weights = pd.DataFrame(components.T,index=FEATURES,columns=pcs)
    score_df = pd.DataFrame(scores,index=x.index,columns=pcs)
    loadings = pd.DataFrame(np.corrcoef(z.T,scores.T)[:5,5:],index=FEATURES,columns=pcs)
    variance.to_csv(tables/'pca_variance.csv'); weights.to_csv(tables/'pca_weights.csv'); loadings.to_csv(tables/'pca_loadings.csv')
    score_df.to_csv(tables/'pca_scores.csv'); pd.DataFrame({'mean':scaler.mean_,'scale':scaler.scale_},index=FEATURES).to_csv(tables/'pca_scaling.csv')
    def save(fig,name):
        fig.tight_layout()
        for ext in ('png','pdf'): fig.savefig(figures/f'pca_{name}.{ext}',dpi=180,bbox_inches='tight')
        plt.close(fig)
    fig,ax=plt.subplots(figsize=(7,4)); ax.bar(pcs,ratio*100,label='Individual'); ax.plot(pcs,cumulative*100,'o-',label='Cumulative'); ax.axhline(80,ls='--',color='gray'); ax.set(ylabel='Explained variance (%)',ylim=(0,105)); ax.legend(); save(fig,'scree')
    fig,ax=plt.subplots(figsize=(8,4)); im=ax.imshow(loadings,cmap='RdBu_r',vmin=-1,vmax=1); ax.set_xticks(range(5),pcs); ax.set_yticks(range(5),LABELS)
    for i in range(5):
        for j in range(5): ax.text(j,i,f'{loadings.iloc[i,j]:.2f}',ha='center',va='center',color='white' if abs(loadings.iloc[i,j])>.65 else 'black')
    fig.colorbar(im,ax=ax,label='Feature–component correlation'); save(fig,'loadings')
    fig,ax=plt.subplots(figsize=(7,5)); recession=df.loc[x.index,'recession']
    for r,label in [(0,'Expansion'),(1,'Recession')]:
        mask=recession.eq(r); ax.scatter(scores[mask,0],scores[mask,1],s=15,alpha=.65,label=label)
    ax.set(xlabel=f'PC1 ({ratio[0]:.1%})',ylabel=f'PC2 ({ratio[1]:.1%})'); ax.legend(); save(fig,'scatter')
    fig,axes=plt.subplots(k,1,figsize=(10,2.4*k),sharex=True,squeeze=False)
    for i,ax in enumerate(axes[:,0]):
        ax.plot(df.index,score_df[pcs[i]].reindex(df.index),lw=1); ax.set_ylabel(pcs[i]); ax.axhline(0,color='gray',lw=.5)
        for date in df.index[df.recession.eq(1)]: ax.axvspan(date,date+pd.offsets.MonthBegin(1),color='gray',alpha=.15,lw=0)
    save(fig,'timeline')
    report={'sample_start':str(df.index.min().date()),'sample_end':str(df.index.max().date()),'complete_rows':len(x),'explained_variance_ratio':dict(zip(pcs,ratio.tolist())),'cumulative_ratio':dict(zip(pcs,cumulative.tolist())),'components_for_80_percent':k,'note':'Descriptive full-sample PCA only; do not reuse fitted scaling or scores for forecasting. Component signs are arbitrary; largest absolute weight set positive.'}
    (tables/'pca_report.json').write_text(json.dumps(report,indent=2)+'\n'); print(variance.round(4)); print(loadings.round(3)); print(json.dumps(report,indent=2))

if __name__=='__main__': main()
