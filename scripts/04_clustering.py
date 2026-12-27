# AI assistance: ChatGPT (OpenAI) assisted with initial code drafts,
# revisions, debugging, and readability. See AI_USAGE.md for details.
"""Stage 04: descriptive clustering.
Full-sample fits are NOT valid forecasting inputs. Refit within training windows.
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
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture
from sklearn.metrics import silhouette_score, davies_bouldin_score, adjusted_rand_score
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
FEATURES = ['inflation_yoy','unemployment','industrial_production_yoy','fed_funds_rate','yield_spread']
SEED = 42

def main():
    tables = ROOT/'output/core/tables'; figures = ROOT/'output/core/figures'
    for p in (tables, figures): p.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(ROOT/'data/processed/macro_monthly.csv',parse_dates=['date']).set_index('date').sort_index()
    if not df.index.equals(pd.date_range('1970-01-01','2025-12-01',freq='MS')): raise ValueError('Unexpected calendar')
    x = df[FEATURES].dropna()
    if not np.isfinite(x.to_numpy()).all() or (x.std()==0).any(): raise ValueError('Invalid features')
    z = StandardScaler().fit_transform(x)
    pca = PCA(svd_solver='full'); scores = pca.fit_transform(z)
    n = int(np.searchsorted(pca.explained_variance_ratio_.cumsum(), .8)+1)
    rows=[]; assignments=pd.DataFrame(index=x.index); profiles=[]; probabilities=pd.DataFrame(index=x.index)
    with threadpool_limits(limits=1):
        for space, X in [('raw',z),('pca',scores[:,:n])]:
            for algorithm in ['kmeans','gmm']:
                for k in range(2,7):
                    name=f'{algorithm}_{space}_k{k}'
                    model = KMeans(n_clusters=k,n_init=30,random_state=SEED) if algorithm=='kmeans' else GaussianMixture(n_components=k,covariance_type='full',reg_covar=1e-5,n_init=10,max_iter=500,random_state=SEED)
                    labels=model.fit_predict(X); counts=np.bincount(labels,minlength=k)
                    valid=len(np.unique(labels))==k
                    row=dict(model=name,algorithm=algorithm,space=space,k=k,silhouette=silhouette_score(X,labels) if valid else np.nan,davies_bouldin=davies_bouldin_score(X,labels) if valid else np.nan,min_cluster_size=int(counts.min()),converged=bool(getattr(model,'converged_',True)),inertia=getattr(model,'inertia_',np.nan),bic=model.bic(X) if algorithm=='gmm' else np.nan,aic=model.aic(X) if algorithm=='gmm' else np.nan)
                    # Initialization sensitivity, not a temporal or sampling stability test.
                    alt=KMeans(n_clusters=k,n_init=30,random_state=SEED+1) if algorithm=='kmeans' else GaussianMixture(n_components=k,covariance_type='full',reg_covar=1e-5,n_init=10,max_iter=500,random_state=SEED+1)
                    row['seed_ari']=adjusted_rand_score(labels,alt.fit_predict(X)); rows.append(row)
                    assignments[name]=labels
                    if algorithm=='gmm':
                        for j, p in enumerate(model.predict_proba(X).T): probabilities[f'{name}_p{j}']=p
                    for j in range(k):
                        subset=x.iloc[labels==j]; profiles.append(dict(model=name,cluster=j,months=len(subset),recession_share=df.loc[subset.index,'recession'].mean(),**subset.mean().to_dict()))
    metrics=pd.DataFrame(rows); metrics.to_csv(tables/'clustering_metrics.csv',index=False)
    assignments.to_csv(tables/'clustering_assignments.csv'); probabilities.to_csv(tables/'clustering_probabilities.csv'); pd.DataFrame(profiles).to_csv(tables/'clustering_profiles.csv',index=False)
    # Compare algorithms and representations at identical k; ARI ignores label numbering.
    agreement=[]
    for k in range(2,7):
        names=[c for c in assignments if c.endswith(f'_k{k}')]
        for i,a in enumerate(names):
            for b in names[i+1:]: agreement.append(dict(k=k,model_a=a,model_b=b,ari=adjusted_rand_score(assignments[a],assignments[b])))
    pd.DataFrame(agreement).to_csv(tables/'clustering_agreement.csv',index=False)
    candidates=[]
    for (algorithm,space), group in metrics.groupby(['algorithm','space']):
        eligible=group[group.converged & group.silhouette.notna()]
        if eligible.empty: continue
        criterion='silhouette' if algorithm=='kmeans' else 'bic'
        best=eligible.loc[eligible[criterion].idxmax() if algorithm=='kmeans' else eligible[criterion].idxmin()]
        candidates.append(dict(model=best.model,criterion=criterion,k=int(best.k),min_cluster_size=int(best.min_cluster_size),silhouette=float(best.silhouette),seed_ari=float(best.seed_ari)))
    report=dict(complete_rows=len(x),pca_components=n,candidates=candidates,note='Provisional candidates only. BIC comparisons within the same feature space; silhouette is geometry-dependent. Recession status used only for descriptive profiles, never fitting. Full-sample fits not for forecasts.')
    (tables/'clustering_report.json').write_text(json.dumps(report,indent=2)+'\n')
    def save(fig,name):
        fig.tight_layout()
        for ext in ['png','pdf']: fig.savefig(figures/f'clustering_{name}.{ext}',dpi=180,bbox_inches='tight')
        plt.close(fig)
    fig,axes=plt.subplots(2,2,figsize=(10,7))
    for ax,metric in zip(axes.flat,['silhouette','davies_bouldin','inertia','bic']):
        for (algorithm,space),g in metrics.groupby(['algorithm','space']):
            if g[metric].notna().any(): ax.plot(g.k,g[metric],marker='o',label=f'{algorithm} {space}')
        ax.set(xlabel='Clusters',ylabel=metric,xticks=range(2,7)); ax.legend(fontsize=8)
    save(fig,'selection')
    fig,axes=plt.subplots(2,2,figsize=(10,8))
    for ax,c in zip(axes.flat,candidates):
        ax.scatter(scores[:,0],scores[:,1],c=assignments[c['model']],cmap='tab10',s=12,alpha=.7); ax.set(title=c['model'],xlabel='PC1',ylabel='PC2')
    save(fig,'candidate_scatter')
    print(metrics.round(3).to_string(index=False)); print(json.dumps(report,indent=2))

if __name__=='__main__': main()
