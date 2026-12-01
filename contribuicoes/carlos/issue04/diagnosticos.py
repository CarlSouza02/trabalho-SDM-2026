import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.diagnostic import acorr_ljungbox, normal_ad
from statsmodels.graphics.tsaplots import plot_acf
import matplotlib.pyplot as plt
from pathlib import Path

def ad_uniform(u):
    u=np.sort(np.asarray(u)); n=len(u)
    # endpoints imply infinite statistic; do not silently clip
    if np.any((u<=0)|(u>=1)): return np.inf
    i=np.arange(1,n+1)
    return -n-np.sum((2*i-1)*(np.log(u)+np.log1p(-u[::-1])))/n

def diagnostics(fit, seed=2026, B=1999, lags=(7,14,28), threshold=3.5):
    fit.validate()
    standardized = (fit.observed.to_numpy()-fit.mean)/np.sqrt(fit.variance)
    u = np.asarray(fit.pit, dtype=float)

    if not np.isfinite(u).all() or np.any((u < 0) | (u > 1)):
        raise ValueError("Invalid PIT values")

    eps = np.finfo(float).eps
    z = stats.norm.ppf(np.clip(u, eps, 1-eps))
    rows=[]
    def add(name,s,p): rows.append(dict(test=name,statistic=s,p_value=p))
    jb=stats.jarque_bera(z); add('JB: normalidade de z',jb.statistic,jb.pvalue)
    a,p=normal_ad(z); add('AD: normalidade de z',a,p)
    a=ad_uniform(u); rng=np.random.default_rng(seed)
    exceed=sum(ad_uniform(rng.random(len(u)))>=a for _ in range(B)); add('AD: PIT uniforme (MC iid)',a,(1+exceed)/(B+1))
    for name,v in [('z',z),('z²',z*z),('PIT',u),('PIT² centrado',(u-.5)**2)]:
        for lag,row in acorr_ljungbox(v,lags=[l for l in lags if l<len(v)],return_df=True).iterrows(): add(f'LB {name}, lag={lag}',row.lb_stat,row.lb_pvalue)
    series=pd.DataFrame({'y':fit.observed,'mu':fit.mean,'variance':fit.variance,'z':z,'standardized_residual':standardized,'pit':u},index=fit.observed.index)
    out=series.loc[np.abs(z)>threshold].copy()
    summary=pd.DataFrame({'n':[len(u)],'pit_mean':[u.mean()],'pit_variance':[u.var(ddof=1)],'outliers':[len(out)],'threshold':[threshold],'pit_endpoints':[int(np.sum((u == 0) | (u == 1)))]})
    return pd.DataFrame(rows),series,out,summary

def export(fit, folder, **kwargs):
    folder=Path(folder); folder.mkdir(parents=True,exist_ok=True)
    tests,s,out,summary=diagnostics(fit,**kwargs)
    for name,df in [('tests',tests),('series',s),('outliers',out),('summary',summary)]: df.to_csv(folder/f'{name}.csv',index=name in ('series','outliers'))
    fig,ax=plt.subplots(3,2,figsize=(12,10),layout='constrained')
    ax[0,0].plot(s.index,s.z,lw=.7); ax[0,0].set_title('Resíduos quantílicos'); ax[0,0].tick_params(axis='x',rotation=30)
    ax[0,1].hist(s.z,bins=30,density=True); ax[0,1].set_title('Histograma de resíduos')
    stats.probplot(s.z,dist='norm',plot=ax[1,0]); ax[1,0].set_title('QQ-plot normal (referência)')
    plot_acf(s.z,lags=28,ax=ax[1,1],title='FAC de z'); plot_acf(s.z**2,lags=28,ax=ax[2,0],title='FAC de z²')
    ax[2,1].hist(s.pit,bins=np.linspace(0,1,11),density=True); ax[2,1].axhline(1,ls='--'); ax[2,1].set_title('PIT: referência uniforme')
    fig.suptitle(f'Diagnósticos: {fit.distribution}'); fig.savefig(folder/'diagnosticos.pdf',bbox_inches='tight'); fig.savefig(folder/'diagnosticos.png',dpi=180,bbox_inches='tight'); plt.close(fig)
    fig,ax=plt.subplots(2,1,figsize=(9,6),layout='constrained'); plot_acf(s.pit,lags=28,ax=ax[0],title='FAC PIT'); plot_acf((s.pit-.5)**2,lags=28,ax=ax[1],title='FAC PIT² centrado'); fig.savefig(folder/'pit_dependencia.pdf'); plt.close(fig)
    return tests,summary

def compare_intervention(adapter, original, adjusted, folder):
    # compare on identical original observations, not on artificially cleaned targets
    if not original.index.equals(adjusted.index): raise ValueError('Same dates required')
    before=adapter.fit(original); after=adapter.fit(adjusted)
    # adapter must evaluate original outcomes under the adjusted fit
    if not hasattr(adapter,'evaluate'): raise NotImplementedError('Adapter.evaluate(fit, original) required for comparable diagnostics')
    after=adapter.evaluate(after,original)
    if not after.observed.equals(original): raise ValueError('Evaluate on original outcomes')
    a,_=export(before,Path(folder)/'before'); b,_=export(after,Path(folder)/'after'); result=a.merge(b,on='test',suffixes=('_before','_after')); result.to_csv(Path(folder)/'comparison.csv',index=False); return result
