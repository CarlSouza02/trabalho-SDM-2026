"""Rolling-origin evaluation. The adapter must update state without refitting."""
from typing import Protocol
import numpy as np
import pandas as pd
from gas_interface import GASFit

class ForecastAdapter(Protocol):
    def fit(self, y: pd.Series) -> GASFit: ...
    def simulate(self, fit: GASFit, future_dates: pd.DatetimeIndex, n_paths: int, rng: np.random.Generator) -> np.ndarray: ...
    def advance(self, fit: GASFit, date: pd.Timestamp, observed: float) -> GASFit: ...

class WeeklyDemo:
    """PROVISIONAL test adapter, not GAS. Seasonal random walk with Gaussian innovations."""
    def fit(self,y):
        from scipy.stats import norm
        mu=y.shift(7).iloc[7:]; obs=y.iloc[7:]; e=obs-mu
        sigma=float(np.sqrt(np.mean(e**2)))
        if sigma<=0: raise ValueError('zero innovation scale')
        return GASFit(obs,mu.to_numpy(),np.full(len(obs),sigma**2),norm.cdf(e/sigma),{'sigma':sigma},float(norm.logpdf(e,scale=sigma).sum()),y.iloc[-7:].to_numpy().copy(),'DEMO_WEEKLY_NORMAL').validate()
    def simulate(self,fit,future_dates,n_paths,rng):
        state=np.tile(fit.final_state,(n_paths,1)); out=np.empty((n_paths,len(future_dates)))
        for j in range(len(future_dates)):
            out[:,j]=state[:,0]+rng.normal(0,fit.parameters['sigma'],n_paths)
            state=np.column_stack([state[:,1:],out[:,j]])
        return out
    def advance(self,fit,date,observed):
        from dataclasses import replace
        return replace(fit,final_state=np.r_[fit.final_state[1:],observed])

def load_ons(path):
    df=pd.read_excel(path,sheet_name='Serie_SIN')
    y=pd.Series(df.carga_sin_mwmed.to_numpy(dtype=float),index=pd.DatetimeIndex(pd.to_datetime(df.data)),name='MWmed').sort_index()
    if not y.index.is_unique or not y.index.equals(pd.date_range(y.index[0],y.index[-1])) or not np.isfinite(y).all(): raise ValueError('Invalid daily series')
    return y

def run(y,adapter,horizons=(1,7,14),n_paths=1000,seed=2026):
    import time
    if n_paths<2 or not horizons or min(horizons)<1: raise ValueError('invalid simulation configuration')
    rng=np.random.default_rng(seed); rows=[]; meta=[]
    for name,start,end in [('Teste 1','2023-01-01','2024-12-31'),('Teste 2','2025-01-01','2026-12-31')]:
        train=y.loc[:pd.Timestamp(start)-pd.Timedelta(days=1)]; test=y.loc[start:end]
        if not len(test) or len(train)<8: raise ValueError('empty split')
        tick=time.perf_counter(); fit=adapter.fit(train.copy()); fit.validate()
        scale=float(train.diff(7).abs().dropna().mean())
        if scale<=0: raise ValueError('zero MASE denominator')
        origin=train.index[-1]
        for i,date in enumerate(test.index):
            k=min(max(horizons),len(test)-i); future=test.index[i:i+k]
            paths=np.asarray(adapter.simulate(fit,future,n_paths,rng))
            if paths.shape!=(n_paths,k) or not np.isfinite(paths).all(): raise ValueError('invalid simulated paths')
            for h in horizons:
                if h>k: continue
                x=paths[:,h-1]; actual=float(test.iloc[i+h-1]); q=np.quantile(x,[.05,.5,.95]); xs=np.sort(x)
                crps=np.mean(abs(x-actual))-np.dot(2*np.arange(1,n_paths+1)-n_paths-1,xs)/n_paths**2
                rows.append(dict(test=name,origin=origin,target=future[h-1],horizon=h,actual=actual,mean=x.mean(),median=q[1],lo90=q[0],hi90=q[2],crps=crps,mase_scale=scale))
            fit=adapter.advance(fit,date,float(test.iloc[i])); origin=date
        meta.append(dict(test=name,train_start=train.index[0],train_end=train.index[-1],test_end=test.index[-1],seed=seed,n_paths=n_paths,seconds=time.perf_counter()-tick,distribution=fit.distribution))
    return pd.DataFrame(rows),pd.DataFrame(meta)

def metrics(rows):
    out=[]
    for (test,h),g in rows.groupby(['test','horizon']):
        e=g['mean']-g.actual; a=abs(e); width=g.hi90-g.lo90
        out.append(dict(test=test,horizon=h,n=len(g),MAE=a.mean(),RMSE=np.sqrt(np.mean(e**2)),MASE=(a/g.mase_scale).mean(),WAPE_pct=100*a.sum()/abs(g.actual).sum(),CRPS=g.crps.mean(),coverage90=((g.actual>=g.lo90)&(g.actual<=g.hi90)).mean(),width90=width.mean(),bias=e.mean()))
    return pd.DataFrame(out)
