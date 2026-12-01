from dataclasses import dataclass
from typing import Protocol, Any
import numpy as np
import pandas as pd

@dataclass
class GASFit:
    observed: pd.Series
    mean: np.ndarray
    variance: np.ndarray
    pit: np.ndarray  # conditional CDF evaluated at each observation
    parameters: dict
    loglik: float
    final_state: Any = None
    distribution: str = 'unspecified continuous distribution'
    def validate(self):
        y=self.observed
        if not isinstance(y.index,pd.DatetimeIndex) or not y.index.is_unique or not y.index.is_monotonic_increasing:
            raise ValueError('Expected unique ordered DatetimeIndex')
        for name in ('mean','variance','pit'):
            x=np.asarray(getattr(self,name),dtype=float)
            if x.shape!=(len(y),) or not np.isfinite(x).all(): raise ValueError(name)
            setattr(self,name,x)
        if not np.isfinite(y.to_numpy()).all() or (self.variance<=0).any() or ((self.pit<0)|(self.pit>1)).any(): raise ValueError('Invalid observations, variance or PIT')
        if len(y)<30 or not np.isfinite(self.loglik): raise ValueError('Insufficient data or invalid loglik')
        return self

class GASAdapter(Protocol):
    def fit(self, y: pd.Series) -> GASFit: ...
    def simulate(self, fit: GASFit, future_dates: pd.DatetimeIndex, n_paths: int, rng: np.random.Generator) -> np.ndarray: ...
