from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

from scipy import stats
from gas_interface import GASFit
from diagnosticos import diagnostics, export

rng = np.random.default_rng(2026)

n = 5000
dates = pd.date_range("2000-01-01", periods=n)

distributions = {
    "NORMAL": stats.norm(loc=100, scale=10),
    "STUDENT_T": stats.t(df=5, loc=100, scale=10),
    "GAMMA": stats.gamma(a=5, scale=20)
}

results = []

for name, dist in distributions.items():

    y = dist.rvs(size=n, random_state=rng)
    u = dist.cdf(y)

    fit = GASFit(
        pd.Series(y, index=dates),
        np.full(n, dist.mean()),
        np.full(n, dist.var()),
        u,
        {},
        float(dist.logpdf(y).sum()),
        np.array([y[-1]]),
        name
    )

    tests, series, outliers, summary = diagnostics(fit)

    expected = stats.norm.ppf(
        np.clip(
            u,
            np.finfo(float).eps,
            1 - np.finfo(float).eps
        )
    )

    np.testing.assert_allclose(
        series["z"].to_numpy(),
        expected
    )

    np.testing.assert_allclose(
        series["standardized_residual"].to_numpy(),
        (y - dist.mean()) / np.sqrt(dist.var())
    )

    export(
        fit,
        Path("validacao_quantile_residuals") / name
    )

    ks = stats.kstest(u, "uniform")

    results.append({
        "distribution": name,
        "n": n,
        "PIT_mean": u.mean(),
        "PIT_variance": u.var(ddof=1),
        "z_mean": expected.mean(),
        "z_variance": expected.var(ddof=1),
        "KS_pvalue": ks.pvalue
    })

    print(f"\n===== {name} =====")
    print(tests.to_string(index=False))

result = pd.DataFrame(results)

result.to_csv(
    "validacao_quantile_residuals/resumo.csv",
    index=False
)

print("\n===== RESUMO DA VALIDACAO =====")
print(result.round(6).to_string(index=False))

print("\n===== ASSERTIONS APROVADAS =====")
