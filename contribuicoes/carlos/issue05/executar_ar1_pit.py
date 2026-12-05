from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from scipy import stats
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.graphics.tsaplots import plot_acf

from previsao import load_ons, run, metrics
from benchmark_ar1 import AR1Gaussian

base = Path(str(Path(__file__).resolve().parents[3] / "dados/ONS_CARGA_ENERGIA_2016_2026.xlsx"))
y = load_ons(base)

assert len(y) == 3961, f"Base inesperada: {len(y)}"
assert y.index.max() == pd.Timestamp("2026-11-04")

out = Path("resultados_AR1_GABRIEL")
out.mkdir(exist_ok=True)

model = AR1Gaussian()

rows, meta = run(
    y,
    model,
    horizons=(1, 7, 14),
    n_paths=1000,
    seed=2026
)

parameters = []
diagnostics = []

for name, start in [
    ("Teste 1", "2023-01-01"),
    ("Teste 2", "2025-01-01")
]:

    train = y.loc[:pd.Timestamp(start) - pd.Timedelta(days=1)]
    fit = model.fit(train)

    c = fit.parameters["c"]
    phi = fit.parameters["phi"]
    sigma = fit.parameters["sigma"]

    parameters.append({
        "test": name,
        "c": c,
        "phi": phi,
        "sigma": sigma
    })

    for h in (1, 7, 14):

        mask = (
            (rows["test"] == name)
            & (rows["horizon"] == h)
        )

        g = rows.loc[mask]

        last = y.reindex(
            pd.DatetimeIndex(g.origin)
        ).to_numpy()

        mu = (
            c * sum(phi**j for j in range(h))
            + phi**h * last
        )

        variance = sigma**2 * sum(
            phi**(2*j) for j in range(h)
        )

        z = (
            g.actual.to_numpy() - mu
        ) / np.sqrt(variance)

        pit = stats.norm.cdf(z)

        rows.loc[mask, "mean_analytic"] = mu
        rows.loc[mask, "variance_analytic"] = variance
        rows.loc[mask, "pit"] = pit
        rows.loc[mask, "quantile_residual"] = z

        ks = stats.kstest(pit, "uniform")

        record = {
            "test": name,
            "horizon": h,
            "n": len(pit),
            "pit_mean": pit.mean(),
            "pit_variance": pit.var(ddof=1),
            "KS_statistic": ks.statistic,
            "KS_pvalue": ks.pvalue if h == 1 else np.nan
        }

        if h == 1:
            lb = acorr_ljungbox(
                z, lags=[7, 14, 28],
                return_df=True
            )

            lb2 = acorr_ljungbox(
                z**2, lags=[7, 14, 28],
                return_df=True
            )

            for lag in [7, 14, 28]:
                record[f"LB_z_{lag}"] = lb.loc[lag, "lb_pvalue"]
                record[f"LB_z2_{lag}"] = lb2.loc[lag, "lb_pvalue"]

        diagnostics.append(record)

        fig, ax = plt.subplots(
            2, 2, figsize=(11, 8),
            layout="constrained"
        )

        ax[0, 0].hist(
            pit,
            bins=np.linspace(0, 1, 11),
            density=True,
            edgecolor="black"
        )

        ax[0, 0].axhline(1, linestyle="--")
        ax[0, 0].set_title("PIT histogram")

        expected = (
            np.arange(1, len(pit)+1) - 0.5
        ) / len(pit)

        ax[0, 1].plot(expected, np.sort(pit))
        ax[0, 1].plot([0, 1], [0, 1], "--")
        ax[0, 1].set_title("Uniform Q-Q plot")

        ax[1, 0].plot(
            pd.to_datetime(g.target),
            pit,
            linewidth=0.6
        )

        ax[1, 0].axhline(0.5, linestyle="--")
        ax[1, 0].set_ylim(0, 1)
        ax[1, 0].set_title("PIT time series")

        plot_acf(
            pit,
            lags=28,
            ax=ax[1, 1],
            alpha=None
        )

        ax[1, 1].set_title("PIT autocorrelation")

        fig.suptitle(
            f"Gaussian AR(1) | {name} | h={h}"
        )

        stem = name.replace(" ", "_") + f"_h{h}_PIT"

        fig.savefig(out / f"{stem}.pdf")
        fig.savefig(out / f"{stem}.png", dpi=300)

        plt.close(fig)

result = metrics(rows)
diag = pd.DataFrame(diagnostics)
params = pd.DataFrame(parameters)

rows.to_csv(out / "previsoes.csv", index=False)
meta.to_csv(out / "metadados.csv", index=False)
result.to_csv(out / "metricas.csv", index=False)
diag.to_csv(out / "pit_diagnosticos.csv", index=False)
params.to_csv(out / "parametros.csv", index=False)

print("\n===== BASE INTEGRADA =====")
print(len(y), y.index.min(), y.index.max())

print("\n===== PARAMETROS =====")
print(params.round(4).to_string(index=False))

print("\n===== METRICAS AR1 =====")
print(result.round(4).to_string(index=False))

print("\n===== DIAGNOSTICOS PIT =====")
print(diag.round(6).to_string(index=False))

print("\n===== ARQUIVOS =====")
for p in sorted(out.iterdir()):
    print(p)
