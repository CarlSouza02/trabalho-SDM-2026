from pathlib import Path
import json

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from scipy import stats
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.graphics.tsaplots import plot_acf

from previsao import load_ons
from benchmark_arx1 import ARX1Gaussian

out = Path("resultados_ARX1")

y = load_ons(str(Path(__file__).resolve().parents[3] / "dados/ONS_CARGA_ENERGIA_2016_2026.xlsx"))

rows = pd.read_csv(
    out / "previsoes.csv",
    parse_dates=["origin", "target"]
)

model = ARX1Gaussian()

diagnostics = []
parameters = []

for name, start in [
    ("Teste 1", "2023-01-01"),
    ("Teste 2", "2025-01-01")
]:

    train = y.loc[
        :pd.Timestamp(start) - pd.Timedelta(days=1)
    ]

    fit = model.fit(train)
    p = fit.parameters

    c = p["c"]
    phi = p["phi"]
    sigma = p["sigma"]
    beta = np.asarray(p["beta"])

    parameters.append({
        "test": name,
        **p
    })

    for h in (1, 7, 14):

        mask = (
            (rows.test == name)
            & (rows.horizon == h)
        )

        g = rows.loc[mask]

        mu = y.reindex(
            pd.DatetimeIndex(g.origin)
        ).to_numpy(dtype=float)

        for j in range(1, h + 1):

            dates = pd.DatetimeIndex(
                g.origin + pd.Timedelta(days=j)
            )

            mu = (
                c
                + phi * mu
                + model.calendar(dates) @ beta
            )

        variance = sigma**2 * sum(
            phi**(2*j) for j in range(h)
        )

        actual = g.actual.to_numpy()

        z = (actual - mu) / np.sqrt(variance)

        pit = stats.norm.cdf(z)

        rows.loc[mask, "mean_analytic"] = mu
        rows.loc[mask, "variance_analytic"] = variance
        rows.loc[mask, "pit"] = pit
        rows.loc[mask, "quantile_residual"] = z

        ks = stats.kstest(pit, "uniform")

        rec = {
            "test": name,
            "horizon": h,
            "n": len(pit),
            "pit_mean": pit.mean(),
            "pit_variance": pit.var(ddof=1),
            "KS_statistic": ks.statistic,
            "KS_pvalue": ks.pvalue if h == 1 else np.nan
        }

        if h == 1:
            for label, v in [("z", z), ("z2", z**2)]:

                lb = acorr_ljungbox(
                    v,
                    lags=[7, 14, 28],
                    return_df=True
                )

                for lag in (7, 14, 28):
                    rec[f"LB_{label}_{lag}"] = (
                        lb.loc[lag, "lb_pvalue"]
                    )

        diagnostics.append(rec)

        fig, ax = plt.subplots(
            2, 2,
            figsize=(11, 8),
            layout="constrained"
        )

        ax[0, 0].hist(
            pit,
            bins=np.linspace(0, 1, 11),
            density=True,
            edgecolor="black"
        )

        ax[0, 0].axhline(1, ls="--")
        ax[0, 0].set_title("PIT histogram")

        q = (
            np.arange(1, len(pit)+1) - 0.5
        ) / len(pit)

        ax[0, 1].plot(q, np.sort(pit))
        ax[0, 1].plot([0, 1], [0, 1], "--")
        ax[0, 1].set_title("Uniform Q-Q plot")

        ax[1, 0].plot(g.target, pit, lw=0.6)
        ax[1, 0].axhline(0.5, ls="--")
        ax[1, 0].set_ylim(0, 1)
        ax[1, 0].set_title("PIT time series")

        plot_acf(
            pit,
            lags=28,
            ax=ax[1, 1],
            alpha=None
        )

        fig.suptitle(f"ARX(1) | {name} | h={h}")

        stem = name.replace(" ", "_") + f"_h{h}_PIT"

        fig.savefig(out / f"{stem}.pdf")
        fig.savefig(out / f"{stem}.png", dpi=300)

        plt.close(fig)

rows.to_csv(
    out / "previsoes_com_pit.csv",
    index=False
)

diag = pd.DataFrame(diagnostics)

diag.to_csv(
    out / "pit_diagnosticos.csv",
    index=False
)

(out / "parametros.json").write_text(
    json.dumps(parameters, indent=2)
)

ar1 = pd.read_csv(
    "resultados_AR1_GABRIEL/pit_diagnosticos.csv"
)

comparison = ar1.merge(
    diag,
    on=["test", "horizon", "n"],
    suffixes=("_AR1", "_ARX1"),
    validate="one_to_one"
)

comparison.to_csv(
    out / "comparacao_PIT_AR1_ARX1.csv",
    index=False
)

print("\n===== PARAMETROS ARX1 =====")
print(json.dumps(parameters, indent=2))

print("\n===== DIAGNOSTICOS PIT ARX1 =====")
print(diag.to_string(index=False))

print("\n===== COMPARACAO PIT =====")

cols = [
    "test", "horizon",
    "pit_mean_AR1", "pit_mean_ARX1",
    "KS_statistic_AR1", "KS_statistic_ARX1"
]

print(comparison[cols].round(6).to_string(index=False))

print("\n===== PIT ARX1 CONCLUIDO =====")
