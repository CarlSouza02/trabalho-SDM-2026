from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from scipy import stats
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.graphics.tsaplots import plot_acf

from previsao import load_ons, WeeklyDemo

out = Path("resultados_WEEKLY")

y = load_ons(str(Path(__file__).resolve().parents[3] / "dados/ONS_CARGA_ENERGIA_2016_2026.xlsx"))

df = pd.read_csv(
    out / "previsoes.csv",
    parse_dates=["origin", "target"]
)

results = []

for name, start in [
    ("Teste 1", "2023-01-01"),
    ("Teste 2", "2025-01-01")
]:

    train = y.loc[
        :pd.Timestamp(start) - pd.Timedelta(days=1)
    ]

    fit = WeeklyDemo().fit(train)
    sigma = fit.parameters["sigma"]

    for h in (1, 7, 14):

        mask = (
            (df.test == name)
            & (df.horizon == h)
        )

        g = df.loc[mask]

        k = int(np.ceil(h / 7))

        lagged_dates = (
            g.target - pd.Timedelta(days=7*k)
        )

        assert (lagged_dates <= g.origin).all()

        mu = y.reindex(
            pd.DatetimeIndex(lagged_dates)
        ).to_numpy()

        variance = k * sigma**2

        z = (
            g.actual.to_numpy() - mu
        ) / np.sqrt(variance)

        u = stats.norm.cdf(z)

        df.loc[mask, "mean_analytic"] = mu
        df.loc[mask, "variance_analytic"] = variance
        df.loc[mask, "pit"] = u
        df.loc[mask, "quantile_residual"] = z

        ks = stats.kstest(u, "uniform")

        rec = {
            "test": name,
            "horizon": h,
            "n": len(u),
            "pit_mean": u.mean(),
            "pit_variance": u.var(ddof=1),
            "KS_statistic": ks.statistic,
            "KS_pvalue": ks.pvalue if h == 1 else np.nan
        }

        if h == 1:

            for label, values in [
                ("z", z),
                ("z2", z**2)
            ]:

                lb = acorr_ljungbox(
                    values,
                    lags=[7, 14, 28],
                    return_df=True
                )

                for lag in (7, 14, 28):
                    rec[f"LB_{label}_{lag}"] = (
                        lb.loc[lag, "lb_pvalue"]
                    )

        results.append(rec)

        fig, ax = plt.subplots(
            2, 2,
            figsize=(11, 8),
            layout="constrained"
        )

        ax[0, 0].hist(
            u,
            bins=np.linspace(0, 1, 11),
            density=True,
            edgecolor="black"
        )

        ax[0, 0].axhline(1, ls="--")
        ax[0, 0].set_title("PIT histogram")

        q = (
            np.arange(1, len(u)+1) - 0.5
        ) / len(u)

        ax[0, 1].plot(q, np.sort(u))
        ax[0, 1].plot([0, 1], [0, 1], "--")
        ax[0, 1].set_title("Uniform Q-Q plot")

        ax[1, 0].plot(g.target, u, lw=0.6)
        ax[1, 0].axhline(0.5, ls="--")
        ax[1, 0].set_ylim(0, 1)
        ax[1, 0].set_title("PIT time series")

        plot_acf(
            u,
            lags=28,
            ax=ax[1, 1],
            alpha=None
        )

        ax[1, 1].set_title("PIT autocorrelation")

        fig.suptitle(
            f"Seasonal RW | {name} | h={h}"
        )

        stem = name.replace(" ", "_") + f"_h{h}_PIT"

        fig.savefig(out / f"{stem}.pdf")
        fig.savefig(out / f"{stem}.png", dpi=300)

        plt.close(fig)

df.to_csv(
    out / "previsoes_com_pit.csv",
    index=False
)

diag = pd.DataFrame(results)

diag.to_csv(
    out / "pit_diagnosticos.csv",
    index=False
)

print("\n===== PIT RANDOM WALK SEMANAL =====")
print(diag.to_string(index=False))

print("\n===== PIT WEEKLY CONCLUIDO =====")
