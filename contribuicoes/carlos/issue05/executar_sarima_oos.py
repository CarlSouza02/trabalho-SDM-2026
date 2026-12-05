from pathlib import Path
import time
import warnings

import numpy as np
import pandas as pd

from scipy import stats
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.stats.diagnostic import acorr_ljungbox

from previsao import load_ons, metrics

OUT = Path("resultados_SARIMA")
OUT.mkdir(exist_ok=True)

SEED = 2026
N_PATHS = 1000
HORIZONS = (1, 7, 14)

rng = np.random.default_rng(SEED)

y = load_ons(
    str(Path(__file__).resolve().parents[3] / "dados/ONS_CARGA_ENERGIA_2016_2026.xlsx")
)

assert len(y) == 3961
assert (y > 0).all()

rows = []
metadata = []
parameters = []
diagnostics = []

for name, start, end in [
    ("Teste 1", "2023-01-01", "2024-12-31"),
    ("Teste 2", "2025-01-01", "2026-12-31")
]:

    tick = time.perf_counter()

    train = y.loc[
        :pd.Timestamp(start) - pd.Timedelta(days=1)
    ]

    test = y.loc[start:end]

    print(f"\n===== {name} =====", flush=True)
    print("Treino:", len(train), flush=True)
    print("Teste:", len(test), flush=True)

    model = SARIMAX(
        np.log(train),
        order=(1, 1, 1),
        seasonal_order=(1, 1, 1, 7)
    )

    fit = model.fit(
        disp=False,
        maxiter=200
    )

    converged = bool(
        fit.mle_retvals.get("converged", False)
    )

    print("Convergencia:", converged, flush=True)
    print("AIC:", fit.aic, flush=True)
    print(fit.params, flush=True)

    if not converged:
        raise RuntimeError(
            f"SARIMA did not converge: {name}"
        )

    for parameter, value in fit.params.items():
        parameters.append({
            "test": name,
            "parameter": parameter,
            "value": value
        })

    scale = float(
        train.diff(7).abs().dropna().mean()
    )

    initial_aic = float(fit.aic)

    origin = train.index[-1]

    for i, date in enumerate(test.index):

        k = min(
            max(HORIZONS),
            len(test) - i
        )

        forecast = fit.get_forecast(steps=k)

        means = np.asarray(
            forecast.predicted_mean
        )

        variances = np.asarray(
            forecast.var_pred_mean
        )

        if not np.isfinite(means).all():
            raise ValueError("Invalid forecast mean")

        if (
            not np.isfinite(variances).all()
            or np.any(variances <= 0)
        ):
            raise ValueError("Invalid forecast variance")

        for h in HORIZONS:

            if h > k:
                continue

            mu = float(means[h-1])
            var = float(variances[h-1])
            sigma = np.sqrt(var)

            actual = float(test.iloc[i+h-1])

            # Amostra da distribuicao marginal preditiva
            x = rng.lognormal(
                mean=mu,
                sigma=sigma,
                size=N_PATHS
            )

            xs = np.sort(x)

            q = np.quantile(
                x, [0.05, 0.5, 0.95]
            )

            crps = (
                np.mean(np.abs(x - actual))
                - np.dot(
                    2*np.arange(1, N_PATHS+1)
                    - N_PATHS - 1,
                    xs
                ) / N_PATHS**2
            )

            z = (
                np.log(actual) - mu
            ) / sigma

            pit = stats.norm.cdf(z)

            rows.append({
                "test": name,
                "origin": origin,
                "target": test.index[i+h-1],
                "horizon": h,
                "actual": actual,
                "mean": x.mean(),
                "median": q[1],
                "lo90": q[0],
                "hi90": q[2],
                "crps": crps,
                "mase_scale": scale,
                "mean_analytic": np.exp(mu + var/2),
                "mu_log": mu,
                "variance_log": var,
                "pit": pit,
                "quantile_residual": z
            })

        # Atualizacao apenas apos observar Y_t
        fit = fit.extend(
            np.log(test.iloc[i:i+1])
        )

        origin = date

        if (i+1) % 100 == 0:
            print(
                f"{name}: {i+1}/{len(test)}",
                flush=True
            )

    metadata.append({
        "test": name,
        "train_start": train.index[0],
        "train_end": train.index[-1],
        "test_end": test.index[-1],
        "seed": SEED,
        "n_paths": N_PATHS,
        "distribution": "LOGNORMAL",
        "converged": converged,
        "AIC_train": initial_aic,
        "seconds": time.perf_counter() - tick
    })

df = pd.DataFrame(rows)

result = metrics(df)

for (name, h), g in df.groupby(
    ["test", "horizon"]
):

    u = g.pit.to_numpy()
    z = g.quantile_residual.to_numpy()

    ks = stats.kstest(u, "uniform")

    rec = {
        "test": name,
        "horizon": h,
        "n": len(g),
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

    diagnostics.append(rec)

diag = pd.DataFrame(diagnostics)

# Auditoria de alinhamento temporal
keys = ["test", "origin", "target", "horizon"]

reference = pd.read_csv(
    "resultados_AR1_GABRIEL/previsoes.csv",
    parse_dates=["origin", "target"]
)

pd.testing.assert_frame_equal(
    reference[keys + ["actual"]]
    .sort_values(keys)
    .reset_index(drop=True),

    df[keys + ["actual"]]
    .sort_values(keys)
    .reset_index(drop=True),

    check_exact=False,
    rtol=1e-10,
    atol=1e-8
)

df.to_csv(OUT / "previsoes.csv", index=False)
result.to_csv(OUT / "metricas.csv", index=False)
diag.to_csv(OUT / "pit_diagnosticos.csv", index=False)

pd.DataFrame(metadata).to_csv(
    OUT / "metadados.csv", index=False
)

pd.DataFrame(parameters).to_csv(
    OUT / "parametros.csv", index=False
)

print("\n===== METRICAS SARIMA =====")
print(result.round(4).to_string(index=False))

print("\n===== PIT SARIMA =====")
print(diag.to_string(index=False))

print("\n===== ALINHAMENTO TEMPORAL APROVADO =====")
print("\n===== SARIMA CONCLUIDO =====")
