"""
Previsão fora da amostra do GAS sazonal e do benchmark ingênuo (roteiro, seção 4.ii-iii; issue #5).

Mesmo protocolo dos benchmarks do Carlos (contribuicoes/carlos/issue05/previsao.py):
  - Teste 1: parâmetros estimados em 2016-2022, previsões para 2023-2024;
  - Teste 2: parâmetros reestimados em 2016-2024, previsões para 2025 até o fim da amostra;
  - horizontes 1, 7 e 14 dias; 1000 trajetórias por origem (SMC); semente 2026;
  - parâmetros fixos dentro de cada teste; o estado do filtro é atualizado a cada dia observado;
  - mesmas origens e datas-alvo dos benchmarks (conferido contra resultados_ARX1).

Usa os ajustes salvos por estimar_gas.py (variantes com dummies de outlier).
Saídas em resultados/previsao/<modelo>/.
"""

import pickle
import time

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats
from statsmodels.stats.diagnostic import acorr_ljungbox

from comum import CARLOS_05, HORIZONTES, N_TRAJETORIAS, SEMENTE, TESTES, carregar_sin, pasta
from gas import AdaptadorGAS, Estado
from gas_interface import GASFit
from previsao import metrics

CACHE = pasta("gas", "cache")
MODELOS = ["GAS-N", "GAS-N-sigma", "GAS-t", "GAS-t-sigma"]


class Ingenuo:
    """Passeio aleatório em log com inovação normal: y_{t+h} = y_t * exp(soma de h choques)."""

    def fit(self, y):
        dl = np.log(y).diff().dropna()
        s = float(dl.std(ddof=1))
        return GASFit(y.iloc[1:], y.shift(1).iloc[1:].to_numpy(), np.full(len(dl), (s * y.iloc[1:].mean()) ** 2),
                      np.asarray(stats.norm.cdf(dl / s)), {"sigma": s}, float(stats.norm.logpdf(dl, scale=s).sum()),
                      float(y.iloc[-1]), "NAIVE_LOGNORMAL")

    def simulate(self, fit, future_dates, n_paths, rng):
        s = fit.parameters["sigma"]
        return fit.final_state * np.exp(np.cumsum(rng.normal(0, s, (n_paths, len(future_dates))), axis=1))

    def advance(self, fit, date, observed):
        from dataclasses import replace
        return replace(fit, final_state=float(observed))


def fits_gas(nome, y):
    """GASFit de cada teste a partir dos ajustes já estimados (sem reestimar)."""
    out = {}
    for teste, rotulo in (("Teste 1", "treino1"), ("Teste 2", "treino2")):
        with open(CACHE / f"{rotulo}_{nome}_com_dummies.pkl", "rb") as fh:
            aj = pickle.load(fh)
        y_tr = y[: aj.fim_treino]
        assert len(y_tr) == aj.n
        mu, psi, f = aj.filtrado["estado"]
        out[teste] = GASFit(y_tr, np.exp(aj.filtrado["m"]), (np.exp(aj.filtrado["m"]) * aj.filtrado["sigma"]) ** 2, aj.pit(),
                            {"ajuste": aj}, aj.loglik_y, Estado(mu, psi, f, aj.fim_treino + pd.Timedelta(days=1)), nome).validate()
    return out


def rodar(y, adaptador, fits=None, n_paths=N_TRAJETORIAS, seed=SEMENTE):
    """Igual a previsao.run (Carlos), acrescentando PIT empírico e, para o GAS, a densidade 1 passo analítica."""
    rng = np.random.default_rng(seed)
    linhas, meta = [], []
    for nome, ini, fim in TESTES:
        train = y.loc[: pd.Timestamp(ini) - pd.Timedelta(days=1)]
        test = y.loc[ini:fim]
        tick = time.perf_counter()
        fit = fits[nome] if fits else adaptador.fit(train.copy())
        scale = float(train.diff(7).abs().dropna().mean())
        origin = train.index[-1]
        for i, date in enumerate(test.index):
            k = min(max(HORIZONTES), len(test) - i)
            future = test.index[i:i + k]
            paths = np.asarray(adaptador.simulate(fit, future, n_paths, rng))
            assert paths.shape == (n_paths, k) and np.isfinite(paths).all()
            dens = adaptador.densidade_1passo(fit) if isinstance(adaptador, AdaptadorGAS) else None
            for h in HORIZONTES:
                if h > k:
                    continue
                x = paths[:, h - 1]
                actual = float(test.iloc[i + h - 1])
                q = np.quantile(x, [0.05, 0.5, 0.95])
                xs = np.sort(x)
                crps = np.mean(abs(x - actual)) - np.dot(2 * np.arange(1, n_paths + 1) - n_paths - 1, xs) / n_paths**2
                pit = (np.sum(x < actual) + 0.5 * np.sum(x == actual)) / n_paths
                row = dict(test=nome, origin=origin, target=future[h - 1], horizon=h, actual=actual, mean=x.mean(), median=q[1],
                           lo90=q[0], hi90=q[2], crps=crps, mase_scale=scale, pit=pit)
                if h == 1 and dens is not None:
                    m, sig = dens
                    aj = fit.parameters["ajuste"]
                    z = (np.log(actual) - m) / sig
                    row["pit_analitico"] = float(stats.t.cdf(z, aj.p["nu"]) if aj.spec.dist == "t" else stats.norm.cdf(z))
                linhas.append(row)
            fit = adaptador.advance(fit, date, float(test.iloc[i]))
            origin = date
        meta.append(dict(test=nome, train_start=train.index[0], train_end=train.index[-1], test_end=test.index[-1], seed=seed,
                         n_paths=n_paths, seconds=time.perf_counter() - tick, distribution=fit.distribution))
    df = pd.DataFrame(linhas)
    if "pit_analitico" not in df:
        df["pit_analitico"] = np.nan
    # PIT 1 passo: analítico quando há (GAS); senão, o empírico das trajetórias
    df["pit_h1"] = np.where(df.horizon == 1, df.pit_analitico.fillna(df.pit), np.nan)
    return df, pd.DataFrame(meta)


def ad_uniforme(u):
    u = np.sort(np.clip(np.asarray(u), 1e-10, 1 - 1e-10))
    n = len(u)
    i = np.arange(1, n + 1)
    return -n - np.sum((2 * i - 1) * (np.log(u) + np.log1p(-u[::-1]))) / n


def diagnostico_pit(df):
    linhas = []
    for (nome, h), g in df.groupby(["test", "horizon"]):
        u = (g.pit_h1 if h == 1 else g.pit).to_numpy()
        z = stats.norm.ppf(np.clip(u, 1e-6, 1 - 1e-6))
        rec = dict(test=nome, horizon=h, n=len(u), pit_mean=u.mean(), pit_variance=u.var(ddof=1),
                   KS_statistic=stats.kstest(u, "uniform").statistic, AD_statistic=ad_uniforme(u),
                   KS_pvalue=stats.kstest(u, "uniform").pvalue if h == 1 else np.nan)
        if h == 1:
            for rot, v in (("z", z), ("z2", z**2)):
                lb = acorr_ljungbox(v, lags=[7, 14, 28], return_df=True)
                for lag in (7, 14, 28):
                    rec[f"LB_{rot}_{lag}"] = lb.loc[lag, "lb_pvalue"]
            rec["JB_pvalue"] = stats.jarque_bera(z).pvalue
        linhas.append(rec)
    return pd.DataFrame(linhas)


def graficos(df, nome, out):
    fig, ax = plt.subplots(2, 3, figsize=(13, 6), layout="constrained")
    for i, (teste, _, _) in enumerate(TESTES):
        for j, h in enumerate(HORIZONTES):
            g = df[(df.test == teste) & (df.horizon == h)]
            u = g.pit_h1 if h == 1 else g.pit
            ax[i, j].hist(u, bins=np.linspace(0, 1, 11), density=True, color="C0", alpha=0.7)
            ax[i, j].axhline(1, color="k", ls="--", lw=0.8)
            ax[i, j].set_title(f"{teste}, h={h}: média {u.mean():.2f}, var {u.var():.3f}", fontsize=9)
    fig.suptitle(f"{nome}: histogramas do PIT fora da amostra (uniforme = calibrado)")
    fig.savefig(out / "pit_oos.png", dpi=120)
    plt.close(fig)

    fig, ax = plt.subplots(len(HORIZONTES), 1, figsize=(13, 10), sharex=True, layout="constrained")
    for j, h in enumerate(HORIZONTES):
        g = df[df.horizon == h].sort_values("target")
        for teste, _, _ in TESTES:
            gg = g[g.test == teste]
            ax[j].fill_between(gg.target, gg.lo90, gg.hi90, color="C3", alpha=0.2, lw=0)
            ax[j].plot(gg.target, gg["median"], color="C3", lw=0.7)
        ax[j].plot(g.target, g.actual, color="k", lw=0.5)
        ax[j].axvline(pd.Timestamp("2025-01-01"), color="k", ls="--", lw=0.8)
        ax[j].axvline(pd.Timestamp("2023-04-29"), color="0.5", ls=":", lw=0.8)
        ax[j].set_title(f"h = {h}: observado (preto), mediana e intervalo de 90% previstos (vermelho)", fontsize=9)
        ax[j].set_ylabel("MWmed")
    fig.suptitle(f"{nome}: previsões fora da amostra (Teste 1 | Teste 2)")
    fig.savefig(out / "previsoes_oos.png", dpi=120)
    plt.close(fig)


def tabela_obs_prev(df, out):
    """Tabela observado x previsto (média e mediana) por mês, teste e horizonte."""
    g = df.assign(mes=df.target.dt.to_period("M"))
    tab = g.groupby(["test", "horizon", "mes"]).agg(
        observado=("actual", "mean"), previsto_media=("mean", "mean"), previsto_mediana=("median", "mean"),
        MAPE_pct=("actual", lambda s: np.nan)).reset_index()
    mape = g.assign(ape=lambda d: (d["mean"] - d.actual).abs() / d.actual * 100).groupby(["test", "horizon", "mes"]).ape.mean()
    tab["MAPE_pct"] = mape.to_numpy()
    tab.to_csv(out / "observado_x_previsto_mensal.csv", index=False, float_format="%.2f")


def main():
    y = carregar_sin()
    ref = pd.read_csv(CARLOS_05 / "resultados_ARX1" / "previsoes.csv", parse_dates=["origin", "target"])
    chaves = ["test", "origin", "target", "horizon"]

    modelos = {nome: (AdaptadorGAS(None), fits_gas(nome, y)) for nome in MODELOS}
    modelos["NAIVE"] = (Ingenuo(), None)
    for nome, (adaptador, fits) in modelos.items():
        t = time.time()
        out = pasta("previsao", nome)
        df, meta = rodar(y, adaptador, fits)
        pd.testing.assert_frame_equal(ref[chaves + ["actual"]].sort_values(chaves).reset_index(drop=True),
                                      df[chaves + ["actual"]].sort_values(chaves).reset_index(drop=True),
                                      check_exact=False, rtol=1e-10, atol=1e-8)
        df.to_csv(out / "previsoes.csv", index=False, float_format="%.6f")
        meta.to_csv(out / "metadados.csv", index=False)
        m = metrics(df)
        m["MAE_mediana"] = df.assign(a=(df["median"] - df.actual).abs()).groupby(["test", "horizon"]).a.mean().to_numpy()
        m.to_csv(out / "metricas.csv", index=False, float_format="%.4f")
        diagnostico_pit(df).to_csv(out / "pit_diagnosticos.csv", index=False, float_format="%.6g")
        graficos(df, nome, out)
        tabela_obs_prev(df, out)
        print(f"{nome}: {time.time() - t:.0f}s (datas alinhadas com os benchmarks)", flush=True)
        print(m[["test", "horizon", "MAE", "RMSE", "MASE", "CRPS", "coverage90", "bias"]].round(3).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
