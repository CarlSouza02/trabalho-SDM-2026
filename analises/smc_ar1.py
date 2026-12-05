"""
Validação do algoritmo de simulação (SMC) de previsões k passos à frente num AR(1).

Roteiro do trabalho, seção 2: para y_t = phi*y_{t-1} + e_t, e_t ~ N(0, s2),
    p(y_{t+k} | y_t) = N(phi^k y_t, s2 (1 - phi^{2k}) / (1 - phi^2)).
Geramos uma série com T = 200, simulamos M trajetórias a partir de y_T
(cada passo usa os valores simulados do passo anterior) e comparamos média,
variância e quantis simulados com os analíticos para k = 1..20.

Saídas em resultados/smc_ar1/.
"""

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

from comum import SEMENTE, pasta

PHI, Y0, S2, T, K = 0.8, 0.0, 1.0, 200, 20
QUANTIS = [0.05, 0.25, 0.5, 0.75, 0.95]


def simular_serie(rng):
    y = np.empty(T)
    ant = Y0
    for t in range(T):
        ant = PHI * ant + rng.normal(0, np.sqrt(S2))
        y[t] = ant
    return y


def smc(y_t, M, rng):
    """Matriz K x M: linha k tem M valores simulados de p(y_{t+k} | y_t)."""
    out = np.empty((K, M))
    atual = np.full(M, y_t)
    for k in range(K):
        atual = PHI * atual + rng.normal(0, np.sqrt(S2), M)
        out[k] = atual
    return out


def analitico(y_t):
    k = np.arange(1, K + 1)
    media = PHI**k * y_t
    var = S2 * (1 - PHI ** (2 * k)) / (1 - PHI**2)
    return media, var


def main():
    rng = np.random.default_rng(SEMENTE)
    out = pasta("smc_ar1")
    y = simular_serie(rng)
    y_T = y[-1]
    media, var = analitico(y_T)

    linhas = []
    for M in (1_000, 10_000, 100_000):
        sim = smc(y_T, M, np.random.default_rng(SEMENTE + M))
        for k in range(K):
            x = sim[k]
            q_sim = np.quantile(x, QUANTIS)
            q_teo = stats.norm.ppf(QUANTIS, media[k], np.sqrt(var[k]))
            ep_media = np.sqrt(var[k] / M)
            linhas.append({
                "M": M, "k": k + 1,
                "media_analitica": media[k], "media_smc": x.mean(),
                "erro_media": x.mean() - media[k], "erro_media_em_ep": (x.mean() - media[k]) / ep_media,
                "var_analitica": var[k], "var_smc": x.var(ddof=1),
                "erro_var_pct": (x.var(ddof=1) / var[k] - 1) * 100,
                "max_erro_quantil": float(np.max(np.abs(q_sim - q_teo))),
                "ks_pvalor": stats.kstest(x, stats.norm(media[k], np.sqrt(var[k])).cdf).pvalue,
            })
    tab = pd.DataFrame(linhas)
    tab.to_csv(out / "smc_vs_analitico.csv", index=False, float_format="%.6f")

    # Gráficos com M = 1000 (o valor usado nas previsões do trabalho)
    M = 1_000
    sim = smc(y_T, M, np.random.default_rng(SEMENTE + M))
    fig, ax = plt.subplots(2, 2, figsize=(12, 8), layout="constrained")
    ks = np.arange(1, K + 1)
    ax[0, 0].plot(np.arange(T), y, lw=0.8, color="0.4")
    ax[0, 0].set_title(f"AR(1) simulado: phi={PHI}, s2={S2}, T={T}")
    ax[0, 1].plot(ks, media, "k-", label="analítica")
    ax[0, 1].plot(ks, sim.mean(axis=1), "o", color="C3", ms=4, label="SMC (M=1000)")
    ax[0, 1].fill_between(ks, *stats.norm.ppf([[0.05], [0.95]], media, np.sqrt(var)), color="0.85", label="IC 90% analítico")
    ax[0, 1].plot(ks, np.quantile(sim, 0.05, axis=1), "--", color="C3", lw=0.8)
    ax[0, 1].plot(ks, np.quantile(sim, 0.95, axis=1), "--", color="C3", lw=0.8, label="quantis 5% e 95% SMC")
    ax[0, 1].set_title("Previsão k passos à frente: média e intervalo")
    ax[0, 1].set_xlabel("k")
    ax[0, 1].legend(fontsize=8)
    ax[1, 0].plot(ks, var, "k-", label="analítica")
    ax[1, 0].plot(ks, sim.var(axis=1, ddof=1), "o", color="C3", ms=4, label="SMC")
    ax[1, 0].set_title("Variância da previsão")
    ax[1, 0].set_xlabel("k")
    ax[1, 0].legend()
    x2 = sim[1]
    ax[1, 1].hist(x2, bins=40, density=True, color="C0", alpha=0.6, label="SMC, k=2")
    g = np.linspace(x2.min(), x2.max(), 200)
    ax[1, 1].plot(g, stats.norm.pdf(g, media[1], np.sqrt(var[1])), "k-",
                  label=r"$N(\phi^2 y_t, \sigma^2(1+\phi^2))$")
    ax[1, 1].set_title("Densidade preditiva para k = 2")
    ax[1, 1].legend(fontsize=8)
    fig.savefig(out / "smc_ar1.png", dpi=130)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5, 5))
    p = np.linspace(0.01, 0.99, 99)
    ax.plot(stats.norm.ppf(p, media[1], np.sqrt(var[1])), np.quantile(x2, p), "o", ms=3)
    lim = ax.get_xlim()
    ax.plot(lim, lim, "k--", lw=0.8)
    ax.set_xlabel("quantis teóricos")
    ax.set_ylabel("quantis SMC")
    ax.set_title("k = 2: quantis SMC x teóricos")
    fig.tight_layout()
    fig.savefig(out / "smc_ar1_quantis_k2.png", dpi=130)
    plt.close(fig)

    resumo = tab.groupby("M").agg(
        max_abs_erro_media_em_ep=("erro_media_em_ep", lambda s: s.abs().max()),
        max_abs_erro_var_pct=("erro_var_pct", lambda s: s.abs().max()),
        max_erro_quantil=("max_erro_quantil", "max"),
        min_ks_pvalor=("ks_pvalor", "min"),
    )
    resumo.to_csv(out / "resumo.csv", float_format="%.4f")
    print(f"y_T = {y_T:.4f}")
    print(tab[tab.M == 1000][["k", "media_analitica", "media_smc", "var_analitica", "var_smc", "max_erro_quantil"]].round(4).head(5).to_string(index=False))
    print(resumo.round(4).to_string())


if __name__ == "__main__":
    main()
