"""
Comparação de desempenho preditivo: GAS x benchmarks (roteiro, seção 4.iv; issue #6).

Junta as métricas do GAS e do ingênuo (resultados/previsao/) com os benchmarks do Carlos
(AR1, ARX1, passeio aleatório sazonal semanal, SARIMA), todos com as mesmas origens,
datas-alvo e horizontes. Acrescenta:
  - testes de Diebold-Mariano (CRPS e erro absoluto) do GAS escolhido contra cada benchmark;
  - desempenho antes e depois da mudança de definição de 29/04/2023 dentro do Teste 1;
  - viés mensal, para explicar falhas.

Saídas em resultados/comparacao/.
"""

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

from comum import CARLOS_05, QUEBRAS, RESULTADOS, pasta

OUT = pasta("comparacao")
CHAVES = ["test", "origin", "target", "horizon"]
GAS = ["GAS-N", "GAS-N-sigma", "GAS-t", "GAS-t-sigma"]
BENCH_CARLOS = {"AR1": "resultados_AR1_GABRIEL", "ARX1": "resultados_ARX1", "RW_SEMANAL": "resultados_WEEKLY", "SARIMA": "resultados_SARIMA"}
METRICAS = ["MAE", "RMSE", "MASE", "WAPE_pct", "CRPS", "coverage90", "width90", "bias"]


def carregar():
    met, prev = [], {}
    for nome in GAS + ["NAIVE"]:
        d = RESULTADOS / "previsao" / nome
        met.append(pd.read_csv(d / "metricas.csv").assign(model=nome))
        prev[nome] = pd.read_csv(d / "previsoes.csv", parse_dates=["origin", "target"])
    for nome, pasta_ in BENCH_CARLOS.items():
        d = CARLOS_05 / pasta_
        met.append(pd.read_csv(d / "metricas.csv").assign(model=nome))
        if (d / "previsoes.csv").exists():
            prev[nome] = pd.read_csv(d / "previsoes.csv", parse_dates=["origin", "target"])
    return pd.concat(met, ignore_index=True), prev


def diebold_mariano(d, h):
    """DM com variância de Newey-West (lag = max(h-1, 7), conservador com perdas diárias
    autocorrelacionadas) e correção de Harvey-Leybourne-Newbold. d = perda(GAS) - perda(bench)."""
    d = np.asarray(d, float)
    n = len(d)
    lag = max(h - 1, 7)
    dc = d - d.mean()
    gamma = [np.dot(dc[k:], dc[: n - k]) / n for k in range(lag + 1)]
    var = gamma[0] + 2 * sum((1 - k / (lag + 1)) * gamma[k] for k in range(1, lag + 1))
    dm = d.mean() / np.sqrt(var / n)
    hln = np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    stat = dm * hln
    return stat, 2 * stats.t.sf(abs(stat), n - 1)


def testes_dm(prev, principal):
    linhas = []
    g = prev[principal].assign(ae=lambda x: (x["mean"] - x.actual).abs())
    for nome, b in prev.items():
        if nome == principal:
            continue
        b = b.assign(ae=lambda x: (x["mean"] - x.actual).abs())
        m = g.merge(b, on=CHAVES, suffixes=("_gas", "_b"))
        assert np.allclose(m.actual_gas, m.actual_b)
        for (teste, h), mm in m.groupby(["test", "horizon"]):
            for perda in ("crps", "ae"):
                d = (mm[f"{perda}_gas"] - mm[f"{perda}_b"]).to_numpy()
                stat, p = diebold_mariano(d, h)
                linhas.append({"gas": principal, "benchmark": nome, "test": teste, "horizon": h, "perda": perda.upper(),
                               "perda_media_gas": mm[f"{perda}_gas"].mean(), "perda_media_bench": mm[f"{perda}_b"].mean(),
                               "dif_media": d.mean(), "DM_HLN": stat, "p_valor": p,
                               "conclusao": ("GAS melhor" if d.mean() < 0 else "benchmark melhor") if p < 0.05 else "sem diferença (5%)"})
    return pd.DataFrame(linhas)


def quebra_teste1(prev):
    d = pd.Timestamp(QUEBRAS["degrau_2023_04"])
    linhas = []
    for nome, df in prev.items():
        g = df[df.test == "Teste 1"]
        for h, gh in g.groupby("horizon"):
            for per, gg in (("antes de 29/04/2023", gh[gh.target < d]), ("a partir de 29/04/2023", gh[gh.target >= d])):
                e = gg["mean"] - gg.actual
                linhas.append({"model": nome, "horizon": h, "periodo": per, "n": len(gg), "MAE": e.abs().mean(),
                               "bias": e.mean(), "bias_pct": (e / gg.actual).mean() * 100, "CRPS": gg.crps.mean(),
                               "coverage90": ((gg.actual >= gg.lo90) & (gg.actual <= gg.hi90)).mean()})
    return pd.DataFrame(linhas)


def grafico_vies_mensal(prev, modelos, caminho):
    fig, ax = plt.subplots(2, 1, figsize=(12, 7), sharex=True, layout="constrained")
    for j, h in enumerate((1, 14)):
        for nome in modelos:
            g = prev[nome][prev[nome].horizon == h]
            vies = ((g["mean"] - g.actual) / g.actual * 100).groupby(g.target.dt.to_period("M")).mean()
            ax[j].plot(vies.index.to_timestamp(), vies, marker="o", ms=3, lw=1, label=nome)
        ax[j].axhline(0, color="k", lw=0.6)
        ax[j].axvline(pd.Timestamp(QUEBRAS["degrau_2023_04"]), color="0.4", ls=":", lw=1)
        ax[j].axvline(pd.Timestamp("2025-01-01"), color="k", ls="--", lw=0.8)
        ax[j].set_ylabel("viés médio (%)")
        ax[j].set_title(f"Viés mensal da previsão, h = {h} (pontilhado: 29/04/2023; tracejado: início do Teste 2)")
    ax[0].legend(ncol=4, fontsize=8)
    fig.savefig(caminho, dpi=120)
    plt.close(fig)


def grafico_metricas(tab, caminho):
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.5), layout="constrained", sharey=True)
    for i, teste in enumerate(("Teste 1", "Teste 2")):
        t = tab[tab.test == teste].pivot(index="model", columns="horizon", values="CRPS")
        t = t.loc[t[1].sort_values().index]
        t.plot.barh(ax=ax[i], width=0.8)
        ax[i].set_title(f"{teste}: CRPS médio (MWmed, menor é melhor)")
        ax[i].set_xlabel("CRPS")
        ax[i].legend(title="h")
    fig.savefig(caminho, dpi=120)
    plt.close(fig)


def main():
    tab, prev = carregar()
    tab = tab[["model", "test", "horizon", "n"] + METRICAS + [c for c in ("MAE_mediana",) if c in tab]]
    tab.to_csv(OUT / "metricas_todos_modelos.csv", index=False, float_format="%.4f")
    for m in METRICAS:
        piv = tab.pivot(index="model", columns=["test", "horizon"], values=m)
        piv.to_csv(OUT / f"tabela_{m}.csv", float_format="%.4f")
        try:
            piv.to_latex(OUT / f"tabela_{m}.tex", float_format="%.3f" if m in ("MASE", "coverage90") else "%.0f", escape=True)
        except Exception:
            pass
    rank = tab.assign(rank=tab.groupby(["test", "horizon"]).CRPS.rank()).pivot(index="model", columns=["test", "horizon"], values="rank")
    rank["rank_medio"] = rank.mean(axis=1)
    rank.sort_values("rank_medio").to_csv(OUT / "ranking_CRPS.csv", float_format="%.2f")

    escolhido = (RESULTADOS / "gas" / "modelo_escolhido.txt").read_text(encoding="utf-8").strip()
    dm = testes_dm(prev, escolhido)
    dm.to_csv(OUT / f"diebold_mariano_{escolhido}.csv", index=False, float_format="%.5g")
    qb = quebra_teste1(prev)
    qb.to_csv(OUT / "teste1_antes_depois_2023_04_29.csv", index=False, float_format="%.3f")
    grafico_vies_mensal(prev, [escolhido, "SARIMA", "RW_SEMANAL", "ARX1"], OUT / "vies_mensal.png")
    grafico_metricas(tab, OUT / "crps_por_modelo.png")

    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(tab.pivot(index="model", columns=["test", "horizon"], values="CRPS").round(0).sort_values(("Teste 1", 1)).to_string())
        print("\nRanking CRPS:\n", rank.sort_values("rank_medio").round(2).to_string())
        print(f"\nDiebold-Mariano ({escolhido} x benchmarks, CRPS):\n",
              dm[dm.perda == "CRPS"][["benchmark", "test", "horizon", "dif_media", "DM_HLN", "p_valor", "conclusao"]].round(3).to_string(index=False))
        print("\nTeste 1 antes/depois de 29/04/2023 (h=1 e 14):\n",
              qb[qb.horizon.isin([1, 14])].round(2).to_string(index=False))


if __name__ == "__main__":
    main()
