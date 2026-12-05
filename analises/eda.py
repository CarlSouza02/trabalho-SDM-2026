"""
Análise exploratória e sazonalidades (issue #2; roteiro, seção 3).

Saídas em resultados/eda/:
    serie_diaria.png            série, médias móveis e mudanças de definição
    resumo_anual.csv, resumo_mensal.csv
    boxplot_dia_semana.png, boxplot_mes.png
    fac_facp.png                FAC/FACP de log(y), Δlog, Δ7 log e ΔΔ7 log
    fac_longa.png               FAC até 400 dias (ciclo anual)
    periodograma.png, periodograma_picos.csv
    perfil_semanal.png, perfil_anual.png
    selecao_fourier.csv         BIC por ordem K (somente treino 2016-2022)
    efeitos_calendario.csv      efeitos de dia da semana e feriados (OLS no treino)
    mudancas_nivel.csv          níveis em torno de 2020, 2021 e 2023
"""

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import statsmodels.api as sm
from scipy import signal
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf

from comum import QUEBRAS, calendario, carregar_sin, degraus, fourier_anual, pasta

OUT = pasta("eda")
FIM_TREINO = "2022-12-31"
DIAS = ["seg", "ter", "qua", "qui", "sex", "sáb", "dom"]
MESES = ["jan", "fev", "mar", "abr", "mai", "jun", "jul", "ago", "set", "out", "nov", "dez"]


def grafico_serie(y):
    fig, ax = plt.subplots(figsize=(12, 4.5))
    ax.plot(y.index, y, color="0.7", lw=0.5, label="diária")
    ax.plot(y.index, y.rolling(7, center=True).mean(), color="C0", lw=0.9, label="média móvel 7 dias")
    ax.plot(y.index, y.rolling(365, center=True).mean(), color="C3", lw=1.5, label="média móvel 365 dias")
    for i, (nome, d) in enumerate([("início COVID-19", "2020-03-16"), ("mar/2021: definição", QUEBRAS["degrau_2021_03"]),
                                   ("29/04/2023: + MMGD", QUEBRAS["degrau_2023_04"])]):
        ax.axvline(pd.Timestamp(d), color="k", ls="--", lw=0.7)
        ax.text(pd.Timestamp(d), 0.98 - 0.06 * i, " " + nome, transform=ax.get_xaxis_transform(), fontsize=8, va="top")
    for nome, ini, fim in [("treino", "2016-01-01", "2022-12-31"), ("teste 1", "2023-01-01", "2024-12-31"),
                           ("teste 2", "2025-01-01", str(y.index[-1].date()))]:
        ax.axvspan(pd.Timestamp(ini), pd.Timestamp(fim), ymax=0.03, color={"treino": "C0", "teste 1": "C1", "teste 2": "C2"}[nome], alpha=0.7)
    ax.set_ylabel("Carga (MWmed)")
    ax.set_title("Carga diária do SIN, 2016-2026 (faixa inferior: treino, teste 1, teste 2)")
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "serie_diaria.png", dpi=130)
    plt.close(fig)


def resumos(y):
    def stats(g):
        return pd.Series({"dias": g.size, "media": g.mean(), "dp": g.std(), "min": g.min(), "mediana": g.median(),
                          "max": g.max(), "cv_pct": g.std() / g.mean() * 100})
    anual = y.groupby(y.index.year).apply(stats).unstack()
    anual["cresc_pct"] = anual["media"].pct_change() * 100
    anual.index.name = "ano"
    anual.to_csv(OUT / "resumo_anual.csv", float_format="%.2f")
    mensal = y.groupby([y.index.year, y.index.month]).mean().unstack()
    mensal.index.name = "ano"
    mensal.columns = MESES
    mensal.to_csv(OUT / "resumo_mensal.csv", float_format="%.0f")

    fig, ax = plt.subplots(figsize=(8, 4))
    rel = y / y.rolling(28, center=True, min_periods=14).mean()
    ax.boxplot([rel[rel.index.dayofweek == d].dropna() for d in range(7)], tick_labels=DIAS, showfliers=True,
               flierprops=dict(ms=2))
    ax.axhline(1, color="k", lw=0.5)
    ax.set_ylabel("carga / média móvel 28 dias")
    ax.set_title("Carga relativa por dia da semana (2016-2026)")
    fig.tight_layout()
    fig.savefig(OUT / "boxplot_dia_semana.png", dpi=130)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 4))
    rel = y / y.rolling(365, center=True, min_periods=180).mean()
    ax.boxplot([rel[rel.index.month == m].dropna() for m in range(1, 13)], tick_labels=MESES, flierprops=dict(ms=2))
    ax.axhline(1, color="k", lw=0.5)
    ax.set_ylabel("carga / média móvel 365 dias")
    ax.set_title("Carga relativa por mês (2016-2026)")
    fig.tight_layout()
    fig.savefig(OUT / "boxplot_mes.png", dpi=130)
    plt.close(fig)
    return anual


def fac(y):
    ly = np.log(y)
    series = {
        r"$\log y_t$": ly,
        r"$\Delta \log y_t$": ly.diff(),
        r"$\Delta_7 \log y_t$": ly.diff(7),
        r"$\Delta\Delta_7 \log y_t$": ly.diff(7).diff(),
    }
    fig, ax = plt.subplots(4, 2, figsize=(12, 12), layout="constrained")
    for i, (nome, s) in enumerate(series.items()):
        s = s.dropna()
        plot_acf(s, lags=42, ax=ax[i, 0], title=f"FAC: {nome}", zero=False, auto_ylims=True)
        plot_pacf(s, lags=42, ax=ax[i, 1], title=f"FACP: {nome}", zero=False, method="ywm", auto_ylims=True)
    fig.savefig(OUT / "fac_facp.png", dpi=120)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(12, 3.5))
    s = (ly - ly.rolling(7, center=True).mean() * 0).diff(7).dropna()
    plot_acf(ly.diff(7).dropna(), lags=400, ax=ax, zero=False, title=r"FAC de $\Delta_7 \log y_t$ até 400 dias", marker=None,
             vlines_kwargs=dict(lw=0.6))
    ax.axvline(365, color="C3", ls="--", lw=0.8)
    fig.tight_layout()
    fig.savefig(OUT / "fac_longa.png", dpi=120)
    plt.close(fig)


def periodograma(y):
    ly = np.log(y)
    # remove tendência suave (média móvel 365) para isolar ciclos semanais e anuais
    x = (ly - ly.rolling(365, center=True, min_periods=1).mean()).to_numpy()
    f, p = signal.periodogram(x, detrend="linear", window="hann")
    f, p = f[1:], p[1:]
    picos, _ = signal.find_peaks(p, distance=5)
    top = picos[np.argsort(p[picos])[::-1][:10]]
    tab = pd.DataFrame({"periodo_dias": 1 / f[top], "frequencia": f[top], "potencia": p[top]}).sort_values("potencia", ascending=False)
    tab.to_csv(OUT / "periodograma_picos.csv", index=False, float_format="%.5g")

    fig, ax = plt.subplots(figsize=(11, 4))
    ax.semilogy(f, p, lw=0.6, color="0.3")
    for per in (365.25, 182.6, 7, 3.5, 2.33):
        ax.axvline(1 / per, color="C3", ls=":", lw=0.8)
        ax.text(1 / per, ax.get_ylim()[1], f"{per:g} d", rotation=90, va="top", ha="right", fontsize=8, color="C3")
    ax.set_xscale("log")
    ax.set_xlabel("frequência (ciclos/dia, escala log)")
    ax.set_ylabel("potência")
    ax.set_title("Periodograma de log(carga) sem tendência (média móvel 365 dias)")
    fig.tight_layout()
    fig.savefig(OUT / "periodograma.png", dpi=130)
    plt.close(fig)
    return tab


def perfis(y):
    cal = calendario(y.index)
    normal = (cal[["feriado_util", "feriado_sab", "natal_ano_novo", "carnaval", "cinzas", "ponte", "fim_de_ano"]].sum(axis=1) == 0)
    ly = np.log(y)
    rel_sem = (ly - ly.rolling(7, center=True).mean())[normal]
    tab = rel_sem.groupby([rel_sem.index.year, rel_sem.index.dayofweek]).mean().unstack()
    fig, ax = plt.subplots(figsize=(8, 4))
    cmap = plt.get_cmap("viridis", len(tab))
    for i, (ano, linha) in enumerate(tab.iterrows()):
        ax.plot(range(7), np.expm1(linha) * 100, marker="o", ms=3, color=cmap(i), label=str(ano))
    ax.set_xticks(range(7), DIAS)
    ax.set_ylabel("% em relação à média da semana")
    ax.set_title("Perfil semanal por ano (sem feriados)")
    ax.legend(ncol=4, fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT / "perfil_semanal.png", dpi=130)
    plt.close(fig)

    # Perfil anual: média da semana (remove semana) relativa à média do ano, pela fração do ano
    sem = ly.rolling(7, center=True).mean()
    rel = sem - sem.groupby(sem.index.year).transform("mean")
    dias_ano = np.where(rel.index.is_leap_year, 366, 365)
    tau = (rel.index.dayofyear - 1) / dias_ano
    fig, ax = plt.subplots(figsize=(10, 4))
    for ano in sorted(set(rel.index.year)):
        m = rel.index.year == ano
        if m.sum() < 300:
            continue
        ax.plot(tau[m] * 12, np.expm1(rel[m]) * 100, lw=0.6, alpha=0.5)
    F = fourier_anual(rel.dropna().index, 4)
    b = np.linalg.lstsq(np.column_stack([np.ones(len(F)), F]), rel.dropna(), rcond=None)[0]
    g = pd.date_range("2021-01-01", "2021-12-31")
    ax.plot((g.dayofyear - 1) / 365 * 12, np.expm1(np.column_stack([np.ones(len(g)), fourier_anual(g, 4)]) @ b) * 100, "k", lw=2,
            label="Fourier K=4 (todos os anos)")
    ax.set_xticks(np.arange(12) + 0.5, MESES)
    ax.set_ylabel("% em relação à média do ano")
    ax.set_title("Perfil anual (média móvel 7 dias) por ano, na fração do ano (trata anos bissextos)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / "perfil_anual.png", dpi=130)
    plt.close(fig)


def selecao_fourier(y):
    """OLS de log(y) em tendência por partes (nível por ano), calendário, degraus e Fourier K.
    Só usa 2016-2022 para não vazar informação dos testes."""
    tr = y[:FIM_TREINO]
    ly = np.log(tr)
    base = pd.concat([pd.get_dummies(tr.index.year, prefix="ano", drop_first=True, dtype=float).set_index(tr.index),
                      calendario(tr.index), degraus(tr.index, tr.index[-1])], axis=1)
    linhas = []
    for K in range(0, 11):
        X = sm.add_constant(pd.concat([base, fourier_anual(tr.index, K)], axis=1) if K else base)
        r = sm.OLS(ly, X).fit()
        linhas.append({"K": K, "n_param": int(r.df_model + 1), "R2": r.rsquared, "sigma_pct": np.sqrt(r.scale) * 100,
                       "AIC": r.aic, "BIC": r.bic})
    tab = pd.DataFrame(linhas)
    tab["delta_BIC"] = tab["BIC"] - tab["BIC"].min()
    tab.to_csv(OUT / "selecao_fourier.csv", index=False, float_format="%.4f")
    K = int(tab.loc[tab["BIC"].idxmin(), "K"])

    X = sm.add_constant(pd.concat([base, fourier_anual(tr.index, K)], axis=1))
    r = sm.OLS(ly, X).fit(cov_type="HAC", cov_kwds={"maxlags": 14})
    cols = [c for c in X.columns if c.startswith(("dow_", "feriado", "natal", "carnaval", "cinzas", "ponte", "fim_de", "degrau"))]
    ef = pd.DataFrame({"coef_log": r.params[cols], "efeito_pct": np.expm1(r.params[cols]) * 100, "ep_hac": r.bse[cols],
                       "t": r.tvalues[cols]})
    ef.index.name = "variavel"
    ef.to_csv(OUT / "efeitos_calendario.csv", float_format="%.4f")
    return tab, K, ef


def mudancas_nivel(y):
    ly = np.log(y)
    linhas = []
    eventos = [("COVID-19 (16/03/2020)", "2020-03-16"), ("definição mar/2021", QUEBRAS["degrau_2021_03"]),
               ("MMGD 29/04/2023", QUEBRAS["degrau_2023_04"])]
    for nome, d in eventos:
        d = pd.Timestamp(d)
        for w in (28, 91):
            a = ly[d - pd.Timedelta(days=w): d - pd.Timedelta(days=1)]
            b = ly[d: d + pd.Timedelta(days=w - 1)]
            a1 = ly[d - pd.DateOffset(years=1) - pd.Timedelta(days=w): d - pd.DateOffset(years=1) - pd.Timedelta(days=1)]
            b1 = ly[d - pd.DateOffset(years=1): d - pd.DateOffset(years=1) + pd.Timedelta(days=w - 1)]
            linhas.append({"evento": nome, "janela": w, "var_nivel_pct": np.expm1(b.mean() - a.mean()) * 100,
                           "var_nivel_ajust_sazonal_pct": np.expm1((b.mean() - a.mean()) - (b1.mean() - a1.mean())) * 100})
    tab = pd.DataFrame(linhas)
    tab.to_csv(OUT / "mudancas_nivel.csv", index=False, float_format="%.2f")
    return tab


def main():
    y = carregar_sin()
    grafico_serie(y)
    anual = resumos(y)
    fac(y)
    picos = periodograma(y)
    perfis(y)
    tab, K, ef = selecao_fourier(y)
    nivel = mudancas_nivel(y)
    with pd.option_context("display.width", 200):
        print(anual.round(1).to_string())
        print("\nPicos do periodograma:\n", picos.round(3).to_string(index=False))
        print("\nSeleção de Fourier (treino):\n", tab.round(2).to_string(index=False))
        print(f"\nK escolhido pelo BIC: {K}\n", ef.round(3).to_string())
        print("\nMudanças de nível:\n", nivel.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
