"""
Especificação, estimação e diagnóstico do GAS sazonal (issue #3; roteiro, seção 4.i).

Para cada amostra de treino (2016-2022 para o Teste 1; 2016-2024 para o Teste 2):
  1. escolhe o número de harmônicos anuais K pelo BIC do GAS-N (só no treino 1, sem vazamento);
  2. compara a estrutura do nível (dois componentes x estacionário x passeio aleatório);
  3. estima as variantes N, N-sigma, t e t-sigma por máxima verossimilhança
     (L-BFGS-B com gradiente analítico, vários inícios);
  4. diagnostica PIT e resíduos quantílicos; cria dummies para |r_t| > 3, reestima e compara;
  5. salva estimativas, erros-padrão, logLik, AIC e BIC.

Saídas em resultados/gas/ (e cache dos ajustes em resultados/gas/cache/, não versionado).
"""

import math
import pickle
import time

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from comum import TESTES, carregar_sin, pasta
from gas import Spec, ajustar, erros_padrao_delta, filtro, livre, normal_concentrada, regressores, tabela_parametros

OUT = pasta("gas")
CACHE = pasta("gas", "cache")
PARAMS = pasta("gas", "parametros")
LIMIAR_OUTLIER = 3.0
VARIANTES = [Spec(dist="normal"), Spec(dist="normal", escala="dinamica"), Spec(dist="t"), Spec(dist="t", escala="dinamica")]


def treinos(y):
    out = {}
    for nome, ini, _ in TESTES:
        out[nome] = y[: pd.Timestamp(ini) - pd.Timedelta(days=1)]
    return out


def selecionar_K(y_tr):
    l = np.log(y_tr.to_numpy())
    linhas = []
    for K in range(1, 11):
        X = regressores(y_tr.index, K, y_tr.index[-1]).to_numpy()
        p = normal_concentrada(l, X, "dois")
        ll, _ = filtro(Spec(K=K), p, l, X @ p["gamma"])
        k = len(livre(Spec(K=K), p))
        lly = ll - l.sum()
        linhas.append({"K": K, "k": k, "loglik_y": lly, "AIC": -2 * lly + 2 * k, "BIC": -2 * lly + math.log(len(l)) * k})
    tab = pd.DataFrame(linhas)
    tab["delta_BIC"] = tab["BIC"] - tab["BIC"].min()
    return tab, int(tab.loc[tab["BIC"].idxmin(), "K"])


def comparar_nivel(y_tr, K):
    l = np.log(y_tr.to_numpy())
    X = regressores(y_tr.index, K, y_tr.index[-1]).to_numpy()
    linhas = []
    for nivel in ("dois", "estacionario", "integrado"):
        spec = Spec(K=K, nivel=nivel)
        p = normal_concentrada(l, X, nivel)
        ll, _ = filtro(spec, p, l, X @ p["gamma"])
        k = len(livre(spec, p))
        lly = ll - l.sum()
        linhas.append({"nivel": nivel, "k": k, "loglik_y": lly, "AIC": -2 * lly + 2 * k, "BIC": -2 * lly + math.log(len(l)) * k,
                       "alpha": p["alpha"], "beta": p["beta"], "rho": p["rho"], "alpha_psi": p["alpha_psi"]})
    return pd.DataFrame(linhas)


def gasfit_log(aj):
    """GASFit na escala log para o módulo de diagnósticos (issue #4)."""
    from gas_interface import GASFit

    var = aj.filtrado["sigma"] ** 2
    if aj.spec.dist == "t":
        var = var * aj.p["nu"] / (aj.p["nu"] - 2)
    obs = pd.Series(aj.l, index=aj.datas, name="log_carga")
    return GASFit(obs, aj.filtrado["m"], var, aj.pit(), {}, aj.loglik, None, aj.spec.nome)


def diagnosticar(aj, destino):
    from diagnosticos import export

    testes, resumo = export(gasfit_log(aj), destino, threshold=LIMIAR_OUTLIER)
    return testes, resumo


def grafico_componentes(aj, caminho, titulo):
    d = aj.datas
    X = aj.X
    g = pd.Series(aj.p["gamma"], index=aj.colunas)
    four = X[[c for c in X.columns if c.startswith(("cos", "sin"))]] @ g[[c for c in X.columns if c.startswith(("cos", "sin"))]]
    sem = X[[c for c in X.columns if c.startswith("dow_")]] @ g[[c for c in X.columns if c.startswith("dow_")]]
    fig, ax = plt.subplots(5, 1, figsize=(12, 13), layout="constrained")
    ax[0].plot(d, np.exp(aj.l), color="0.6", lw=0.5, label="observado")
    ax[0].plot(d, np.exp(aj.filtrado["mu"]), color="C3", lw=1.2, label=r"nível de longo prazo $e^{\mu_t}$")
    ax[0].set_ylabel("MWmed"); ax[0].legend(); ax[0].set_title(titulo)
    ax[1].plot(d, np.expm1(aj.filtrado["psi"]) * 100, lw=0.6)
    ax[1].set_ylabel(r"$\psi_t$ (%)"); ax[1].set_title("componente transitório AR(1)")
    ax[2].plot(d, np.expm1(four) * 100, lw=1)
    ax[2].set_ylabel("%"); ax[2].set_title("sazonalidade anual (Fourier)")
    efeitos = [0.0] + [g[f"dow_{r}"] for r in ("ter", "qua", "qui", "sex", "sab", "dom")]
    ax[3].bar(["seg", "ter", "qua", "qui", "sex", "sáb", "dom"], np.expm1(efeitos) * 100, color="C0")
    ax[3].set_ylabel("% vs segunda"); ax[3].set_title("efeito do dia da semana (fixo)")
    for i in (0, 1, 2, 4):
        ax[i].set_xlim(d[0], d[-1])
    ax[4].plot(d, aj.filtrado["sigma"] * 100, lw=0.6, color="C2")
    ax[4].set_ylabel(r"$\sigma_t$ (% em log)"); ax[4].set_title("escala")
    fig.savefig(caminho, dpi=120)
    plt.close(fig)


def resumo_ajuste(periodo, etapa, aj):
    return {"periodo": periodo, "modelo": aj.spec.nome, "etapa": etapa, "K": aj.spec.K, "n": aj.n, "k": aj.k,
            "n_outliers": len(aj.outliers), "loglik_y": aj.loglik_y, "AIC": aj.aic, "BIC": aj.bic,
            "convergiu": aj.convergiu, "amplitude_loglik_inicios": aj.inicios["loglik"].max() - aj.inicios["loglik"].min(),
            "hessiana_pd": getattr(aj, "hessiana_ok", np.nan), "alpha": aj.p["alpha"], "rho": aj.p["rho"],
            "alpha_psi": aj.p["alpha_psi"], "sigma": math.exp(aj.p["log_sigma"]), "nu": aj.p["nu"],
            "phi": aj.p["phi"], "kappa": aj.p["kappa"]}


def main():
    y = carregar_sin()
    tr = treinos(y)
    t0 = time.time()

    tabK, K = selecionar_K(tr["Teste 1"])
    tabK.to_csv(OUT / "selecao_K.csv", index=False, float_format="%.3f")
    print(f"K escolhido (BIC, treino 1): {K}", flush=True)
    comparar_nivel(tr["Teste 1"], K).to_csv(OUT / "estrutura_nivel.csv", index=False, float_format="%.5f")

    resumo, comparacao_diag = [], []
    for periodo, y_tr in tr.items():
        rotulo = "treino1" if periodo == "Teste 1" else "treino2"
        for base in VARIANTES:
            spec = Spec(dist=base.dist, escala=base.escala, nivel=base.nivel, K=K)
            t = time.time()
            aj0 = ajustar(y_tr, spec, n_inicios=3)
            r = aj0.residuos_quantilicos()
            datas_out = tuple(aj0.datas[np.abs(r) > LIMIAR_OUTLIER])
            aj1 = ajustar(y_tr, spec, outliers=datas_out, inicial=aj0.p, n_inicios=2)
            aj0.ep = erros_padrao_delta(aj0)
            aj1.ep = erros_padrao_delta(aj1)
            print(f"{periodo} {spec.nome}: {time.time() - t:.0f}s, ll {aj0.loglik_y:.1f} -> {aj1.loglik_y:.1f}, "
                  f"outliers {len(datas_out)}", flush=True)
            for etapa, aj in (("sem_dummies", aj0), ("com_dummies", aj1)):
                resumo.append(resumo_ajuste(periodo, etapa, aj))
                with open(CACHE / f"{rotulo}_{spec.nome}_{etapa}.pkl", "wb") as fh:
                    pickle.dump(aj, fh)
                tabela_parametros(aj).to_csv(PARAMS / f"{rotulo}_{spec.nome}_{etapa}.csv", index=False, float_format="%.6g")
                testes, _ = diagnosticar(aj, OUT / "diagnosticos" / rotulo / spec.nome / etapa)
                testes.insert(0, "etapa", etapa)
                testes.insert(0, "modelo", spec.nome)
                testes.insert(0, "periodo", periodo)
                comparacao_diag.append(testes)
            pd.DataFrame({"data": [d.date() for d in datas_out], "residuo_quantilico": r[np.abs(r) > LIMIAR_OUTLIER]}).to_csv(
                PARAMS / f"{rotulo}_{spec.nome}_outliers.csv", index=False, float_format="%.3f")

    res = pd.DataFrame(resumo)
    res.to_csv(OUT / "comparacao_modelos.csv", index=False, float_format="%.6g")
    diag = pd.concat(comparacao_diag, ignore_index=True)
    diag.to_csv(OUT / "diagnosticos_testes.csv", index=False, float_format="%.6g")

    # Modelo principal: menor BIC no treino 1 (com dummies)
    sel = res[(res.periodo == "Teste 1") & (res.etapa == "com_dummies")].sort_values("BIC").iloc[0]["modelo"]
    (OUT / "modelo_escolhido.txt").write_text(sel + "\n", encoding="utf-8")
    for rotulo in ("treino1", "treino2"):
        with open(CACHE / f"{rotulo}_{sel}_com_dummies.pkl", "rb") as fh:
            aj = pickle.load(fh)
        grafico_componentes(aj, OUT / f"componentes_{rotulo}.png", f"{sel}: componentes filtrados ({rotulo})")

    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(res.round(4).to_string(index=False))
        print("Modelo escolhido pelo BIC (treino 1):", sel)
    print(f"Tempo total: {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
