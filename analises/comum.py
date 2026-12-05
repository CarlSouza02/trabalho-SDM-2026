"""Funções compartilhadas pelas análises: caminhos, leitura da série e calendário."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]
PLANILHA = RAIZ / "dados" / "ONS_CARGA_ENERGIA_2016_2026.xlsx"
RESULTADOS = RAIZ / "resultados"
CARLOS_05 = RAIZ / "contribuicoes" / "carlos" / "issue05"
CARLOS_04 = RAIZ / "contribuicoes" / "carlos" / "issue04"

# Mesmo protocolo das branches de benchmark (issue #5)
TESTES = [("Teste 1", "2023-01-01", "2024-12-31"), ("Teste 2", "2025-01-01", "2026-12-31")]
HORIZONTES = (1, 7, 14)
N_TRAJETORIAS = 1000
SEMENTE = 2026

# Mudanças de definição da carga pela ONS (ver docs/auditoria_base_ons.md)
QUEBRAS = {"degrau_2021_03": "2021-03-01", "degrau_2023_04": "2023-04-29"}

sys.path.insert(0, str(RAIZ))
sys.path.insert(0, str(CARLOS_05))
sys.path.insert(0, str(CARLOS_04))

from auditoria_carga import feriados  # noqa: E402


def carregar_sin() -> pd.Series:
    """Série diária do SIN (MWmed) da planilha versionada, a mesma usada nos benchmarks."""
    from previsao import load_ons

    return load_ons(str(PLANILHA))


def pasta(*partes) -> Path:
    p = RESULTADOS.joinpath(*partes)
    p.mkdir(parents=True, exist_ok=True)
    return p


def calendario(datas: pd.DatetimeIndex) -> pd.DataFrame:
    """Variáveis de calendário determinísticas (conhecidas para qualquer data futura).

    - dia da semana: dummies de terça a domingo (segunda é a referência);
    - feriados nacionais em dia útil (seg-sex) e no sábado; feriado no domingo não muda o dia;
    - Natal/Ano Novo e vésperas, separados por terem efeito muito maior;
    - Carnaval (segunda e terça) e Quarta de Cinzas;
    - pontes: segunda antes de feriado na terça e sexta depois de feriado na quinta;
    - dias úteis entre o Natal e o Ano Novo.
    """
    fer = feriados(range(datas.year.min() - 1, datas.year.max() + 2))
    dow = datas.dayofweek
    nome = pd.Series([fer.get(d, "") for d in datas], index=datas)
    natal = nome.isin(["Véspera de Natal", "Natal", "Véspera de Ano Novo", "Confraternização Universal"])
    carnaval = nome.str.startswith("Carnaval")
    cinzas = nome.eq("Quarta de Cinzas")
    comum = nome.ne("") & ~natal & ~carnaval & ~cinzas
    um = pd.Timedelta(days=1)
    ponte = np.array([
        (d.dayofweek == 0 and (d + um) in fer and fer[d + um] not in ("Quarta de Cinzas",))
        or (d.dayofweek == 4 and (d - um) in fer and fer[d - um] not in ("Quarta de Cinzas",))
        for d in datas
    ]) & nome.eq("").to_numpy()
    fim_ano = (((datas.month == 12) & (datas.day >= 26)) | ((datas.month == 1) & (datas.day == 2))) & nome.eq("").to_numpy() & (dow < 5)

    X = pd.DataFrame(index=datas)
    for k, rotulo in enumerate(["ter", "qua", "qui", "sex", "sab", "dom"], start=1):
        X[f"dow_{rotulo}"] = (dow == k).astype(float)
    X["feriado_util"] = (comum & (dow < 5)).astype(float).to_numpy()
    X["feriado_sab"] = (comum & (dow == 5)).astype(float).to_numpy()
    X["natal_ano_novo"] = (natal & (dow < 6)).astype(float).to_numpy()
    X["carnaval"] = carnaval.astype(float).to_numpy()
    X["cinzas"] = cinzas.astype(float).to_numpy()
    X["ponte"] = ponte.astype(float)
    X["fim_de_ano"] = fim_ano.astype(float)
    return X


def fourier_anual(datas: pd.DatetimeIndex, K: int) -> pd.DataFrame:
    """Harmônicos anuais na fração do ano: (dia do ano - 1) / dias do ano.
    Usar a fração (e não t/365,25) alinha o ciclo ao calendário também nos anos bissextos."""
    dias_ano = np.where(datas.is_leap_year, 366.0, 365.0)
    tau = (datas.dayofyear.to_numpy() - 1) / dias_ano
    cols = {}
    for k in range(1, K + 1):
        cols[f"cos{k}"] = np.cos(2 * np.pi * k * tau)
        cols[f"sin{k}"] = np.sin(2 * np.pi * k * tau)
    return pd.DataFrame(cols, index=datas)


def degraus(datas: pd.DatetimeIndex, ate: pd.Timestamp | None = None) -> pd.DataFrame:
    """Degraus nas datas de mudança de definição. Só entram degraus observáveis até `ate`
    (um degrau sem nenhuma observação depois dele não é identificável no treino)."""
    X = pd.DataFrame(index=datas)
    for nome, d in QUEBRAS.items():
        d = pd.Timestamp(d)
        if ate is None or d <= ate:
            X[nome] = (datas >= d).astype(float)
    return X
