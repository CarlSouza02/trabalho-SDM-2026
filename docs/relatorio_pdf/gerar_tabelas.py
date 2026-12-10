#!/usr/bin/env python3
"""Regenera tabelas LaTeX de comparação a partir dos CSVs consolidados."""

from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "resultados" / "comparacao"
OUT = Path(__file__).resolve().parent / "tabelas"
OUT.mkdir(parents=True, exist_ok=True)

ARQUIVOS = [
    "tabela_CRPS.csv",
    "tabela_MAE.csv",
    "tabela_RMSE.csv",
    "tabela_MASE.csv",
    "tabela_WAPE_pct.csv",
    "tabela_coverage90.csv",
    "tabela_width90.csv",
    "tabela_bias.csv",
]

for nome in ARQUIVOS:
    src = SRC / nome
    if not src.exists():
        raise FileNotFoundError(src)

    df = pd.read_csv(src, index_col=0)
    destino = OUT / f"{src.stem}.tex"
    destino.write_text(
        df.to_latex(
            escape=False,
            float_format=lambda x: f"{x:.3f}",
            na_rep="",
        ),
        encoding="utf-8",
    )
    print(destino)

print("Tabelas regeneradas com sucesso.")
