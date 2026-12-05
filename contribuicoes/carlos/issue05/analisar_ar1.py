from pathlib import Path
import runpy
import numpy as np
import pandas as pd

out = Path("resultados_AR1_GABRIEL")

df = pd.read_csv(
    out / "previsoes.csv",
    parse_dates=["origin", "target"]
)

audit = runpy.run_path(
    "../dados_integrados/auditoria_gabriel.py"
)

feriados = audit["feriados"](
    range(2016, 2027)
)

ext = pd.read_csv(
    "../dados_integrados/extremos_gabriel.csv",
    parse_dates=["data"]
)

ext = ext.loc[ext["serie"] == "SIN"]

df["feriado"] = df["target"].map(feriados)
df["eh_feriado"] = df["feriado"].notna()

df["mad_extremo"] = df["target"].isin(ext["data"])

df["regime"] = np.select(
    [
        df.target < pd.Timestamp("2021-03-01"),
        df.target < pd.Timestamp("2023-04-29")
    ],
    ["R1", "R2"],
    default="R3"
)

df["erro"] = df["mean_analytic"] - df["actual"]
df["erro_abs"] = df["erro"].abs()
df["erro2"] = df["erro"]**2

df["outlier_pit"] = (
    df["quantile_residual"].abs() > 3.5
)

def resumir(grupos):
    result = df.groupby(grupos).agg(
        n=("actual", "size"),
        MAE=("erro_abs", "mean"),
        MSE=("erro2", "mean"),
        bias=("erro", "mean"),
        CRPS=("crps", "mean"),
        PIT_mean=("pit", "mean"),
        PIT_var=("pit", "var")
    ).reset_index()

    result["RMSE"] = np.sqrt(result.pop("MSE"))
    return result

for nome, grupos in [
    ("regimes", ["test", "horizon", "regime"]),
    ("feriados", ["test", "horizon", "eh_feriado"]),
    ("mad", ["test", "horizon", "mad_extremo"])
]:
    result = resumir(grupos)

    result.to_csv(
        out / f"analise_{nome}.csv",
        index=False
    )

    print(f"\n===== ANALISE {nome.upper()} =====")
    print(result.round(4).to_string(index=False))

h1 = df.loc[df.horizon == 1]

cross = pd.crosstab(
    h1["mad_extremo"],
    h1["outlier_pit"],
    margins=True
)

print("\n===== MAD GABRIEL x OUTLIERS PIT =====")
print(cross)

cross.to_csv(out / "comparacao_outliers.csv")

df.to_csv(
    out / "previsoes_auditadas.csv",
    index=False
)

print("\n===== ANALISE CONCLUIDA =====")
