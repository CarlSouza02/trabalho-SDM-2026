from pathlib import Path
import pandas as pd

from previsao import load_ons, run, metrics, WeeklyDemo

y = load_ons(str(Path(__file__).resolve().parents[3] / "dados/ONS_CARGA_ENERGIA_2016_2026.xlsx"))

out = Path("resultados_WEEKLY")
out.mkdir(exist_ok=True)

rows, meta = run(
    y,
    WeeklyDemo(),
    horizons=(1, 7, 14),
    n_paths=1000,
    seed=2026
)

result = metrics(rows)

rows.to_csv(out / "previsoes.csv", index=False)
meta.to_csv(out / "metadados.csv", index=False)
result.to_csv(out / "metricas.csv", index=False)

sources = {
    "AR1": "resultados_AR1_GABRIEL",
    "ARX1": "resultados_ARX1",
    "RW_WEEKLY": "resultados_WEEKLY"
}

tables = []
reference = None

keys = ["test", "origin", "target", "horizon"]

for model, folder in sources.items():

    pred = pd.read_csv(
        Path(folder) / "previsoes.csv"
    )

    check = pred[keys + ["actual"]].sort_values(
        keys
    ).reset_index(drop=True)

    if reference is None:
        reference = check
    else:
        pd.testing.assert_frame_equal(
            reference,
            check,
            check_exact=False,
            rtol=1e-10,
            atol=1e-8
        )

    m = pd.read_csv(
        Path(folder) / "metricas.csv"
    )

    m.insert(0, "model", model)
    tables.append(m)

consolidated = pd.concat(
    tables, ignore_index=True
)

dest = Path("resultados_CONSOLIDADOS")
dest.mkdir(exist_ok=True)

consolidated.to_csv(
    dest / "metricas_benchmarks.csv",
    index=False
)

print("\n===== COMPARACAO CRPS =====")

print(
    consolidated.pivot(
        index=["test", "horizon"],
        columns="model",
        values="CRPS"
    ).round(2)
)

print("\n===== COMPARACAO MAE =====")

print(
    consolidated.pivot(
        index=["test", "horizon"],
        columns="model",
        values="MAE"
    ).round(2)
)

print("\n===== COMPARACAO COBERTURA =====")

print(
    (100 * consolidated.pivot(
        index=["test", "horizon"],
        columns="model",
        values="coverage90"
    )).round(2)
)

print("\n===== RANKING POR CRPS =====")

ranking = consolidated.sort_values(
    ["test", "horizon", "CRPS"]
)

print(
    ranking[
        ["test", "horizon", "model", "CRPS"]
    ].to_string(index=False)
)

print("\n===== ALINHAMENTO TEMPORAL APROVADO =====")
