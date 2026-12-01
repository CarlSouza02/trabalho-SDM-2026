from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

out = Path("../issue07/resultados_benchmarks")
out.mkdir(parents=True, exist_ok=True)

sources = {
    "AR1": (
        "resultados_AR1_GABRIEL",
        "previsoes.csv"
    ),
    "ARX1": (
        "resultados_ARX1",
        "previsoes_com_pit.csv"
    ),
    "RW_WEEKLY": (
        "resultados_WEEKLY",
        "previsoes_com_pit.csv"
    ),
    "SARIMA": (
        "resultados_SARIMA",
        "previsoes.csv"
    )
}

labels = {
    "AR1": "AR(1)",
    "ARX1": "ARX(1)",
    "RW_WEEKLY": "Seasonal RW",
    "SARIMA": "SARIMA"
}

tables = []
predictions = {}
reference = None

keys = ["test", "origin", "target", "horizon"]

for model, (folder, filename) in sources.items():

    path = Path(folder)

    diag = pd.read_csv(
        path / "pit_diagnosticos.csv"
    )

    assert len(diag) == 6

    diag.insert(0, "model", model)
    tables.append(diag)

    df = pd.read_csv(path / filename)

    assert np.isfinite(df.pit).all()
    assert df.pit.between(0, 1).all()

    check = df[keys + ["actual"]].sort_values(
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

    predictions[model] = df

result = pd.concat(tables, ignore_index=True)

assert len(result) == 24

result.to_csv(
    out / "pit_consolidado.csv",
    index=False
)

for metric in [
    "pit_mean",
    "pit_variance",
    "KS_statistic"
]:

    table = result.pivot(
        index=["test", "horizon"],
        columns="model",
        values=metric
    )

    table = table[list(sources)]
    table = table.rename(columns=labels)

    table.to_latex(
        out / f"table_{metric}.tex",
        float_format="%.4f"
    )

    print(f"\n===== {metric.upper()} =====")
    print(table.round(4))

plt.rcParams.update({
    "font.size": 10,
    "pdf.fonttype": 42,
    "axes.spines.top": False,
    "axes.spines.right": False
})

for test in ["Teste 1", "Teste 2"]:

    fig, axes = plt.subplots(
        4, 3,
        figsize=(12, 11),
        sharex=True,
        sharey=True,
        layout="constrained"
    )

    for i, model in enumerate(sources):

        df = predictions[model]

        for j, h in enumerate([1, 7, 14]):

            ax = axes[i, j]

            u = df.loc[
                (df.test == test)
                & (df.horizon == h),
                "pit"
            ]

            ax.hist(
                u,
                bins=np.linspace(0, 1, 11),
                density=True,
                edgecolor="black",
                alpha=0.8
            )

            ax.axhline(
                1,
                color="black",
                ls="--",
                lw=1
            )

            ax.set_title(
                f"{labels[model]} | h={h}"
            )

            ax.set_xlim(0, 1)

            if j == 0:
                ax.set_ylabel("Density")

            if i == 3:
                ax.set_xlabel("PIT")

    name = test.replace(" ", "_")

    fig.savefig(out / f"PIT_{name}.pdf")
    fig.savefig(out / f"PIT_{name}.png", dpi=300)

    plt.close(fig)

print("\n===== 24 DIAGNOSTICOS CONSOLIDADOS =====")
print("Alinhamento temporal aprovado")
print("Figuras e tabelas geradas")
