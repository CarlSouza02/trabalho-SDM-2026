from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

source = Path("resultados_CONSOLIDADOS")
out = Path("../issue07/resultados_benchmarks")
out.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(
    source / "metricas_4_benchmarks.csv"
)

models = ["AR1", "ARX1", "RW_WEEKLY", "SARIMA"]

labels = {
    "AR1": "AR(1)",
    "ARX1": "ARX(1)",
    "RW_WEEKLY": "Seasonal RW",
    "SARIMA": "SARIMA"
}

colors = ["#64748b", "#d97706", "#168b92", "#4978cd"]

plt.rcParams.update({
    "font.size": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42
})

for metric in [
    "MAE", "RMSE", "CRPS",
    "coverage90", "width90", "bias"
]:

    fig, axes = plt.subplots(
        1, 2,
        figsize=(12, 4.8),
        layout="constrained"
    )

    for i, test in enumerate(
        ["Teste 1", "Teste 2"]
    ):

        ax = axes[i]
        x = np.arange(3)
        width = 0.19

        for j, model in enumerate(models):

            g = df.loc[
                (df.test == test)
                & (df.model == model)
            ].sort_values("horizon")

            values = g[metric].to_numpy()

            if metric == "coverage90":
                values = 100 * values

            ax.bar(
                x + (j-1.5)*width,
                values,
                width=width,
                label=labels[model],
                color=colors[j]
            )

        ax.set_xticks(x, [1, 7, 14])
        ax.set_xlabel("Forecast horizon (days)")
        ax.set_title(f"Test {i+1}")
        ax.grid(axis="y", alpha=0.2)

        if metric == "coverage90":
            ax.axhline(90, ls="--", color="black")
            ax.set_ylim(0, 105)
            ax.set_ylabel("Coverage (%)")
        else:
            ax.set_ylabel(f"{metric} (MWmed)")

    axes[0].legend(
        fontsize=8, ncol=2
    )

    fig.savefig(out / f"{metric}.pdf")
    fig.savefig(out / f"{metric}.png", dpi=300)

    plt.close(fig)

    table = df.pivot(
        index=["test", "horizon"],
        columns="model",
        values=metric
    )[models]

    if metric == "coverage90":
        table = 100 * table

    table = table.rename(columns=labels)

    table.to_latex(
        out / f"table_{metric}.tex",
        float_format="%.2f"
    )

print("\n===== FIGURAS E TABELAS GERADAS =====")

for p in sorted(out.iterdir()):
    print(p)
