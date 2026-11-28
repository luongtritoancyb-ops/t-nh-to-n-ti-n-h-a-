
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from statsmodels.stats.multitest import multipletests


INPUT = Path("results/cec2017/official/raw_results.csv")
OUTPUT = Path("results/cec2017/analysis")

OUTPUT.mkdir(parents=True, exist_ok=True)

ALGORITHMS = [
    "DE",
    "DE-AF",
    "DE-ACR",
    "DE-AFCR",
    "DE-AFCR-B",
    "DE-Advanced",
]

df = pd.read_csv(INPUT)

required = {
    "function", "algorithm", "seed", "error"
}

if not required.issubset(df.columns):
    raise ValueError("Missing required columns")

if df.duplicated(
    ["function", "algorithm", "seed"]
).any():
    raise ValueError("Duplicate experiment records")

if not np.isfinite(df["error"]).all():
    raise ValueError("Invalid error values")

# 1. Thong ke mo ta
summary = (
    df.groupby(["function", "algorithm"])["error"]
    .agg(
        mean="mean",
        std="std",
        median="median",
        best="min",
        worst="max",
        runs="count",
    )
    .reset_index()
)

summary.to_csv(
    OUTPUT / "summary.csv",
    index=False,
    encoding="utf-8-sig",
)

# 2. Wilcoxon ghep cap theo seed
rows = []

for function, group in df.groupby("function"):
    pivot = group.pivot(
        index="seed",
        columns="algorithm",
        values="error",
    )

    baseline = pivot["DE"]

    for algorithm in ALGORITHMS[1:]:
        candidate = pivot[algorithm]

        paired = pd.concat(
            [baseline, candidate], axis=1
        ).dropna()

        a = paired.iloc[:, 0].to_numpy()
        b = paired.iloc[:, 1].to_numpy()

        if len(a) != 30:
            raise ValueError(
                f"Incomplete runs: {function}, {algorithm}"
            )

        differences = a - b

        if np.allclose(differences, 0, atol=0, rtol=0):
            p_value = 1.0
        else:
            p_value = float(
                wilcoxon(
                    a,
                    b,
                    alternative="two-sided",
                    zero_method="wilcox",
                ).pvalue
            )

        rows.append({
            "function": function,
            "comparison": f"DE vs {algorithm}",
            "p_value": p_value,
            "wins": int(np.sum(b < a)),
            "losses": int(np.sum(b > a)),
            "ties": int(np.sum(b == a)),
            "mean_DE": float(np.mean(a)),
            "mean_candidate": float(np.mean(b)),
        })

tests = pd.DataFrame(rows)

# 3. Holm correction cho toan bo phep so sanh
_, p_adjusted, _, _ = multipletests(
    tests["p_value"],
    alpha=0.05,
    method="holm",
)

tests["p_holm"] = p_adjusted
tests["significant"] = p_adjusted < 0.05

tests.to_csv(
    OUTPUT / "statistical_tests.csv",
    index=False,
    encoding="utf-8-sig",
)

# 4. Boxplot cho tung ham
for function, group in df.groupby("function"):
    data = [
        group.loc[
            group["algorithm"] == algorithm,
            "error",
        ].to_numpy()
        for algorithm in ALGORITHMS
    ]

    fig, ax = plt.subplots(figsize=(9, 6))

    ax.boxplot(data, tick_labels=ALGORITHMS)

    ax.set_yscale("symlog", linthresh=1e-8)
    ax.set_title(f"CEC2017 {function} - 30 Runs")
    ax.set_ylabel("Error (symlog scale)")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()

    fig.savefig(
        OUTPUT / f"{function}_boxplot.png",
        dpi=300,
    )
    plt.close(fig)

# 5. In ket qua
print("\n===== THONG KE TONG HOP =====")
print(
    summary[
        ["function", "algorithm", "mean", "std", "median"]
    ].to_string(index=False)
)

print("\n===== WILCOXON + HOLM =====")
print(
    tests[
        [
            "function", "comparison",
            "wins", "losses",
            "p_value", "p_holm",
            "significant",
        ]
    ].to_string(index=False)
)

print("\nSo phep kiem dinh:", len(tests))
print(
    "So khac biet co y nghia:",
    int(tests["significant"].sum()),
)
print("\nOutput:", OUTPUT)
