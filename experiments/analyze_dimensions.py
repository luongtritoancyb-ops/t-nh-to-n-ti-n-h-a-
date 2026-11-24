
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon


INPUT = Path("results/dimensions/raw_results.csv")
OUTPUT = Path("results/dimensions/analysis")
OUTPUT.mkdir(parents=True, exist_ok=True)

ALGORITHMS = ["DE", "DE-AF", "DE-ACR", "DE-AFCR"]
DIMENSIONS = [10, 30, 50]

df = pd.read_csv(INPUT)

# 1. Thong ke tong hop
summary = (
    df.groupby(
        ["benchmark", "dimension", "algorithm"]
    )["fitness"]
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

# 2. Kiem dinh Wilcoxon theo cap seed
tests = []

for (benchmark, dimension), group in df.groupby(
    ["benchmark", "dimension"]
):
    pivot = group.pivot(
        index="seed",
        columns="algorithm",
        values="fitness",
    )

    baseline = pivot["DE"]

    for algorithm in ALGORITHMS[1:]:
        candidate = pivot[algorithm]
        differences = baseline - candidate

        if np.all(differences == 0):
            p_value = 1.0
        else:
            p_value = wilcoxon(
                baseline,
                candidate,
                alternative="two-sided",
            ).pvalue

        tests.append({
            "benchmark": benchmark,
            "dimension": dimension,
            "algorithm": algorithm,
            "mean_DE": baseline.mean(),
            "mean_algorithm": candidate.mean(),
            "p_value": float(p_value),
        })

tests_df = pd.DataFrame(tests)

# 3. Hieu chinh Holm cho toan bo phep kiem dinh
m = len(tests_df)
order = np.argsort(tests_df["p_value"].to_numpy())
sorted_p = tests_df["p_value"].to_numpy()[order]

adjusted_sorted = np.maximum.accumulate(
    sorted_p * np.arange(m, 0, -1)
)
adjusted_sorted = np.minimum(adjusted_sorted, 1.0)

adjusted = np.empty(m)
adjusted[order] = adjusted_sorted

tests_df["p_holm"] = adjusted
tests_df["significant_05"] = adjusted < 0.05

tests_df.to_csv(
    OUTPUT / "statistical_tests.csv",
    index=False,
    encoding="utf-8-sig",
)

# 4. Ve bieu do sai so theo so chieu
for benchmark, group in summary.groupby("benchmark"):
    plt.figure(figsize=(9, 6))

    for algorithm in ALGORITHMS:
        data = group[
            group["algorithm"] == algorithm
        ].sort_values("dimension")

        plt.plot(
            data["dimension"],
            np.maximum(
                data["mean"].to_numpy(),
                1e-16,
            ),
            marker="o",
            label=algorithm,
        )

    plt.yscale("log")
    plt.xticks(DIMENSIONS)
    plt.xlabel("Dimension")
    plt.ylabel("Mean Best Fitness (log scale)")
    plt.title(f"Dimension Analysis - {benchmark}")
    plt.legend()
    plt.grid(True, which="both", alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        OUTPUT / f"{benchmark.lower()}_dimension.png",
        dpi=300,
    )
    plt.close()

# 5. Xuat bang xep hang theo Mean
summary["rank"] = (
    summary.groupby(
        ["benchmark", "dimension"]
    )["mean"]
    .rank(method="min")
)

summary.to_csv(
    OUTPUT / "ranking.csv",
    index=False,
    encoding="utf-8-sig",
)

print("\n===== KET QUA PHAN TICH =====")
print("So phep kiem dinh:", m)
print(
    "Co y nghia sau Holm:",
    int(tests_df["significant_05"].sum()),
)

print("\n===== RANK 1 =====")
print(
    summary[summary["rank"] == 1][
        ["benchmark", "dimension", "algorithm", "mean"]
    ].to_string(index=False)
)

print("\nDa luu ket qua tai:", OUTPUT)
