
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


INPUT = Path("results/cec2017/official")
OUTPUT = Path("results/cec2017/figures")
OUTPUT.mkdir(parents=True, exist_ok=True)

FUNCTIONS = ["F1", "F5", "F10"]
ALGORITHMS = ["DE", "DE-AF", "DE-ACR", "DE-AFCR"]

# 1. Ve bieu do hoi tu
for function in FUNCTIONS:
    plt.figure(figsize=(10, 6))

    for algorithm in ALGORITHMS:
        path = INPUT / f"{function}_{algorithm}_history.csv"

        df = pd.read_csv(path)

        plt.semilogy(
            df["evaluations"],
            np.maximum(df["mean_error"], 1e-12),
            label=algorithm,
            linewidth=2,
        )

    plt.title(f"CEC2017 {function} - Convergence")
    plt.xlabel("Function Evaluations (FEs)")
    plt.ylabel("Mean Error (log scale)")
    plt.legend()
    plt.grid(True, which="both", alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        OUTPUT / f"{function}_convergence.png",
        dpi=300,
    )
    plt.close()

# 2. Ve boxplot
raw = pd.read_csv(INPUT / "raw_results.csv")

for function in FUNCTIONS:
    subset = raw[raw["function"] == function]

    data = [
        subset[
            subset["algorithm"] == algorithm
        ]["error"].to_numpy()
        for algorithm in ALGORITHMS
    ]

    plt.figure(figsize=(9, 6))

    plt.boxplot(
        data,
        tick_labels=ALGORITHMS,
        showmeans=True,
    )

    plt.yscale("symlog", linthresh=1e-8)
    plt.title(f"CEC2017 {function} - Error Distribution")
    plt.ylabel("Final Error (symlog scale)")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        OUTPUT / f"{function}_boxplot.png",
        dpi=300,
    )
    plt.close()

# 3. In thong bao
print("\n===== HOAN THANH BIEU DO CEC2017 =====")

for path in sorted(OUTPUT.glob("*.png")):
    print(path)

print("\nTong so bieu do:", len(list(OUTPUT.glob("*.png"))))
