
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


SOURCE = Path("results/cec2017/official")
OUTPUT = Path("results/cec2017/diagnostics")
OUTPUT.mkdir(parents=True, exist_ok=True)

ALGORITHMS = ["DE", "DE-AF", "DE-ACR", "DE-AFCR"]


def main():
    raw = pd.read_csv(SOURCE / "raw_results.csv")
    data = raw[raw["function"] == "F1"]

    print("\n========== PHAN TICH CEC2017 F1 ==========")

    rows = []

    for algorithm in ALGORITHMS:
        scores = data.loc[
            data["algorithm"] == algorithm, "error"
        ].to_numpy()

        if len(scores) != 30:
            raise ValueError(
                f"{algorithm}: expected 30 runs"
            )

        row = {
            "algorithm": algorithm,
            "mean": float(np.mean(scores)),
            "median": float(np.median(scores)),
            "std": float(np.std(scores, ddof=1)),
            "best": float(np.min(scores)),
            "worst": float(np.max(scores)),
            "runs_below_1": int(np.sum(scores < 1)),
            "runs_above_100": int(np.sum(scores > 100)),
        }

        rows.append(row)

        print(f"\n{algorithm}")
        print(f"Mean: {row['mean']:.6e}")
        print(f"Median: {row['median']:.6e}")
        print(f"Std: {row['std']:.6e}")
        print(f"Best: {row['best']:.6e}")
        print(f"Worst: {row['worst']:.6e}")
        print(f"Error < 1: {row['runs_below_1']}/30")
        print(f"Error > 100: {row['runs_above_100']}/30")

    pd.DataFrame(rows).to_csv(
        OUTPUT / "f1_diagnostics.csv",
        index=False,
        encoding="utf-8-sig",
    )

    # Bieu do hoi tu tu du lieu da luu
    plt.figure(figsize=(10, 6))

    for algorithm in ALGORITHMS:
        history = pd.read_csv(
            SOURCE / f"F1_{algorithm}_history.csv"
        )

        plt.plot(
            history["evaluations"],
            np.maximum(history["mean_error"], 1e-12),
            label=algorithm,
            linewidth=2,
        )

    plt.yscale("log")
    plt.xlabel("Function Evaluations")
    plt.ylabel("Mean Error")
    plt.title("CEC2017 F1 - Convergence Analysis")
    plt.grid(True, which="both", alpha=0.3)
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        OUTPUT / "f1_convergence.png",
        dpi=300,
    )
    plt.close()

    print("\nDa luu ket qua tai:", OUTPUT)


if __name__ == "__main__":
    main()
