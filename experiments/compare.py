
from pathlib import Path
import csv

import numpy as np
import matplotlib.pyplot as plt

from algorithms.de import differential_evolution
from benchmarks.functions import (
    sphere,
    rastrigin,
    ackley,
    rosenbrock,
    griewank,
)


BENCHMARKS = {
    "Sphere": (sphere, (-5.12, 5.12)),
    "Rastrigin": (rastrigin, (-5.12, 5.12)),
    "Ackley": (ackley, (-32.768, 32.768)),
    "Rosenbrock": (rosenbrock, (-5, 10)),
    "Griewank": (griewank, (-600, 600)),
}

DIMENSIONS = 10
POPULATION_SIZE = 50
GENERATIONS = 300
RUNS = 5


def run_experiments():
    Path("results").mkdir(exist_ok=True)

    rows = []

    for name, (function, bound) in BENCHMARKS.items():
        print(f"\nDang kiem thu: {name}")

        fitness_values = []
        histories = []

        bounds = [bound] * DIMENSIONS

        for run in range(RUNS):
            result = differential_evolution(
                objective_function=function,
                bounds=bounds,
                population_size=POPULATION_SIZE,
                generations=GENERATIONS,
                F=0.5,
                CR=0.9,
                seed=42 + run,
            )

            fitness_values.append(result["best_fitness"])
            histories.append(result["history"])

            print(
                f"Run {run + 1}: "
                f"{result['best_fitness']:.8e}"
            )

        values = np.array(fitness_values)

        row = {
            "benchmark": name,
            "dimension": DIMENSIONS,
            "runs": RUNS,
            "best": float(np.min(values)),
            "worst": float(np.max(values)),
            "mean": float(np.mean(values)),
            "median": float(np.median(values)),
            "std": float(np.std(values)),
        }

        rows.append(row)

        # Ve duong hoi tu trung binh
        histories = np.array(histories)
        mean_history = np.mean(histories, axis=0)

        plt.figure(figsize=(9, 5))
        plt.semilogy(
            np.arange(len(mean_history)),
            np.maximum(mean_history, 1e-15),
            label="Basic DE",
        )

        plt.title(f"DE Convergence - {name}")
        plt.xlabel("Generation")
        plt.ylabel("Mean Best Fitness")
        plt.grid(True)
        plt.legend()
        plt.tight_layout()

        plt.savefig(
            f"results/{name.lower()}_convergence.png",
            dpi=300,
        )
        plt.close()

    # Xuat ket qua CSV
    output = Path("results/de_benchmark_results.csv")

    with output.open(
        "w", newline="", encoding="utf-8-sig"
    ) as file:
        writer = csv.DictWriter(
            file, fieldnames=rows[0].keys()
        )
        writer.writeheader()
        writer.writerows(rows)

    print("\n========== TONG KET ==========")

    for row in rows:
        print(
            f"{row['benchmark']:12s} | "
            f"Mean: {row['mean']:.6e} | "
            f"Std: {row['std']:.6e}"
        )

    print(f"\nDa luu ket qua: {output}")


if __name__ == "__main__":
    run_experiments()
