
from pathlib import Path
import csv

import matplotlib.pyplot as plt
import numpy as np

from algorithms.de import differential_evolution
from algorithms.de_adaptive_f import (
    differential_evolution_adaptive_f,
)
from algorithms.de_adaptive_cr import (
    differential_evolution_adaptive_cr,
)
from algorithms.adaptive_de import (
    differential_evolution_adaptive,
)
from benchmarks.functions import (
    sphere, rastrigin, ackley,
    rosenbrock, griewank,
)


BENCHMARKS = {
    "Sphere": (sphere, (-5.12, 5.12)),
    "Rastrigin": (rastrigin, (-5.12, 5.12)),
    "Ackley": (ackley, (-32.768, 32.768)),
    "Rosenbrock": (rosenbrock, (-5, 10)),
    "Griewank": (griewank, (-600, 600)),
}

ALGORITHMS = {
    "DE": differential_evolution,
    "DE-AF": differential_evolution_adaptive_f,
    "DE-ACR": differential_evolution_adaptive_cr,
    "DE-AFCR": differential_evolution_adaptive,
}

DIMENSION = 10
POPULATION_SIZE = 50
GENERATIONS = 300
RUNS = 5


def run():
    output = Path("results")
    output.mkdir(exist_ok=True)

    rows = []

    for name, (function, bound) in BENCHMARKS.items():
        print(f"\n========== {name} ==========")

        bounds = [bound] * DIMENSION
        results = {}

        for alg_name, algorithm in ALGORITHMS.items():
            scores = []
            histories = []

            for run_id in range(RUNS):
                result = algorithm(
                    objective_function=function,
                    bounds=bounds,
                    population_size=POPULATION_SIZE,
                    generations=GENERATIONS,
                    seed=42 + run_id,
                )

                scores.append(result["best_fitness"])
                histories.append(result["history"])

            scores = np.asarray(scores)
            histories = np.asarray(histories)

            results[alg_name] = {
                "scores": scores,
                "histories": histories,
            }

            row = {
                "benchmark": name,
                "algorithm": alg_name,
                "dimension": DIMENSION,
                "runs": RUNS,
                "mean": float(np.mean(scores)),
                "std": float(np.std(scores, ddof=1)),
                "best": float(np.min(scores)),
                "worst": float(np.max(scores)),
                "median": float(np.median(scores)),
            }

            rows.append(row)

            print(
                f"{alg_name:8s} | "
                f"Mean={row['mean']:.8e} | "
                f"Std={row['std']:.8e}"
            )

        # Ve bieu do hoi tu 4 thuat toan
        plt.figure(figsize=(10, 6))

        for alg_name, data in results.items():
            mean_history = np.mean(
                data["histories"], axis=0
            )

            plt.semilogy(
                np.maximum(mean_history, 1e-15),
                label=alg_name,
            )

        plt.title(f"Algorithm Comparison - {name}")
        plt.xlabel("Generation")
        plt.ylabel("Mean Best Fitness")
        plt.legend()
        plt.grid(True)
        plt.tight_layout()

        plt.savefig(
            output / f"{name.lower()}_all.png",
            dpi=300,
        )
        plt.close()

    csv_path = output / "compare_all_results.csv"

    with csv_path.open(
        "w",
        newline="",
        encoding="utf-8-sig",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=rows[0].keys(),
        )
        writer.writeheader()
        writer.writerows(rows)

    print("\nHoan thanh so sanh 4 thuat toan!")
    print("Ket qua:", csv_path)


if __name__ == "__main__":
    run()
