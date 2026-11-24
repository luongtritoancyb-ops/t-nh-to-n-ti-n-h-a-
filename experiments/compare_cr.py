
from pathlib import Path
import csv

import numpy as np
import matplotlib.pyplot as plt

from algorithms.de import differential_evolution
from algorithms.de_adaptive_cr import (
    differential_evolution_adaptive_cr,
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

DIMENSION = 10
POPULATION_SIZE = 50
GENERATIONS = 300
RUNS = 5


def run():
    output = Path("results")
    output.mkdir(exist_ok=True)
    rows = []

    for name, (function, bound) in BENCHMARKS.items():
        print(f"\n===== {name} =====")

        bounds = [bound] * DIMENSION
        scores_de = []
        scores_cr = []
        histories_de = []
        histories_cr = []
        cr_histories = []

        for run_id in range(RUNS):
            seed = 42 + run_id

            basic = differential_evolution(
                objective_function=function,
                bounds=bounds,
                population_size=POPULATION_SIZE,
                generations=GENERATIONS,
                F=0.5,
                CR=0.9,
                seed=seed,
            )

            adaptive = differential_evolution_adaptive_cr(
                objective_function=function,
                bounds=bounds,
                population_size=POPULATION_SIZE,
                generations=GENERATIONS,
                F=0.5,
                CR_initial=0.9,
                tau_CR=0.1,
                seed=seed,
            )

            scores_de.append(basic["best_fitness"])
            scores_cr.append(adaptive["best_fitness"])

            histories_de.append(basic["history"])
            histories_cr.append(adaptive["history"])
            cr_histories.append(adaptive["CR_history"])

            print(
                f"Run {run_id + 1}: "
                f"DE={basic['best_fitness']:.6e} | "
                f"DE-ACR={adaptive['best_fitness']:.6e}"
            )

        for label, values in [
            ("DE", scores_de),
            ("DE-ACR", scores_cr),
        ]:
            values = np.asarray(values)

            rows.append({
                "benchmark": name,
                "algorithm": label,
                "dimension": DIMENSION,
                "runs": RUNS,
                "mean": float(np.mean(values)),
                "std": float(np.std(values, ddof=1)),
                "best": float(np.min(values)),
                "worst": float(np.max(values)),
                "median": float(np.median(values)),
            })

        mean_de = np.mean(histories_de, axis=0)
        mean_cr = np.mean(histories_cr, axis=0)

        # Bieu do hoi tu
        plt.figure(figsize=(10, 6))

        plt.semilogy(
            np.maximum(mean_de, 1e-15),
            label="Basic DE",
        )

        plt.semilogy(
            np.maximum(mean_cr, 1e-15),
            label="DE-ACR",
        )

        plt.xlabel("Generation")
        plt.ylabel("Mean Best Fitness")
        plt.title(f"Convergence - {name}")
        plt.legend()
        plt.grid(True)
        plt.tight_layout()

        plt.savefig(
            output / f"{name.lower()}_compare_cr.png",
            dpi=300,
        )
        plt.close()

        # Bieu do thay doi CR
        mean_cr_history = np.mean(
            cr_histories, axis=0
        )

        plt.figure(figsize=(10, 5))
        plt.plot(
            mean_cr_history,
            label="Mean Adaptive CR",
        )
        plt.axhline(
            0.9,
            linestyle="--",
            label="Basic DE CR=0.9",
        )

        plt.xlabel("Generation")
        plt.ylabel("Mean CR")
        plt.title(f"Adaptive CR - {name}")
        plt.legend()
        plt.grid(True)
        plt.tight_layout()

        plt.savefig(
            output / f"{name.lower()}_cr_history.png",
            dpi=300,
        )
        plt.close()

        print(
            f"Mean DE: {np.mean(scores_de):.6e}"
        )
        print(
            f"Mean DE-ACR: {np.mean(scores_cr):.6e}"
        )

    csv_path = output / "compare_cr_results.csv"

    with csv_path.open(
        "w", newline="", encoding="utf-8-sig"
    ) as file:
        writer = csv.DictWriter(
            file, fieldnames=rows[0].keys()
        )
        writer.writeheader()
        writer.writerows(rows)

    print("\nDa luu:", csv_path)


if __name__ == "__main__":
    run()
