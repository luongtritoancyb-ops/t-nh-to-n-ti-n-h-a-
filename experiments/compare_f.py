
from pathlib import Path
import csv

import matplotlib.pyplot as plt
import numpy as np

from algorithms.de import differential_evolution
from algorithms.de_adaptive_f import (
    differential_evolution_adaptive_f,
)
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

DIMENSION = 10
POPULATION_SIZE = 50
GENERATIONS = 300
RUNS = 5


def run():
    output_dir = Path("results")
    output_dir.mkdir(exist_ok=True)

    rows = []

    for name, (function, bound) in BENCHMARKS.items():
        print(f"\n===== {name} =====")

        bounds = [bound] * DIMENSION

        basic_scores = []
        adaptive_scores = []

        basic_histories = []
        adaptive_histories = []
        f_histories = []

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

            adaptive = differential_evolution_adaptive_f(
                objective_function=function,
                bounds=bounds,
                population_size=POPULATION_SIZE,
                generations=GENERATIONS,
                CR=0.9,
                seed=seed,
            )

            basic_scores.append(basic["best_fitness"])
            adaptive_scores.append(adaptive["best_fitness"])

            basic_histories.append(basic["history"])
            adaptive_histories.append(adaptive["history"])
            f_histories.append(adaptive["F_history"])

            print(
                f"Run {run_id + 1}: "
                f"DE={basic['best_fitness']:.6e} | "
                f"DE-AF={adaptive['best_fitness']:.6e}"
            )

        basic_scores = np.array(basic_scores)
        adaptive_scores = np.array(adaptive_scores)

        for algorithm, scores in [
            ("DE", basic_scores),
            ("DE-AF", adaptive_scores),
        ]:
            rows.append({
                "benchmark": name,
                "algorithm": algorithm,
                "dimension": DIMENSION,
                "runs": RUNS,
                "mean": float(np.mean(scores)),
                "std": float(np.std(scores, ddof=1)),
                "best": float(np.min(scores)),
                "worst": float(np.max(scores)),
                "median": float(np.median(scores)),
            })

        # Bieu do hoi tu
        plt.figure(figsize=(10, 6))

        for label, histories in [
            ("DE", basic_histories),
            ("DE-AF", adaptive_histories),
        ]:
            mean_history = np.mean(histories, axis=0)

            plt.semilogy(
                np.maximum(mean_history, 1e-15),
                label=label,
            )

        plt.title(f"Convergence - {name}")
        plt.xlabel("Generation")
        plt.ylabel("Mean Best Fitness")
        plt.legend()
        plt.grid(True)
        plt.tight_layout()

        plt.savefig(
            output_dir / f"{name.lower()}_compare_f.png",
            dpi=300,
        )
        plt.close()

        # Bieu do F thay doi
        mean_f = np.mean(f_histories, axis=0)

        plt.figure(figsize=(10, 5))
        plt.plot(mean_f, label="Mean F")
        plt.axhline(
            0.5,
            linestyle="--",
            label="Basic DE F=0.5",
        )

        plt.xlabel("Generation")
        plt.ylabel("Mean F")
        plt.title(f"Adaptive F - {name}")
        plt.legend()
        plt.grid(True)
        plt.tight_layout()

        plt.savefig(
            output_dir / f"{name.lower()}_f_history.png",
            dpi=300,
        )
        plt.close()

        print(
            f"Mean DE: {np.mean(basic_scores):.6e}"
        )
        print(
            f"Mean DE-AF: {np.mean(adaptive_scores):.6e}"
        )

    csv_path = output_dir / "compare_f_results.csv"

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

    print("\nDa luu:", csv_path)


if __name__ == "__main__":
    run()
