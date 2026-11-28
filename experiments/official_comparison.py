
from pathlib import Path
import csv

import numpy as np
from scipy.stats import wilcoxon

from algorithms.de import differential_evolution
from algorithms.de_adaptive_f import differential_evolution_adaptive_f
from algorithms.de_adaptive_cr import differential_evolution_adaptive_cr
from algorithms.adaptive_de import differential_evolution_adaptive

from benchmarks.functions import (
    sphere, rastrigin, ackley, rosenbrock, griewank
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
RUNS = 30


def append_csv(path, rows):
    if not rows:
        return

    if isinstance(rows, dict):
        rows = [rows]

    file_exists = path.exists() and path.stat().st_size > 0
    encoding = "utf-8" if file_exists else "utf-8-sig"

    with path.open(
        "a", newline="", encoding=encoding
    ) as file:
        writer = csv.DictWriter(
            file, fieldnames=rows[0].keys()
        )
        if not file_exists:
            writer.writeheader()
        writer.writerows(rows)


def main():
    output = Path("results/official")
    output.mkdir(parents=True, exist_ok=True)

    raw_path = output / "raw_results.csv"
    summary_path = output / "summary_results.csv"
    raw_path.unlink(missing_ok=True)
    summary_path.unlink(missing_ok=True)

    for name, (function, bound) in BENCHMARKS.items():
        print(f"\n========== {name} ==========")

        bounds = [bound] * DIMENSION
        scores = {}

        for alg_name, algorithm in ALGORITHMS.items():
            values = []

            for run_id in range(RUNS):
                seed = 1000 + run_id

                result = algorithm(
                    objective_function=function,
                    bounds=bounds,
                    population_size=POPULATION_SIZE,
                    generations=GENERATIONS,
                    seed=seed,
                )

                score = float(result["best_fitness"])
                values.append(score)

                raw_row = {
                    "benchmark": name,
                    "algorithm": alg_name,
                    "dimension": DIMENSION,
                    "run": run_id + 1,
                    "seed": seed,
                    "fitness": score,
                    "evaluations": result["evaluations"],
                }
                append_csv(raw_path, raw_row)

            scores[alg_name] = np.asarray(values)

            print(
                f"{alg_name:8s} | "
                f"Mean={np.mean(values):.8e} | "
                f"Std={np.std(values, ddof=1):.8e}"
            )

        # So sanh voi DE goc theo cung seed
        baseline = scores["DE"]

        for alg_name, values in scores.items():
            if alg_name == "DE":
                p_value = None
            else:
                differences = baseline - values

                if np.all(differences == 0):
                    p_value = 1.0
                else:
                    p_value = float(
                        wilcoxon(
                            baseline,
                            values,
                            alternative="two-sided",
                            zero_method="wilcox",
                        ).pvalue
                    )

            summary_row = {
                "benchmark": name,
                "algorithm": alg_name,
                "dimension": DIMENSION,
                "runs": RUNS,
                "mean": float(np.mean(values)),
                "std": float(np.std(values, ddof=1)),
                "median": float(np.median(values)),
                "best": float(np.min(values)),
                "worst": float(np.max(values)),
                "p_value_vs_DE": p_value,
            }
            append_csv(summary_path, summary_row)

    print("\nHOAN THANH 30 LAN CHAY!")
    print("Ket qua:", output)


if __name__ == "__main__":
    main()
