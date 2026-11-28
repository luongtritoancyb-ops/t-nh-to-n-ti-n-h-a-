
from pathlib import Path
import csv
import time

import numpy as np
from scipy.stats import wilcoxon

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

ALGORITHMS = {
    "DE": differential_evolution,
    "DE-AF": differential_evolution_adaptive_f,
    "DE-ACR": differential_evolution_adaptive_cr,
    "DE-AFCR": differential_evolution_adaptive,
}

DIMENSIONS = [10, 30, 50]
POPULATION_SIZE = 50
GENERATIONS = 300
RUNS = 10

OUTPUT = Path("results/dimensions")


def append_csv(path, rows):
    if not rows:
        return

    if isinstance(rows, dict):
        rows = [rows]

    file_exists = path.exists() and path.stat().st_size > 0
    encoding = "utf-8" if file_exists else "utf-8-sig"

    with path.open(
        "a",
        newline="",
        encoding=encoding,
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=rows[0].keys(),
        )
        if not file_exists:
            writer.writeheader()
        writer.writerows(rows)


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)

    raw_path = OUTPUT / "raw_results.csv"
    summary_path = OUTPUT / "summary_results.csv"
    raw_path.unlink(missing_ok=True)
    summary_path.unlink(missing_ok=True)

    start_time = time.perf_counter()

    for dimension in DIMENSIONS:
        print(f"\n{'=' * 50}")
        print(f"DIMENSION = {dimension}")
        print(f"{'=' * 50}")

        for name, (function, bound) in BENCHMARKS.items():
            print(f"\n===== {name} =====")

            bounds = [bound] * dimension
            scores = {}

            for alg_name, algorithm in ALGORITHMS.items():
                values = []
                evaluations = []

                for run_id in range(RUNS):
                    seed = 2000 + run_id

                    result = algorithm(
                        objective_function=function,
                        bounds=bounds,
                        population_size=POPULATION_SIZE,
                        generations=GENERATIONS,
                        seed=seed,
                    )

                    score = float(
                        result["best_fitness"]
                    )

                    values.append(score)
                    evaluations.append(
                        result["evaluations"]
                    )

                    raw_row = {
                        "dimension": dimension,
                        "benchmark": name,
                        "algorithm": alg_name,
                        "run": run_id + 1,
                        "seed": seed,
                        "fitness": score,
                        "evaluations": result["evaluations"],
                    }
                    append_csv(raw_path, raw_row)

                if len(set(evaluations)) != 1:
                    raise RuntimeError(
                        "Inconsistent evaluation budgets"
                    )

                scores[alg_name] = np.array(values)

                print(
                    f"{alg_name:8s} | "
                    f"Mean={np.mean(values):.6e} | "
                    f"Std={np.std(values, ddof=1):.6e}"
                )

            baseline = scores["DE"]

            for alg_name, values in scores.items():
                if alg_name == "DE":
                    p_value = None
                elif np.all(baseline == values):
                    p_value = 1.0
                else:
                    p_value = float(
                        wilcoxon(
                            baseline,
                            values,
                            alternative="two-sided",
                        ).pvalue
                    )

                summary_row = {
                    "dimension": dimension,
                    "benchmark": name,
                    "algorithm": alg_name,
                    "runs": RUNS,
                    "mean": float(np.mean(values)),
                    "std": float(np.std(values, ddof=1)),
                    "median": float(np.median(values)),
                    "best": float(np.min(values)),
                    "worst": float(np.max(values)),
                    "p_value_vs_DE": p_value,
                }
                append_csv(summary_path, summary_row)

    elapsed = time.perf_counter() - start_time

    print("\n" + "=" * 50)
    print("HOAN THANH THUC NGHIEM SO CHIEU")
    print(f"Thoi gian chay: {elapsed:.2f} giay")
    print(f"Ket qua: {OUTPUT}")
    print("=" * 50)


if __name__ == "__main__":
    main()
