
from pathlib import Path
import csv

import numpy as np
from opfunu.cec_based import cec2017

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


ALGORITHMS = {
    "DE": differential_evolution,
    "DE-AF": differential_evolution_adaptive_f,
    "DE-ACR": differential_evolution_adaptive_cr,
    "DE-AFCR": differential_evolution_adaptive,
}

FUNCTIONS = {
    "F1": cec2017.F12017,
    "F5": cec2017.F52017,
    "F10": cec2017.F102017,
}

DIMENSION = 10
POPULATION_SIZE = 50
GENERATIONS = 300
RUNS = 3


def main():
    output = Path("results/cec2017")
    output.mkdir(parents=True, exist_ok=True)

    rows = []

    for name, function_class in FUNCTIONS.items():
        benchmark = function_class(ndim=DIMENSION)
        optimum = float(benchmark.f_global)

        print(f"\n========== CEC2017 {name} ==========")

        bounds = [(-100, 100)] * DIMENSION

        for alg_name, algorithm in ALGORITHMS.items():
            errors = []

            for run_id in range(RUNS):
                result = algorithm(
                    objective_function=benchmark.evaluate,
                    bounds=bounds,
                    population_size=POPULATION_SIZE,
                    generations=GENERATIONS,
                    seed=3000 + run_id,
                )

                if result["evaluations"] != (
                    POPULATION_SIZE * (GENERATIONS + 1)
                ):
                    raise RuntimeError(
                        "Evaluation budget mismatch"
                    )

                error = max(
                    0.0,
                    float(result["best_fitness"]) - optimum,
                )

                errors.append(error)

            mean_error = float(np.mean(errors))
            std_error = float(np.std(errors, ddof=1))

            rows.append({
                "function": name,
                "dimension": DIMENSION,
                "algorithm": alg_name,
                "runs": RUNS,
                "mean_error": mean_error,
                "std_error": std_error,
            })

            print(
                f"{alg_name:8s} | "
                f"Mean Error={mean_error:.6e} | "
                f"Std={std_error:.6e}"
            )

    path = output / "cec2017_test.csv"

    with path.open(
        "w", newline="", encoding="utf-8-sig"
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=rows[0].keys(),
        )
        writer.writeheader()
        writer.writerows(rows)

    print("\nHoan thanh CEC2017!")
    print("Ket qua:", path)


if __name__ == "__main__":
    main()
