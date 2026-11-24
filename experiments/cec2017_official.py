
from pathlib import Path
import csv
import time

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


FUNCTIONS = {
    "F1": cec2017.F12017,
    "F5": cec2017.F52017,
    "F10": cec2017.F102017,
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

OUTPUT = Path("results/cec2017/official")
EXPECTED_EVALUATIONS = POPULATION_SIZE * (GENERATIONS + 1)


def save_csv(path, rows):
    if not rows:
        return

    with path.open(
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


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)

    raw_rows = []
    summary_rows = []
    start = time.perf_counter()

    for name, function_class in FUNCTIONS.items():
        benchmark = function_class(ndim=DIMENSION)
        optimum = float(benchmark.f_global)

        expected_optimum = int(name[1:]) * 100

        if not np.isclose(optimum, expected_optimum):
            raise RuntimeError(
                f"Unexpected optimum for {name}: {optimum}"
            )

        bounds = [(-100, 100)] * DIMENSION

        print(f"\n========== CEC2017 {name} ==========")
        print(f"Global optimum: {optimum}")

        for alg_name, algorithm in ALGORITHMS.items():
            errors = []
            histories = []

            for run_id in range(RUNS):
                seed = 3000 + run_id

                result = algorithm(
                    objective_function=benchmark.evaluate,
                    bounds=bounds,
                    population_size=POPULATION_SIZE,
                    generations=GENERATIONS,
                    seed=seed,
                )

                if result["evaluations"] != EXPECTED_EVALUATIONS:
                    raise RuntimeError(
                        "Evaluation budget mismatch"
                    )

                fitness = float(result["best_fitness"])
                error = max(0.0, fitness - optimum)

                if not np.isfinite(error):
                    raise RuntimeError("Non-finite error")

                errors.append(error)

                history = np.maximum(
                    np.asarray(result["history"]) - optimum,
                    0.0,
                )

                histories.append(history)

                raw_rows.append({
                    "function": name,
                    "dimension": DIMENSION,
                    "algorithm": alg_name,
                    "run": run_id + 1,
                    "seed": seed,
                    "best_fitness": fitness,
                    "error": error,
                    "evaluations": result["evaluations"],
                })

                # Luu ngay sau moi lan chay
                save_csv(
                    OUTPUT / "raw_results.csv",
                    raw_rows,
                )

                print(
                    f"{alg_name:8s} | "
                    f"Run {run_id + 1:2d}/{RUNS} | "
                    f"Error={error:.6e}"
                )

            values = np.asarray(errors)
            histories = np.asarray(histories)

            summary_rows.append({
                "function": name,
                "dimension": DIMENSION,
                "algorithm": alg_name,
                "runs": RUNS,
                "mean": float(np.mean(values)),
                "std": float(np.std(values, ddof=1)),
                "median": float(np.median(values)),
                "best": float(np.min(values)),
                "worst": float(np.max(values)),
            })

            mean_history = np.mean(histories, axis=0)

            history_rows = [
                {
                    "generation": generation,
                    "evaluations": POPULATION_SIZE * (generation + 1),
                    "mean_error": float(value),
                }
                for generation, value in enumerate(mean_history)
            ]

            save_csv(
                OUTPUT / f"{name}_{alg_name}_history.csv",
                history_rows,
            )

            save_csv(
                OUTPUT / "summary_results.csv",
                summary_rows,
            )

            print(
                f"MEAN {alg_name:8s}: "
                f"{np.mean(values):.8e} | "
                f"STD: {np.std(values, ddof=1):.8e}"
            )

    elapsed = time.perf_counter() - start

    print("\n========== HOAN THANH ==========")
    print(f"Elapsed: {elapsed:.2f} seconds")
    print("Output:", OUTPUT)


if __name__ == "__main__":
    main()
