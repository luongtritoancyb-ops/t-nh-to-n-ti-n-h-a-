
from pathlib import Path
import csv

import numpy as np
import matplotlib.pyplot as plt

from opfunu.cec_based import cec2017
from algorithms.de_adaptive_f import (
    differential_evolution_adaptive_f,
)


FUNCTIONS = {
    "F1": cec2017.F12017,
    "F5": cec2017.F52017,
}

CR_VALUES = [0.3, 0.6, 0.9]
DIMENSION = 10
POPULATION_SIZE = 50
GENERATIONS = 300
RUNS = 10

OUTPUT = Path("results/cec2017/cr_sensitivity")


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)

    raw_rows = []
    summary_rows = []

    for name, benchmark_class in FUNCTIONS.items():
        benchmark = benchmark_class(ndim=DIMENSION)
        bounds = [(-100, 100)] * DIMENSION

        print(f"\n========== {name} ==========")

        for cr in CR_VALUES:
            errors = []

            for run_id in range(RUNS):
                seed = 3000 + run_id

                result = differential_evolution_adaptive_f(
                    objective_function=benchmark.evaluate,
                    bounds=bounds,
                    population_size=POPULATION_SIZE,
                    generations=GENERATIONS,
                    CR=cr,
                    seed=seed,
                )

                if result["evaluations"] != 15050:
                    raise RuntimeError("Invalid evaluation budget")

                error = max(
                    0.0,
                    float(result["best_fitness"])
                    - float(benchmark.f_global),
                )

                errors.append(error)

                raw_rows.append({
                    "function": name,
                    "CR": cr,
                    "seed": seed,
                    "error": error,
                })

            summary_rows.append({
                "function": name,
                "CR": cr,
                "mean": float(np.mean(errors)),
                "median": float(np.median(errors)),
                "std": float(np.std(errors, ddof=1)),
                "best": float(np.min(errors)),
                "worst": float(np.max(errors)),
            })

            print(
                f"CR={cr:.1f} | "
                f"Mean={np.mean(errors):.6e} | "
                f"Median={np.median(errors):.6e} | "
                f"Std={np.std(errors, ddof=1):.6e}"
            )

    for filename, rows in [
        ("raw_results.csv", raw_rows),
        ("summary_results.csv", summary_rows),
    ]:
        with (OUTPUT / filename).open(
            "w", newline="", encoding="utf-8-sig"
        ) as file:
            writer = csv.DictWriter(
                file, fieldnames=rows[0].keys()
            )
            writer.writeheader()
            writer.writerows(rows)

    for name in FUNCTIONS:
        subset = [
            row for row in raw_rows
            if row["function"] == name
        ]

        data = [
            [
                row["error"]
                for row in subset
                if row["CR"] == cr
            ]
            for cr in CR_VALUES
        ]

        plt.figure(figsize=(9, 5))
        plt.boxplot(
            data,
            tick_labels=[str(cr) for cr in CR_VALUES],
        )
        plt.yscale("symlog", linthresh=1e-8)
        plt.xlabel("Fixed CR")
        plt.ylabel("Final Error")
        plt.title(f"CEC2017 {name} - CR Sensitivity")
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(
            OUTPUT / f"{name}_cr_sensitivity.png",
            dpi=300,
        )
        plt.close()

    print("\nHOAN THANH PHAN TICH CR")
    print("Output:", OUTPUT)


if __name__ == "__main__":
    main()
