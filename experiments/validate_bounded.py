
from pathlib import Path
import csv

import numpy as np
import pandas as pd
from opfunu.cec_based import cec2017

from algorithms.de import differential_evolution
from algorithms.de_adaptive_f import (
    differential_evolution_adaptive_f,
)
from algorithms.adaptive_de import (
    differential_evolution_adaptive,
)
from algorithms.de_adaptive_bounded import (
    differential_evolution_bounded,
)


FUNCTIONS = {
    "F3": cec2017.F32017,
    "F4": cec2017.F42017,
    "F6": cec2017.F62017,
    "F7": cec2017.F72017,
}

ALGORITHMS = {
    "DE": differential_evolution,
    "DE-AF": differential_evolution_adaptive_f,
    "DE-AFCR": differential_evolution_adaptive,
    "DE-AFCR-B": differential_evolution_bounded,
}

DIMENSION = 10
POPULATION_SIZE = 50
GENERATIONS = 300
RUNS = 10
EXPECTED_FES = POPULATION_SIZE * (GENERATIONS + 1)

OUTPUT = Path("results/cec2017/holdout")
OUTPUT.mkdir(parents=True, exist_ok=True)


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
    raw_path = OUTPUT / "raw_results.csv"
    raw_path.unlink(missing_ok=True)
    rows = []

    for name, benchmark_class in FUNCTIONS.items():
        benchmark = benchmark_class(ndim=DIMENSION)

        optimum = float(benchmark.f_global)
        bounds = [(-100, 100)] * DIMENSION

        print(f"\n========== CEC2017 {name} ==========")
        print("Benchmark:", benchmark.name)

        # Kiem tra gia tri tai nghiem toi uu
        x_opt = np.asarray(
            benchmark.x_global, dtype=float
        )

        if x_opt.shape != (DIMENSION,):
            raise RuntimeError("Invalid optimum shape")

        if not np.isclose(
            benchmark.evaluate(x_opt),
            optimum,
            atol=1e-6,
        ):
            raise RuntimeError(
                f"Benchmark audit failed: {name}"
            )

        for alg_name, algorithm in ALGORITHMS.items():
            errors = []

            for run_id in range(RUNS):
                seed = 9000 + run_id

                result = algorithm(
                    objective_function=benchmark.evaluate,
                    bounds=bounds,
                    population_size=POPULATION_SIZE,
                    generations=GENERATIONS,
                    seed=seed,
                )

                if result["evaluations"] != EXPECTED_FES:
                    raise RuntimeError(
                        "Evaluation budget mismatch"
                    )

                error = max(
                    0.0,
                    float(result["best_fitness"]) - optimum
                )

                if not np.isfinite(error):
                    raise RuntimeError("Non-finite error")

                errors.append(error)

                raw_row = {
                    "function": name,
                    "algorithm": alg_name,
                    "seed": seed,
                    "error": error,
                    "evaluations": result["evaluations"],
                }
                rows.append(raw_row)
                append_csv(raw_path, raw_row)

            print(
                f"{alg_name:10s} | "
                f"Mean={np.mean(errors):.6e} | "
                f"Median={np.median(errors):.6e} | "
                f"Std={np.std(errors, ddof=1):.6e}"
            )

    df = pd.DataFrame(rows)

    summary = (
        df.groupby(["function", "algorithm"])["error"]
        .agg(
            mean="mean",
            median="median",
            std="std",
            best="min",
            worst="max",
            runs="count",
        )
        .reset_index()
    )

    summary.to_csv(
        OUTPUT / "summary.csv",
        index=False,
        encoding="utf-8-sig",
    )

    print("\n===== THUAT TOAN TOT NHAT THEO MEAN =====")

    winners = summary.loc[
        summary.groupby("function")["mean"].idxmin()
    ]

    print(
        winners[
            ["function", "algorithm", "mean"]
        ].to_string(index=False)
    )

    print("\nHOAN THANH!")
    print("Output:", OUTPUT)


if __name__ == "__main__":
    main()
