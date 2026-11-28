
from pathlib import Path
import csv

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from statsmodels.stats.multitest import multipletests
from opfunu.cec_based import cec2017

from algorithms.de_adaptive_f import (
    differential_evolution_adaptive_f,
)

FUNCTIONS = {
    "F1": cec2017.F12017,
    "F5": cec2017.F52017,
    "F10": cec2017.F102017,
}

CR_VALUES = [0.3, 0.6, 0.9]
RUNS = 20
DIMENSION = 10
POPULATION_SIZE = 50
GENERATIONS = 300

OUTPUT = Path("results/cec2017/cr_validation")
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
        bounds = [(-100, 100)] * DIMENSION

        print(f"\n========== {name} ==========")

        for cr in CR_VALUES:
            errors = []

            for run_id in range(RUNS):
                seed = 6000 + run_id

                result = differential_evolution_adaptive_f(
                    objective_function=benchmark.evaluate,
                    bounds=bounds,
                    population_size=POPULATION_SIZE,
                    generations=GENERATIONS,
                    CR=cr,
                    seed=seed,
                )

                if result["evaluations"] != 15050:
                    raise RuntimeError(
                        "Evaluation budget mismatch"
                    )

                error = max(
                    0.0,
                    float(result["best_fitness"])
                    - float(benchmark.f_global),
                )

                errors.append(error)

                raw_row = {
                    "function": name,
                    "CR": cr,
                    "seed": seed,
                    "error": error,
                }
                rows.append(raw_row)
                append_csv(raw_path, raw_row)

            print(
                f"CR={cr:.1f} | "
                f"Mean={np.mean(errors):.6e} | "
                f"Median={np.median(errors):.6e} | "
                f"Std={np.std(errors, ddof=1):.6e}"
            )

    df = pd.DataFrame(rows)

    summary = (
        df.groupby(["function", "CR"])["error"]
        .agg(
            mean="mean",
            median="median",
            std="std",
            best="min",
            worst="max",
        )
        .reset_index()
    )

    summary.to_csv(
        OUTPUT / "summary.csv",
        index=False,
        encoding="utf-8-sig",
    )

    tests = []

    for name, group in df.groupby("function"):
        pivot = group.pivot(
            index="seed",
            columns="CR",
            values="error",
        )

        reference = pivot[0.9].to_numpy()

        for cr in [0.3, 0.6]:
            candidate = pivot[cr].to_numpy()

            differences = reference - candidate

            if np.all(differences == 0):
                p_value = 1.0
            else:
                p_value = float(
                    wilcoxon(
                        reference,
                        candidate,
                        alternative="two-sided",
                    ).pvalue
                )

            tests.append({
                "function": name,
                "comparison": f"0.9 vs {cr}",
                "wins_CR09": int(
                    np.sum(reference < candidate)
                ),
                "losses_CR09": int(
                    np.sum(reference > candidate)
                ),
                "p_value": p_value,
            })

    tests_df = pd.DataFrame(tests)

    _, adjusted, _, _ = multipletests(
        tests_df["p_value"],
        alpha=0.05,
        method="holm",
    )

    tests_df["p_holm"] = adjusted
    tests_df["significant"] = adjusted < 0.05

    tests_df.to_csv(
        OUTPUT / "statistical_tests.csv",
        index=False,
        encoding="utf-8-sig",
    )

    print("\n===== KET QUA KIEM DINH =====")
    print(tests_df.to_string(index=False))

    print("\n===== HOAN THANH =====")
    print("Output:", OUTPUT)


if __name__ == "__main__":
    main()
