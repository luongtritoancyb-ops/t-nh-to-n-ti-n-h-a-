
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from opfunu.cec_based import cec2017

from algorithms.de_adaptive_f import (
    differential_evolution_adaptive_f,
)
from algorithms.de_adaptive_cr import (
    differential_evolution_adaptive_cr,
)
from algorithms.adaptive_de import (
    differential_evolution_adaptive,
)


OUTPUT = Path("results/cec2017/parameters")
OUTPUT.mkdir(parents=True, exist_ok=True)

ALGORITHMS = {
    "DE-AF": differential_evolution_adaptive_f,
    "DE-ACR": differential_evolution_adaptive_cr,
    "DE-AFCR": differential_evolution_adaptive,
}

RUNS = 10
DIMENSION = 10
POPULATION_SIZE = 50
GENERATIONS = 300


def main():
    benchmark = cec2017.F12017(ndim=DIMENSION)
    bounds = [(-100, 100)] * DIMENSION

    rows = []
    histories = {}

    print("===== PHAN TICH F VA CR TREN F1 =====")

    for name, algorithm in ALGORITHMS.items():
        f_histories = []
        cr_histories = []
        errors = []

        for run_id in range(RUNS):
            result = algorithm(
                objective_function=benchmark.evaluate,
                bounds=bounds,
                population_size=POPULATION_SIZE,
                generations=GENERATIONS,
                seed=3000 + run_id,
            )

            error = max(
                0.0,
                result["best_fitness"] - benchmark.f_global,
            )
            errors.append(error)

            if "F_history" in result:
                f_histories.append(result["F_history"])

            if "CR_history" in result:
                cr_histories.append(result["CR_history"])

            rows.append({
                "algorithm": name,
                "seed": 3000 + run_id,
                "error": error,
                "final_mean_F": (
                    result["F_history"][-1]
                    if "F_history" in result
                    else 0.5
                ),
                "final_mean_CR": (
                    result["CR_history"][-1]
                    if "CR_history" in result
                    else 0.9
                ),
            })

        histories[name] = {
            "F": f_histories,
            "CR": cr_histories,
        }

        print(
            f"{name:8s} | "
            f"Mean Error={np.mean(errors):.6e} | "
            f"Median={np.median(errors):.6e}"
        )

    # Luu ket qua tung seed
    pd.DataFrame(rows).to_csv(
        OUTPUT / "parameter_diagnostics.csv",
        index=False,
        encoding="utf-8-sig",
    )

    # Ve lich su F
    plt.figure(figsize=(10, 5))

    for name in ["DE-AF", "DE-AFCR"]:
        data = np.asarray(histories[name]["F"])
        mean_f = np.mean(data, axis=0)
        plt.plot(mean_f, label=name)

    plt.axhline(0.5, linestyle="--", label="Initial F")
    plt.xlabel("Generation")
    plt.ylabel("Mean F")
    plt.title("CEC2017 F1 - Parameter F")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(OUTPUT / "f_history.png", dpi=300)
    plt.close()

    # Ve lich su CR
    plt.figure(figsize=(10, 5))

    for name in ["DE-ACR", "DE-AFCR"]:
        data = np.asarray(histories[name]["CR"])
        mean_cr = np.mean(data, axis=0)
        plt.plot(mean_cr, label=name)

    plt.axhline(
        0.9, linestyle="--", label="Initial CR"
    )
    plt.xlabel("Generation")
    plt.ylabel("Mean CR")
    plt.title("CEC2017 F1 - Parameter CR")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(OUTPUT / "cr_history.png", dpi=300)
    plt.close()

    print("\n===== FINAL PARAMETERS =====")
    summary = pd.DataFrame(rows).groupby(
        "algorithm"
    )[["final_mean_F", "final_mean_CR"]].mean()
    print(summary.to_string())

    print("\nOutput:", OUTPUT)


if __name__ == "__main__":
    main()
