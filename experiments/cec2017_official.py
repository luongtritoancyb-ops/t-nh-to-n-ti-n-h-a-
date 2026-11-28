
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import csv
import os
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
from algorithms.de_adaptive_bounded import (
    differential_evolution_bounded,
)
from algorithms.advanced_de import (
    differential_evolution_advanced,
)


FUNCTIONS = {
    "F1": cec2017.F12017,
    "F3": cec2017.F32017,
    "F4": cec2017.F42017,
    "F5": cec2017.F52017,
    "F6": cec2017.F62017,
    "F7": cec2017.F72017,
    "F8": cec2017.F82017,
    "F9": cec2017.F92017,
    "F10": cec2017.F102017,
}

ALGORITHMS = {
    "DE": differential_evolution,
    "DE-AF": differential_evolution_adaptive_f,
    "DE-ACR": differential_evolution_adaptive_cr,
    "DE-AFCR": differential_evolution_adaptive,
    "DE-AFCR-B": differential_evolution_bounded,
    "DE-Advanced": differential_evolution_advanced,
}

DIMENSION = 10
POPULATION_SIZE = 50
GENERATIONS = 300
RUNS = 30

OUTPUT = Path("results/cec2017/official")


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


def _run_single_seed(args):
    """
    Chạy độc lập 1 seed trong worker process.
    Khởi tạo benchmark OPFUNU bên trong worker để tránh lỗi pickling.
    """
    (
        func_name,
        alg_name,
        run_id,
        seed,
        dimension,
        population_size,
        generations,
        optimum,
    ) = args

    benchmark = FUNCTIONS[func_name](ndim=dimension)
    algorithm = ALGORITHMS[alg_name]
    bounds = [(-100, 100)] * dimension

    result = algorithm(
        objective_function=benchmark.evaluate,
        bounds=bounds,
        population_size=population_size,
        generations=generations,
        seed=seed,
    )

    expected_evals = population_size * (generations + 1)
    if result["evaluations"] != expected_evals:
        raise RuntimeError(
            f"Evaluation budget mismatch: {result['evaluations']} != {expected_evals}"
        )

    fitness = float(result["best_fitness"])
    error = max(0.0, fitness - optimum)

    if not np.isfinite(error):
        raise RuntimeError(
            f"Non-finite error for {func_name}/{alg_name}/seed={seed}"
        )

    error_history = np.maximum(
        np.asarray(result["history"], dtype=float) - optimum,
        0.0,
    )

    f_history = (
        np.asarray(result["F_history"], dtype=float)
        if "F_history" in result
        else None
    )
    cr_history = (
        np.asarray(result["CR_history"], dtype=float)
        if "CR_history" in result
        else None
    )

    return {
        "run_id": run_id,
        "seed": seed,
        "best_fitness": fitness,
        "error": error,
        "evaluations": result["evaluations"],
        "error_history": error_history,
        "f_history": f_history,
        "cr_history": cr_history,
    }


def _build_history_rows(
    histories,
    f_histories,
    cr_histories,
    population_size,
):
    """Tổng hợp ma trận (RUNS x (GENERATIONS + 1)) thành các dòng CSV."""
    err_matrix = np.asarray(histories, dtype=float)
    mean_error = np.mean(err_matrix, axis=0)
    median_error = np.median(err_matrix, axis=0)
    q25_error = np.percentile(err_matrix, 25, axis=0)
    q75_error = np.percentile(err_matrix, 75, axis=0)

    has_f = len(f_histories) == len(histories)
    has_cr = len(cr_histories) == len(histories)

    if has_f:
        f_matrix = np.asarray(f_histories, dtype=float)
        ddof_f = 1 if f_matrix.shape[0] > 1 else 0
        mean_f = np.mean(f_matrix, axis=0)
        std_f = np.std(f_matrix, axis=0, ddof=ddof_f)

    if has_cr:
        cr_matrix = np.asarray(cr_histories, dtype=float)
        ddof_cr = 1 if cr_matrix.shape[0] > 1 else 0
        mean_cr = np.mean(cr_matrix, axis=0)
        std_cr = np.std(cr_matrix, axis=0, ddof=ddof_cr)

    n_steps = err_matrix.shape[1]
    history_rows = []

    for generation in range(n_steps):
        row = {
            "generation": generation,
            "evaluations": population_size * (generation + 1),
            "mean_error": float(mean_error[generation]),
            "median_error": float(median_error[generation]),
            "q25_error": float(q25_error[generation]),
            "q75_error": float(q75_error[generation]),
        }

        if has_f:
            row["mean_F"] = float(mean_f[generation])
            row["std_F"] = float(std_f[generation])

        if has_cr:
            row["mean_CR"] = float(mean_cr[generation])
            row["std_CR"] = float(std_cr[generation])

        history_rows.append(row)

    return history_rows


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)

    raw_path = OUTPUT / "raw_results.csv"
    summary_path = OUTPUT / "summary_results.csv"
    raw_path.unlink(missing_ok=True)
    summary_path.unlink(missing_ok=True)

    max_workers = min(RUNS, os.cpu_count() or 1)
    start = time.perf_counter()

    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        for name, function_class in FUNCTIONS.items():
            benchmark = function_class(ndim=DIMENSION)
            optimum = float(benchmark.f_global)

            expected_optimum = int(name[1:]) * 100
            if not np.isclose(optimum, expected_optimum):
                raise RuntimeError(
                    f"Unexpected optimum for {name}: {optimum}"
                )

            print(f"\n========== CEC2017 {name} ==========")
            print(f"Global optimum: {optimum} | Workers: {max_workers}")

            for alg_name in ALGORITHMS:
                tasks = [
                    (
                        name,
                        alg_name,
                        run_id,
                        3000 + run_id,
                        DIMENSION,
                        POPULATION_SIZE,
                        GENERATIONS,
                        optimum,
                    )
                    for run_id in range(RUNS)
                ]

                errors = []
                histories = []
                f_histories = []
                cr_histories = []

                for run_out in executor.map(_run_single_seed, tasks):
                    errors.append(run_out["error"])
                    histories.append(run_out["error_history"])

                    if run_out["f_history"] is not None:
                        f_histories.append(run_out["f_history"])

                    if run_out["cr_history"] is not None:
                        cr_histories.append(run_out["cr_history"])

                    raw_row = {
                        "function": name,
                        "dimension": DIMENSION,
                        "algorithm": alg_name,
                        "run": run_out["run_id"] + 1,
                        "seed": run_out["seed"],
                        "best_fitness": run_out["best_fitness"],
                        "error": run_out["error"],
                        "evaluations": run_out["evaluations"],
                    }

                    # Ghi nối tiếp ngay sau mỗi lần chạy (O(1) I/O)
                    append_csv(raw_path, raw_row)

                    print(
                        f"{alg_name:8s} | "
                        f"Run {run_out['run_id'] + 1:2d}/{RUNS} | "
                        f"Error={run_out['error']:.6e}"
                    )

                values = np.asarray(errors, dtype=float)
                ddof = 1 if len(values) > 1 else 0

                summary_row = {
                    "function": name,
                    "dimension": DIMENSION,
                    "algorithm": alg_name,
                    "runs": RUNS,
                    "mean": float(np.mean(values)),
                    "std": float(np.std(values, ddof=ddof)),
                    "median": float(np.median(values)),
                    "best": float(np.min(values)),
                    "worst": float(np.max(values)),
                }

                history_rows = _build_history_rows(
                    histories=histories,
                    f_histories=f_histories,
                    cr_histories=cr_histories,
                    population_size=POPULATION_SIZE,
                )

                save_csv(
                    OUTPUT / f"{name}_{alg_name}_history.csv",
                    history_rows,
                )

                append_csv(summary_path, summary_row)

                print(
                    f"MEAN {alg_name:8s}: "
                    f"{np.mean(values):.8e} | "
                    f"STD: {np.std(values, ddof=ddof):.8e}"
                )

    elapsed = time.perf_counter() - start

    print("\n========== HOAN THANH ==========")
    print(f"Elapsed: {elapsed:.2f} seconds")
    print("Output:", OUTPUT)


if __name__ == "__main__":
    main()
