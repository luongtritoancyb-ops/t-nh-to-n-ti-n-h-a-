
import numpy as np
import opfunu
from opfunu.cec_based import cec2017


FUNCTIONS = {
    "F1": cec2017.F12017,
    "F5": cec2017.F52017,
    "F10": cec2017.F102017,
}

DIMENSION = 10


def main():
    print("===== KIEM TRA OPFUNU CEC2017 =====")
    print("OPFUNU:", getattr(opfunu, "__version__", "unknown"))

    all_passed = True

    for name, function_class in FUNCTIONS.items():
        benchmark = function_class(ndim=DIMENSION)

        optimum = float(benchmark.f_global)
        solution = np.asarray(
            benchmark.x_global, dtype=float
        )

        value = float(benchmark.evaluate(solution))
        error = value - optimum

        valid = (
            solution.shape == (DIMENSION,)
            and np.all(np.isfinite(solution))
            and np.all(solution >= -100)
            and np.all(solution <= 100)
            and np.isfinite(value)
            and abs(error) < 1e-6
        )

        all_passed &= valid

        print(f"\n{name}: {benchmark.name}")
        print("Dimension:", DIMENSION)
        print("Expected optimum:", optimum)
        print("Value at known optimum:", value)
        print("Error:", error)
        print("Status:", "PASS" if valid else "CHECK")

    print("\n===== TONG KET =====")
    print(
        "PASS - All checks passed"
        if all_passed
        else "CHECK - Review benchmark definitions"
    )


if __name__ == "__main__":
    main()
