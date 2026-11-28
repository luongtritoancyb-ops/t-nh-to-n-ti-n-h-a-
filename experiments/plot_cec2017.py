from pathlib import Path

from utils.visualization import (
    build_visualization_data,
    plot_unified_analysis,
)


INPUT = Path("results/cec2017/official")
OUTPUT = Path("results/cec2017/figures")
OUTPUT.mkdir(parents=True, exist_ok=True)

FUNCTIONS = ["F1", "F3", "F4", "F5", "F6", "F7", "F8", "F9", "F10"]
ALGORITHMS = [
    "DE",
    "DE-AF",
    "DE-ACR",
    "DE-AFCR",
    "DE-AFCR-B",
    "DE-Advanced",
]
POPULATION_SIZE = 50

FIXED_PARAMS = {
    "DE": {"F": 0.5, "CR": 0.9},
    "DE-AF": {"CR": 0.9},
    "DE-ACR": {"F": 0.5},
}


def main():
    for function in FUNCTIONS:
        data = build_visualization_data(
            raw_csv_path=INPUT / "raw_results.csv",
            history_dir=INPUT,
            function_name=function,
            algorithms=ALGORITHMS,
            fixed_params=FIXED_PARAMS,
        )

        plot_unified_analysis(
            data_by_algorithm=data,
            function_name=f"CEC2017 {function}",
            save_path=OUTPUT / f"{function}_unified_analysis.png",
            population_size=POPULATION_SIZE,
        )

    print("\n===== HOAN THANH BIEU DO HOP NHAT CEC2017 =====")
    charts = sorted(OUTPUT.glob("*_unified_analysis.png"))
    for path in charts:
        print(path)
    print("\nTong so bieu do:", len(charts))


if __name__ == "__main__":
    main()
