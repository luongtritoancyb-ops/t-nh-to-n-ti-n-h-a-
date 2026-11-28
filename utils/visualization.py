from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def _extract_matrix_or_series(
    value: Any,
) -> np.ndarray | None:
    """Chuyển đổi dữ liệu chuỗi thời gian về mảng NumPy (1D hoặc 2D)."""
    if value is None:
        return None
    arr = np.asarray(value, dtype=float)
    if arr.size == 0:
        return None
    return arr


def build_visualization_data(
    raw_csv_path: Path | str,
    history_dir: Path | str,
    function_name: str,
    algorithms: list[str],
    fixed_params: dict[str, dict[str, float]] | None = None,
) -> dict[str, dict[str, Any]]:
    """
    Tổng hợp dữ liệu đầu vào cho hàm `plot_unified_analysis` từ `raw_results.csv`
    và các file `{function_name}_{algorithm}_history.csv`.

    Hỗ trợ cả 2 định dạng `_history.csv`:
      1. Dạng đầy đủ theo từng run (cột: `seed`/`run`, `generation`, `evaluations`,
         `error`, tùy chọn `F`, `CR`) -> tính chính xác Median + IQR và Mean ± Std.
      2. Dạng tổng hợp sẵn (cột: `generation`, `evaluations`, `mean_error`,
         tùy chọn `median_error`, `q25_error`, `q75_error`, `mean_F`, `std_F`,
         `mean_CR`, `std_CR`).
    """
    raw_df = pd.read_csv(raw_csv_path)
    history_root = Path(history_dir)
    fixed_params = fixed_params or {}

    func_raw = raw_df[raw_df["function"] == function_name]
    payload: dict[str, dict[str, Any]] = {}

    for alg in algorithms:
        alg_raw = func_raw[func_raw["algorithm"] == alg]
        entry: dict[str, Any] = {
            "raw_errors": alg_raw["error"].to_numpy(dtype=float)
            if "error" in alg_raw.columns
            else np.array([], dtype=float),
        }

        history_path = history_root / f"{function_name}_{alg}_history.csv"
        if history_path.exists():
            hist_df = pd.read_csv(history_path)

            # Trường hợp 1: History lưu theo từng run/seed (long format)
            run_col = next(
                (c for c in ("seed", "run") if c in hist_df.columns),
                None,
            )
            if run_col is not None and "generation" in hist_df.columns:
                err_col = "error" if "error" in hist_df.columns else "mean_error"
                err_pivot = hist_df.pivot(
                    index=run_col,
                    columns="generation",
                    values=err_col,
                ).sort_index(axis=1)

                entry["generations"] = err_pivot.columns.to_numpy(dtype=int)
                entry["errors"] = err_pivot.to_numpy(dtype=float)

                if "evaluations" in hist_df.columns:
                    fes_map = (
                        hist_df.groupby("generation")["evaluations"]
                        .first()
                        .reindex(err_pivot.columns)
                    )
                    entry["evaluations"] = fes_map.to_numpy(dtype=float)

                for col_name, key_name in [("F", "F_history"), ("CR", "CR_history")]:
                    if col_name in hist_df.columns:
                        param_pivot = hist_df.pivot(
                            index=run_col,
                            columns="generation",
                            values=col_name,
                        ).reindex(columns=err_pivot.columns)
                        entry[key_name] = param_pivot.to_numpy(dtype=float)

            # Trường hợp 2: History đã tổng hợp theo thế hệ (như cec2017_official.py hiện tại)
            else:
                hist_df = hist_df.sort_values("generation")
                entry["generations"] = hist_df["generation"].to_numpy(dtype=int)
                if "evaluations" in hist_df.columns:
                    entry["evaluations"] = hist_df["evaluations"].to_numpy(dtype=float)

                if "median_error" in hist_df.columns:
                    entry["error_median"] = hist_df["median_error"].to_numpy(dtype=float)
                    if {"q25_error", "q75_error"}.issubset(hist_df.columns):
                        entry["error_q25"] = hist_df["q25_error"].to_numpy(dtype=float)
                        entry["error_q75"] = hist_df["q75_error"].to_numpy(dtype=float)
                elif "mean_error" in hist_df.columns:
                    entry["errors"] = hist_df["mean_error"].to_numpy(dtype=float)

                if "mean_F" in hist_df.columns:
                    entry["F_mean"] = hist_df["mean_F"].to_numpy(dtype=float)
                    if "std_F" in hist_df.columns:
                        entry["F_std"] = hist_df["std_F"].to_numpy(dtype=float)

                if "mean_CR" in hist_df.columns:
                    entry["CR_mean"] = hist_df["mean_CR"].to_numpy(dtype=float)
                    if "std_CR" in hist_df.columns:
                        entry["CR_std"] = hist_df["std_CR"].to_numpy(dtype=float)

        # Gắn tham số cố định (ví dụ DE có F=0.5, CR=0.9) nếu chưa có lịch sử thích nghi
        if alg in fixed_params:
            n_gens = len(entry.get("generations", []))
            if n_gens > 0:
                if "F" in fixed_params[alg] and "F_history" not in entry and "F_mean" not in entry:
                    entry["F_fixed"] = float(fixed_params[alg]["F"])
                if "CR" in fixed_params[alg] and "CR_history" not in entry and "CR_mean" not in entry:
                    entry["CR_fixed"] = float(fixed_params[alg]["CR"])

        payload[alg] = entry

    return payload


def plot_unified_analysis(
    data_by_algorithm: dict[str, dict[str, Any]],
    function_name: str,
    save_path: Path | str | None = None,
    population_size: int = 50,
    eps: float = 1e-12,
    dpi: int = 300,
    show: bool = False,
) -> plt.Figure:
    """
    Vẽ biểu đồ hợp nhất 1x3 giải thích cơ chế hội tụ và biến thiên tham số:
      - Subplot 1: Convergence Curve (X: FEs, Y: Error log scale, Median + vùng IQR 25%-75%).
      - Subplot 2: F Trajectory (X: Generations, Y: F in [0, 1.05], Mean ± 1 Std).
      - Subplot 3: CR Trajectory (X: Generations, Y: CR in [0, 1.05], Mean ± 1 Std).

    Parameters
    ----------
    data_by_algorithm : dict[str, dict[str, Any]]
        Dictionary ánh xạ `ten_thuat_toan -> dict du lieu` chứa:
        - `errors`: ndarray 2D `(n_runs, n_gens)` (hoặc 1D fallback), hoặc bộ
          `error_median`, `error_q25`, `error_q75`.
        - `evaluations` (tùy chọn): mảng FEs tương ứng mỗi thế hệ.
        - `generations` (tùy chọn): mảng chỉ số thế hệ.
        - `F_history`: ndarray 2D `(n_runs, n_gens)`, hoặc `F_mean` + `F_std`, hoặc `F_fixed`.
        - `CR_history`: ndarray 2D `(n_runs, n_gens)`, hoặc `CR_mean` + `CR_std`, hoặc `CR_fixed`.
        - `raw_errors` (tùy chọn): mảng sai số cuối cùng từ `raw_results.csv` (dùng ghi chú thống kê).
    function_name : str
        Tên hàm benchmark (ví dụ: `"CEC2017 F1"`).
    save_path : Path | str | None
        Đường dẫn lưu file PNG (tự động tạo thư mục cha nếu chưa tồn tại).
    population_size : int
        Kích thước quần thể, dùng tính FEs nếu không truyền sẵn `evaluations`.
    eps : float
        Ngưỡng sàn để tránh `log(0)` trên trục Y logarit.
    dpi : int
        Độ phân giải ảnh xuất ra.
    show : bool
        Có hiển thị cửa sổ đồ thị hay không.
    """
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.2))
    ax_conv, ax_f, ax_cr = axes

    for alg_name, alg_data in data_by_algorithm.items():
        # --- Xác định trục thế hệ (Generations) và FEs ---
        errors_arr = _extract_matrix_or_series(alg_data.get("errors"))
        median_arr = _extract_matrix_or_series(alg_data.get("error_median"))

        if errors_arr is not None:
            n_steps = errors_arr.shape[-1]
        elif median_arr is not None:
            n_steps = len(median_arr)
        else:
            continue

        gens = (
            np.asarray(alg_data["generations"], dtype=int)
            if "generations" in alg_data and alg_data["generations"] is not None
            else np.arange(n_steps)
        )
        fes = (
            np.asarray(alg_data["evaluations"], dtype=float)
            if "evaluations" in alg_data and alg_data["evaluations"] is not None
            else population_size * (gens + 1)
        )

        # --- Subplot 1: Convergence (Median + IQR 25%-75%, semilogy) ---
        if errors_arr is not None and errors_arr.ndim == 2:
            clipped = np.maximum(errors_arr, eps)
            q25, median, q75 = np.percentile(clipped, [25, 50, 75], axis=0)
            line, = ax_conv.semilogy(fes, median, label=alg_name, linewidth=2.0)
            ax_conv.fill_between(
                fes,
                q25,
                q75,
                color=line.get_color(),
                alpha=0.18,
            )
        elif median_arr is not None:
            median = np.maximum(median_arr, eps)
            line, = ax_conv.semilogy(fes, median, label=alg_name, linewidth=2.0)
            q25_arr = _extract_matrix_or_series(alg_data.get("error_q25"))
            q75_arr = _extract_matrix_or_series(alg_data.get("error_q75"))
            if q25_arr is not None and q75_arr is not None:
                ax_conv.fill_between(
                    fes,
                    np.maximum(q25_arr, eps),
                    np.maximum(q75_arr, eps),
                    color=line.get_color(),
                    alpha=0.18,
                )
        else:
            # Fallback 1D (ví dụ chỉ có mean_error từ file history cũ)
            curve = np.maximum(errors_arr, eps)
            line, = ax_conv.semilogy(fes, curve, label=alg_name, linewidth=2.0)

        color = line.get_color()

        # --- Subplot 2: F Trajectory (Mean ± 1 Std) ---
        f_arr = _extract_matrix_or_series(alg_data.get("F_history"))
        f_mean_arr = _extract_matrix_or_series(alg_data.get("F_mean"))
        if f_arr is not None and f_arr.ndim == 2:
            f_mean = np.mean(f_arr, axis=0)
            f_std = np.std(f_arr, axis=0, ddof=1 if f_arr.shape[0] > 1 else 0)
            ax_f.plot(gens, f_mean, label=alg_name, color=color, linewidth=2.0)
            ax_f.fill_between(
                gens,
                np.clip(f_mean - f_std, 0.0, 1.05),
                np.clip(f_mean + f_std, 0.0, 1.05),
                color=color,
                alpha=0.18,
            )
        elif f_mean_arr is not None:
            ax_f.plot(gens, f_mean_arr, label=alg_name, color=color, linewidth=2.0)
            f_std_arr = _extract_matrix_or_series(alg_data.get("F_std"))
            if f_std_arr is not None:
                ax_f.fill_between(
                    gens,
                    np.clip(f_mean_arr - f_std_arr, 0.0, 1.05),
                    np.clip(f_mean_arr + f_std_arr, 0.0, 1.05),
                    color=color,
                    alpha=0.18,
                )
        elif f_arr is not None and f_arr.ndim == 1:
            ax_f.plot(gens, f_arr, label=alg_name, color=color, linewidth=2.0)
        elif "F_fixed" in alg_data:
            ax_f.axhline(
                float(alg_data["F_fixed"]),
                label=f"{alg_name} (fixed={alg_data['F_fixed']})",
                color=color,
                linestyle="--",
                linewidth=1.5,
                alpha=0.85,
            )

        # --- Subplot 3: CR Trajectory (Mean ± 1 Std) ---
        cr_arr = _extract_matrix_or_series(alg_data.get("CR_history"))
        cr_mean_arr = _extract_matrix_or_series(alg_data.get("CR_mean"))
        if cr_arr is not None and cr_arr.ndim == 2:
            cr_mean = np.mean(cr_arr, axis=0)
            cr_std = np.std(cr_arr, axis=0, ddof=1 if cr_arr.shape[0] > 1 else 0)
            ax_cr.plot(gens, cr_mean, label=alg_name, color=color, linewidth=2.0)
            ax_cr.fill_between(
                gens,
                np.clip(cr_mean - cr_std, 0.0, 1.05),
                np.clip(cr_mean + cr_std, 0.0, 1.05),
                color=color,
                alpha=0.18,
            )
        elif cr_mean_arr is not None:
            ax_cr.plot(gens, cr_mean_arr, label=alg_name, color=color, linewidth=2.0)
            cr_std_arr = _extract_matrix_or_series(alg_data.get("CR_std"))
            if cr_std_arr is not None:
                ax_cr.fill_between(
                    gens,
                    np.clip(cr_mean_arr - cr_std_arr, 0.0, 1.05),
                    np.clip(cr_mean_arr + cr_std_arr, 0.0, 1.05),
                    color=color,
                    alpha=0.18,
                )
        elif cr_arr is not None and cr_arr.ndim == 1:
            ax_cr.plot(gens, cr_arr, label=alg_name, color=color, linewidth=2.0)
        elif "CR_fixed" in alg_data:
            ax_cr.axhline(
                float(alg_data["CR_fixed"]),
                label=f"{alg_name} (fixed={alg_data['CR_fixed']})",
                color=color,
                linestyle="--",
                linewidth=1.5,
                alpha=0.85,
            )

    # --- Định dạng 3 subplots ---
    ax_conv.set_title(f"{function_name} — Convergence (Median & IQR)")
    ax_conv.set_xlabel("Function Evaluations (FEs)")
    ax_conv.set_ylabel("Error (log scale)")

    ax_f.set_title(f"{function_name} — F Trajectory (Mean ± Std)")
    ax_f.set_xlabel("Generations")
    ax_f.set_ylabel("Mutation Factor (F)")
    ax_f.set_ylim(0.0, 1.05)

    ax_cr.set_title(f"{function_name} — CR Trajectory (Mean ± Std)")
    ax_cr.set_xlabel("Generations")
    ax_cr.set_ylabel("Crossover Rate (CR)")
    ax_cr.set_ylim(0.0, 1.05)

    for ax in axes:
        ax.grid(True, which="both", linestyle="--", alpha=0.3)
        handles, _ = ax.get_legend_handles_labels()
        if handles:
            ax.legend(loc="best", frameon=True, framealpha=0.85, fontsize=9)

    fig.tight_layout()

    if save_path is not None:
        out_path = Path(save_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=dpi, bbox_inches="tight")

    if show:
        plt.show()
    else:
        plt.close(fig)

    return fig
