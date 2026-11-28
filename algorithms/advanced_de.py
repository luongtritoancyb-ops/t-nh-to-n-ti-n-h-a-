import numpy as np


def _sample_distinct_r1_r2(
    population_size: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Lấy mẫu vector hóa O(NP) các chỉ số r1, r2 cho toàn bộ quần thể cùng lúc,
    đảm bảo với mọi i in [0, NP - 1]:
        r1[i] != i,  r2[i] != i,  và  r2[i] != r1[i].

    Cơ chế ánh xạ song ánh (không cần vòng lặp từ chối, phân phối đều tuyệt đối):
      1. Chọn r1 trong [0, NP - 2]. Nếu r1[i] >= i thì cộng thêm 1 -> loại trừ chính xác i.
      2. Đặt lo = min(i, r1[i]) và hi = max(i, r1[i]) (luôn có lo < hi).
         Chọn r2 trong [0, NP - 3].
         - Nếu r2[i] >= lo[i] thì cộng 1 (nhảy qua vị trí lo).
         - Sau đó, nếu r2[i] >= hi[i] thì cộng 1 (nhảy qua vị trí hi).
         Kết quả là tập giá trị đều trên {0, ..., NP - 1} \\ {i, r1[i]}.
    """
    idx = np.arange(population_size)

    r1 = rng.integers(0, population_size - 1, size=population_size)
    r1 += r1 >= idx

    lo = np.minimum(idx, r1)
    hi = np.maximum(idx, r1)

    r2 = rng.integers(0, population_size - 2, size=population_size)
    r2 += r2 >= lo
    r2 += r2 >= hi

    return r1, r2


def differential_evolution_advanced(
    objective_function,
    bounds,
    population_size=50,
    generations=300,
    F_initial=0.5,
    CR_initial=0.9,
    F_min=0.1,
    F_max=0.9,
    CR_min=0.0,
    CR_max=1.0,
    tau_F=0.1,
    tau_CR=0.1,
    p=0.11,
    seed=None,
):
    """
    Biến thể DE nâng cao vector hóa toàn phần bằng NumPy:
      - Chiến lược đột biến: DE/current-to-pbest/1 (hướng về top p% cá thể tốt nhất).
      - Xử lý biên: Midpoint-Target Boundary Repair (tránh tích tụ trên biên).
      - Thích nghi tham số: jDE (F, CR cấp cá thể) sử dụng NumPy Boolean Masking.
    """
    rng = np.random.default_rng(seed)
    bounds = np.asarray(bounds, dtype=float)

    if bounds.ndim != 2 or bounds.shape[1] != 2:
        raise ValueError("Bounds must have shape (D, 2)")

    if not np.all(np.isfinite(bounds)):
        raise ValueError("Bounds must be finite")

    dimension = len(bounds)
    lower = bounds[:, 0]
    upper = bounds[:, 1]

    if dimension < 1 or np.any(lower >= upper):
        raise ValueError("Invalid bounds")

    if population_size < 4 or generations < 0:
        raise ValueError("Population size must be >= 4 and generations >= 0")

    if not (0 < F_min <= F_initial <= F_max <= 2):
        raise ValueError("Invalid F parameters")

    if not (0 <= CR_min <= CR_initial <= CR_max <= 1):
        raise ValueError("Invalid CR parameters")

    if not (0 <= tau_F <= 1 and 0 <= tau_CR <= 1):
        raise ValueError("Invalid adaptation probabilities")

    if not (0 < p <= 1):
        raise ValueError("p must be in (0, 1]")

    # 1. Khởi tạo quần thể (NP, D) và đánh giá ban đầu
    population = rng.uniform(
        lower,
        upper,
        size=(population_size, dimension),
    )

    fitness = np.fromiter(
        (objective_function(ind) for ind in population),
        dtype=float,
        count=population_size,
    )

    F_values = np.full(population_size, F_initial, dtype=float)
    CR_values = np.full(population_size, CR_initial, dtype=float)

    history = [float(np.min(fitness))]
    F_history = [float(np.mean(F_values))]
    CR_history = [float(np.mean(CR_values))]
    evaluations = population_size

    # Số lượng cá thể trong nhóm top p% (tối thiểu 2 cá thể)
    p_num = min(population_size, max(2, int(round(p * population_size))))
    idx = np.arange(population_size)

    # 2. Vòng lặp tiến hóa (vector hóa toàn bộ thao tác trên ma trận (NP, D))
    for _ in range(generations):
        # 2a. Thích nghi jDE cho F và CR bằng NumPy Boolean Masking
        mutate_f_mask = rng.random(population_size) < tau_F
        candidate_F = np.where(
            mutate_f_mask,
            rng.uniform(F_min, F_max, size=population_size),
            F_values,
        )

        mutate_cr_mask = rng.random(population_size) < tau_CR
        candidate_CR = np.where(
            mutate_cr_mask,
            rng.uniform(CR_min, CR_max, size=population_size),
            CR_values,
        )

        # 2b. Chọn X_pbest ngẫu nhiên (có hoàn lại) từ top p% cá thể tốt nhất
        # Dùng argpartition O(NP) thay cho argsort O(NP log NP)
        pbest_pool = np.argpartition(fitness, p_num - 1)[:p_num]
        pbest_idx = rng.choice(pbest_pool, size=population_size, replace=True)
        X_pbest = population[pbest_idx]

        # 2c. Lấy mẫu r1, r2 đôi một khác nhau và khác i cho toàn bộ quần thể
        r1, r2 = _sample_distinct_r1_r2(population_size, rng)

        # 2d. Đột biến vector hóa DE/current-to-pbest/1:
        #     V = X + F * (X_pbest - X) + F * (X_r1 - X_r2)
        F_col = candidate_F[:, np.newaxis]
        mutant = (
            population
            + F_col * (X_pbest - population)
            + F_col * (population[r1] - population[r2])
        )

        # 2e. Midpoint-Target Boundary Repair:
        #     Nếu vượt biên, kéo về trung điểm giữa biên và vị trí cá thể gốc X
        mutant = np.where(mutant < lower, 0.5 * (lower + population), mutant)
        mutant = np.where(mutant > upper, 0.5 * (upper + population), mutant)

        # 2f. Lai ghép nhị thức (Binomial Crossover) vector hóa
        crossover = rng.random((population_size, dimension)) < candidate_CR[:, np.newaxis]
        j_rand = rng.integers(0, dimension, size=population_size)
        crossover[idx, j_rand] = True

        trial = np.where(crossover, mutant, population)

        # 2g. Đánh giá nghiệm thử
        trial_fitness = np.fromiter(
            (objective_function(ind) for ind in trial),
            dtype=float,
            count=population_size,
        )
        evaluations += population_size

        # 2h. Chọn lọc đồng bộ và cập nhật F/CR bằng Boolean Masking
        improved = trial_fitness <= fitness
        population[improved] = trial[improved]
        fitness[improved] = trial_fitness[improved]
        F_values[improved] = candidate_F[improved]
        CR_values[improved] = candidate_CR[improved]

        history.append(float(np.min(fitness)))
        F_history.append(float(np.mean(F_values)))
        CR_history.append(float(np.mean(CR_values)))

    best_index = int(np.argmin(fitness))

    return {
        "best_solution": population[best_index].copy(),
        "best_fitness": float(fitness[best_index]),
        "history": history,
        "F_history": F_history,
        "CR_history": CR_history,
        "final_F_values": F_values.copy(),
        "final_CR_values": CR_values.copy(),
        "evaluations": evaluations,
    }
