
import numpy as np


def differential_evolution(
    objective_function,
    bounds,
    population_size=50,
    generations=500,
    F=0.5,
    CR=0.9,
    seed=None
):
    rng = np.random.default_rng(seed)

    bounds = np.array(bounds, dtype=float)
    dimension = len(bounds)

    lower = bounds[:, 0]
    upper = bounds[:, 1]

    if population_size < 4:
        raise ValueError("Population size must be >= 4")

    # 1. Khởi tạo quần thể
    population = rng.uniform(
        lower,
        upper,
        size=(population_size, dimension)
    )

    fitness = np.array([
        objective_function(individual)
        for individual in population
    ])

    history = [float(np.min(fitness))]

    # 2. Quá trình tiến hóa
    for generation in range(generations):

        new_population = population.copy()
        new_fitness = fitness.copy()

        for i in range(population_size):

            # Chọn 3 cá thể khác nhau
            candidates = [
                j for j in range(population_size)
                if j != i
            ]

            r1, r2, r3 = rng.choice(
                candidates,
                size=3,
                replace=False
            )

            # 3. Đột biến
            mutant = population[r1] + F * (
                population[r2] - population[r3]
            )

            mutant = np.clip(mutant, lower, upper)

            # 4. Lai ghép
            crossover = rng.random(dimension) < CR

            # Đảm bảo ít nhất một chiều được lai ghép
            crossover[rng.integers(dimension)] = True

            trial = np.where(
                crossover,
                mutant,
                population[i]
            )

            # 5. Chọn lọc
            trial_fitness = objective_function(trial)

            if trial_fitness <= fitness[i]:
                new_population[i] = trial
                new_fitness[i] = trial_fitness

        population = new_population
        fitness = new_fitness

        history.append(float(np.min(fitness)))

    # 6. Trả về nghiệm tốt nhất
    best_index = np.argmin(fitness)

    return {
        "best_solution": population[best_index].copy(),
        "best_fitness": float(fitness[best_index]),
        "history": history,
        "evaluations": population_size * (generations + 1)
    }
