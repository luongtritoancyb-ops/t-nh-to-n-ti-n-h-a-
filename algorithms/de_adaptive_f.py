
import numpy as np


def differential_evolution_adaptive_f(
    objective_function,
    bounds,
    population_size=50,
    generations=500,
    CR=0.9,
    F_min=0.1,
    F_max=0.9,
    tau_F=0.1,
    seed=None,
):
    rng = np.random.default_rng(seed)

    bounds = np.asarray(bounds, dtype=float)

    if bounds.ndim != 2 or bounds.shape[1] != 2:
        raise ValueError("Bounds must have shape (D, 2)")

    if not np.all(np.isfinite(bounds)):
        raise ValueError("Bounds must be finite")

    dimension = len(bounds)

    lower = bounds[:, 0]
    upper = bounds[:, 1]

    if np.any(lower >= upper):
        raise ValueError("Invalid bounds")

    if population_size < 4:
        raise ValueError("Population size must be >= 4")

    if not (0 <= CR <= 1):
        raise ValueError("CR must be between 0 and 1")

    if not (0 < F_min < F_max <= 2):
        raise ValueError("Invalid F range")

    if not (0 <= tau_F <= 1):
        raise ValueError("tau_F must be between 0 and 1")

    # Khoi tao quan the
    population = rng.uniform(
        lower,
        upper,
        size=(population_size, dimension),
    )

    fitness = np.array([
        objective_function(individual)
        for individual in population
    ])

    # Moi ca the co mot tham so F rieng
    F_values = np.full(population_size, 0.5)

    history = [float(np.min(fitness))]
    F_history = [float(np.mean(F_values))]

    evaluations = population_size

    for generation in range(generations):

        new_population = population.copy()
        new_fitness = fitness.copy()
        new_F_values = F_values.copy()

        for i in range(population_size):

            candidates = [
                j for j in range(population_size)
                if j != i
            ]

            r1, r2, r3 = rng.choice(
                candidates,
                size=3,
                replace=False,
            )

            # Tu thich nghi tham so F
            candidate_F = F_values[i]

            if rng.random() < tau_F:
                candidate_F = rng.uniform(
                    F_min,
                    F_max,
                )

            # Dot bien DE/rand/1
            mutant = (
                population[r1]
                + candidate_F * (
                    population[r2] - population[r3]
                )
            )

            mutant = np.clip(
                mutant,
                lower,
                upper,
            )

            # Lai ghep voi CR co dinh
            crossover = rng.random(dimension) < CR

            j_rand = rng.integers(dimension)
            crossover[j_rand] = True

            trial = np.where(
                crossover,
                mutant,
                population[i],
            )

            # Danh gia nghiem moi
            trial_fitness = objective_function(trial)
            evaluations += 1

            # Chon loc va cap nhat F
            if trial_fitness <= fitness[i]:
                new_population[i] = trial
                new_fitness[i] = trial_fitness
                new_F_values[i] = candidate_F

        population = new_population
        fitness = new_fitness
        F_values = new_F_values

        history.append(float(np.min(fitness)))
        F_history.append(float(np.mean(F_values)))

    best_index = np.argmin(fitness)

    return {
        "best_solution": population[best_index].copy(),
        "best_fitness": float(fitness[best_index]),
        "history": history,
        "F_history": F_history,
        "final_F_values": F_values.copy(),
        "evaluations": evaluations,
    }
