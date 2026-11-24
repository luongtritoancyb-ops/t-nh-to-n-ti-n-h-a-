
import numpy as np


def differential_evolution_adaptive_cr(
    objective_function,
    bounds,
    population_size=50,
    generations=500,
    F=0.5,
    CR_initial=0.9,
    tau_CR=0.1,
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

    if dimension < 1 or np.any(lower >= upper):
        raise ValueError("Invalid bounds")

    if population_size < 4:
        raise ValueError("Population size must be >= 4")

    if not (0 < F <= 2):
        raise ValueError("F must be in (0, 2]")

    if not (0 <= CR_initial <= 1):
        raise ValueError("CR_initial must be in [0, 1]")

    if not (0 <= tau_CR <= 1):
        raise ValueError("tau_CR must be in [0, 1]")

    # Khoi tao quan the
    population = rng.uniform(
        lower, upper,
        size=(population_size, dimension)
    )

    fitness = np.array([
        objective_function(individual)
        for individual in population
    ])

    # CR rieng cho moi ca the
    CR_values = np.full(
        population_size, CR_initial
    )

    history = [float(np.min(fitness))]
    CR_history = [float(np.mean(CR_values))]
    evaluations = population_size

    for generation in range(generations):
        new_population = population.copy()
        new_fitness = fitness.copy()
        new_CR_values = CR_values.copy()

        for i in range(population_size):
            candidates = [
                j for j in range(population_size)
                if j != i
            ]

            r1, r2, r3 = rng.choice(
                candidates, size=3, replace=False
            )

            # De xuat CR moi
            candidate_CR = CR_values[i]

            if rng.random() < tau_CR:
                candidate_CR = rng.random()

            # Dot bien voi F co dinh
            mutant = (
                population[r1]
                + F * (population[r2] - population[r3])
            )

            mutant = np.clip(
                mutant, lower, upper
            )

            # Lai ghep voi CR thich nghi
            crossover = (
                rng.random(dimension) < candidate_CR
            )

            j_rand = rng.integers(dimension)
            crossover[j_rand] = True

            trial = np.where(
                crossover, mutant, population[i]
            )

            trial_fitness = objective_function(trial)
            evaluations += 1

            # Chi luu CR khi nghiem duoc chap nhan
            if trial_fitness <= fitness[i]:
                new_population[i] = trial
                new_fitness[i] = trial_fitness
                new_CR_values[i] = candidate_CR

        population = new_population
        fitness = new_fitness
        CR_values = new_CR_values

        history.append(float(np.min(fitness)))
        CR_history.append(float(np.mean(CR_values)))

    best_index = np.argmin(fitness)

    return {
        "best_solution": population[best_index].copy(),
        "best_fitness": float(fitness[best_index]),
        "history": history,
        "CR_history": CR_history,
        "final_CR_values": CR_values.copy(),
        "evaluations": evaluations,
    }
