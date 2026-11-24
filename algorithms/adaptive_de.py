
import numpy as np


def differential_evolution_adaptive(
    objective_function,
    bounds,
    population_size=50,
    generations=500,
    F_initial=0.5,
    CR_initial=0.9,
    F_min=0.1,
    F_max=0.9,
    tau_F=0.1,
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

    if not (0 < F_min <= F_initial <= F_max <= 2):
        raise ValueError("Invalid F parameters")

    if not (0 <= CR_initial <= 1):
        raise ValueError("Invalid CR_initial")

    if not (0 <= tau_F <= 1 and 0 <= tau_CR <= 1):
        raise ValueError("Invalid adaptation probabilities")

    population = rng.uniform(
        lower, upper,
        size=(population_size, dimension),
    )

    fitness = np.array([
        objective_function(individual)
        for individual in population
    ])

    F_values = np.full(population_size, F_initial)
    CR_values = np.full(population_size, CR_initial)

    history = [float(np.min(fitness))]
    F_history = [float(np.mean(F_values))]
    CR_history = [float(np.mean(CR_values))]

    evaluations = population_size

    for generation in range(generations):
        new_population = population.copy()
        new_fitness = fitness.copy()
        new_F_values = F_values.copy()
        new_CR_values = CR_values.copy()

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

            # Thich nghi F
            candidate_F = F_values[i]

            if rng.random() < tau_F:
                candidate_F = rng.uniform(
                    F_min, F_max
                )

            # Thich nghi CR
            candidate_CR = CR_values[i]

            if rng.random() < tau_CR:
                candidate_CR = rng.random()

            # Dot bien
            mutant = (
                population[r1]
                + candidate_F
                * (population[r2] - population[r3])
            )

            mutant = np.clip(
                mutant, lower, upper
            )

            # Lai ghep
            crossover = (
                rng.random(dimension) < candidate_CR
            )

            j_rand = rng.integers(dimension)
            crossover[j_rand] = True

            trial = np.where(
                crossover,
                mutant,
                population[i],
            )

            trial_fitness = objective_function(trial)
            evaluations += 1

            # Chon loc
            if trial_fitness <= fitness[i]:
                new_population[i] = trial
                new_fitness[i] = trial_fitness

                new_F_values[i] = candidate_F
                new_CR_values[i] = candidate_CR

        population = new_population
        fitness = new_fitness

        F_values = new_F_values
        CR_values = new_CR_values

        history.append(float(np.min(fitness)))
        F_history.append(float(np.mean(F_values)))
        CR_history.append(float(np.mean(CR_values)))

    best_index = np.argmin(fitness)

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
