
import matplotlib.pyplot as plt

from algorithms.de import differential_evolution
from benchmarks.functions import sphere


def main():

    dimension = 10
    population_size = 50
    generations = 500

    bounds = [(-5.12, 5.12)] * dimension

    result = differential_evolution(
        objective_function=sphere,
        bounds=bounds,
        population_size=population_size,
        generations=generations,
        F=0.5,
        CR=0.9,
        seed=42
    )

    print("=" * 50)
    print("DIFFERENTIAL EVOLUTION - BASIC")
    print("=" * 50)

    print("Benchmark: Sphere")
    print("Dimension:", dimension)
    print("Population size:", population_size)
    print("Generations:", generations)

    print("\nBest solution:")
    print(result["best_solution"])

    print("\nBest fitness:")
    print(result["best_fitness"])

    print("\nFunction evaluations:")
    print(result["evaluations"])

    plt.figure(figsize=(10, 6))

    plt.semilogy(
        result["history"],
        label="Basic DE"
    )

    plt.xlabel("Generation")
    plt.ylabel("Best fitness")
    plt.title("DE Convergence - Sphere Function")
    plt.legend()
    plt.grid(True)

    plt.savefig(
        "results/de_sphere.png",
        dpi=300
    )

    plt.show()


if __name__ == "__main__":
    main()
