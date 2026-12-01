
import random
import matplotlib.pyplot as plt

# Simulation parameters
NUM_SPECIES = 7
GENERATIONS = 1000

# Evolutionary parameters
SIGMA = 0.15
SELECTION_STRENGTH = 0.02
DIRECTIONAL_STRENGTH = 0.02

OPTIMUM = 5.0
INITIAL_EXPRESSION = 5.0

random.seed(42)


# Brownian motion model
def brownian_motion():

    x = INITIAL_EXPRESSION
    values = [x]

    for generation in range(GENERATIONS):

        random_change = random.gauss(0, SIGMA)

        x = x + random_change

        values.append(x)

    return values


# Stabilizing selection model
def stabilizing_selection():

    x = INITIAL_EXPRESSION
    values = [x]

    for generation in range(GENERATIONS):

        random_change = random.gauss(0, SIGMA)

        selection_force = (
            -SELECTION_STRENGTH * (x - OPTIMUM)
        )

        x = x + random_change + selection_force

        values.append(x)

    return values


# Directional selection model
def directional_selection():

    x = INITIAL_EXPRESSION
    values = [x]

    for generation in range(GENERATIONS):

        random_change = random.gauss(0, SIGMA)

        x = (
            x + random_change
            + DIRECTIONAL_STRENGTH
        )

        values.append(x)

    return values


# Simulate seven species
brownian_results = []
stabilizing_results = []
directional_results = []

for species in range(NUM_SPECIES):

    brownian_results.append(brownian_motion())

    stabilizing_results.append(
        stabilizing_selection()
    )

    directional_results.append(
        directional_selection()
    )


# Calculate mean expression
def calculate_mean(data):

    means = []

    for generation in range(GENERATIONS + 1):

        total = 0

        for species in range(NUM_SPECIES):
            total += data[species][generation]

        means.append(total / NUM_SPECIES)

    return means


brownian_mean = calculate_mean(brownian_results)

stabilizing_mean = calculate_mean(
    stabilizing_results
)

directional_mean = calculate_mean(
    directional_results
)


# Calculate final divergence
def calculate_variance(data):

    final_values = [
        data[i][-1] for i in range(NUM_SPECIES)
    ]

    mean = sum(final_values) / NUM_SPECIES

    variance = sum(
        (x - mean) ** 2 for x in final_values
    ) / NUM_SPECIES

    return variance


print("EVOLUTIONARY SIMULATION RESULTS")
print("--------------------------------")

print("Brownian Motion Variance:",
      round(calculate_variance(brownian_results), 4))

print("Stabilizing Selection Variance:",
      round(calculate_variance(stabilizing_results), 4))

print("Directional Selection Variance:",
      round(calculate_variance(directional_results), 4))


# Plot evolutionary trajectories
plt.figure(figsize=(12, 8))

plt.subplot(2, 2, 1)

for i in range(NUM_SPECIES):
    plt.plot(brownian_results[i], alpha=0.7)

plt.title("Brownian Motion")
plt.xlabel("Generations")
plt.ylabel("Gene Expression")


plt.subplot(2, 2, 2)

for i in range(NUM_SPECIES):
    plt.plot(stabilizing_results[i], alpha=0.7)

plt.axhline(OPTIMUM, color="red",
            linestyle="--", label="Optimum")

plt.title("Stabilizing Selection")
plt.xlabel("Generations")
plt.ylabel("Gene Expression")
plt.legend()


plt.subplot(2, 2, 3)

for i in range(NUM_SPECIES):
    plt.plot(directional_results[i], alpha=0.7)

plt.title("Directional Selection")
plt.xlabel("Generations")
plt.ylabel("Gene Expression")


plt.subplot(2, 2, 4)

plt.plot(brownian_mean, label="Brownian Motion")
plt.plot(stabilizing_mean, label="Stabilizing Selection")
plt.plot(directional_mean, label="Directional Selection")

plt.axhline(OPTIMUM, color="black",
            linestyle="--", label="Optimum")

plt.title("Mean Gene Expression Comparison")
plt.xlabel("Generations")
plt.ylabel("Mean Expression")
plt.legend()

plt.tight_layout()
plt.show()
