from graph import ColoredGraph
import matplotlib.pyplot as plt


def read_dimacs_file(file_path):
    with open(file_path, "r") as file:
        lines = file.readlines()
    return lines


# graph = nx.gnm_random_graph(n=10, m=20)
# graph = nx.gnp_random_graph(n=10, p=0.3, directed=False)
common_graph = ColoredGraph.from_dimacs(read_dimacs_file("../data/dimacs_test.col"))


def fitness(chromosome):
    # colored_graph = ColoredGraph.from_given_colors(common_graph, chromosome)
    common_graph.set_colors(chromosome)
    return common_graph.num_edges() - common_graph.num_conflicts()

    # return 1 / (1 + common_graph.num_conflicts())


def random_population(num_individuals, num_colors):
    population = []
    for _ in range(num_individuals):
        common_graph.randomize_colors(num_colors=num_colors)

        population.append(common_graph.get_colors())
    return population


def visualize_population(population):
    num_individuals = len(population)
    fig, axes = plt.subplots(1, num_individuals, figsize=(5 * num_individuals, 5))

    for i, (individual, ax) in enumerate(zip(population, axes)):
        # individualGraph = ColoredGraph.from_given_colors(common_graph, individual)
        common_graph.set_colors(individual)
        common_graph.visualize(ax=ax, show=False)
        conflicts = common_graph.num_conflicts()
        ax.set_title(
            f"Individual {i + 1}\nConflicts: {conflicts}\nFitness: {fitness(individual):.4f}\nChromosome: {individual}",
        )

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    population = random_population(num_individuals=4, num_colors=5)
    visualize_population(population)
