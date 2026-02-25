from src.graph import ColoredGraph
import matplotlib.pyplot as plt
import networkx as nx


# graph = nx.gnm_random_graph(n=10, m=20)
graph = nx.gnp_random_graph(n=10, p=0.3, directed=False)
common_graph = ColoredGraph.from_empty(graph)


def fitness(chromosome):
    # colored_graph = ColoredGraph.from_given_colors(common_graph, chromosome)
    common_graph.set_colors(chromosome)

    return 1 / (1 + common_graph.num_conflicts())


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
        print("individual", individual)
        # individualGraph = ColoredGraph.from_given_colors(common_graph, individual)
        common_graph.set_colors(individual)
        common_graph.visualize(ax=ax, show=False)
        conflicts = common_graph.num_conflicts()
        ax.set_title(
            f"Individual {i + 1}\nConflicts: {conflicts}\nFitness: {fitness(individual):.4f}"
        )
        # ax.set_xlabel("Chromosome: " + ", ".join(map(str, individual.get_colors())))
        # This places text at the bottom center of the axis area
        ax.text(
            0.5,
            -0.15,
            f"Chromosome: {list(individual)}",
            ha="center",
            va="top",
            transform=ax.transAxes,
            fontsize=10,
            bbox=dict(facecolor="white", alpha=0.5),
        )

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    population = random_population(num_individuals=4, num_colors=5)
    visualize_population(population)
