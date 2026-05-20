import numpy as np
import networkx as nx


def graph_from_dimacs(dimacs_fpath):
    graph = nx.Graph()

    with open(dimacs_fpath, "r") as f:
        for line in f:
            line = line.strip()
            if line.startswith("c"):
                continue  # skip comments
            elif line.startswith("p"):
                _, _, num_vertices, _ = line.split()
                graph.add_nodes_from(range(int(num_vertices)))
            elif line.startswith("e"):
                _, u, v = line.split()
                graph.add_edge(int(u) - 1, int(v) - 1)  # convert to 0-based indexing

    return graph


def visualize_cgraph(graph, colors=None, ax=None, show=True, seed=42):
    def node_color(v):
        import colorsys

        if colors is None or colors[v] == -1:
            return "#FFFFFF"  # white for uncolored vertices

        # The Golden Ratio inverse
        golden_inversed = 1 / ((1 + 5**0.5) / 2)

        # Using modulo 1.0 keeps it in the [0, 1] range for colorsys
        hue = (colors[v] * golden_inversed) % 1.0

        r, g, b = colorsys.hsv_to_rgb(hue, 0.7, 0.9)

        return f"#{int(r*255):02x}{int(g*255):02x}{int(b*255):02x}"

    node_colors = [node_color(v) for v in graph.nodes()]

    pos = nx.spring_layout(graph, seed=seed, k=0.15, iterations=50)

    nx.draw(
        graph,
        pos,
        ax=ax,
        with_labels=True,
        node_color=node_colors,
        node_size=800,
        arrows=True,  # Explicitly enable arrows for oriented graphs
        arrowsize=(
            20 if graph.is_directed() else 0
        ),  # Set arrow size for oriented graphs, hide for undirected
    )

    if show:
        import matplotlib.pyplot as plt

        plt.show()


def num_conflicts(graph: nx.Graph, colorsBatch):
    colorsBatch = np.atleast_2d(colorsBatch)
    adjacency_matrix = nx.to_numpy_array(graph, dtype=int)

    same_color_matrix = (colorsBatch[:, :, None] == colorsBatch[:, None, :]).astype(int)
    conflict_matrix = adjacency_matrix * same_color_matrix

    # do NOT divide by 2 for oriented graphs, because (u,v) and (v,u) are not the same conflict
    divident = 2 if not graph.is_directed() else 1

    return np.sum(conflict_matrix, axis=(1, 2)) // divident


def randomize_colors(graph: nx.Graph, n):
    return np.random.randint(0, n, size=graph.number_of_nodes(), dtype=int)


def get_per_node_conflicts(graph: nx.Graph, colors):
    colors = np.atleast_2d(colors)
    adjacency_matrix = nx.to_numpy_array(graph, dtype=int)
    same_color_matrix = (colors[:, :, None] == colors[:, None, :]).astype(int)
    conflict_matrix = adjacency_matrix * same_color_matrix
    return np.sum(conflict_matrix, axis=1)


def get_degrees(graph: nx.Graph):
    return np.array([degree for _, degree in graph.degree()])


if __name__ == "__main__":
    graph = nx.gnm_random_graph(n=3, m=2, seed=42, directed=False)
    random_chromosome = randomize_colors(graph, n=2)
    print("Random chromosome:", random_chromosome)
    print("Number of conflicts:", num_conflicts(graph, random_chromosome))
    print("Per-vertex conflicts:", get_per_node_conflicts(graph, random_chromosome))
    print("Degrees:", get_degrees(graph))
    degrees = get_degrees(graph)
    weights = 1 + (degrees / degrees.max())
    print("Weights based on degree:", weights)
    print(
        "Weighted sum of conflicts:",
        np.sum(get_per_node_conflicts(graph, random_chromosome)[0] * weights),
    )
    visualize_cgraph(graph, random_chromosome)
