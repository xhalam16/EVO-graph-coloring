# File: src/graph.py
# Graph manipulation and analysis functions for the graph coloring problem
# Author: Marek Halamka (xhalam16)
# Date: May 2026

import numpy as np
import networkx as nx


# translate DIMACS .col format to a NetworkX graph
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


# Note: Optimized to O(E)
def get_per_node_conflicts(graph: nx.Graph, colors):
    colors = np.atleast_2d(colors)
    num_batches, num_vertices = colors.shape

    # Extract edges
    edges = np.array(graph.edges())
    if len(edges) == 0:
        return np.zeros((num_batches, num_vertices), dtype=int)

    us = edges[:, 0]
    vs = edges[:, 1]

    # Find conflicts across all edges for the entire batch
    # shape: (num_batches, num_edges)
    is_conflict = (colors[:, us] == colors[:, vs]).astype(int)

    # shape (num_batches, num_vertices)
    conflicts = np.zeros((num_batches, num_vertices), dtype=int)

    # Create a column vector of batch indices for 2D routing (Shape: B x 1)
    batch_indices = np.arange(num_batches)[:, None]

    # np.add.at safely accumulates the 1s back to the corresponding node columns.
    # conflicts[batch, u] += is_conflict[batch, edge]
    np.add.at(conflicts, (batch_indices, us), is_conflict)
    np.add.at(conflicts, (batch_indices, vs), is_conflict)

    return conflicts


def get_degrees(graph: nx.Graph):
    return np.array([degree for _, degree in graph.degree()])
