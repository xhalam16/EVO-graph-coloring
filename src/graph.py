import numpy as np
import networkx as nx


class ColoredGraph:

    NO_COLOR = -1

    def __init__(self, graph: nx.Graph, colors=None):
        self.G = graph

        if colors is None:
            colors = np.full(graph.number_of_nodes(), self.NO_COLOR, dtype=int)

        if len(colors) != graph.number_of_nodes():
            raise ValueError(
                f"Number of colors ({len(colors)}) must match number of vertices ({graph.number_of_nodes()}). Use factory methods for handling this automatically."
            )
        self.colors = np.array(colors, dtype=int)

    @classmethod
    def from_empty(cls, graph: nx.Graph):
        return cls(graph, colors=None)

    @classmethod
    def from_random_colors(cls, graph: nx.Graph, num_colors):
        return cls(graph).randomize_colors(num_colors)

    @classmethod
    def from_given_colors(cls, graph: nx.Graph, provided_colors):
        n = graph.number_of_nodes()
        colors = np.full(n, cls.NO_COLOR, dtype=int)

        provided = np.array(provided_colors, dtype=int)

        # if we provided more than n, then lim is n
        # if we provided less than n, then lim is the number of provided colors
        lim = min(n, len(provided))

        provided_slice = provided[:lim]

        colors[:lim] = provided_slice

        return cls(graph, colors)

    @classmethod
    def from_dimacs(cls, dimacs_statements):
        graph = nx.Graph()

        for line in dimacs_statements:
            line = line.strip()
            if line.startswith("c"):
                continue  # skip comments
            elif line.startswith("p"):
                _, _, num_vertices, _ = line.split()
                graph.add_nodes_from(range(int(num_vertices)))
            elif line.startswith("e"):
                _, u, v = line.split()
                graph.add_edge(int(u) - 1, int(v) - 1)  # convert to 0-based indexing

        return cls.from_empty(graph)

    # Todo: make this method more complex by trying some heuristics to generate better colorings, instead of just random colors
    def randomize_colors(self, num_colors):
        self.colors = np.random.randint(
            0, num_colors, size=self.G.number_of_nodes(), dtype=int
        )

        # return self to allow chaining of methods, e.g. graph.randomize_colors(3).visualize()
        return self

    def get_colors(self):
        return self.colors

    def set_colors(self, new_colors):
        if len(new_colors) != self.G.number_of_nodes():
            raise ValueError(
                f"Number of colors ({len(new_colors)}) must match number of vertices ({self.G.number_of_nodes()})."
            )
        self.colors = np.array(new_colors, dtype=int)

    def num_edges(self):
        return self.G.number_of_edges()

    def num_vertices(self):
        return self.G.number_of_nodes()

    def get_adjacency_matrix(self):
        return nx.to_numpy_array(self.G, dtype=int)

    def num_conflicts(self):
        same_color_matrix = self.colors[:, None] == self.colors[None, :]
        conflict_matrix = self.get_adjacency_matrix() * same_color_matrix

        # do NOT divide by 2 for oriented graphs, because (u,v) and (v,u) are not the same conflict
        divident = 2 if not self.G.is_directed() else 1

        return np.sum(conflict_matrix) // divident

    def _node_color(self, v):
        import colorsys

        if self.colors[v] == -1:
            return "#FFFFFF"  # white for uncolored vertices

        # The Golden Ratio inverse
        golden_inversed = 1 / ((1 + 5**0.5) / 2)

        # Using modulo 1.0 keeps it in the [0, 1] range for colorsys
        hue = (self.colors[v] * golden_inversed) % 1.0

        r, g, b = colorsys.hsv_to_rgb(hue, 0.7, 0.9)

        return f"#{int(r*255):02x}{int(g*255):02x}{int(b*255):02x}"

    def visualize(self, ax=None, show=True, seed=42):
        import matplotlib.pyplot as plt

        node_colors = [self._node_color(v) for v in self.G.nodes()]

        pos = nx.spring_layout(self.G, seed=seed, k=0.15, iterations=50)

        nx.draw(
            self.G,
            pos,
            ax=ax,
            with_labels=True,
            node_color=node_colors,
            node_size=800,
            arrows=True,  # Explicitly enable arrows for oriented graphs
            arrowsize=(
                20 if self.G.is_directed() else 0
            ),  # Set arrow size for oriented graphs, hide for undirected
        )

        if show:
            plt.show()

    def to_dimacs(self):
        lines = []
        lines.append(f"p edge {self.G.number_of_nodes()} {self.G.number_of_edges()}")
        for u, v in self.G.edges():
            lines.append(f"e {u + 1} {v + 1}")  # convert to 1-based indexing
        return "\n".join(lines)
