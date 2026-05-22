import numpy as np


class CrossoverController:
    def __init__(self, graph, p_crossover):
        self.graph = graph
        self.p_crossover = p_crossover

    def custom_crossover(self, parents, offspring_size, ga_instance):
        num_offspring = offspring_size[0]
        num_nodes = offspring_size[1]
        offspring = np.empty(offspring_size, dtype=int)

        for i in range(num_offspring):
            # 1. Pick two parents (rotating through the pool)
            p1 = parents[i % parents.shape[0]].copy()
            p2 = parents[(i + 1) % parents.shape[0]].copy()

            child = np.full(num_nodes, -1)  # -1 means unassigned
            unassigned_mask = np.ones(num_nodes, dtype=bool)

            # We try to fill the child using color classes from parents
            # We'll alternate between Parent 1 and Parent 2
            num_colors_to_extract = len(np.unique(p1))

            for k in range(num_colors_to_extract):
                current_parent = p1 if k % 2 == 0 else p2

                # Find the largest color class in the current parent
                # only considering nodes that haven't been assigned to the child yet
                remaining_nodes_colors = current_parent[unassigned_mask]

                if len(remaining_nodes_colors) == 0:
                    break

                # Find which color ID appears most often in the unassigned set
                colors, counts = np.unique(remaining_nodes_colors, return_counts=True)
                best_color = colors[np.argmax(counts)]

                # Identify which nodes in the parent have that color
                color_class_mask = (current_parent == best_color) & unassigned_mask

                # Assign those nodes to the child using the index 'k' as the new color
                child[color_class_mask] = k

                # Update the mask: these nodes are no longer unassigned
                unassigned_mask[color_class_mask] = False

            # 2. Handle "The Leftovers"
            # If any nodes are still unassigned, give them a random existing color
            # or a brand new one to ensure the child is a valid individual
            if np.any(unassigned_mask):
                leftover_colors = np.random.randint(
                    0, num_colors_to_extract, size=np.sum(unassigned_mask)
                )
                child[unassigned_mask] = leftover_colors

            offspring[i] = child

        return offspring

    def uniform_crossover(self, parents, offspring_size, ga_instance):
        p_cross = self.p_crossover
        num_offspring = offspring_size[0]
        num_genes = offspring_size[1]

        # Create arrays of indices for parent 1 and parent 2
        idx1 = np.arange(num_offspring) % parents.shape[0]
        idx2 = (np.arange(num_offspring) + 1) % parents.shape[0]

        p1_genes = parents[idx1]
        p2_genes = parents[idx2]

        mask = np.random.rand(num_offspring, num_genes) < p_cross

        # Build the offspring matrix
        offspring = np.where(mask, p2_genes, p1_genes)

        return offspring
