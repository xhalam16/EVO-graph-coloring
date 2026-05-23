# File: src/crossover.py
# Crossover operators implementation
# Author: Marek Halamka (xhalam16)
# Date: May 2026

import numpy as np
import graph as gr


class CrossoverController:
    def __init__(self, graph, p_crossover):
        self.graph = graph
        self.p_crossover = p_crossover

    def determine_operator(self, name):
        if name == "conflict_directed":
            return self.conflict_directed_crossover
        elif name == "uniform":
            return self.uniform_crossover
        else:
            raise ValueError(f"Unknown crossover operator: {name}")

    def conflict_directed_crossover(self, parents, offspring_size, ga_instance):
        num_offspring = offspring_size[0]

        # Pair up parents in rotating manner
        idx1 = np.arange(num_offspring) % parents.shape[0]
        idx2 = (np.arange(num_offspring) + 1) % parents.shape[0]

        # shape: (num_offspring, num_nodes)
        p1_genes = parents[idx1]
        p2_genes = parents[idx2]

        # Evaluate the conflicts for the specific parent batches
        c1 = gr.get_per_node_conflicts(self.graph, p1_genes)
        c2 = gr.get_per_node_conflicts(self.graph, p2_genes)

        # Determine which parent has fewer conflicts
        p2_strictly_better = c2 < c1

        # For ties, we decide 50-50
        coin_flip = np.random.rand(*offspring_size) < 0.5

        # Take Parent 2's gene if it has fewer conflicts
        # OR with 50% chance if they are tied
        tied = c1 == c2
        take_p2 = p2_strictly_better | (tied & coin_flip)

        do_crossover = np.random.rand(num_offspring) < self.p_crossover
        offspring = np.where(take_p2 & do_crossover[:, np.newaxis], p2_genes, p1_genes)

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
