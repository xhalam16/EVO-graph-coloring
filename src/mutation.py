# File: src/mutation.py
# Mutation operators implementation
# Author: Marek Halamka (xhalam16)
# Date: May 2026


import numpy as np
import graph as gr


class MutationController:
    def __init__(self, graph, p_mutation):
        self.graph = graph
        self.p_mutation = p_mutation

    def determine_operator(self, name):
        if name == "random":
            return self.random_mutation
        elif name == "roulette":
            return self.roulette_mutation
        else:
            raise ValueError(f"Unknown mutation operator: {name}")

    def _select_vertices_to_mutate_roulette(self, conflicting_nodes_matrix):
        num_batches, num_vertices = conflicting_nodes_matrix.shape
        row_totals = conflicting_nodes_matrix.sum(axis=1, keepdims=True)

        # number of mutations for each row
        num_mutations = np.random.binomial(
            num_vertices, self.p_mutation, size=num_batches
        )

        num_mutations[row_totals.flatten() == 0] = 0  # if no conflicts, no mutations

        total_mutations = num_mutations.sum()
        if total_mutations == 0:
            return np.array([], dtype=int), np.array(
                [], dtype=int
            )  # no mutations needed

        # avoid division by zero (1 is safe because row_total is always integer)
        probabilities = conflicting_nodes_matrix / np.maximum(row_totals, 1)
        cumulative_probs = np.cumsum(probabilities, axis=1)

        # repeats each batch index num_mutations[batch_index] times
        batch_indices = np.repeat(np.arange(num_batches), num_mutations)

        # get total_mutations random numbers
        spins = np.random.rand(total_mutations, 1)

        # finds the first index in cumulative_probs[batch_indices] where the random number is less than the cumulative probability
        selections = (cumulative_probs[batch_indices] > spins).argmax(axis=1)

        return batch_indices, selections

    def roulette_mutation(self, offspring, ga_instance):
        conflicting_nodes_matrix = gr.get_per_node_conflicts(self.graph, offspring)
        active_rows, active_cols = self._select_vertices_to_mutate_roulette(
            conflicting_nodes_matrix
        )

        # only apply mutation if at least one vertex was selected
        if len(active_rows) > 0:
            available_colors = ga_instance.gene_space
            # pick random colors for all active nodes simultaneously
            random_colors = np.random.choice(available_colors, size=len(active_rows))

            # apply the mutations to the offspring array
            offspring[active_rows, active_cols] = random_colors

        return offspring

    def random_mutation(self, offspring, ga_instance):
        p_mutation = self.p_mutation

        num_batches, num_vertices = offspring.shape

        change_mask = np.random.rand(num_batches, num_vertices) < p_mutation

        available_colors = ga_instance.gene_space
        new_values = np.random.choice(
            available_colors, size=np.count_nonzero(change_mask)
        )

        offspring[change_mask] = new_values

        return offspring
