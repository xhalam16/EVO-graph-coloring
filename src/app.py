import graph as gr
import matplotlib.pyplot as plt
import pygad
import numpy as np
import networkx as nx
import multiprocessing as mp
from functools import partial
from argParse import ArgumentParser

# graph = nx.gnm_random_graph(n=10, m=20)
# graph = nx.gnp_random_graph(n=10, p=0.3, directed=False)
config = ArgumentParser()
common_graph = gr.graph_from_dimacs(f"../data/{config.get_graph()}.col")

# fitness represents the negative value of conflicts
BEST_FITNESS = 0


def fitness(solution):
    # print(f"Evaluating solution with chromosome {solution}")
    return -gr.num_conflicts(common_graph, solution)[0]


def select_vertices_to_mutate_roulette(conflicting_nodes_matrix, p_mutation):
    num_batches, num_vertices = conflicting_nodes_matrix.shape
    row_totals = conflicting_nodes_matrix.sum(axis=1, keepdims=True)

    # number of mutations for each row
    num_mutations = np.random.binomial(num_vertices, p_mutation, size=num_batches)

    num_mutations[row_totals.flatten() == 0] = 0  # if no conflicts, no mutations

    total_mutations = num_mutations.sum()
    if total_mutations == 0:
        return np.array([], dtype=int), np.array([], dtype=int)  # no mutations needed

    # avoid division by zero (1 is safe because row_total is always integer)
    probabilities = conflicting_nodes_matrix / np.maximum(row_totals, 1)
    cumulative_probs = np.cumsum(probabilities, axis=1)

    batch_indices = np.repeat(np.arange(num_batches), num_mutations)

    spins = np.random.rand(total_mutations, 1)

    selections = (cumulative_probs[batch_indices] > spins).argmax(axis=1)

    return batch_indices, selections

    # # > or >= does not matter in continuous domain
    # spin = np.random.rand(num_batches, 1)
    # selection = (cumulative_probs > spin).argmax(axis=1)

    # # mark batches with no conflicts to skip mutation
    # can_mutate = np.random.rand(num_batches) < p_mutation
    # # if no conflicts or we decide not to mutate, mark with -1 to indicate no mutation
    # selection[(~can_mutate)] = -1  # -1 indicates no mutation

    # return np.arange(num_batches), selection


def custom_mutation(offspring, ga_instance):

    conflicting_nodes_matrix = gr.get_per_node_conflicts(common_graph, offspring)
    active_rows, active_cols = select_vertices_to_mutate_roulette(
        conflicting_nodes_matrix, p_mutation=config.get_p_mut()
    )

    # Only apply mutation if at least one vertex was selected
    if len(active_rows) > 0:
        available_colors = ga_instance.gene_space
        # Pick random colors for all active nodes simultaneously
        random_colors = np.random.choice(available_colors, size=len(active_rows))

        # Apply the mutations to the offspring array
        offspring[active_rows, active_cols] = random_colors

    return offspring


def random_mutation(offspring, ga_instance):
    p_mutation = config.get_p_mut()

    num_batches, num_vertices = offspring.shape

    change_mask = np.random.rand(num_batches, num_vertices) < p_mutation

    available_colors = ga_instance.gene_space
    new_values = np.random.choice(available_colors, size=np.count_nonzero(change_mask))

    offspring[change_mask] = new_values

    return offspring


# Uses random_sequential coloring as its heuristic
def initial_population(
    graph: nx.Graph,
    num_individuals,
    num_genes,
    num_colors,
    pct_heuristic=0.2,
):

    if pct_heuristic is None or pct_heuristic <= 0:
        return None

    num_heuristic = int(num_individuals * pct_heuristic)
    num_random = num_individuals - num_heuristic

    population = np.empty((num_individuals, num_genes), dtype=int)

    # Heuristic-based individuals using the specified coloring method
    for i in range(num_heuristic):
        coloring = gr.random_sequential_coloring(graph)
        chromosome = np.array([coloring[i] for i in range(num_genes)])

        # clip potential color indices to fit within num_colors
        chromosome = np.mod(chromosome, num_colors)
        population[i] = chromosome

    # Random individuals
    population[num_heuristic:] = np.random.randint(
        0, num_colors, size=(num_random, num_genes), dtype=int
    )

    return population


def custom_crossover(parents, offspring_size, ga_instance):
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


def uniform_crossover(parents, offspring_size, ga_instance):
    p_cross = config.get_p_cross()
    num_offspring = offspring_size[0]
    offspring = np.empty(offspring_size, dtype=int)

    for i in range(num_offspring):
        parent1 = parents[i % parents.shape[0]]
        parent2 = parents[(i + 1) % parents.shape[0]]

        # with probability p_cross take gene from parent2, otherwise from parent1
        mask = np.random.rand(parent1.size) < p_cross
        offspring[i] = np.where(mask, parent2, parent1)

    return offspring


# Note: this wasn't performing well compared to built-in tournament, so its here only for reference
def custom_parent_selection(fitness, num_parents, ga_instance):
    population = ga_instance.population
    pop_size = np.size(population, axis=0)
    tournament_size = 3
    # how much we punish "identical" individuals
    diversity_factory = 0.5
    selected_indices = []
    top_individual = population[np.argmax(fitness)]

    candidates = np.random.randint(0, pop_size, size=(num_parents, tournament_size))
    similarities = np.sum(population[candidates] == top_individual, axis=2)
    scores = fitness[candidates] - (diversity_factory * similarities)
    winners = np.argmax(scores, axis=1)
    selected_indices = candidates[np.arange(num_parents), winners]

    return population[selected_indices], np.array(selected_indices)


def on_stop(ga_instance, values):
    print("GA stopped. Values:", values)


def on_generation(ga_instance):
    print("Generated population:", ga_instance.population)


def run_program(
    t_id,
    num_individuals,
    num_runs,
    k_upper_bound,
    k_lower_bound,
    mutation_strat,
    crossover_strat,
    pct_heuristic,
):
    import time

    def print_w_tid(*args, **kwargs):
        print(f"T{t_id}:", *args, **kwargs)

    print(f"Running program with thread id: {t_id}")
    np.random.seed(int(time.time() * 1000) % 2**32 + t_id)

    print(f"Using K_LOWER_BOUND={k_lower_bound} from command line argument")

    print("Best objective (edges without conflicts) is:", BEST_FITNESS)
    print("number of nodes:", common_graph.number_of_nodes())

    best_K = k_upper_bound
    best_sol = None

    start_time = time.time()
    generations = 0
    while True:
        success = False
        for r in range(num_runs):
            print_w_tid(f"Trying with K={best_K} colors, run {r + 1}/{num_runs}")
            ga = pygad.GA(
                # initial_population=population,  # use our custom random population
                num_genes=common_graph.number_of_nodes(),  # chromosome length = number of vertices
                sol_per_pop=num_individuals,  # population size
                gene_type=int,  # genes are integers (color indices)
                # gene_space=range(NUM_COLORS),  # possible gene values = color indices
                gene_space=range(best_K),  # possible gene values = color indices
                stop_criteria=f"reach_{BEST_FITNESS}",  # stop when we reach the best fitness
                fitness_batch_size=1,  # evaluate fitness one by one
                fitness_func=lambda ga_instance, solution, solution_idx: fitness(
                    solution
                ),  # our custom fitness function
                num_generations=500,  # maximum number of generations
                num_parents_mating=20,  # number of parents to mate
                # on_stop=on_stop,  # callback when GA stops
                # on_generation=on_generation,  # callback on each generation
                # MUTATION
                # mutation_type=random_mutation,
                mutation_type=mutation_strat,
                # CROSSOVER
                # crossover_type="uniform",  # use uniform crossover
                crossover_type=crossover_strat,  # use our custom crossover
                parent_selection_type="tournament",  # use tournament selection
                keep_parents=0,
                keep_elitism=num_individuals // 10,  # top 10%
                initial_population=initial_population(
                    graph=common_graph,
                    num_individuals=num_individuals,
                    num_genes=common_graph.number_of_nodes(),
                    num_colors=best_K,
                    pct_heuristic=pct_heuristic,
                ),
            )

            ga.run()
            found_sol, found_sol_fitness, _ = ga.best_solution(
                ga.last_generation_fitness
            )

            generations += ga.generations_completed

            found_K = len(set(found_sol))

            if found_sol_fitness == BEST_FITNESS and found_K <= best_K:
                best_K = found_K
                best_sol = found_sol
                success = True
                print_w_tid(f"Found valid coloring with K={best_K} colors")
                break  # stop trying with this K, try smaller K

        if success:

            if best_K <= k_lower_bound:
                print_w_tid(f"Reached known lower bound K={best_K}. Stopping.")
                break  # reached known lower bound, stop searching for smaller K

            best_K -= 1  # try to find a solution with fewer colors
        else:
            print_w_tid(f"No valid coloring found with K={best_K} colors. Stopping.")
            best_K += 1  # revert to last successful K
            break  # no solution found with this K, stop searching for smaller K

    print("-" * 50)
    end_time = time.time()
    print_w_tid(f"Total time: {end_time - start_time:.2f} seconds")
    if best_sol is not None:
        print_w_tid(f"Best K found: {best_K} with fitness {fitness(best_sol)}")
        print_w_tid(f"Best solution (coloring): {best_sol}")
    else:
        print_w_tid(
            "No valid coloring found. Try increasing K_UPPER_BOUND or NUM_RUNS."
        )

    return {
        "trial": t_id,
        "time": end_time - start_time,
        "generations": generations,
        "best_K": best_K,
        "best_solution": best_sol,
        "best_fitness": fitness(best_sol) if best_sol is not None else None,
    }


if __name__ == "__main__":

    NUM_TRIALS = config.get_trials()
    NUM_INDIVIDUALS = config.get_individuals()
    NUM_RUNS = config.get_runs()
    # K_UPPER_BOUND = len(set(gr.dsatur_coloring(common_graph).values())) + 10
    K_UPPER_BOUND = common_graph.number_of_nodes() // 2
    K_LOWER_BOUND = config.get_k_lower()

    func = partial(
        run_program,
        num_individuals=NUM_INDIVIDUALS,
        num_runs=NUM_RUNS,
        k_upper_bound=K_UPPER_BOUND,
        k_lower_bound=K_LOWER_BOUND,
        mutation_strat=(
            custom_mutation if config.get_mutation() == "custom" else random_mutation
        ),
        crossover_strat=(
            custom_crossover
            if config.get_crossover() == "custom"
            else uniform_crossover
        ),
        pct_heuristic=config.get_pop_pct_heuristic(),
    )

    with mp.Pool(processes=NUM_TRIALS) as pool:
        results = pool.map(
            func,
            range(NUM_TRIALS),
        )

    times = [result["time"] for result in results]
    generations = [result["generations"] for result in results]
    print("\n" + "=" * 50)
    print(
        f"Mean Time: {np.mean(times):.2f}s, Mean Generations: {np.mean(generations):.2f}"
    )
    print(
        f"Standard Deviation: {np.std(times):.2f}s, {np.std(generations):.2f} generations"
    )
    print(f"Best Trial: {np.min(times):.2f}s | Worst Trial: {np.max(times):.2f}s")
    best_Ks = [result["best_K"] for result in results]
    print("\nSummary of results:")
    for result in results:
        print(
            f"Trial {result['trial']}: Time = {result['time']:.2f} seconds, Best K = {result['best_K']}, Fitness = {result['best_fitness']}, Generations = {result['generations']}"
        )

    best_solution = min(
        results,
        key=lambda x: (
            x["best_K"],
            -x["best_fitness"] if x["best_fitness"] is not None else float("inf"),
        ),
    )
    if best_solution["best_fitness"] is None:
        print("\nNo valid coloring found in any trial.")
    else:
        print(
            f"\nMost accurate solution found in Trial {best_solution['trial']} with K={best_solution['best_K']} and fitness={best_solution['best_fitness']}"
        )
        print(f"Best solution coloring: {best_solution['best_solution']}")
