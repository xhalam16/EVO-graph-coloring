import time

from crossover import CrossoverController
import graph as gr
import matplotlib.pyplot as plt
import pygad
import numpy as np
import networkx as nx
import multiprocessing as mp
from argParse import ArgumentParser
from mutation import MutationController
import stats


# graph = nx.gnm_random_graph(n=10, m=20)
# graph = nx.gnp_random_graph(n=10, p=0.3, directed=False)
def relative(path):
    import os

    return os.path.join(os.path.dirname(__file__), path)


def fprint(*args, **kwargs):
    print(*args, **kwargs, flush=True)


config = ArgumentParser()
common_graph = gr.graph_from_dimacs(relative(f"../data/{config.get_graph()}.col"))
degrees = gr.get_degrees(common_graph)
normalized_degrees = 1 + (degrees / degrees.max())

# fitness represents the negative value of conflicts
BEST_FITNESS = 0


edges = np.array(common_graph.edges())
edge_u = edges[:, 0]
edge_v = edges[:, 1]

# Pre-calculate penalties
edge_penalties = normalized_degrees[edge_u] + normalized_degrees[edge_v]


def fitness(solution):
    is_conflict = solution[edge_u] == solution[edge_v]

    # Multiply the boolean mask by the penalties and sum
    return -np.sum(is_conflict * edge_penalties)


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
    fprint("GA stopped. Values:", values)


def on_generation(ga_instance):
    fprint("Generated population:", ga_instance.population)


def run_GA(
    num_individuals,
    num_generations,
    best_K,
    mutation_strat,
    crossover_strat,
):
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
        num_generations=num_generations,  # maximum number of generations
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
        initial_population=None,  # random population
    )

    ga.run()
    found_sol, found_sol_fitness, _ = ga.best_solution(ga.last_generation_fitness)
    fitness_history = ga.best_solutions_fitness
    evaluations_count = ga.generations_completed * num_individuals

    return (
        found_sol,
        found_sol_fitness,
        ga.generations_completed,
        fitness_history,
        evaluations_count,
    )


def _ga_worker(args):
    (
        run_id,
        num_individuals,
        max_gens,
        best_K,
        mutation_strat,
        crossover_strat,
        base_seed,
    ) = args

    # Create a unique seed for each run
    seed = (base_seed * 1_000_000) + (best_K * 1000) + run_id
    np.random.seed(seed)

    # run_GA needs to be updated to return 'fitness_history' and 'evaluations_count'
    # evaluations_count = generations * num_individuals (usually)
    found_sol, found_sol_fitness, gen_completed, fitness_history, evals_done = run_GA(
        num_individuals=num_individuals,
        num_generations=max_gens,
        best_K=best_K,
        mutation_strat=mutation_strat,
        crossover_strat=crossover_strat,
    )

    # Return a dictionary for easy parsing
    fprint(f"Run {run_id} for K={best_K} completed with fitness {found_sol_fitness}.")
    return {
        "sol": found_sol,
        "fitness": found_sol_fitness,
        "gens": gen_completed,
        "evals": evals_done,
        "history": fitness_history,  # List of best fitness per generation
        "k": best_K,
    }


def run_program(
    num_individuals,
    num_generations,
    num_runs,
    k_upper_bound,
    k_lower_bound,
    mutation_strat,
    crossover_strat,
    num_processes=mp.cpu_count(),
    seed=42,
    early_stopping=True,
):
    import time

    np.random.seed(seed)

    fprint(f"""
        Starting GA on graph '{config.get_graph()}' with parameters:
        - NUM_INDIVIDUALS: {num_individuals}
        - NUM_GENERATIONS: {num_generations}
        - NUM_RUNS: {num_runs}
        - K_UPPER_BOUND: {k_upper_bound}
        - K_LOWER_BOUND: {k_lower_bound}
        - Mutation Strategy: {mutation_strat.__name__}
        - Crossover Strategy: {crossover_strat.__name__}
        - NUM_PROCESSES: {num_processes}
        - SEED: {seed}
        - Statistical Mode: {not early_stopping}
        - P-MUT: {config.get_p_mut()}
        - P-CROSS: {config.get_p_cross()} 
        using {config.get_processes()} parallel processes
    """)

    fprint(f"Using K_LOWER_BOUND={k_lower_bound} from command line argument")

    fprint("Best objective (edges without conflicts) is:", BEST_FITNESS)
    fprint("number of nodes:", common_graph.number_of_nodes())

    best_K = k_upper_bound
    best_sol = None

    start_time = time.time()
    results_log = {}  # {K: [{"best_fitness": ..., "generations": ..., "time": ...}] }
    while True:
        fprint(f"\n--- Testing K = {best_K} ---")
        success = False
        results_log[best_K] = []

        tasks = [
            (
                r + 1,
                num_individuals,
                num_generations,
                best_K,
                mutation_strat,
                crossover_strat,
                seed,
            )
            for r in range(num_runs)
        ]

        pool = mp.Pool(processes=num_processes)

        try:
            for result in pool.imap_unordered(_ga_worker, tasks):

                results_log[best_K].append(result)

                found_sol = result["sol"]
                found_sol_fitness = result["fitness"]

                found_K = len(set(found_sol))

                # Check if this specific run found a valid solution
                if found_sol_fitness == BEST_FITNESS and found_K <= best_K:
                    # we found a solution, but we DO NOT terminate the pool
                    if not success:
                        success = True
                        best_sol = result["sol"]
                        fprint(f"Run succeeded with K={best_K}!")

                    if early_stopping:
                        fprint(f"Early stopping for K={best_K} triggered")
                        pool.terminate()
                        break
        finally:
            pool.close()  # close the pool to new tasks
            pool.join()  # wait for them to finish cleaning up

        if success:

            if best_K <= k_lower_bound:
                fprint(f"Reached known lower bound K={best_K}. Stopping.")
                break  # reached known lower bound, stop searching for smaller K

            best_K -= 1  # try to find a solution with fewer colors
        else:
            fprint(f"No valid coloring found with K={best_K} colors. Stopping.")
            best_K += 1  # revert to last successful K
            break  # no solution found with this K, stop searching for smaller K

    fprint("-" * 50)
    end_time = time.time()
    fprint(f"Total time: {end_time - start_time:.2f} seconds")
    if best_sol is not None:
        fprint(f"Best K found: {best_K} with fitness {fitness(best_sol)}")
        fprint(f"Best solution (coloring): {best_sol}")
    else:
        fprint("No valid coloring found. Try increasing K_UPPER_BOUND or NUM_RUNS.")

    return results_log


if __name__ == "__main__":

    fprint(f"{time.strftime('%Y-%m-%d %H:%M:%S')}: Starting program")
    NUM_INDIVIDUALS = config.get_individuals()
    NUM_GENERATIONS = config.get_gens()
    NUM_RUNS = config.get_runs()
    K_UPPER_BOUND = (
        config.get_k_upper()
        if config.get_k_upper() is not None
        else common_graph.number_of_nodes() // 2
    )
    K_LOWER_BOUND = config.get_k_lower()

    SEED = (
        config.get_seed()
        if config.get_seed() is not None
        else np.random.randint(0, 1000)
    )

    MC = MutationController(graph=common_graph, p_mutation=config.get_p_mut())
    CC = CrossoverController(graph=common_graph, p_crossover=config.get_p_cross())

    results = run_program(
        num_individuals=NUM_INDIVIDUALS,
        num_runs=NUM_RUNS,
        num_generations=NUM_GENERATIONS,
        k_upper_bound=K_UPPER_BOUND,
        k_lower_bound=K_LOWER_BOUND,
        mutation_strat=(
            MC.custom_mutation
            if config.get_mutation() == "custom"
            else MC.random_mutation
        ),
        crossover_strat=(
            CC.custom_crossover
            if config.get_crossover() == "custom"
            else CC.uniform_crossover
        ),
        num_processes=config.get_processes(),
        early_stopping=not config.is_statistical_mode(),
        seed=SEED,
    )

    fprint("-" * 50)
    # fprint("Final results:", results)

    # save to file
    def construct_fname(base):
        from datetime import datetime

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        params = f"pop={NUM_INDIVIDUALS}_gens={NUM_GENERATIONS}_pmut={config.get_p_mut()}_pcross={config.get_p_cross()}_mut={config.get_mutation()}_cross={config.get_crossover()}_seed={SEED}"
        return f"{base}__{params}_{timestamp}.npz"

    fname = relative("../results/" + construct_fname(config.get_graph()))
    stats.save_statistics(results, fname)
    fprint(f"{time.strftime('%Y-%m-%d %H:%M:%S')}: Results saved to {fname}")

    # results = stats.load_statistics(fname)

    # stats.visualize_ga_results(results, best_fitness_target=BEST_FITNESS)
