# File: src/app.py
# Main application file for running the genetic algorithm on graph coloring problem
# Author: Marek Halamka (xhalam16)
# Date: May 2026

import time

from crossover import CrossoverController
import graph as gr
import pygad
import numpy as np
import multiprocessing as mp
from argParse import ArgumentParser
from mutation import MutationController
import stats


# helper function to construct file paths relative to this script's location
def relative(path):
    import os

    return os.path.join(os.path.dirname(__file__), path)


# helper function for consistent printing with flush
def fprint(*args, **kwargs):
    print(*args, **kwargs, flush=True)


# parsed CLI arguments
config = ArgumentParser()

# load the specified graph and precompute degree-based weights for fitness evaluation
common_graph = gr.graph_from_dimacs(relative(f"../data/{config.get_graph()}.col"))
degrees = gr.get_degrees(common_graph)
normalized_degrees = 1 + (degrees / degrees.max())

# fitness represents the negative value of conflicts
BEST_FITNESS = 0


# Note: vectorized
def fitness(solutions):
    """
    solutions shape: (batch_size, num_vertices)
    """
    per_node_conflicts = gr.get_per_node_conflicts(common_graph, solutions)
    weighted_conflicts = per_node_conflicts * normalized_degrees
    batch_fitness = -np.sum(weighted_conflicts, axis=1)
    return batch_fitness


# run the genetic algorithm with the specified parameters and return results
def run_GA(
    num_individuals,
    num_generations,
    best_K,
    mutation_strat,
    crossover_strat,
):
    ga = pygad.GA(
        num_genes=common_graph.number_of_nodes(),  # chromosome length = number of vertices
        sol_per_pop=num_individuals,  # population size
        gene_type=int,  # genes are integers (color indices)
        gene_space=range(best_K),  # possible gene values = color indices
        stop_criteria=f"reach_{BEST_FITNESS}",  # stop when we reach the best fitness
        fitness_batch_size=num_individuals,  # evaluate entire population at once for efficiency
        fitness_func=lambda ga, solutions, indices: fitness(
            solutions
        ),  # custom fitness function
        num_generations=num_generations,  # maximum number of generations
        num_parents_mating=20,  # number of parents to mate
        # MUTATION
        mutation_type=mutation_strat,  # use specified mutation strategy
        # CROSSOVER
        crossover_type=crossover_strat,  # use specified crossover strategy
        parent_selection_type="tournament",  # use tournament selection
        K_tournament=3,  # tournament size for selection
        keep_parents=0,
        keep_elitism=num_individuals // 10,  # top 10%
        initial_population=None,  # random initial population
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


# helper function passed as callback to multiprocessing pool, runs a single GA instance with given parameters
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

    start_time = time.time()
    found_sol, found_sol_fitness, gen_completed, fitness_history, evals_done = run_GA(
        num_individuals=num_individuals,
        num_generations=max_gens,
        best_K=best_K,
        mutation_strat=mutation_strat,
        crossover_strat=crossover_strat,
    )
    end_time = time.time()

    # Return results in a structured format
    fprint(f"Run {run_id} for K={best_K} completed with fitness {found_sol_fitness}.")
    return {
        "sol": found_sol,
        "fitness": found_sol_fitness,
        "gens": gen_completed,
        "evals": evals_done,
        "history": fitness_history,  # List of best fitness per generation
        "k": best_K,
        "time": end_time - start_time,
    }


# run the whole program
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

    # test K's in descending manner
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

        # create a multiprocessing pool and run the GA worker function on the tasks
        pool = mp.Pool(processes=num_processes)

        try:
            # iterate over results as they come in and log them
            for result in pool.imap_unordered(_ga_worker, tasks):

                results_log[best_K].append(result)

                found_sol = result["sol"]
                found_sol_fitness = result["fitness"]

                found_K = len(set(found_sol))

                # check if this specific run found a valid solution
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
        fprint(f"Best K found: {best_K} with fitness {fitness(best_sol)[0]}")
        fprint(f"Best solution (coloring): {best_sol}")
    else:
        fprint("No valid coloring found. Try increasing K_UPPER_BOUND or NUM_RUNS.")

    return results_log


if __name__ == "__main__":

    fprint(f"{time.strftime('%Y-%m-%d %H:%M:%S')}: Starting program")
    # population size
    NUM_INDIVIDUALS = config.get_individuals()
    # number of generations
    NUM_GENERATIONS = config.get_gens()
    # number of independent runs per K value
    NUM_RUNS = config.get_runs()
    # K upper bound (start of search)
    K_UPPER_BOUND = (
        config.get_k_upper()
        if config.get_k_upper() is not None
        else common_graph.number_of_nodes() // 2
    )
    # K lower bound (stop of search)
    K_LOWER_BOUND = config.get_k_lower()

    # base seed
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
        mutation_strat=(MC.determine_operator(config.get_mutation())),
        crossover_strat=(CC.determine_operator(config.get_crossover())),
        num_processes=config.get_processes(),
        early_stopping=not config.is_statistical_mode(),
        seed=SEED,
    )

    fprint("-" * 50)

    # save to file
    def construct_fname(base):
        from datetime import datetime

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        params = f"pop={NUM_INDIVIDUALS}_gens={NUM_GENERATIONS}_pmut={config.get_p_mut()}_pcross={config.get_p_cross()}_mut={config.get_mutation()}_cross={config.get_crossover()}_seed={SEED}"
        return f"{base}__{params}_{timestamp}.npz"

    fname = relative("../results/" + construct_fname(config.get_graph()))
    stats.save_statistics(results, fname)
    fprint(f"{time.strftime('%Y-%m-%d %H:%M:%S')}: Results saved to {fname}")
