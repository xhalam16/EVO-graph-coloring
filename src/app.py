import graph as gr
import matplotlib.pyplot as plt
import pygad
import numpy as np
import networkx as nx


# graph = nx.gnm_random_graph(n=10, m=20)
# graph = nx.gnp_random_graph(n=10, p=0.3, directed=False)
common_graph = gr.graph_from_dimacs("../data/david.col")


BEST_FITNESS = (
    common_graph.number_of_edges()
)  # maximum fitness is when there are no conflicts

def fitness_func(ga_instance, solution, solution_idx):
    # print(f"Evaluating solution with chromosome {solution}")
    conflicts = gr.num_conflicts(common_graph, solution)[0]
    return BEST_FITNESS - conflicts  # we want to maximize the number of edges without conflicts



def random_population(num_individuals, num_colors):
    population = []
    for _ in range(num_individuals):
        # common_graph.randomize_colors(num_colors=num_colors)
        population.append(gr.randomize_colors(common_graph, num_colors=num_colors))
    return population


def visualize_population(population):
    num_individuals = len(population)
    fig, axes = plt.subplots(1, num_individuals, figsize=(5 * num_individuals, 5))

    for i, (individual, ax) in enumerate(zip(population, axes)):
        # individualGraph = ColoredGraph.from_given_colors(common_graph, individual)
        conflicts = gr.num_conflicts(common_graph, individual)
        gr.visualize_cgraph(common_graph, colors=individual, ax=ax, show=False)
        ax.set_title(
            f"Individual {i + 1}\nConflicts: {conflicts}\nFitness: {fitness_func(None, individual, 0):.4f}\nChromosome: {individual}",
        )

    plt.tight_layout()
    plt.show()


def custom_crossover(parents, offspring_size, ga_instance):
    pass


def custom_mutation(offspring, ga_instance):
    pass


def custom_parent_selection(fitness, num_parents, ga_instance):
    pass




def on_stop(ga_instance, values):
    print("GA stopped. Values:", values)


def on_generation(ga_instance):
    print("Generated population:", ga_instance.population)


if __name__ == "__main__":
    # NUM_COLORS = 2
    NUM_INDIVIDUALS = 100  # population size
    NUM_RUNS = 5
    
    # initial guess for number of colors
    # K_UPPER_BOUND = common_graph.number_of_nodes() // 2
    
    # upper bound on K from DSATUR heuristic, +1 because we want to try one less than that
    K_UPPER_BOUND = len(set(gr.dsatur_coloring(common_graph).values()))
    
    # we sometimes may know clique number or known chromatic
    K_LOWER_BOUND = 11

    # population = random_population(
    #     num_individuals=NUM_INDIVIDUALS, num_colors=NUM_COLORS
    # )

    # visualize_population(population)
    print("Best objective (edges without conflicts) is:", BEST_FITNESS)
    print("number of nodes:", common_graph.number_of_nodes())
    
    
    best_K = K_UPPER_BOUND
    best_sol = None
    
    while True:
        success = False
        for r in range(NUM_RUNS):
            print(f"Trying with K={best_K} colors, run {r + 1}/{NUM_RUNS}")
            ga = pygad.GA(
                # initial_population=population,  # use our custom random population
                num_genes=common_graph.number_of_nodes(),  # chromosome length = number of vertices
                sol_per_pop=NUM_INDIVIDUALS,  # population size
                gene_type=int,  # genes are integers (color indices)
                # gene_space=range(NUM_COLORS),  # possible gene values = color indices
                gene_space=range(best_K),  # possible gene values = color indices
                # stop_criteria=f"reach_{BEST_FITNESS}",  # stop when we reach the best fitness
                fitness_batch_size=1,  # evaluate fitness one by one
                fitness_func=fitness_func,  # our custom fitness function
                num_generations=500,  # maximum number of generations
                num_parents_mating=20,  # number of parents to mate
                # on_stop=on_stop,  # callback when GA stops
                # on_generation=on_generation,  # callback on each generation
                mutation_type="swap",  # use random mutation
                crossover_type="two_points",  # use single point crossover
                parent_selection_type="tournament",  # use tournament selection
                
                keep_parents = 0,
                keep_elitism = NUM_INDIVIDUALS // 10, # top 10%
            )
            
            ga.run()
            found_sol, found_sol_fitness, _ = ga.best_solution(ga.last_generation_fitness)
            found_K = len(set(found_sol))
            
            if found_sol_fitness == BEST_FITNESS and found_K <= best_K:
                best_K = found_K
                best_sol = found_sol
                success = True
                print(f"Found valid coloring with K={best_K} colors")
                break  # stop trying with this K, try smaller K
            
        if success:
            
            if best_K == K_LOWER_BOUND:
                print(f"Reached known lower bound K={best_K}. Stopping.")
                break  # reached known lower bound, stop searching for smaller K
            
            best_K -= 1  # try to find a solution with fewer colors
        else:
            print(f"No valid coloring found with K={best_K} colors. Stopping.")
            best_K += 1 # revert to last successful K
            break  # no solution found with this K, stop searching for smaller K

            
    print("-" * 50)
    if best_sol is not None:
        print(f"Best K found: {best_K} with fitness {fitness_func(None, best_sol, 0)}")
        print(f"Best solution (coloring): {best_sol}")
    else:
        print("No valid coloring found. Try increasing K_UPPER_BOUND or NUM_RUNS.")
    # gr.visualize_cgraph(common_graph, colors=best_sol, show=True)
