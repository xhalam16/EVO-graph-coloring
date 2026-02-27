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
    conflicts = gr.num_conflicts(common_graph, solution)
    obj1_vec = BEST_FITNESS - conflicts  # maximize the number of edges without conflicts
    
    
    colors_used = np.array([len(np.unique(sol)) for sol in solution])
    obj2_vec = common_graph.number_of_nodes() - colors_used  # maximize the number of colors saved (minimize colors used)
    # print(f"Fitness value: {fitness_value}")
    # return np.array([f1_edges, f2_colors])
    return np.column_stack((obj1_vec, obj2_vec)).tolist()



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

    # population = random_population(
    #     num_individuals=NUM_INDIVIDUALS, num_colors=NUM_COLORS
    # )

    # visualize_population(population)
    print("Best objective 1 (edges without conflicts) is:", BEST_FITNESS)
    print("Best objective 2 (colors saved) is:", common_graph.number_of_nodes())
    print("number of nodes:", common_graph.number_of_nodes())

    ga = pygad.GA(
        # initial_population=population,  # use our custom random population
        num_genes=common_graph.number_of_nodes(),  # chromosome length = number of vertices
        sol_per_pop=NUM_INDIVIDUALS,  # population size
        gene_type=int,  # genes are integers (color indices)
        # gene_space=range(NUM_COLORS),  # possible gene values = color indices
        gene_space=range(common_graph.number_of_nodes()),  # allow as many colors as vertices (worst case)
        # stop_criteria=f"reach_{BEST_FITNESS}",  # stop when we reach the best fitness
        fitness_batch_size=NUM_INDIVIDUALS,  # evaluate fitness one by one
        fitness_func=fitness_func,  # our custom fitness function
        num_generations=500,  # maximum number of generations
        num_parents_mating=20,  # number of parents to mate
        # on_stop=on_stop,  # callback when GA stops
        # on_generation=on_generation,  # callback on each generation
        mutation_type="swap",  # use random mutation
        mutation_probability=0.5,  # mutation probability
        crossover_type="two_points",  # use single point crossover
        parent_selection_type="tournament",  # use tournament selection
        
        allow_duplicate_genes=False
    )
    best_K = None
    best_sol = None
    best_sol_fitness = None
    
    
    for r in range(NUM_RUNS):
        print(f"Run {r + 1}/{NUM_RUNS}")

        ga.run()
        # note: its bugged without passing ga.last_generation_fitness
        found_sol, found_sol_fitness, _ = ga.best_solution(ga.last_generation_fitness)
        # print(f"Found K: {len(set(best_sol))}")
        found_K = len(set(found_sol))
        
        if best_K is None or found_K < best_K:
            best_K = found_K
            best_sol = found_sol
            best_sol_fitness = found_sol_fitness
        
            
    print(f"Best K found: {best_K} with fitness {best_sol_fitness}")
    # gr.visualize_cgraph(common_graph, colors=best_sol, show=True)
