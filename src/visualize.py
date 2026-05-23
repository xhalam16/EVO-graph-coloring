# File: src/visualize.py
# Visualizes the results of GA experiment
# Author: Marek Halamka (xhalam16)
# Date: May 2026


import stats
import sys
import graph as g


def relative(path):
    import os

    return os.path.join(os.path.dirname(__file__), path)


if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("Usage: python visualize.py <results_file.npz> <output_mode>")
        print("- output_mode: 'show', 'save_single', or 'save_separate'")
        sys.exit(1)

    results_file = sys.argv[1]
    results_log = stats.load_statistics(results_file)

    stats.visualize_ga_results(
        results_log,
        best_fitness_target=0,
        max_k_to_show=15,
        output_mode=sys.argv[2],
    )

    best_solution = [
        (k, r["sol"])
        for k in sorted(results_log.keys())
        for r in results_log[k]
        if r["fitness"] == 0
    ][0]

    if best_solution:
        best_K, best_sol = best_solution
        graph_name = results_file.split("/")[-1].split("__")[
            0
        ]  # Extract graph name from filename
        graph = g.graph_from_dimacs(relative(f"../data/{graph_name}.col"))
        print(f"Best solution found for K={best_K}: {best_sol}")
        g.visualize_cgraph(graph, best_sol)
