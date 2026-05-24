# File: src/visualize.py
# Visualizes the results of GA experiment
# Author: Marek Halamka (xhalam16)
# Date: May 2026


import stats
import graph as g
import argparse

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Visualize GA results")
    parser.add_argument(
        "--results",
        type=str,
        required=True,
        help="Path to the .npz file containing GA results",
    )
    parser.add_argument(
        "--output_mode",
        type=str,
        choices=["show", "save_single", "save_separate"],
        default="show",
        help="Output of the visualizations: 'show' to display, 'save_single' to save all in one file, 'save_separate' to save each graph separately",
    )

    args = parser.parse_args()

    results_file = args.results
    results_log = stats.load_statistics(results_file)

    # visualize results
    stats.visualize_ga_results(
        results_log,
        best_fitness_target=0,
        max_k_to_show=10,
        output_mode=args.output_mode,
    )

    # best possible solution (for visualization)
    best_solution = [
        (k, r["sol"])
        for k in sorted(results_log.keys())
        for r in results_log[k]
        if r["fitness"] == 0
    ][0]

    if best_solution and args.output_mode == "show":
        best_K, best_sol = best_solution
        graph_name = results_file.split("/")[-1].split("__")[
            0
        ]  # Extract graph name from filename
        graph = g.graph_from_dimacs(stats.relative(f"../data/{graph_name}.col"))
        print(f"Best solution found for K={best_K}: {best_sol}")

        # visualize the colored graph
        g.visualize_cgraph(graph, best_sol)
