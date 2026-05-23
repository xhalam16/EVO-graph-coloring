# File: src/stats.py
# Statistics and visualization functions for GA results
# Author: Marek Halamka (xhalam16)
# Date: May 2026


import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec


def save_statistics(results_log, filename):

    os.makedirs(os.path.dirname(filename), exist_ok=True)

    np.savez_compressed(filename, results_log=results_log)


def load_statistics(filename):
    data = np.load(filename, allow_pickle=True)
    return data["results_log"].item()  # .item() to get the original dict back


def visualize_ga_results(
    results_log, best_fitness_target=0, max_k_to_show=15, output_mode="show"
):
    """
        Refined visualization for GA Graph Coloring results.
        - Filters for the most relevant (lowest) K values.
        - Inverts negative fitness to positive conflict counts.
        - 3 Graphs: Eval Boxplots, Final Conflict Distribution, and Full-Width Convergence.
        Parameters:
    - results_log: Dict of K -> List of runs (each run is a dict with 'fitness', 'history', 'evals')
    - best_fitness_target: The fitness value that indicates a successful solution (default 0 for no conflicts)
    - max_k_to_show: Maximum number of K values to display (default 15)
    - output_mode: 'show' to display the plot, 'save_single' to save all three graphs in one file, 'save_separate' to save each graph separately
    """

    # We want the lowest K values (the hardest ones)
    all_ks = sorted(results_log.keys())
    relevant_ks = all_ks[:max_k_to_show] if len(all_ks) > max_k_to_show else all_ks

    # Identify critical K values for convergence
    lowest_successful_k = min(
        [
            k
            for k in all_ks
            if any(r["fitness"] == best_fitness_target for r in results_log[k])
        ],
        default=None,
    )
    failed_k = max(
        [
            k
            for k in all_ks
            if all(r["fitness"] != best_fitness_target for r in results_log[k])
        ],
        default=None,
    )

    fig = plt.figure(figsize=(15, 12))
    gs = GridSpec(2, 2, figure=fig)
    fig.suptitle(
        "GA Analysis",
        fontsize=16,
        fontweight="bold",
    )

    # --- GRAPH 1 (Top Left): Evaluations vs K ---
    ax1 = fig.add_subplot(gs[0, 0])

    # Filter relevant_ks to only include those that had at least one success
    eval_ks = [
        k
        for k in relevant_ks
        if any(r["fitness"] == best_fitness_target for r in results_log[k])
    ]

    eval_data = [[r["evals"] for r in results_log[k]] for k in eval_ks]
    ax1.boxplot(eval_data, labels=eval_ks)

    ax1.set_title(f"Evaluation Distribution")
    ax1.set_xlabel("Number of Colors (K)")
    ax1.set_ylabel("Total Fitness Evaluations")
    ax1.grid(True, axis="y", linestyle="--", alpha=0.6)
    ax1.invert_xaxis()

    # --- GRAPH 2 (Top Right): Final Conflict Distribution for Failed/Hard K ---
    ax2 = fig.add_subplot(gs[0, 1])

    # Show the distribution of conflicts for the failed K and the one right above it
    compare_ks = [k for k in [failed_k, lowest_successful_k] if k is not None]

    # Invert negative fitness to positive conflicts
    conflict_data = [[abs(r["fitness"]) for r in results_log[k]] for k in compare_ks]

    ax2.boxplot(conflict_data, labels=[f"K={k}" for k in compare_ks])
    ax2.set_title("Conflict Distribution")
    ax2.set_ylabel("Number of Conflicts")
    ax2.grid(True, axis="y", linestyle="--", alpha=0.6)

    # --- GRAPH 3 (Bottom): Convergence Curve (Full Width) ---
    ax3 = fig.add_subplot(gs[1, :])  # Span both columns

    # Ks to highlight in trajectory
    ks_to_plot = sorted(list(set(compare_ks)))
    colors = ["#e74c3c", "#2ecc71"]  # Red for failed, Green for success

    for idx, k in enumerate(ks_to_plot):
        runs = results_log[k]

        # Pad and Invert Histories
        max_gens = max(len(r["history"]) for r in runs)
        padded_histories = []
        for r in runs:
            # We take abs value because internal fitness is negative
            hist = [abs(f) for f in r["history"]]
            if len(hist) < max_gens:
                hist.extend([hist[-1]] * (max_gens - len(hist)))
            padded_histories.append(hist)

        hist_matrix = np.array(padded_histories)
        mean_hist = np.mean(hist_matrix, axis=0)
        std_hist = np.std(hist_matrix, axis=0)
        gens = np.arange(max_gens)

        label = f"K={k} (Failed)" if k == failed_k else f"K={k} (Success)"
        color = colors[idx % len(colors)]

        ax3.plot(gens, mean_hist, label=label, color=color, linewidth=2.5)
        ax3.fill_between(
            gens, mean_hist - std_hist, mean_hist + std_hist, color=color, alpha=0.15
        )

    ax3.set_title("Convergence Curves (Mean ± Std Dev)")
    ax3.set_xlabel("Generation")
    ax3.set_ylabel("Conflicts")
    ax3.legend(loc="upper right")
    ax3.grid(True, linestyle=":", alpha=0.8)

    plt.tight_layout(rect=[0, 0.03, 1, 0.95])

    # OUTPUT
    if output_mode == "save_single":
        # Save single png with all three graphs
        plt.savefig("ga_dashboard.png", dpi=300, bbox_inches="tight")
        print("Saved dashboard as 'ga_dashboard.png'")
        plt.close(fig)

    elif output_mode == "save_separate":
        # Save each graph separately
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()

        bbox1 = ax1.get_tightbbox(renderer).transformed(fig.dpi_scale_trans.inverted())
        bbox2 = ax2.get_tightbbox(renderer).transformed(fig.dpi_scale_trans.inverted())
        bbox3 = ax3.get_tightbbox(renderer).transformed(fig.dpi_scale_trans.inverted())

        fig.savefig("ga_evals.png", bbox_inches=bbox1, dpi=300)
        fig.savefig("ga_conflicts.png", bbox_inches=bbox2, dpi=300)
        fig.savefig("ga_convergence.png", bbox_inches=bbox3, dpi=300)

        print(
            "Saved 3 individual plots: ga_evals.png, ga_conflicts.png, ga_convergence.png"
        )
        plt.close(fig)

    else:  # default to 'show'
        plt.show()
