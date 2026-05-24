# File: src/stats.py
# Statistics and visualization functions for GA results
# Author: Marek Halamka (xhalam16)
# Date: May 2026


import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec


def relative(path):
    import os

    return os.path.join(os.path.dirname(__file__), path)


def save_statistics(results_log, filename):

    os.makedirs(os.path.dirname(filename), exist_ok=True)

    np.savez_compressed(filename, results_log=results_log)


def load_statistics(filename):
    data = np.load(filename, allow_pickle=True)
    return data["results_log"].item()  # .item() to get the original dict back


def visualize_ga_results(
    results_log,
    best_fitness_target=0,
    max_k_to_show=15,
    output_mode="show",
):
    """
    Visualization for GA Graph Coloring results.
    - 2 Graphs: Eval Boxplots and Full-Width Convergence
    Parameters:
    - results_log: Dict of K -> List of runs (each run is a dict with 'fitness', 'history', 'evals')
    - best_fitness_target: The fitness value that indicates a successful solution (default 0 for no conflicts)
    - max_k_to_show: Maximum number of K values to display (default 15)
    - output_mode: 'show' to display the plot, 'save_single' to save all graphs in one file, 'save_separate' to save each graph separately
    """
    plt.rcParams.update(
        {
            "font.size": 18,  # Global base size
        }
    )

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

    fig = plt.figure(figsize=(20, 10))
    gs = GridSpec(2, 1, figure=fig)  # Changed to 2 rows, 1 column

    # --- GRAPH 1 (Top): Evaluations vs K ---
    ax1 = fig.add_subplot(gs[0, 0])

    # Filter relevant_ks to only include those that had at least one success
    eval_ks = [
        k
        for k in relevant_ks
        if any(r["fitness"] == best_fitness_target for r in results_log[k])
    ]

    if eval_ks:  # Added safety check in case no successes were found
        eval_data = []
        custom_labels = []

        for k in eval_ks:
            runs = results_log[k]
            eval_data.append([r["evals"] for r in runs])

            # Count exactly how many runs hit the target fitness
            successes = sum(1 for r in runs if r["fitness"] == best_fitness_target)
            total_runs = len(runs)

            success_prcnt = (successes / total_runs) * 100 if total_runs > 0 else 0

            # Create a label with K on top and (Successes/Total) on bottom
            custom_labels.append(f"{k}\n({success_prcnt:.1f}%)")

        ax1.boxplot(eval_data, labels=custom_labels)

    ax1.set_title("Evaluation Distribution (+ Success %)")
    ax1.set_xlabel("Number of Colors (K)")
    ax1.set_ylabel("Total Fitness Evaluations")
    ax1.set_yscale("symlog", linthresh=0.1)
    ax1.grid(True, axis="y", linestyle="--", alpha=0.6)
    if eval_ks:
        ax1.invert_xaxis()

    # --- GRAPH 2: Convergence Curves ---
    ax2 = fig.add_subplot(gs[1, 0])

    compare_ks = [k for k in [failed_k, lowest_successful_k] if k is not None]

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
                # Pad with the last value
                hist.extend([hist[-1]] * (max_gens - len(hist)))
            padded_histories.append(hist)

        hist_matrix = np.array(padded_histories)

        # Median
        median_hist = np.median(hist_matrix, axis=0)

        # Q1 and Q3 for IQR
        q1_hist = np.percentile(hist_matrix, 25, axis=0)
        q3_hist = np.percentile(hist_matrix, 75, axis=0)

        gens = np.arange(max_gens)

        label = f"K={k} (Failed)" if k == failed_k else f"K={k} (Success)"
        color = colors[idx % len(colors)]

        # Plot median
        ax2.plot(gens, median_hist, label=label, color=color, linewidth=2.5)

        # Fill between Q1 and Q3
        ax2.fill_between(gens, q1_hist, q3_hist, color=color, alpha=0.15)

    ax2.set_title("Convergence Curves (Median with IQR)")
    ax2.set_xlabel("Generation")
    ax2.set_ylabel("Fitness (Inverted)")

    ax2.set_yscale("symlog", linthresh=0.1)
    # ax2.axhline(0, color="red", linestyle="--", label="y = 0", xmax=0.95)
    ax2.legend(loc="upper right")
    ax2.grid(True, linestyle=":", alpha=0.8)

    plt.tight_layout(rect=[0, 0.03, 1, 0.95])

    # OUTPUT
    if output_mode == "save_single":
        # Save single png with both graphs
        plt.savefig("ga_dashboard.png", dpi=300, bbox_inches="tight")
        print("Saved dashboard as 'ga_dashboard.png'")
        plt.close(fig)

    elif output_mode == "save_separate":
        # Save each graph separately
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()

        bbox1 = ax1.get_tightbbox(renderer).transformed(fig.dpi_scale_trans.inverted())
        bbox2 = ax2.get_tightbbox(renderer).transformed(fig.dpi_scale_trans.inverted())

        fig.savefig("ga_evals.png", bbox_inches=bbox1, dpi=300)
        fig.savefig("ga_convergence.png", bbox_inches=bbox2, dpi=300)

        print("Saved 2 individual plots: ga_evals.png, ga_convergence.png")
        plt.close(fig)

    else:  # default to 'show'
        plt.show()
