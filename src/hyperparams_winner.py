# File: src/hyperparams_winner.py
# Hyperparameter tuning results analysis and visualization
# Author: Marek Halamka (xhalam16)
# Date: May 2026

import os
import glob
import argparse
import re
import numpy as np
from stats import load_statistics
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd


def visualize_heatmaps(results):
    plt.rcParams.update(
        {
            "font.size": 18,  # Global base size
        }
    )

    df = pd.DataFrame(
        [
            {
                "Architecture": f"Pop: {r['raw_params']['pop']} | Gens: {r['raw_params']['gens']}",
                "p_mut": r["raw_params"]["pmut"],
                "p_cross": r["raw_params"]["pcross"],
                "avg_conflicts": r["avg_conflicts"],
            }
            for r in results
        ]
    )

    architectures = df["Architecture"].unique()

    if len(architectures) == 0:
        print("No data available to visualize.")
        return

    # Dynamically create subplots based on the number of architectures (2 expected)
    fig, axes = plt.subplots(1, len(architectures), figsize=(6 * len(architectures), 5))
    if len(architectures) == 1:
        axes = [axes]

    for ax, arch in zip(axes, architectures):
        # Filter data for this specific architecture
        subset = df[df["Architecture"] == arch]

        # rows = p_mut, cols = p_cross, values = avg_conflicts (inverted fitness)
        matrix = subset.pivot(index="p_mut", columns="p_cross", values="avg_conflicts")

        # Draw the heatmap
        cbar_annotation = (
            {"label": "Avg Conflicts (Inverted Avg Fitness)"}
            if arch == architectures[-1]
            else None
        )
        sns.heatmap(
            matrix,
            annot=True,
            fmt=".2f",
            cmap="viridis_r",
            ax=ax,
            cbar_kws=cbar_annotation,
        )

        plt.xlabel("p_cross")
        plt.ylabel("p_mut")
        ax.set_title(arch)
        ax.invert_yaxis()  # Put lower mutation rates at the bottom

    plt.tight_layout()
    plt.show()


def parse_filename(filename):
    """Extracts hyperparameters from the standardized filename."""
    # Matches: graphname__pop=2000_gens=500_pmut=0.05_pcross=0.8_mut=shift_cross=1point_seed=321.npz
    pattern = re.compile(
        r".*__pop=(\d+)_gens=(\d+)_pmut=([0-9\.]+)_pcross=([0-9\.]+)_mut=([^_]+)_cross=([^_]+)_seed=(\d+)"
    )
    match = pattern.search(filename)
    if not match:
        return None

    return {
        "pop": int(match.group(1)),
        "gens": int(match.group(2)),
        "pmut": float(match.group(3)),
        "pcross": float(match.group(4)),
        "mut": match.group(5),
        "cross": match.group(6),
        "seed": int(match.group(7)),
    }


def evaluate_configurations(directory, visualize=False):
    files = glob.glob(os.path.join(directory, "*.npz"))
    if not files:
        print(f"No .npz files found in {directory}.")
        return

    results = []

    for file in files:
        params = parse_filename(os.path.basename(file))
        if not params:
            print(f"Skipping incorrectly formatted file: {file}")
            continue

        # Load the data dictionary
        try:
            data = load_statistics(file)
            k_key = list(data.keys())[0]
            runs = data[k_key]
        except Exception as e:
            print(f"Error loading {file}: {e}")
            continue

        # Calculate metrics across R runs
        # Higher is better
        fitness_scores = [run["fitness"] for run in runs]
        # Lower is better
        conflicts = [-f for f in fitness_scores]
        # Lower is better
        times = [run["time"] for run in runs]

        # 0 conflicts is a success
        successes = sum(1 for f in fitness_scores if f == 0)
        success_rate = (successes / len(runs)) * 100
        avg_conflicts = np.mean(conflicts)
        avg_time = np.mean(times)

        config_name = f"Pop: {params['pop']} | Gens: {params['gens']} | p_mut: {params['pmut']} | p_cross: {params['pcross']}"

        results.append(
            {
                "config": config_name,
                "raw_params": params,
                "success_rate": success_rate,
                "success_count": successes,
                "avg_conflicts": avg_conflicts,
                "avg_time": avg_time,
                "total_runs": len(runs),
            }
        )

    if not results:
        print("No valid data parsed.")
        return

    # Sort logic:
    # 1. Success count (Descending, more runs hitting 0 conflicts is better)
    # 2. Average conflicts (Descending: lower is better)
    # 3. Average time (Ascending faster is better)
    results.sort(key=lambda x: (-x["success_count"], x["avg_conflicts"], x["avg_time"]))

    find_best_configuration(results)

    if visualize:
        visualize_heatmaps(results)


def find_best_configuration(results):
    winner = results[0]

    print("\n" + "=" * 70)
    print("WINNING CONFIGURATION".center(70))
    print("=" * 70)
    print(f"\nBEST SETUP: {winner['config']}")
    print(
        f"   Success Rate:    {winner['success_rate']:.1f}% ({winner['success_count']}/{winner['total_runs']})"
    )
    print(f"   Avg Conflicts:   {winner['avg_conflicts']:.2f}")
    print(f"   Avg Exec Time:   {winner['avg_time']:.2f} seconds\n")

    print("-" * 70)
    print(" TOP 5 OTHER ".center(70, "-"))
    print("-" * 70)

    for i, res in enumerate(results[1:6], start=2):  # Show top 5
        print(f"#{i}. {res['config']}")
        print(
            f"    Success: {res['success_rate']:.0f}% | Avg Conflicts: {res['avg_conflicts']:.2f} | Time: {res['avg_time']:.1f}s"
        )

    print("\n" + "=" * 70 + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Find the best GA configuration")
    # the directory of the .npz files to analyze
    parser.add_argument(
        "--directory",
        type=str,
        help="Path to the folder containing .npz files",
        required=True,
    )
    # whether to generate heatmaps for the results
    parser.add_argument(
        "--visualize",
        action="store_true",
        help="Generate heatmaps for the hyperparameter tuning results",
    )

    args = parser.parse_args()

    if os.path.isdir(args.directory):
        evaluate_configurations(args.directory, visualize=args.visualize)
    else:
        print(f"Error: Directory '{args.directory}' does not exist.")
