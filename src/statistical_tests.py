# File: src/statistical_tests.py
# Statistical tests for comparing GA configurations
# Author: Marek Halamka (xhalam16)
# Date: May 2026


from scipy.stats import fisher_exact, mannwhitneyu
import stats


def extract_success_rates(stats, for_K, best_fitness=0):
    """
    Extracts the number of successes and failures for a given K value.
    A success is defined as any run that achieved the best_fitness (default 0).
    """
    runs = stats.get(for_K, [])
    successes = sum(1 for r in runs if r["fitness"] == best_fitness)
    failures = len(runs) - successes
    return successes, failures


def mannwhitneyu_test_evals(stats1, stats2, for_K):
    """
    Performs the Mann-Whitney U test on the number of evaluations for a given K value
    """
    evals1 = [r["evals"] for r in stats1.get(for_K, [])]
    evals2 = [r["evals"] for r in stats2.get(for_K, [])]

    if not evals1 or not evals2:
        print(f"No evaluation data for K={for_K} in one of the groups")
        return None

    stat, p_value = mannwhitneyu(evals1, evals2, alternative="two-sided")
    return p_value


def mannwhitneyu_test_conflicts(stats1, stats2, for_K):
    """
    Performs the Mann-Whitney U test on the final fitness (number of conflicts) for a given K value
    """
    conflicts1 = [-r["fitness"] for r in stats1.get(for_K, [])]
    conflicts2 = [-r["fitness"] for r in stats2.get(for_K, [])]

    if not conflicts1 or not conflicts2:
        print(f"No fitness data for K={for_K} in one of the groups")
        return None

    stat, p_value = mannwhitneyu(conflicts1, conflicts2, alternative="two-sided")
    return p_value


def perform_fishers_exact_test(stats1, stats2, for_K, best_fitness=0):
    """
    Performs Fisher's Exact Test on the success rates for a given K value
    """
    successes1, failures1 = extract_success_rates(stats1, for_K, best_fitness)
    successes2, failures2 = extract_success_rates(stats2, for_K, best_fitness)

    # contigency table:
    #          | Success | Failure
    # ---------|---------|--------
    # C1       |   a     |   b
    # C2       |   c     |   d
    cont_table = [[successes1, failures1], [successes2, failures2]]
    oddsratio, p_value = fisher_exact(cont_table)
    return p_value


def calculate_ert(stats, for_K, best_fitness=0):
    """
    Calculates the Expected Running Time (ERT) for a given K value.
    ERT is defined as the average number of evaluations needed to reach the best fitness,
    accounting for both successful and unsuccessful runs.
    """
    runs = stats.get(for_K, [])
    if not runs:
        print(f"No data for K={for_K}")
        return None

    total_evals = sum(r["evals"] for r in runs)
    successes = sum(1 for r in runs if r["fitness"] == best_fitness)

    if successes == 0:
        return float("inf")  # Infinity if no successes

    ert = total_evals / successes
    return ert


if __name__ == "__main__":
    # C1 = ROULETTE mutation + UNIFORM crossover
    c1_file = stats.relative(
        "../results/DSJC250.1__pop=500_gens=4000_pmut=0.02_pcross=0.9_mut=roulette_cross=uniform_seed=42_20260524_054403.npz"
    )

    # C2 = ROULETTE mutation + CONFLICT-DIRECTED crossover
    c2_file = stats.relative(
        "../results/DSJC250.1__pop=500_gens=4000_pmut=0.02_pcross=0.9_mut=roulette_cross=conflict_directed_seed=42_20260524_091158.npz"
    )

    c1_stats = stats.load_statistics(c1_file)
    c2_stats = stats.load_statistics(c2_file)

    # Fisher's Exact Test for Success Rates (for K=9)
    min_K = 9
    p_value_fisher = perform_fishers_exact_test(c1_stats, c2_stats, for_K=min_K)
    print(
        "=" * 50
        + f" PERFORMING Fisher's Exact Test for Success Rates at K={min_K} ".center(50)
        + "=" * 50
    )
    print(f"Fisher's Exact Test p-value for K={min_K}: {p_value_fisher:.4f}")

    # Mann-Whitney U for Speed
    for_K = 10

    print(
        "\n"
        + "=" * 50
        + f" PERFORMING Mann-Whitney U Test for Evaluations at K={for_K} ".center(50)
        + "=" * 50
    )
    p_value_mannwhitney = mannwhitneyu_test_evals(c1_stats, c2_stats, for_K)
    print(
        f"Mann-Whitney U Evaluations Test p-value for K={for_K}: {p_value_mannwhitney:.8f}"
    )

    # Mann-Whitney U for Quality at K = 8 (where both failed)
    print(
        "\n"
        + "=" * 50
        + f" PERFORMING Mann-Whitney U Test for Conflicts at K=8 ".center(50)
        + "=" * 50
    )
    p_value_mannwhitney_8 = mannwhitneyu_test_conflicts(c1_stats, c2_stats, for_K=8)
    print(f"Mann-Whitney U Conflict Test p-value for K=8: {p_value_mannwhitney_8:.4f}")

    # calculate ERT
    print(
        "\n"
        + "=" * 50
        + f" CALCULATING Expected Running Time (ERT) at K={for_K} ".center(50)
        + "=" * 50
    )
    ert_c1 = calculate_ert(c1_stats, for_K)
    ert_c2 = calculate_ert(c2_stats, for_K)
    print(
        f"ERT for C1 (Roulette mutation + Uniform crossover) at K={for_K}: {ert_c1:.2f}"
    )
    print(
        f"ERT for C2 (Roulette mutation + Conflict-Directed crossover) at K={for_K}: {ert_c2:.2f}"
    )
    speedup = ert_c1 / ert_c2 if ert_c2 > 0 else float("inf")
    print(f"Speedup of C2 over C1 at K={for_K}: {speedup:.2f}x")
