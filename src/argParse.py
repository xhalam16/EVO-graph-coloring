# File: src/argParse.py
# Argument parsing module for the graph coloring GA experiment
# Author: Marek Halamka (xhalam16)
# Date: May 2026

import argparse


class ArgumentParser:
    def __init__(self):
        self._parser = argparse.ArgumentParser(
            description="Experiment configuration parser.",
            formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        )
        self._setup_arguments()
        self._args = self._parser.parse_args()
        self.validate_arguments()

    # --- Custom Validators ---
    @staticmethod
    def _check_num_processes(value):
        ivalue = ArgumentParser._check_positive_int(value)
        import multiprocessing

        max_cpu = multiprocessing.cpu_count()
        if ivalue > max_cpu:
            raise argparse.ArgumentTypeError(
                f"Number of processes cannot exceed the number of CPU cores ({max_cpu}), got {ivalue}"
            )
        return ivalue

    @staticmethod
    def _check_positive_int(value):
        ivalue = int(value)
        if ivalue <= 0:
            raise argparse.ArgumentTypeError(
                f"Value must be a positive integer, got {ivalue}"
            )
        return ivalue

    @staticmethod
    def _check_probability(value):
        fvalue = float(value)
        if fvalue < 0.0 or fvalue > 1.0:
            raise argparse.ArgumentTypeError(
                f"Probability must be between 0.0 and 1.0, got {fvalue}"
            )
        return fvalue

    # --- Argument Setup ---
    def _setup_arguments(self):
        self._parser.add_argument(
            "--individuals",
            type=self._check_positive_int,
            default=100,
            help="Number of individuals (positive integer)",
        )
        self._parser.add_argument(
            "--runs",
            type=self._check_positive_int,
            default=5,
            help="Number of runs (positive integer)",
        )
        self._parser.add_argument(
            "--gens",
            type=self._check_positive_int,
            default=1000,
            help="Number of generations (positive integer)",
        )
        self._parser.add_argument(
            "--processes",
            type=self._check_num_processes,
            default=1,
            help="Number of processes for parallel execution (positive integer)",
        )
        self._parser.add_argument(
            "--k_lower",
            type=self._check_positive_int,
            default=1,
            help="K lower bound (positive integer)",
        )
        self._parser.add_argument(
            "--k_upper",
            type=self._check_positive_int,
            default=None,
            help="K upper bound (positive integer)",
            required=False,
        )
        self._parser.add_argument(
            "--graph", type=str, required=True, help="Graph name or path (string)"
        )
        self._parser.add_argument(
            "--mutation",
            type=str,
            choices=["random", "roulette"],
            required=True,
            help="Mutation strategy",
        )
        self._parser.add_argument(
            "--crossover",
            type=str,
            choices=["conflict_directed", "uniform"],
            required=True,
            help="Crossover strategy",
        )
        self._parser.add_argument(
            "--p_mut",
            type=self._check_probability,
            required=True,
            help="Mutation probability (float between 0.0 and 1.0)",
        )
        self._parser.add_argument(
            "--p_cross",
            type=self._check_probability,
            required=True,
            help="Crossover probability (float between 0.0 and 1.0)",
        )
        self._parser.add_argument(
            "--seed",
            type=int,
            default=None,
            help="Random seed for reproducibility (integer)",
        )
        self._parser.add_argument(
            "--statistical",
            action="store_true",
            help="Enable statistical mode, resulting in runs NOT being stopped early for specific K value",
        )

    # --- Getter Methods ---
    def validate_arguments(self):
        if self._args.k_upper is not None and self._args.k_upper < self._args.k_lower:
            raise argparse.ArgumentTypeError(
                f"K upper bound ({self._args.k_upper}) cannot be less than K lower bound ({self._args.k_lower})"
            )

    def get_individuals(self):
        return self._args.individuals

    def get_runs(self):
        return self._args.runs

    def get_k_lower(self):
        return self._args.k_lower

    def get_graph(self):
        return self._args.graph

    def get_mutation(self):
        return self._args.mutation

    def get_crossover(self):
        return self._args.crossover

    def get_p_mut(self):
        return self._args.p_mut

    def get_p_cross(self):
        return self._args.p_cross

    def get_gens(self):
        return self._args.gens

    def get_processes(self):
        return self._args.processes

    def get_seed(self):
        return self._args.seed

    def is_statistical_mode(self):
        return self._args.statistical

    def get_k_upper(self):
        return self._args.k_upper
