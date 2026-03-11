import argparse


class ArgumentParser:
    def __init__(self):
        self._parser = argparse.ArgumentParser(
            description="Experiment configuration parser.",
            formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        )
        self._setup_arguments()
        self._args = self._parser.parse_args()

    # --- Custom Validators ---
    @staticmethod
    def _check_trials(value):
        ivalue = int(value)
        if ivalue <= 0 or ivalue > 10:
            raise argparse.ArgumentTypeError(
                f"Trials must be between 1 and 10, got {ivalue}"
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
            "--trials",
            type=self._check_trials,
            default=1,
            help="Number of trials (integer, 1 to 10)",
        )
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
            "--k_lower",
            type=self._check_positive_int,
            default=1,
            help="K lower bound (positive integer)",
        )
        self._parser.add_argument(
            "--graph", type=str, required=True, help="Graph name or path (string)"
        )
        self._parser.add_argument(
            "--pop_pct_heuristic",
            type=self._check_probability,
            default=0.0,
            help="Population percentage heuristic (float between 0.0 and 1.0)",
        )
        self._parser.add_argument(
            "--mutation",
            type=str,
            choices=["random", "custom"],
            required=True,
            help="Mutation strategy",
        )
        self._parser.add_argument(
            "--crossover",
            type=str,
            choices=["custom", "uniform"],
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

    # --- Getter Methods ---
    def get_trials(self):
        return self._args.trials

    def get_individuals(self):
        return self._args.individuals

    def get_runs(self):
        return self._args.runs

    def get_k_lower(self):
        return self._args.k_lower

    def get_graph(self):
        return self._args.graph

    def get_pop_pct_heuristic(self):
        return self._args.pop_pct_heuristic

    def get_mutation(self):
        return self._args.mutation

    def get_crossover(self):
        return self._args.crossover

    def get_p_mut(self):
        return self._args.p_mut

    def get_p_cross(self):
        return self._args.p_cross
