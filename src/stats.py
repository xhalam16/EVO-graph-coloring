import os
from numpy import load, savez_compressed


def save_statistics(results_log, filename):

    os.makedirs(os.path.dirname(filename), exist_ok=True)

    savez_compressed(filename, results_log=results_log)


def load_statistics(filename):
    data = load(filename, allow_pickle=True)
    print(f"LOded data are: {data}")
    return data["results_log"].item()  # .item() to get the original dict back
