
"""Calculate Population Stability Index (PSI) for MP207 numeric features."""

import numpy as np
import pandas as pd
import yaml

from mp207.checks import NUMERIC_COLUMNS, load_params, read_tables
from mp207.clean import clean_train


EPSILON = 1e-6
N_BINS = 10


def calculate_psi(reference, comparison, bins=10):
    """Calculate PSI using quantile bins from the reference distribution."""

    reference = pd.Series(reference).dropna().to_numpy(dtype=float)
    comparison = pd.Series(comparison).dropna().to_numpy(dtype=float)

    if len(reference) == 0 or len(comparison) == 0:
        raise ValueError("PSI cannot be calculated for an empty feature.")

    # Build bin boundaries from the reference (cleaned training) data.
    quantiles = np.linspace(0, 1, bins + 1)
    boundaries = np.unique(np.quantile(reference, quantiles))

    # Infinite outer boundaries include values outside the training range.
    edges = np.concatenate(([-np.inf], boundaries[1:-1], [np.inf]))

    ref_counts, _ = np.histogram(reference, bins=edges)
    comp_counts, _ = np.histogram(comparison, bins=edges)

    # Smooth zero-frequency bins to avoid log(0).
    ref_pct = (ref_counts + EPSILON) / (ref_counts.sum() + EPSILON * len(ref_counts))
    comp_pct = (comp_counts + EPSILON) / (
        comp_counts.sum() + EPSILON * len(comp_counts)
    )

    psi = np.sum((comp_pct - ref_pct) * np.log(comp_pct / ref_pct))
    return float(psi)


def calculate_feature_psi(cleaned_train, later):
    results = {}

    for column in NUMERIC_COLUMNS:
        results[column] = calculate_psi(
            cleaned_train[column],
            later[column],
            bins=N_BINS,
        )

    return results


def main():
    params = load_params()
    columns = params["columns"]

    train, later, holdout = read_tables(params)

    cleaned_train = clean_train(
        train,
        later,
        holdout,
        columns["group"],
        columns["target"],
    )

    results = calculate_feature_psi(cleaned_train, later)

    print("PSI results (cleaned train vs later):")
    print(yaml.safe_dump(results, sort_keys=False))

    highest = max(results, key=results.get)
    print(f"Most drifted feature: {highest} (PSI={results[highest]:.6f})")


if __name__ == "__main__":
    main()
