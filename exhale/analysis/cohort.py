"""Sample-level summaries and tests for aligned element correlation fingerprints."""

from collections.abc import Callable
from concurrent.futures import CancelledError
from dataclasses import dataclass
from itertools import permutations
from math import factorial

import numpy as np
import pandas as pd
from scipy.stats import false_discovery_control, mannwhitneyu

from .correlations import SampleSimilarityMatrix

MANTEL_RANDOM_PERMUTATIONS = 999
MANTEL_SEED = 0


def _pair_keys(result: SampleSimilarityMatrix) -> list[tuple[str, str]]:
    keys = result.element_keys
    rows, columns = np.triu_indices(len(keys), 1)
    return [(keys[row], keys[column]) for row, column in zip(rows, columns, strict=True)]


def summarize_pairs(result: SampleSimilarityMatrix) -> pd.DataFrame:
    """Summarize each element pair across the selected samples."""
    rows = []
    for (first, second), values in zip(_pair_keys(result), result.fingerprints.T, strict=True):
        finite = values[np.isfinite(values)]
        rows.append(
            (
                first,
                second,
                len(finite),
                float(finite.mean()) if finite.size else np.nan,
                float(finite.std(ddof=1)) if finite.size > 1 else np.nan,
                float(finite.min()) if finite.size else np.nan,
                float(finite.max()) if finite.size else np.nan,
            )
        )
    return pd.DataFrame(
        rows, columns=("Element 1", "Element 2", "Samples", "Mean r", "SD", "Min r", "Max r")
    )


def compare_groups(
    result: SampleSimilarityMatrix,
    assignments: dict[str, str],
    *,
    cancelled: Callable[[], bool] | None = None,
) -> pd.DataFrame:
    """Compare two independent sample groups and correct the finite p-values together."""
    groups = np.array([assignments.get(sample_id, "") for sample_id in result.sample_ids])
    labels = sorted(set(groups) - {""})
    if len(labels) != 2:
        raise ValueError("Assign the selected samples to exactly two groups.")
    first, second = labels
    a = result.fingerprints[groups == first]
    b = result.fingerprints[groups == second]
    if min(len(a), len(b)) < 2:
        raise ValueError("Each group must contain at least two selected samples.")

    rows = []
    for (first_key, second_key), left, right in zip(_pair_keys(result), a.T, b.T, strict=True):
        if cancelled is not None and cancelled():
            raise CancelledError
        left = left[np.isfinite(left)]
        right = right[np.isfinite(right)]
        mean_left = float(left.mean()) if left.size else np.nan
        mean_right = float(right.mean()) if right.size else np.nan
        p = (
            float(mannwhitneyu(left, right, alternative="two-sided").pvalue)
            if min(left.size, right.size) >= 2
            else np.nan
        )
        rows.append(
            (
                first_key,
                second_key,
                left.size,
                right.size,
                mean_left,
                mean_right,
                mean_left - mean_right,
                p,
            )
        )
    table = pd.DataFrame(
        rows,
        columns=(
            "Element 1",
            "Element 2",
            f"N ({first})",
            f"N ({second})",
            f"Mean r ({first})",
            f"Mean r ({second})",
            "Δ mean r",
            "p",
        ),
    )
    valid = np.isfinite(table["p"].to_numpy())
    adjusted = np.full(len(table), np.nan)
    if np.any(valid):
        adjusted[valid] = false_discovery_control(table.loc[valid, "p"].to_numpy(), method="bh")
    table["BH adjusted p"] = adjusted
    return table


@dataclass(frozen=True)
class MantelResult:
    """Two-sided element-label permutation test between two samples."""

    statistic: float
    p_value: float
    permutations: int
    exact: bool


def mantel_test(
    result: SampleSimilarityMatrix,
    first_id: str,
    second_id: str,
    *,
    cancelled: Callable[[], bool] | None = None,
) -> MantelResult:
    """Correlate the upper triangles, permuting both axes of one matrix together."""
    if first_id == second_id:
        raise ValueError("Select two different samples.")
    arrays = result.fingerprints
    first = arrays[result.sample_ids.index(first_id)]
    second = arrays[result.sample_ids.index(second_id)]
    size = len(result.element_keys)
    if size < 3 or not (np.isfinite(first).all() and np.isfinite(second).all()):
        raise ValueError(
            "The Mantel test needs complete correlations for at least three common elements."
        )

    first = first - first.mean()
    second = second - second.mean()
    norm = np.linalg.norm(first) * np.linalg.norm(second)
    if not norm:
        raise ValueError("The Mantel test needs variation in both correlation fingerprints.")
    observed = float(np.clip(np.dot(first, second) / norm, -1.0, 1.0))
    upper = np.triu_indices(size, 1)
    symmetric = np.zeros((size, size))
    symmetric[upper] = first / norm
    symmetric += symmetric.T

    exact = size <= 6
    count = factorial(size) if exact else MANTEL_RANDOM_PERMUTATIONS
    rng = np.random.default_rng(MANTEL_SEED)
    orders = permutations(range(size)) if exact else (rng.permutation(size) for _ in range(count))
    extreme = 0
    threshold = abs(observed) - 8 * np.finfo(float).eps
    for order in orders:
        if cancelled is not None and cancelled():
            raise CancelledError
        order = np.asarray(order)
        statistic = np.dot(symmetric[order[upper[0]], order[upper[1]]], second)
        extreme += abs(statistic) >= threshold
    correction = int(not exact)
    return MantelResult(
        observed, float((extreme + correction) / (count + correction)), count, exact
    )
