"""Measure element signal and cluster overlap inside and around reviewed nuclei."""

from collections.abc import Callable
from concurrent.futures import CancelledError

import numpy as np
import pandas as pd

from ..data.segmentation import perinuclear_labels


def _abundance_by_region(index, values, include, size):
    counts = np.bincount(index[include], minlength=size)
    totals = np.bincount(index[include], weights=values[include], minlength=size)
    means = np.divide(totals, counts, out=np.full(size, np.nan), where=counts > 0)
    return counts, means


def _nucleus_annotations(nuclei, annotation):
    """Find each nucleus's unique largest positive label overlap and its fraction."""
    if annotation.shape != nuclei.shape:
        raise ValueError("The region annotation and nuclei must have the same dimensions.")
    inside = nuclei > 0
    labels = annotation[inside]
    ids, index, area = np.unique(nuclei[inside], return_inverse=True, return_counts=True)
    annotated = labels > 0
    pairs, counts = np.unique(
        np.column_stack((index[annotated], labels[annotated])), axis=0, return_counts=True
    )
    rows = pairs[:, 0].astype(np.intp)
    largest = np.zeros(len(ids), dtype=np.intp)
    np.maximum.at(largest, rows, counts)
    winners = counts == largest[rows]
    unique = np.bincount(rows[winners], minlength=len(ids)) == 1
    selected = winners & unique[rows]
    dominant = pd.array([pd.NA] * len(ids), dtype="Int64")
    dominant[rows[selected]] = pairs[selected, 1]
    return pd.DataFrame(
        {"Nucleus ID": ids, "Annotation label": dominant, "Annotation overlap": largest / area}
    )


def measure_regions(
    nuclei: np.ndarray,
    elements: tuple[tuple[str, np.ndarray, np.ndarray | None], ...],
    ring_width_px: int,
    *,
    cancelled: Callable[[], bool] | None = None,
    annotation: np.ndarray | None = None,
) -> pd.DataFrame:
    """Return one row per nucleus or ring and element.

    A cluster counts in every region with which it shares pixels. Cluster
    abundance averages only the overlapping pixels. Both abundance means
    exclude non-finite pixels. Rings use nearest-label expansion and are
    limited to the map.
    """
    if nuclei.ndim != 2 or not np.any(nuclei > 0):
        raise ValueError("The reviewed segmentation contains no nuclei.")
    if not elements:
        raise ValueError("Select at least one element map.")
    supports = [("Nucleus", nuclei)]
    if ring_width_px > 0:
        ring = perinuclear_labels(nuclei, ring_width_px)
        if np.any(ring > 0):
            supports.append(("Ring", ring))

    tables = []
    for part, labels in supports:
        inside = labels > 0
        ids, index, area = np.unique(labels[inside], return_inverse=True, return_counts=True)
        for key, raw, clusters in elements:
            if cancelled is not None and cancelled():
                raise CancelledError
            if raw.shape != nuclei.shape:
                raise ValueError(f"The map for {key} has different dimensions from the nuclei.")
            values = raw[inside]
            finite = np.isfinite(values)
            count, mean = _abundance_by_region(index, values, finite, len(ids))
            rows = {
                "Nucleus ID": ids,
                "Region": part,
                "Element": key,
                "Area (px)": area,
                "Valid pixels": count,
                "Mean abundance": mean,
            }
            if clusters is not None:
                if clusters.shape != nuclei.shape:
                    raise ValueError(
                        f"The cluster labels for {key} have different dimensions from the nuclei."
                    )
                cluster_ids = clusters[inside]
                occupied = cluster_ids > 0
                pairs = np.unique(
                    np.column_stack(
                        (
                            index[occupied].astype(np.uint64),
                            cluster_ids[occupied].astype(np.uint64),
                        )
                    ),
                    axis=0,
                )
                rows["Clusters"] = np.bincount(pairs[:, 0].astype(np.intp), minlength=len(ids))
                rows["Cluster pixels"] = np.bincount(index[occupied], minlength=len(ids))
                _, cluster_mean = _abundance_by_region(index, values, occupied & finite, len(ids))
                rows["Cluster mean abundance"] = cluster_mean
            tables.append(pd.DataFrame(rows))
    result = pd.concat(tables, ignore_index=True)
    if annotation is not None:
        if cancelled is not None and cancelled():
            raise CancelledError
        result = result.merge(_nucleus_annotations(nuclei, annotation), on="Nucleus ID")
    return result.sort_values(["Nucleus ID", "Region", "Element"], ignore_index=True)
