"""Measure the geometry and abundance of clusters in saved label maps."""

from concurrent.futures import CancelledError

import numpy as np
import pandas as pd
from skimage.measure import regionprops

from ..data.segmentation import perinuclear_labels

FRACTION_COLUMNS = ("nuclei_fraction", "perinuclear_fraction", "extracellular_fraction")
MEASUREMENT_COLUMNS = (
    "label",
    "area_px",
    "mean_abundance",
    "eccentricity",
    "solidity",
    *FRACTION_COLUMNS,
)
BOUNDS_COLUMNS = ("top", "left", "bottom", "right")


def cluster_compartments(nuclei, ring_width_px):
    """Encode extracellular space, nuclei and perinuclear rings as disjoint regions."""
    if nuclei is None or not np.any(nuclei):
        return None
    compartments = (nuclei > 0).astype(np.uint8)
    if ring_width_px:
        compartments[perinuclear_labels(nuclei, ring_width_px) > 0] = 2
    return compartments


def measure_morphology(labels, abundance, *, cancelled, compartments=None):
    """Measure saved clusters, using all cluster pixels for the compartment fractions."""
    if labels.ndim != 2 or labels.shape != abundance.shape:
        raise ValueError("Cluster labels and abundance must have the same two-dimensional shape.")
    if compartments is not None and compartments.shape != labels.shape:
        raise ValueError("The reviewed segmentation has different dimensions from the clusters.")

    rows = []
    for region in regionprops(labels):
        if cancelled():
            raise CancelledError
        cluster = region.image
        pixels = abundance[region.slice][cluster]
        finite = pixels[np.isfinite(pixels)]
        mean = finite.mean(dtype=np.float64) if finite.size else np.nan
        fractions = (np.nan, np.nan, np.nan)
        if compartments is not None:
            extracellular, nuclear, perinuclear = (
                np.bincount(compartments[region.slice][cluster], minlength=3) / region.area
            )
            fractions = (nuclear, perinuclear, extracellular)
        rows.append(
            (
                region.label,
                int(region.area),
                mean,
                region.eccentricity,
                region.solidity,
                *fractions,
                *region.bbox,
            )
        )
    return pd.DataFrame.from_records(rows, columns=MEASUREMENT_COLUMNS + BOUNDS_COLUMNS)


def summarize_morphology(elements):
    """Summarize measured clusters within each element, including empty label maps."""
    rows = []
    for name, measurements in elements:
        area = measurements["area_px"]
        middle = area.quantile([0.25, 0.75])
        rows.append(
            (
                name,
                len(measurements),
                area.median(),
                f"{middle.iloc[0]:.6g}–{middle.iloc[1]:.6g}" if len(area) else "",
                measurements["eccentricity"].median(),
                measurements["solidity"].median(),
            )
        )
    return pd.DataFrame.from_records(
        rows,
        columns=(
            "Element",
            "Clusters",
            "Median area (px²)",
            "Middle 50% (px²)",
            "Median eccentricity",
            "Median solidity",
        ),
    )
