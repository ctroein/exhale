"""Numerical checks for aligned nucleus and perinuclear measurements."""

import numpy as np
import pandas as pd

from exhale.analysis.region_measurements import measure_regions


def test_region_measurements_keep_sparse_ids_and_count_overlap_once_per_region():
    labels = np.zeros((3, 7), dtype=np.uint32)
    labels[1, 1] = 50
    labels[1, 5] = 900_000
    raw = np.full(labels.shape, 4.0)
    raw[1, 1] = 12.0
    raw[0, 1] = np.nan
    clusters = np.zeros_like(labels, dtype=np.uint64)
    clusters[1, :3] = 2**63 + 13

    result = measure_regions(labels, (("Fe", raw, clusters),), 1)
    result = result.set_index(["Nucleus ID", "Region"])
    assert set(result.index) == {
        (50, "Nucleus"),
        (50, "Ring"),
        (900_000, "Nucleus"),
        (900_000, "Ring"),
    }
    assert result.loc[(50, "Nucleus"), "Mean abundance"] == 12
    first_ring = result.loc[(50, "Ring")]
    assert first_ring["Area (px)"] == 4
    assert first_ring["Valid pixels"] == 3
    assert first_ring["Mean abundance"] == 4
    assert first_ring["Clusters"] == 1
    assert first_ring["Cluster pixels"] == 2
    assert result.loc[(900_000, "Ring"), "Clusters"] == 0


def test_cluster_mean_uses_only_finite_overlapping_pixels():
    labels = np.array([[1, 1, 1, 1, 1, 0, 2, 2, 3]])
    raw = np.array([[np.nan, 2, 4, 12, 100, 999, np.inf, 9, 0]])
    clusters = np.array([[4, 4, 4, 5, 0, 5, 8, 0, 0]])

    result = measure_regions(labels, (("Fe", raw, clusters),), 0).set_index("Nucleus ID")
    assert result.loc[1, "Mean abundance"] == 29.5
    assert result.loc[1, "Cluster mean abundance"] == 6
    assert result.loc[1, "Cluster pixels"] == 4
    assert result.loc[2, "Cluster pixels"] == 1
    assert np.isnan(result.loc[2, "Cluster mean abundance"])
    assert result.loc[3, "Cluster pixels"] == 0
    assert np.isnan(result.loc[3, "Cluster mean abundance"])

    unclustered = measure_regions(labels, (("Fe", raw, None),), 0)
    assert "Cluster mean abundance" not in unclustered


def test_nucleus_annotation_is_shared_with_ring_and_ties_are_blank():
    nuclei = np.array([[1, 1, 1, 0, 2, 2, 0, 3, 0], [0, 0, 0, 0, 0, 0, 0, 0, 0]])
    annotation = np.array([[8, 8, 0, 3, 7, 9, 0, 0, 1], [6, 6, 6, 0, 0, 0, 0, 0, 0]])
    result = measure_regions(
        nuclei, (("Fe", np.ones(nuclei.shape), None),), 1, annotation=annotation
    ).set_index(["Nucleus ID", "Region"])

    assert result.loc[(1, "Nucleus"), "Annotation label"] == 8
    assert result.loc[(1, "Ring"), "Annotation label"] == 8
    np.testing.assert_allclose(result.loc[1, "Annotation overlap"], [2 / 3, 2 / 3])
    assert pd.isna(result.loc[(2, "Nucleus"), "Annotation label"])
    assert result.loc[(2, "Nucleus"), "Annotation overlap"] == 0.5
    assert pd.isna(result.loc[(3, "Nucleus"), "Annotation label"])
    assert result.loc[(3, "Nucleus"), "Annotation overlap"] == 0.0
