"""Verify morphology against saved labels and raw map values."""

import numpy as np
import pytest

from exhale.analysis.cluster_morphology import (
    FRACTION_COLUMNS,
    cluster_compartments,
    measure_morphology,
    summarize_morphology,
)


def test_morphology_preserves_labels_and_uses_finite_abundance():
    labels = np.array([[7, 7, 0, 0, 0], [7, 7, 0, 0, 13], [0, 0, 0, 0, 13]], dtype=int)
    abundance = np.array([[1, 2, 8, 8, 8], [np.nan, 3, 8, 8, 4], [8, 8, 8, 8, 6]])
    table = measure_morphology(labels, abundance, cancelled=lambda: False)

    assert table["label"].tolist() == [7, 13]
    assert table["area_px"].tolist() == [4, 2]
    assert table["mean_abundance"].tolist() == [2, 5]
    assert table["eccentricity"].tolist() == [0, 1]
    assert table["solidity"].tolist() == [1, 1]
    assert tuple(table.loc[1, ["top", "left", "bottom", "right"]]) == (1, 4, 3, 5)
    assert table[list(FRACTION_COLUMNS)].isna().all().all()


@pytest.mark.parametrize("ring_width, expected", [(1, [0.2, 0.4, 0.4]), (0, [0.2, 0.0, 0.8])])
def test_cluster_fractions_include_all_pixels_and_use_disjoint_regions(ring_width, expected):
    labels = np.array([[7, 7, 7, 7, 7, 0, 9]])
    nuclei = np.array([[0, 0, 10, 0, 0, 0, 0]])
    abundance = np.array([[2, 2, np.nan, 2, 2, 2, 2]])
    table = measure_morphology(
        labels,
        abundance,
        cancelled=lambda: False,
        compartments=cluster_compartments(nuclei, ring_width),
    )
    fractions = table[list(FRACTION_COLUMNS)].to_numpy()
    np.testing.assert_allclose(fractions, [expected, [0, 0, 1]])
    np.testing.assert_allclose(fractions.sum(axis=1), 1)


def test_morphology_summary_includes_empty_label_maps():
    labels = np.array([[0, 1, 0, 7, 7, 7]])
    abundance = np.ones(labels.shape)
    table = measure_morphology(labels, abundance, cancelled=lambda: False)
    empty = measure_morphology(np.zeros_like(labels), abundance, cancelled=lambda: False)
    summary = summarize_morphology([("Fe", table), ("Zn", empty)])

    assert summary["Clusters"].tolist() == [2, 0]
    assert summary.loc[0, "Median area (px²)"] == pytest.approx(2)
    assert summary["Middle 50% (px²)"].tolist() == ["1.5–2.5", ""]
    assert np.isnan(summary.loc[1, "Median solidity"])
