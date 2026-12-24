"""Numerical and project-state checks for cohort analyses."""

import numpy as np
import pytest

from exhale.analysis.cohort import compare_groups, mantel_test, summarize_pairs
from exhale.analysis.correlations import CorrelationMatrix, sample_similarity_matrix
from exhale.data.projectdata import ProjectData
from exhale.project.projectio import export_project_state, load_project_state


def _fingerprints(rows, element_keys):
    size = len(element_keys)
    upper = np.triu_indices(size, 1)
    matrices = []
    for row in rows:
        matrix = np.zeros((size, size))
        matrix[upper] = row
        matrix += matrix.T
        np.fill_diagonal(matrix, 1)
        matrices.append(CorrelationMatrix(element_keys, element_keys, matrix, np.ones_like(matrix)))
    ids = tuple(f"id-{index}" for index in range(len(rows)))
    # Duplicate display names must not change the sample identities used for analysis.
    return sample_similarity_matrix(tuple(matrices), ("Sample",) * len(ids), ids)


def test_group_comparison_uses_sample_ids_and_corrects_only_tested_pairs():
    matrix = _fingerprints(
        [
            [0.00, 0.02, np.nan],
            [0.01, 0.03, np.nan],
            [0.02, 0.04, 0.10],
            [0.50, 0.52, 0.20],
            [0.51, 0.53, 0.30],
            [0.52, 0.54, 0.40],
            [1.00, 1.00, 1.00],
        ],
        ("Fe", "Zn", "Ca"),
    )
    groups = {f"id-{index}": "Control" if index < 3 else "Treated" for index in range(6)}
    table = compare_groups(matrix, groups)
    assert list(table["N (Control)"]) == [3, 3, 1]
    assert list(table["N (Treated)"]) == [3, 3, 3]
    np.testing.assert_allclose(table["Δ mean r"][:2], [-0.5, -0.5])
    np.testing.assert_allclose(table["BH adjusted p"], [0.1, 0.1, np.nan])
    assert list(summarize_pairs(matrix)["Samples"]) == [7, 7, 5]


def test_mantel_uses_whole_label_permutations_and_rejects_missing_pairs():
    values = [-0.1, 0.05, 0.35, 0.2, 0.3, 0.81]
    matrix = _fingerprints([values, values], ("Fe", "Zn", "Ca", "P"))
    result = mantel_test(matrix, "id-0", "id-1")
    assert result.exact and result.permutations == 24
    assert result.statistic == pytest.approx(1.0)
    assert result.p_value == pytest.approx(1 / 24)

    incomplete = _fingerprints([values, [np.nan, *values[1:]]], matrix.element_keys)
    with pytest.raises(ValueError, match="complete correlations"):
        mantel_test(incomplete, "id-0", "id-1")


def test_cohort_groups_round_trip_and_follow_sample_identity():
    project = ProjectData()
    first = project.create_sample("Sample")
    second = project.create_sample("Sample")
    project.sample_groups.update({first.sample_id: "A", second.sample_id: "B"})
    project.rename_sample(first.sample_id, "Renamed")

    restored = ProjectData()
    assert not load_project_state(restored, export_project_state(project), open_files=False)
    assert restored.sample_groups == project.sample_groups
    restored.remove_sample(first.sample_id)
    assert restored.sample_groups == {second.sample_id: "B"}
