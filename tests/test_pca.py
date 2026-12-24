"""Numerical and persistence checks for element principal components."""

import numpy as np
import pytest

from exhale.analysis.pca import element_pca
from exhale.data.plotsettings import PcaSettings
from exhale.data.projectdata import ProjectData
from exhale.project.projectio import export_project_state, load_project_state


@pytest.mark.parametrize("center", (False, True))
def test_pca_keeps_all_components_and_reconstructs_finite_pixels(center):
    arrays = (
        np.array([[1.0, 3.0, np.nan], [6.0, 8.0, 9.0]]),
        np.array([[5.0, 5.0, 5.0], [5.0, 5.0, 5.0]]),
        np.array([[2.0, 1.0, 6.0], [0.0, 3.0, 11.0]]),
    )
    result = element_pca(arrays, PcaSettings(center=center))
    assert result.valid_pixels == 5
    assert result.scores.shape == (3, 2, 3)
    assert np.isnan(result.scores[:, 0, 2]).all()
    np.testing.assert_array_equal(result.constant, (False, True, False))
    assert result.scale[1] == 1
    assert result.origin[1] == (5 if center else 0)
    np.testing.assert_allclose(result.loadings.T @ result.loadings, np.eye(3), atol=1e-14)
    reconstructed = result.scores.reshape(3, -1).T @ result.loadings.T
    finite = np.isfinite(arrays[0]).ravel()
    expected = (np.stack(arrays).reshape(3, -1).T[finite] - result.origin) / result.scale
    np.testing.assert_allclose(reconstructed[finite], expected, atol=1e-14)
    assert result.explained.sum() == pytest.approx(1.0)
    if center:
        assert result.explained[-1] == 0
        assert np.isnan(result.morans_i[-1])


def test_pca_completes_the_basis_when_there_are_more_maps_than_pixels():
    arrays = tuple(np.array([[index, 2 * index + 1.0]]) for index in range(1, 5))
    result = element_pca(arrays, PcaSettings(scale=False))
    assert result.loadings.shape == (4, 4)
    np.testing.assert_array_equal(result.scores[2:], 0)
    np.testing.assert_array_equal(result.explained[2:], 0)


def test_pca_options_round_trip_and_default_to_zero_origin():
    assert not PcaSettings().center
    assert PcaSettings().scale
    project = ProjectData()
    project.pca_settings = PcaSettings(center=True, scale=False, cluster_masks=True)
    restored = ProjectData()
    assert not load_project_state(restored, export_project_state(project), open_files=False)
    assert restored.pca_settings == project.pca_settings
