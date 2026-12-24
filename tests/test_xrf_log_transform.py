"""Regression tests for the XRF tissue log transform."""

import numpy as np
import pytest

from exhale.xrf_refcopy import xrf_utils as xu


def test_log_transform_ignores_missing_pixels_and_handles_zero_maps():
    source = np.array([[0.0, 2.0, np.nan], [8.0, np.inf, 30.0]])
    finite = np.isfinite(source)
    with np.errstate(all="raise"):
        transformed = xu.log_transform(source)
        expected = xu.log_transform(source[finite])
        np.testing.assert_array_equal(xu.log_transform(np.zeros((3, 4))), 0)
    np.testing.assert_array_equal(transformed[finite], expected)
    assert np.isnan(transformed[~finite]).all()
    with pytest.raises(ValueError, match="no finite intensities"):
        xu.log_transform(np.full((2, 2), np.nan))
