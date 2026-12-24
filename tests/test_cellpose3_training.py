"""Verify that Cellpose training augmentation preserves flow orientation."""

from unittest.mock import Mock

import numpy as np

from exhale.analysis.cellpose3_training import _batch_patch


def test_training_patch_reflects_image_mask_and_flow_vectors_together():
    image = np.arange(8).reshape((2, 2, 2))
    target = np.arange(12, dtype=np.float32).reshape((3, 2, 2))
    original = target.copy()
    rng = Mock()
    rng.integers.return_value = 0
    rng.random.side_effect = [0.0, 0.0]

    image_patch, target_patch = _batch_patch(image, target, 2, rng)

    np.testing.assert_array_equal(image_patch, image[:, ::-1, ::-1])
    np.testing.assert_array_equal(target_patch[:2], -original[:2, ::-1, ::-1])
    np.testing.assert_array_equal(target_patch[2], original[2, ::-1, ::-1])
    np.testing.assert_array_equal(target, original)
