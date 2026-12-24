"""Full principal-component decomposition of co-registered element maps."""

from collections.abc import Callable
from concurrent.futures import CancelledError
from dataclasses import dataclass

import numpy as np
from scipy.linalg import svd

from ..data.plotsettings import PcaSettings


@dataclass(frozen=True)
class PcaResult:
    """Element coefficients, pixel scores, and preprocessing for one decomposition."""

    loadings: np.ndarray
    scores: np.ndarray
    explained: np.ndarray
    morans_i: np.ndarray
    origin: np.ndarray
    scale: np.ndarray
    constant: np.ndarray
    valid_pixels: int


def _morans_i(image, valid):
    """Measure autocorrelation over horizontal and vertical finite-pixel neighbours."""
    pixels = image[valid]
    if pixels.min() == pixels.max():
        return np.nan
    centered = image - pixels.mean()
    variance_sum = np.sum(centered[valid] ** 2)
    pairs = (
        (centered[:, :-1], centered[:, 1:], valid[:, :-1] & valid[:, 1:]),
        (centered[:-1, :], centered[1:, :], valid[:-1, :] & valid[1:, :]),
    )
    count = sum(np.count_nonzero(mask) for _, _, mask in pairs)
    if not count or not variance_sum:
        return np.nan
    cross = sum(np.sum(first[mask] * second[mask]) for first, second, mask in pairs)
    return cross / variance_sum * (pixels.size / count)


def element_pca(
    arrays: tuple[np.ndarray, ...],
    settings: PcaSettings,
    *,
    cancelled: Callable[[], bool] | None = None,
) -> PcaResult:
    """Use all components and fit only pixels finite across the selected maps.

    Centering is optional and scaling uses each map's population standard
    deviation on the fitted pixels. Constant maps use a scale of one. The
    explained fractions partition variance for centered data and squared
    magnitude about zero for uncentered data.
    """
    if len(arrays) < 2:
        raise ValueError("PCA requires at least two selected elements.")
    arrays = tuple(np.asarray(array) for array in arrays)
    shape = arrays[0].shape
    if len(shape) != 2 or any(array.shape != shape for array in arrays):
        raise ValueError("PCA requires two-dimensional maps with matching dimensions.")
    valid = np.ones(shape, dtype=bool)
    for array in arrays:
        valid &= np.isfinite(array)
    pixels = int(np.count_nonzero(valid))
    if pixels < 2:
        raise ValueError("PCA needs at least two pixels with finite values in every selected map.")
    components = len(arrays)
    origin = np.zeros(components)
    scale = np.ones(components)
    constant = np.zeros(components, dtype=bool)
    data = np.empty((pixels, components), dtype=np.float64, order="F")
    for index, array in enumerate(arrays):
        if cancelled is not None and cancelled():
            raise CancelledError
        values = data[:, index]
        values[:] = array[valid]
        constant[index] = values.min() == values.max()
        if settings.center:
            origin[index] = values[0] if constant[index] else values.mean()
        if settings.scale and not constant[index]:
            scale[index] = values.std()
            if not np.isfinite(scale[index]) or scale[index] == 0:
                raise ValueError("PCA could not calculate a finite positive scale for an element.")
        values -= origin[index]
        values /= scale[index]
    if not np.isfinite(data).all():
        raise ValueError("Centering or scaling produced non-finite values.")
    left, singular, right = svd(
        data, full_matrices=pixels < components, overwrite_a=True, check_finite=False
    )
    if cancelled is not None and cancelled():
        raise CancelledError
    if not np.isfinite(singular).all():
        raise ValueError("PCA produced non-finite singular values.")
    if singular[0] == 0:
        raise ValueError("The selected maps have no signal under the chosen PCA settings.")
    singular[singular <= singular[0] * max(data.shape) * np.finfo(float).eps] = 0.0
    energy = np.zeros(components)
    energy[: len(singular)] = (singular / singular[0]) ** 2
    energy /= energy.sum()
    # Fix the arbitrary sign consistently using each component's largest coefficient.
    signs = np.sign(right[np.arange(components), np.argmax(np.abs(right), axis=1)])
    right *= signs[:, None]
    left *= singular * signs[: len(singular)]
    if pixels == valid.size and components <= pixels:
        maps = left.T.reshape((components, *shape))
    else:
        maps = np.full((components, *shape), np.nan)
        maps[: len(singular), valid] = left.T
        maps[len(singular) :, valid] = 0.0

    coherence = np.empty(components)
    for index, image in enumerate(maps):
        if cancelled is not None and cancelled():
            raise CancelledError
        coherence[index] = _morans_i(image, valid)
    return PcaResult(right.T, maps, energy, coherence, origin, scale, constant, pixels)
