"""Numerical correlation matrices and sample fingerprints."""

from __future__ import annotations

from concurrent.futures import CancelledError
from dataclasses import dataclass

import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.stats import rankdata

from ..data.plotsettings import CorrelationMethod, CorrelationRegion
from ..data.segmentationref import SegmentationReference


@dataclass(frozen=True)
class CorrelationMatrix:
    """A labelled matrix with observation counts for each coefficient."""

    labels: tuple[str, ...]
    keys: tuple[str, ...]
    values: np.ndarray
    counts: np.ndarray
    method: CorrelationMethod = CorrelationMethod.PEARSON
    cluster_masks: bool = False
    region: CorrelationRegion = CorrelationRegion.FULL_MAP
    segmentation_reference: SegmentationReference | None = None

    @property
    def label(self) -> str:
        details = ["cluster masks"] if self.cluster_masks else []
        if self.region is not CorrelationRegion.FULL_MAP:
            details.append(self.region.label.lower())
        suffix = f" ({', '.join(details)})" if details else ""
        return self.method.label + suffix


@dataclass(frozen=True)
class SampleSimilarityMatrix:
    """Sample correlations computed from consistently ordered fingerprints."""

    labels: tuple[str, ...]
    sample_ids: tuple[str, ...]
    values: np.ndarray
    counts: np.ndarray
    feature_labels: tuple[str, ...]
    fingerprints: np.ndarray
    element_keys: tuple[str, ...]


@dataclass(frozen=True)
class DensityGrid:
    """An irregular, value-positioned two-dimensional density grid."""

    x_edges: np.ndarray
    y_edges: np.ndarray
    density: np.ndarray
    count: int


def _density_edges(values: np.ndarray, bins: int) -> np.ndarray:
    lower = values.min()
    upper = values.max()
    if lower < upper:
        return np.linspace(lower, upper, bins + 1)
    value = float(lower)
    margin = max(abs(value), 1.0) * 0.5
    return np.asarray((value - margin, value + margin))


def density_grid(first: np.ndarray, second: np.ndarray, *, bins: int = 60) -> DensityGrid:
    """Bin the full paired-value range and divide counts by value-space area."""
    if bins < 1:
        raise ValueError("The number of bins must be positive")
    first = np.asarray(first, dtype=np.float64).ravel()
    second = np.asarray(second, dtype=np.float64).ravel()
    if first.shape != second.shape:
        raise ValueError("Density inputs must have the same shape")
    valid = np.isfinite(first) & np.isfinite(second)
    first = first[valid]
    second = second[valid]
    if first.size == 0:
        raise ValueError("Density inputs have no paired finite values")
    x_edges = _density_edges(first, bins)
    y_edges = _density_edges(second, bins)
    inside = (
        (first >= x_edges[0])
        & (first <= x_edges[-1])
        & (second >= y_edges[0])
        & (second <= y_edges[-1])
    )
    counts, _, _ = np.histogram2d(first[inside], second[inside], bins=(x_edges, y_edges))
    area = np.multiply.outer(np.diff(x_edges), np.diff(y_edges))
    density = counts / area
    return DensityGrid(x_edges=x_edges, y_edges=y_edges, density=density, count=int(inside.sum()))


def _area_average_axis(values, source_edges, target_edges, axis):
    """Area-average a piecewise-constant array along one axis."""
    values = np.moveaxis(values, axis, 0)
    source_widths = np.diff(source_edges)
    weighted = values * source_widths.reshape((-1,) + (1,) * (values.ndim - 1))
    cumulative = np.concatenate(
        (np.zeros((1,) + values.shape[1:], dtype=np.float64), np.cumsum(weighted, axis=0))
    )
    indices = np.searchsorted(source_edges, target_edges, side="right") - 1
    indices = np.clip(indices, 0, len(source_widths) - 1)
    integrals = np.take(cumulative, indices, axis=0)
    offsets = target_edges - source_edges[indices]
    integrals += np.take(values, indices, axis=0) * offsets.reshape(
        (-1,) + (1,) * (values.ndim - 1)
    )
    target_widths = np.diff(target_edges)
    averaged = np.diff(integrals, axis=0) / target_widths.reshape((-1,) + (1,) * (values.ndim - 1))
    return np.moveaxis(averaged, 0, axis)


def interpolated_density(grid: DensityGrid, size: int | None = None) -> np.ndarray:
    """Conservatively resample and smooth density for stable display."""
    if size is None:
        size = max(256, *grid.density.shape)
    if size < 2:
        raise ValueError("The interpolated density size must be at least two")
    x_edges = np.linspace(grid.x_edges[0], grid.x_edges[-1], size + 1)
    y_edges = np.linspace(grid.y_edges[0], grid.y_edges[-1], size + 1)
    density = grid.density
    if density.shape[0] != size:
        density = _area_average_axis(density, grid.x_edges, x_edges, 0)
    if density.shape[1] != size:
        density = _area_average_axis(density, grid.y_edges, y_edges, 1)
    sigma = max(1.0, size / 256.0)
    return np.log1p(gaussian_filter(density, sigma=sigma, mode="reflect")).T


def _pearson_pair(first: np.ndarray, second: np.ndarray, *, rank=False) -> tuple[float, int]:
    """Correlate paired finite observations, optionally using their average ranks."""
    first = np.asarray(first, dtype=np.float64).ravel()
    second = np.asarray(second, dtype=np.float64).ravel()
    if first.shape != second.shape:
        raise ValueError("Correlation inputs must have the same shape")
    valid = np.isfinite(first) & np.isfinite(second)
    count = int(valid.sum())
    if count < 2:
        return np.nan, count
    first = first[valid]
    second = second[valid]
    if rank:
        first = rankdata(first)
        second = rankdata(second)
    first = first - first.mean()
    second = second - second.mean()
    denominator = np.sqrt(np.dot(first, first) * np.dot(second, second))
    if denominator == 0:
        return np.nan, count
    return float(np.clip(np.dot(first, second) / denominator, -1.0, 1.0)), count


def correlation_matrix(
    arrays: tuple[np.ndarray, ...],
    labels: tuple[str, ...],
    keys: tuple[str, ...],
    *,
    method: CorrelationMethod = CorrelationMethod.PEARSON,
    region_mask: np.ndarray | None = None,
    cancelled=None,
) -> CorrelationMatrix:
    """Compute Pearson, Spearman, or a split matrix using paired finite pixels."""
    method = CorrelationMethod(method)
    if method is CorrelationMethod.MANDERS:
        raise ValueError("Manders fractions require a target mask for each element.")
    if region_mask is not None:
        arrays = restrict_to_region(arrays, region_mask)
    if method is CorrelationMethod.SPLIT:
        pearson = correlation_matrix(arrays, labels, keys, cancelled=cancelled)
        spearman = correlation_matrix(
            arrays, labels, keys, method=CorrelationMethod.SPEARMAN, cancelled=cancelled
        )
        values = spearman.values
        upper = np.triu_indices(len(keys), k=1)
        values[upper] = pearson.values[upper]
        np.fill_diagonal(values, np.nan)
        np.fill_diagonal(pearson.counts, 0)
        return CorrelationMatrix(labels, keys, values, pearson.counts, method)
    if not (len(arrays) == len(labels) == len(keys)):
        raise ValueError("Arrays, labels and keys must have equal lengths")
    arrays = tuple(np.asarray(array) for array in arrays)
    size = len(arrays)
    if size and any(array.size != arrays[0].size for array in arrays):
        raise ValueError("Correlation inputs must have the same shape")
    rank = method is CorrelationMethod.SPEARMAN
    if rank and size and arrays[0].size >= 2 and all(np.isfinite(a).all() for a in arrays):
        # With complete maps every pair uses the same pixels, so rank each map once.
        ranks = np.empty((size, arrays[0].size), dtype=np.float64)
        for index, array in enumerate(arrays):
            if cancelled is not None and cancelled():
                raise CancelledError
            ranks[index] = rankdata(array)
        with np.errstate(divide="ignore", invalid="ignore"):
            values = np.atleast_2d(np.corrcoef(ranks))
        counts = np.full((size, size), arrays[0].size, dtype=np.int64)
        return CorrelationMatrix(labels, keys, values, counts, method)

    values = np.full((size, size), np.nan, dtype=np.float64)
    counts = np.zeros((size, size), dtype=np.int64)
    for row in range(size):
        for column in range(row, size):
            if cancelled is not None and cancelled():
                raise CancelledError
            value, count = _pearson_pair(arrays[row], arrays[column], rank=rank)
            values[row, column] = values[column, row] = value
            counts[row, column] = counts[column, row] = count
    return CorrelationMatrix(labels, keys, values, counts, method)


def restrict_to_region(arrays, region_mask):
    if any(array.shape != region_mask.shape for array in arrays):
        raise ValueError("The region and element maps have different dimensions.")
    if not region_mask.any():
        raise ValueError("The selected region contains no pixels.")
    return tuple(array[region_mask] for array in arrays)


def manders_matrix(arrays, masks, labels, keys, *, region_mask=None, cancelled=None):
    """Return each row's positive signal fraction inside each column's cluster mask."""
    if not (len(arrays) == len(masks) == len(labels) == len(keys)):
        raise ValueError("Each element needs an intensity map and a cluster mask.")
    if any(array.shape != mask.shape for array, mask in zip(arrays, masks, strict=True)):
        raise ValueError("Element maps and cluster masks have different dimensions.")
    if arrays and any(array.shape != arrays[0].shape for array in arrays):
        raise ValueError("Element maps have different dimensions.")
    if region_mask is not None:
        arrays = restrict_to_region(arrays, region_mask)
        masks = restrict_to_region(masks, region_mask)
    size = len(keys)
    values = np.full((size, size), np.nan)
    counts = np.zeros((size, size), dtype=np.int64)
    finite = tuple(np.isfinite(array) for array in arrays)
    for row, array in enumerate(arrays):
        signal = np.maximum(array, 0)
        for column, mask in enumerate(masks):
            if cancelled is not None and cancelled():
                raise CancelledError
            valid = finite[row] & finite[column]
            counts[row, column] = valid.sum()
            total = signal[valid].sum(dtype=np.float64)
            if total > 0:
                values[row, column] = signal[valid & (mask > 0)].sum(dtype=np.float64) / total
    return CorrelationMatrix(labels, keys, values, counts, CorrelationMethod.MANDERS)


@dataclass(frozen=True)
class BlockShuffleResult:
    """Observed Pearson coefficient, one-sided probability, and retained block count."""

    correlation: float
    p_value: float
    blocks: int


BLOCK_SHUFFLE_PERMUTATIONS = 199


def block_shuffle_test(first, second, block_size, *, cancelled=None):
    """Test positive Pearson association by permuting complete square blocks."""
    if first.ndim != 2 or first.shape != second.shape or block_size < 1:
        raise ValueError("The test requires two equally sized maps and a positive block width.")
    height, width = (length // block_size for length in first.shape)

    def blocks(array):
        return (
            array[: height * block_size, : width * block_size]
            .reshape(height, block_size, width, block_size)
            .transpose(0, 2, 1, 3)
            .reshape(height * width, block_size**2)
        )

    first, second = blocks(first), blocks(second)
    eligible = np.isfinite(first).all(axis=1) & np.isfinite(second).all(axis=1)
    first = first[eligible].astype(np.float64, copy=False)
    second = second[eligible].astype(np.float64, copy=False)
    count = len(first)
    if count < 4:
        raise ValueError("The test requires at least four complete blocks with finite values.")
    first -= first.mean()
    second -= second.mean()
    norm = np.linalg.norm(first) * np.linalg.norm(second)
    if norm == 0:
        raise ValueError("The test requires variation in both maps.")
    observed = np.sum(first * second) / norm
    rng = np.random.default_rng(0)
    threshold = observed - 8 * np.finfo(float).eps
    at_least_observed = 0
    for _ in range(BLOCK_SHUFFLE_PERMUTATIONS):
        if cancelled is not None and cancelled():
            raise CancelledError
        shuffled = second[rng.permutation(count)]
        at_least_observed += np.sum(first * shuffled) / norm >= threshold
    return BlockShuffleResult(
        float(np.clip(observed, -1.0, 1.0)),
        (int(at_least_observed) + 1) / (BLOCK_SHUFFLE_PERMUTATIONS + 1),
        count,
    )


def sample_similarity_matrix(
    matrices: tuple[CorrelationMatrix, ...],
    labels: tuple[str, ...],
    sample_ids: tuple[str, ...],
) -> SampleSimilarityMatrix:
    """Correlate upper-triangle element-correlation fingerprints between samples."""
    if not (len(matrices) == len(labels) == len(sample_ids)):
        raise ValueError("Matrices, labels and sample IDs must have equal lengths")
    if not matrices:
        raise ValueError("At least one sample is required")
    keys = matrices[0].keys
    if any(matrix.keys != keys for matrix in matrices[1:]):
        raise ValueError("Sample fingerprints must use the same element keys")

    upper = np.triu_indices(len(keys), 1)
    fingerprints = np.asarray([matrix.values[upper] for matrix in matrices])
    feature_labels = tuple(
        f"{keys[row]} × {keys[column]}" for row, column in zip(*upper, strict=True)
    )
    size = len(matrices)
    values = np.full((size, size), np.nan, dtype=np.float64)
    counts = np.zeros((size, size), dtype=np.int64)
    for row in range(size):
        for column in range(row, size):
            value, count = _pearson_pair(fingerprints[row], fingerprints[column])
            values[row, column] = values[column, row] = value
            counts[row, column] = counts[column, row] = count
    return SampleSimilarityMatrix(
        labels=labels,
        sample_ids=sample_ids,
        values=values,
        counts=counts,
        feature_labels=feature_labels,
        fingerprints=fingerprints,
        element_keys=keys,
    )
