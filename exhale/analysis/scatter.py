"""Prepare scatter data and render full pixel clouds away from the GUI thread."""

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import convolve

from .chart_export import POINT_COLOR, Chart, Trend
from .correlations import DensityGrid, density_grid, interpolated_density


@dataclass(frozen=True)
class ScatterResult:
    """Pair statistics and the data underlying either scatter presentation."""

    chart: Chart
    count: int
    correlation: float
    trend: Trend | None
    bounds: tuple[float, float, float, float]


def density_chart(grid, x_label, y_label):
    """Use a single occupied bin as the ten-percent density reference."""
    image = interpolated_density(grid)
    area = float(np.diff(grid.x_edges)[0] * np.diff(grid.y_edges)[0])
    single = np.zeros_like(grid.density)
    single[tuple(n // 2 for n in single.shape)] = 1.0 / area
    reference = DensityGrid(grid.x_edges, grid.y_edges, single, count=1)
    peak = float(np.max(interpolated_density(reference)))
    maximum = max(float(np.max(image)), 2 * peak)
    minimum = (peak - 0.1 * maximum) / 0.9
    return Chart(
        grid.x_edges, grid.y_edges, x_label, y_label, density=image, levels=(minimum, maximum)
    )


def prepare_scatter(first, second, labels, bins=None):
    """Fit Y on X and calculate Pearson r over exactly the plotted pixel pairs."""
    x, y = (np.asarray(a, dtype=np.float64).ravel() for a in (first, second))
    if x.shape != y.shape:
        raise ValueError("Element maps must have the same size.")
    valid = np.isfinite(x) & np.isfinite(y)
    x, y = x[valid], y[valid]
    if not x.size:
        raise ValueError("No paired finite pixels.")
    xmin, xmax, ymin, ymax = x.min(), x.max(), y.min(), y.max()
    r = np.nan
    trend = None
    if xmax > xmin:
        mx, my = x.mean(), y.mean()
        dx, dy = x - mx, y - my
        xx, xy, yy = np.sum(dx * dx), np.sum(dx * dy), np.sum(dy * dy)
        if ymax > ymin:
            r = float(np.clip(xy / (np.sqrt(xx) * np.sqrt(yy)), -1, 1))
        slope = xy / xx
        right = x > xmin + 0.65 * (xmax - xmin)
        top = np.count_nonzero(right & (y > ymin + 0.8 * (ymax - ymin)))
        bottom = np.count_nonzero(right & (y < ymin + 0.2 * (ymax - ymin)))
        trend = Trend(
            (xmin, xmax),
            (my + slope * (xmin - mx), my + slope * (xmax - mx)),
            f"Pearson r = {r:.4g}" if np.isfinite(r) else "Pearson r undefined",
            top <= bottom,
        )
    chart = (
        Chart(x, y, *labels)
        if bins is None
        else density_chart(density_grid(x, y, bins=bins), *labels)
    )
    return ScatterResult(chart, x.size, r, trend, (xmin, xmax, ymin, ymax))


def point_layer(chart, rect, width, height):
    """Accumulate overlapping three-pixel markers at the current display resolution."""
    x = np.floor((chart.x - rect.left()) * (width / rect.width()))
    y = np.floor((chart.y - rect.top()) * (height / rect.height()))
    inside = (x >= 0) & (x < width) & (y >= 0) & (y < height)
    indices = y[inside].astype(np.intp) * width + x[inside].astype(np.intp)
    centers = np.bincount(indices, minlength=width * height).reshape(height, width)
    # Alpha compositing is additive in log transmittance. Count the four
    # diagonally adjacent pixels at half coverage to round the markers.
    weights = np.array([[0.5, 1, 0.5], [1, 1, 1], [0.5, 1, 0.5]])
    opacity = -np.log1p(-weights * POINT_COLOR[3] / 255)
    depth = convolve(centers, opacity, mode="constant", output=np.float32)
    image = np.empty((height, width, 4), dtype=np.uint8)
    image[:, :, :3] = POINT_COLOR[:3]
    image[:, :, 3] = np.rint(-255 * np.expm1(-depth))
    return image
