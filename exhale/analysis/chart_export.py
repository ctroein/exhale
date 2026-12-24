"""Publication axes and marks for element scatter and PCA scree plots."""

from dataclasses import dataclass
from math import ceil, floor, log10

import numpy as np
import pyqtgraph as pg
from qtpy import QtCore, QtGui

from ..data.matrixpalettes import ColorStop
from .figure_export import POINTS_PER_MM, draw_color_bar, publication_font, write_figure

DENSITY_LABEL = "log(1 + density)"
DENSITY_STOPS = tuple(
    ColorStop(position, (grey, grey, grey, 255))
    for position, grey in ((0, 255), (0.01, 247), (0.25, 204), (0.5, 128), (0.75, 51), (1, 0))
)
POINT_COLOR = (60, 130, 220, 100)


TREND_COLOR = "#d64b24"


@dataclass(frozen=True)
class Trend:
    """Fitted segment and legend placement shared by the viewer and exports."""

    x: tuple[float, float]
    y: tuple[float, float]
    label: str
    upper_right: bool


@dataclass(frozen=True)
class Chart:
    """Capture displayed points or a density raster with its bin edges and levels."""

    x: np.ndarray
    y: np.ndarray
    x_label: str
    y_label: str
    scree: bool = False
    log_y: bool = False
    density: np.ndarray | None = None
    levels: tuple[float, float] | None = None
    trend: Trend | None = None

    @property
    def title(self):
        return "Export scree plot" if self.scree else "Export element scatter"


@dataclass(frozen=True)
class ChartLayout:
    """Axis bounds, labelled ticks and available area in typographic points."""

    page_width: float
    page_height: float
    plot: QtCore.QRectF
    x_range: tuple[float, float]
    y_range: tuple[float, float]
    x_ticks: list
    y_ticks: list
    bar: QtCore.QRectF | None
    bar_ticks: list
    tick_width: float


def _range(values, *, pad=True):
    low, high = float(values.min()), float(values.max())
    margin = (high - low) * 0.05 if pad else 0
    if high == low:
        margin = max(0.5, abs(low) * 0.05)
    return low - margin, high + margin


def _ticks(bounds, *, logarithmic=False):
    """Use round tick intervals, with powers of ten on wide log axes."""
    low, high = bounds
    raw = (high - low) / 5
    power = 10 ** floor(log10(raw))
    step = next(m * power for m in (1, 2, 2.5, 5, 10) if m * power >= raw)
    if logarithmic and high - low >= 2:
        step = ceil(step)
    positions = [i * step for i in range(ceil(low / step), floor(high / step) + 1)]
    values = [10**x for x in positions] if logarithmic else positions
    for digits in range(4, 18):
        labels = [f"{v:.{digits}g}" for v in values]
        if len(set(labels)) == len(labels):
            break
    return list(zip(positions, labels, strict=True))


def chart_layout(spec, publication, settings, *, minimum=False):
    """Measure captions and ticks before fitting the chart to the requested page."""
    metrics = QtGui.QFontMetricsF(publication_font(publication))
    measure = metrics.horizontalAdvance
    h = metrics.height()
    is_density = spec.density is not None
    x_range = _range(spec.x, pad=not is_density)
    y = spec.y
    if spec.log_y:
        y = np.log10(y[y > 0])
    elif spec.scree:
        y = np.append(y, 0)
    y_range = _range(y, pad=not is_density)
    y_ticks = _ticks(y_range, logarithmic=spec.log_y)
    x_ticks = (
        _ticks(x_range) if not spec.scree else [(i, str(i)) for i in range(1, len(spec.x) + 1)]
    )
    x_width = max(measure(label) for _, label in x_ticks)
    left = max(2.2 * h + max(measure(label) for _, label in y_ticks), x_width / 2)
    right = max(h / 2, x_width / 2)
    bar_ticks = []
    tick_width = side = 0
    if is_density and settings.color_bar_position != "hidden":
        bar_ticks = [(v, f"{v:.3g}", True) for v in np.linspace(*spec.levels, 5)]
        tick_width = max(measure(label) for _, label, _ in bar_ticks)
        side = 4.5 * h + tick_width
    min_w = (
        left
        + right
        + side
        + max(
            measure(spec.x_label) + h,
            10 * h,
            measure(spec.trend.label) + 4 * h if spec.trend else 0,
            (x_width + h / 2) * (min(5, len(x_ticks)) if spec.scree else len(x_ticks)),
        )
    )
    min_h = 4 * h + max(
        8 * h, measure(spec.y_label) + h, measure(DENSITY_LABEL) + h if bar_ticks else 0
    )
    width, height = min_w, min_h
    if not minimum:
        if settings.width_mm:
            width = settings.width_mm * POINTS_PER_MM
        elif settings.height_mm:
            width = max(min_w, settings.height_mm * POINTS_PER_MM * 1.5)
        else:
            width = max(min_w, 100 * POINTS_PER_MM)
        height = (
            settings.height_mm * POINTS_PER_MM if settings.height_mm else max(min_h, width / 1.5)
        )
        if width < min_w - 1e-6 or height < min_h - 1e-6:
            raise ValueError("The figure is too small for the labels at this font size.")
    on_left = settings.color_bar_position == "left"
    plot = QtCore.QRectF(
        left + (side if on_left else 0), h, width - left - right - side, height - 4 * h
    )
    if spec.scree:
        stride = max(1, ceil((x_width + h / 2) * (x_range[1] - x_range[0]) / plot.width()))
        x_ticks = x_ticks[::stride]
    bar = None
    if bar_ticks:
        bar = QtCore.QRectF(
            h / 4 if on_left else width - side + h, plot.top(), 0.6 * h, plot.height()
        )
    return ChartLayout(
        width, height, plot, x_range, y_range, x_ticks, y_ticks, bar, bar_ticks, tick_width
    )


def export_chart(spec, publication, settings, filename):
    """Paint vector axes and points, with a raster only for the density grid."""
    layout = chart_layout(spec, publication, settings)
    rect = layout.plot
    font = publication_font(publication)
    metrics = QtGui.QFontMetricsF(font)
    h = metrics.height()

    def x_pos(x):
        return rect.left() + (x - layout.x_range[0]) * rect.width() / (
            layout.x_range[1] - layout.x_range[0]
        )

    def y_pos(y):
        return rect.bottom() - (y - layout.y_range[0]) * rect.height() / (
            layout.y_range[1] - layout.y_range[0]
        )

    def paint(painter):
        painter.fillRect(
            QtCore.QRectF(0, 0, layout.page_width, layout.page_height), QtGui.QColor("white")
        )
        painter.setFont(font)
        painter.setRenderHint(QtGui.QPainter.Antialiasing)
        black = QtGui.QColor("black")
        if spec.density is not None:
            low, high = spec.levels
            # Image row zero is the lowest y bin, whereas Qt draws from the top.
            pixels = (
                np.interp(
                    spec.density[::-1],
                    [low + s.position * (high - low) for s in DENSITY_STOPS],
                    [s.color[0] for s in DENSITY_STOPS],
                )
                .round()
                .astype(np.uint8)
            )
            rows, columns = pixels.shape
            image = QtGui.QImage(
                pixels.data, columns, rows, pixels.strides[0], QtGui.QImage.Format_Grayscale8
            )
            painter.drawImage(rect, image)
        else:
            valid = spec.y > 0 if spec.log_y else slice(None)
            ys = np.log10(spec.y[valid]) if spec.log_y else spec.y
            points = pg.functions.arrayToQPolygonF(x_pos(spec.x[valid]), y_pos(ys))
            if spec.scree:
                painter.setPen(QtGui.QPen(black, 0.8))
                painter.drawPolyline(points)
            pen = QtGui.QPen(
                black if spec.scree else QtGui.QColor(*POINT_COLOR), 3.5 if spec.scree else 2
            )
            pen.setCapStyle(QtCore.Qt.RoundCap)
            painter.setPen(pen)
            painter.drawPoints(points)
        if spec.trend:
            trend = spec.trend
            painter.save()
            painter.setClipRect(rect)
            painter.setPen(QtGui.QPen(QtGui.QColor(TREND_COLOR), 1.25))
            painter.drawLine(
                *(QtCore.QPointF(x_pos(x), y_pos(y)) for x, y in zip(trend.x, trend.y, strict=True))
            )
            width = metrics.horizontalAdvance(trend.label) + 3 * h
            legend = QtCore.QRectF(
                rect.right() - width - 0.4 * h,
                rect.top() + 0.4 * h if trend.upper_right else rect.bottom() - 2 * h,
                width,
                1.6 * h,
            )
            painter.fillRect(legend, QtGui.QColor(255, 255, 255, 230))
            painter.drawLine(
                QtCore.QPointF(legend.left() + 0.4 * h, legend.center().y()),
                QtCore.QPointF(legend.left() + 1.9 * h, legend.center().y()),
            )
            painter.setPen(black)
            painter.drawText(
                legend.adjusted(2.3 * h, 0, 0, 0),
                QtCore.Qt.AlignVCenter | QtCore.Qt.AlignLeft,
                trend.label,
            )
            painter.restore()
        painter.setPen(QtGui.QPen(black, 0.6))
        painter.drawLine(rect.topLeft(), rect.bottomLeft())
        painter.drawLine(rect.bottomLeft(), rect.bottomRight())

        def centered(x, y, text):
            painter.drawText(
                QtCore.QPointF(
                    x - metrics.horizontalAdvance(text) / 2,
                    y + (metrics.ascent() - metrics.descent()) / 2,
                ),
                text,
            )

        for value, label in layout.x_ticks:
            x = x_pos(value)
            painter.drawLine(
                QtCore.QPointF(x, rect.bottom()), QtCore.QPointF(x, rect.bottom() + h * 0.3)
            )
            centered(x, rect.bottom() + h, label)
        for value, label in layout.y_ticks:
            y = y_pos(value)
            painter.drawLine(
                QtCore.QPointF(rect.left() - h * 0.3, y), QtCore.QPointF(rect.left(), y)
            )
            centered(rect.left() - h * 0.55 - metrics.horizontalAdvance(label) / 2, y, label)
        centered(rect.center().x(), rect.bottom() + 2.3 * h, spec.x_label)
        painter.save()
        painter.translate(
            (
                layout.bar.left() + layout.tick_width + 3.8 * h
                if layout.bar and settings.color_bar_position == "left"
                else 0
            )
            + 0.7 * h,
            rect.center().y(),
        )
        painter.rotate(-90)
        centered(0, 0, spec.y_label)
        painter.restore()
        if layout.bar:
            tick_x = layout.bar.right() + 0.9 * h
            draw_color_bar(
                painter,
                layout.bar,
                DENSITY_STOPS,
                spec.levels,
                layout.bar_ticks,
                DENSITY_LABEL,
                tick_x,
                layout.tick_width,
                tick_x + layout.tick_width + 0.5 * h,
                h,
            )

    write_figure(layout, settings, filename, paint)
