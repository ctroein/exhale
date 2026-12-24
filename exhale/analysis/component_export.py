"""Publication figures from native-resolution PCA scores and a vector colour scale."""

from dataclasses import dataclass

import numpy as np
from qtpy import QtCore, QtGui

from ..data.matrixpalettes import MATRIX_PALETTES_BY_KEY
from .figure_export import (
    POINTS_PER_MM,
    draw_color_bar,
    publication_font,
    write_figure,
)


@dataclass(frozen=True)
class ComponentMap:
    """Describe the signed scale and image used by both the viewer and export."""

    values: np.ndarray
    extent: float
    label: str = "Component score"

    @property
    def ticks(self):
        return [(v, f"{v:.3g}") for v in np.linspace(-self.extent, self.extent, 5)]


@dataclass(frozen=True)
class ComponentLayout:
    """Place an undistorted raster and optional colour scale on the requested page."""

    page_width: float
    page_height: float
    image: QtCore.QRectF
    bar: QtCore.QRectF | None
    tick_width: float
    tick_x: float
    label_x: float


def component_layout(spec, publication, settings, *, minimum=False):
    """Use one output pixel per source pixel at automatic size, enlarged to fit labels."""
    metrics = QtGui.QFontMetricsF(publication_font(publication))
    h = metrics.height()
    digit = metrics.horizontalAdvance("0")
    tick_width = max(metrics.horizontalAdvance(label) for _, label in spec.ticks)
    gap = 1.5 * h
    bar_width = 0.6 * h
    tick_offset = bar_width + 1.5 * digit
    label_offset = tick_offset + tick_width + h - digit * 5 / 6
    show_bar = settings.color_bar_position != "hidden"
    side = gap + label_offset + h if show_bar else 0
    vertical = h if show_bar else 0
    rows, columns = spec.values.shape
    aspect = columns / rows
    minimum_height = max(6 * h, metrics.horizontalAdvance(spec.label) + h) if show_bar else 0
    width = height = None
    if not minimum:
        width = settings.width_mm * POINTS_PER_MM if settings.width_mm else None
        height = settings.height_mm * POINTS_PER_MM if settings.height_mm else None
    limits = []
    if width is not None:
        limits.append((width - side) / aspect)
    if height is not None:
        limits.append(height - vertical)
    natural = 0 if minimum else rows * 72 / settings.dpi
    image_height = min(limits) if limits else max(minimum_height, natural)
    if image_height < minimum_height - 1e-6:
        raise ValueError("The figure is too small for the colour scale at this font size.")
    image_width = image_height * aspect
    width = width or image_width + side
    height = height or image_height + vertical
    x = (width - image_width - side) / 2
    y = (height - image_height) / 2
    if settings.color_bar_position == "left":
        bar_x = x
        x += side
    else:
        bar_x = x + image_width + gap
    return ComponentLayout(
        width,
        height,
        QtCore.QRectF(x, y, image_width, image_height),
        QtCore.QRectF(bar_x, y, bar_width, image_height) if show_bar else None,
        tick_width,
        bar_x + tick_offset,
        bar_x + label_offset,
    )


def export_component(spec, publication, settings, filename):
    """Colour the data once and embed the raster without capturing screen widgets."""
    layout = component_layout(spec, publication, settings)
    stops = MATRIX_PALETTES_BY_KEY[settings.palette].color_stops
    positions = [stop.position for stop in stops]
    scaled = spec.values / spec.extent * 0.5 + 0.5
    missing = ~np.isfinite(scaled)
    scaled[missing] = 0
    rgb = np.empty((*scaled.shape, 3), dtype=np.uint8)
    for channel in range(3):
        colors = [stop.color[channel] for stop in stops]
        rgb[..., channel] = np.rint(np.interp(scaled, positions, colors))
    rgb[missing] = 255
    rows, columns = scaled.shape
    image = QtGui.QImage(rgb.data, columns, rows, rgb.strides[0], QtGui.QImage.Format_RGB888)

    def paint(painter):
        painter.fillRect(
            QtCore.QRectF(0, 0, layout.page_width, layout.page_height), QtGui.QColor("white")
        )
        painter.drawImage(layout.image, image)
        if layout.bar is None:
            return
        painter.setFont(publication_font(publication))
        painter.setRenderHint(QtGui.QPainter.TextAntialiasing)
        ticks = [(v, label, True) for v, label in spec.ticks]
        draw_color_bar(
            painter,
            layout.bar,
            stops,
            (-spec.extent, spec.extent),
            ticks,
            spec.label,
            layout.tick_x,
            layout.tick_width,
            layout.label_x,
            QtGui.QFontMetricsF(painter.font()).height(),
        )

    write_figure(layout, settings, filename, paint)
