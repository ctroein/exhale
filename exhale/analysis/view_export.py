"""Publication output for the visible part of a calibrated image."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from qtpy import QtCore, QtGui

from ..data.imagesettings import ImageSettings
from ..imaging.annotations import paint_annotation
from ..imaging.imagecomposer import (
    draw_annotation,
    fit_raster,
    save_raster,
    scale_bar_measurement,
    scale_bar_primitives,
)
from ..imaging.pdfexport import paint_composition
from .figure_export import POINTS_PER_MM, publication_font, write_figure


@dataclass(frozen=True)
class ImageView:
    """Source pixel dimensions and the scale-bar settings to edit."""

    width: int
    height: int
    calibration: ImageSettings
    image_local: bool = False
    composition: bool = False
    plot_type: str | None = None

    @property
    def scale_settings(self):
        return self.calibration.for_plot(self.plot_type)


@dataclass(frozen=True)
class ViewLayout:
    page_width: float
    page_height: float
    image: QtCore.QRectF


def view_layout(spec, publication, settings, *, minimum=False):
    """Fit the selected pixels uniformly, preserving both explicit page dimensions."""
    aspect = spec.width / spec.height
    min_height = 0
    # Compositions lay out their own scale bar inside the merged panel.
    measurement = (
        None if spec.composition else scale_bar_measurement(spec.scale_settings, spec.width)
    )
    if measurement is not None:
        metrics = QtGui.QFontMetricsF(publication_font(publication))
        clearance = 2 * metrics.height()
        min_height = max(
            3 * metrics.height(), (metrics.horizontalAdvance(measurement[1]) + clearance) / aspect
        )
    if minimum:
        return ViewLayout(min_height * aspect, min_height, QtCore.QRectF())
    width = settings.width_mm * POINTS_PER_MM if settings.width_mm else None
    height = settings.height_mm * POINTS_PER_MM if settings.height_mm else None
    limits = []
    if width:
        limits.append(width / aspect)
    if height:
        limits.append(height)
    h = min(limits) if limits else max(min_height, spec.height * 72 / settings.dpi)
    if h < min_height - 1e-6:
        raise ValueError("The figure is too small for the scale bar at this font size.")
    w = h * aspect
    width = width or w
    height = height or h
    return ViewLayout(width, height, QtCore.QRectF((width - w) / 2, (height - h) / 2, w, h))


def raster_size(layout, dpi):
    return tuple(
        max(1, round(points * dpi / 72)) for points in (layout.page_width, layout.page_height)
    )


def export_view(spec, rgba, publication, settings, filename):
    """Embed the native image and paint the bar and label in vector coordinates."""
    layout = view_layout(spec, publication, settings)
    pixels = np.ascontiguousarray(rgba)
    if pixels.shape != (spec.height, spec.width, 4) or pixels.dtype != np.uint8:
        raise ValueError("The rendered image does not match the selected area.")
    if Path(filename).suffix.lower() not in (".pdf", ".svg"):
        canvas = fit_raster(Image.fromarray(pixels), raster_size(layout, settings.dpi))
        scale = settings.dpi / 72
        marks = scale_bar_primitives(
            spec.scale_settings,
            tuple(v * scale for v in layout.image.getRect()),
            layout.image.width() * scale / spec.width,
            publication.font_size * scale,
            font_family=publication.font_family or "DejaVu Sans",
        )
        draw = ImageDraw.Draw(canvas)
        for mark in marks:
            draw_annotation(canvas, draw, mark)
        save_raster(canvas, settings.dpi, filename)
        return
    image = QtGui.QImage(
        pixels.data, spec.width, spec.height, pixels.strides[0], QtGui.QImage.Format_RGBA8888
    )

    font = publication_font(publication)
    marks = scale_bar_primitives(
        spec.scale_settings,
        layout.image.getRect(),
        layout.image.width() / spec.width,
        font.pixelSize(),
        qt_text=True,
        font_family=font.family(),
    )

    def paint(painter):
        painter.fillRect(
            QtCore.QRectF(0, 0, layout.page_width, layout.page_height), QtGui.QColor("white")
        )
        painter.setRenderHint(QtGui.QPainter.RenderHint.LosslessImageRendering)
        painter.setRenderHint(QtGui.QPainter.SmoothPixmapTransform)
        painter.drawImage(layout.image, image)
        painter.setRenderHint(QtGui.QPainter.Antialiasing)
        for primitive in marks:
            paint_annotation(painter, primitive)

    write_figure(layout, settings, filename, paint)


def export_composition(spec, composer, region, publication, settings, filename):
    """Render the visible composition in canvas coordinates at the chosen print scale."""
    layout = view_layout(spec, publication, settings)
    fixed = settings.width_mm is not None or settings.height_mm is not None
    if Path(filename).suffix.lower() != ".svg":
        page_size = raster_size(layout, settings.dpi) if fixed else None
        composer.compose(spec.calibration, filename, crop=region.getRect(), page_size=page_size)
        return

    # SVG is the only additional format. Reuse the PDF panel and annotation painter.
    scale = layout.image.width() / spec.width
    description = composer.describe(spec.calibration, qt_text=True)

    def draw(painter):
        painter.setRenderHint(QtGui.QPainter.SmoothPixmapTransform)
        painter.save()
        painter.setClipRect(layout.image)
        painter.translate(layout.image.topLeft())
        painter.scale(scale, scale)
        painter.translate(-region.x(), -region.y())
        painter.setRenderHint(QtGui.QPainter.Antialiasing)
        paint_composition(painter, description, QtCore.QRectF(region))
        painter.restore()
        # Qt's SVG generator ignores painter clipping. Cover the page margins too.
        page = QtCore.QRectF(0, 0, layout.page_width, layout.page_height)
        if page != layout.image:
            margins = QtGui.QPainterPath()
            margins.addRect(page)
            margins.addRect(layout.image)
            painter.fillPath(margins, QtGui.QColor("white"))

    write_figure(layout, settings, filename, draw)
