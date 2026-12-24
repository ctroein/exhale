"""Hybrid PDF rendering for composed images."""

import math
from pathlib import Path

import numpy as np
from qtpy import QtCore, QtGui

from .annotations import paint_annotation
from .imagecomposer import RasterPrimitive, _array_to_rgba


def _qimage(array):
    rgba = np.ascontiguousarray(_array_to_rgba(array))
    height, width = rgba.shape[:2]
    image = QtGui.QImage(
        rgba.data,
        width,
        height,
        rgba.strides[0],
        QtGui.QImage.Format.Format_RGBA8888,
    )
    return image.copy()


def export_composition_pdf(description, dpi, filename, *, crop=None, page_size=None):
    """Write native raster panels with vector annotations to a PDF page."""
    region = QtCore.QRectF(*(crop or (0, 0, *description.size)))
    width, height = page_size or (region.width(), region.height())
    writer = QtGui.QPdfWriter(str(Path(filename)))
    writer.setResolution(round(dpi))
    page_size = QtGui.QPageSize(
        QtCore.QSizeF(width * 25.4 / dpi, height * 25.4 / dpi),
        QtGui.QPageSize.Millimeter,
        "EXHALE composition",
        QtGui.QPageSize.ExactMatch,
    )
    writer.setPageSize(page_size)
    writer.setPageMargins(QtCore.QMarginsF(0, 0, 0, 0), QtGui.QPageLayout.Millimeter)

    painter = QtGui.QPainter(writer)
    if not painter.isActive():
        raise OSError(f"Could not create PDF {filename}")
    try:
        painter.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing)
        painter.setRenderHint(QtGui.QPainter.RenderHint.TextAntialiasing)
        painter.setRenderHint(QtGui.QPainter.RenderHint.SmoothPixmapTransform)
        painter.setWindow(0, 0, round(width), round(height))
        scale = min(width / region.width(), height / region.height())
        painter.translate(
            (width - scale * region.width()) / 2, (height - scale * region.height()) / 2
        )
        painter.scale(scale, scale)
        painter.translate(-region.topLeft())
        painter.setClipRect(region)
        paint_composition(painter, description, region)
    finally:
        painter.end()


def paint_composition(painter, description, region=None):
    """Keep the original panel rasters and vector annotations separate."""
    width, height = description.size
    painter.fillRect(QtCore.QRectF(0, 0, width, height), QtGui.QColor(*description.background))
    for primitive in description.primitives:
        if isinstance(primitive, RasterPrimitive):
            target = QtCore.QRectF(*primitive.rect)
            array = primitive.array
            if region is not None and not region.contains(target):
                visible = target.intersected(region)
                if visible.isEmpty():
                    continue
                # Retain edge pixels in full, even on a magnified merged panel.
                sx = target.width() / array.shape[1]
                sy = target.height() / array.shape[0]
                local = visible.translated(-target.topLeft())
                x, y = math.floor(local.left() / sx), math.floor(local.top() / sy)
                right, bottom = math.ceil(local.right() / sx), math.ceil(local.bottom() / sy)
                array = array[y:bottom, x:right]
                target = QtCore.QRectF(
                    target.x() + x * sx,
                    target.y() + y * sy,
                    array.shape[1] * sx,
                    array.shape[0] * sy,
                )
            painter.drawImage(target, _qimage(array))
        else:
            paint_annotation(painter, primitive)
