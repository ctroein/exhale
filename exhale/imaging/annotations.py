"""Qt painting for vector annotations in image views and exports."""

import numpy as np
from qtpy import QtCore, QtGui

from .imagecomposer import (
    LinePrimitive,
    RectanglePrimitive,
    TextPrimitive,
    _outline_color,
    _qt_text_path,
)


def _color(rgba):
    return QtGui.QColor(*rgba)


def _draw_rectangle(painter, primitive):
    x0, y0, x1, y1 = primitive.box
    outer_width = x1 - x0 + 1
    outer_height = y1 - y0 + 1
    if primitive.fill is not None:
        painter.fillRect(QtCore.QRectF(x0, y0, outer_width, outer_height), _color(primitive.fill))
    if primitive.outline is None:
        return

    width = primitive.width
    color = _color(primitive.outline)
    painter.fillRect(QtCore.QRectF(x0, y0, outer_width, width), color)
    painter.fillRect(QtCore.QRectF(x0, y1 - width + 1, outer_width, width), color)
    inner_height = max(0, outer_height - 2 * width)
    if inner_height:
        painter.fillRect(QtCore.QRectF(x0, y0 + width, width, inner_height), color)
        painter.fillRect(QtCore.QRectF(x1 - width + 1, y0 + width, width, inner_height), color)


def _text_path(primitive):
    path = _qt_text_path(primitive.text, primitive.font_size, primitive.font_family)
    bounds = path.boundingRect()
    horizontal = primitive.anchor[0]
    x = primitive.xy[0]
    if horizontal == "l":
        x -= bounds.left()
    elif horizontal == "r":
        x -= bounds.right()
    else:
        x -= bounds.center().x()
    return path.translated(x, primitive.xy[1])


def _draw_text(painter, primitive):
    path = _text_path(primitive)
    if primitive.outlined:
        outline = _outline_color(np.array(primitive.fill[:3]) / 255.0)
        pen = QtGui.QPen(_color(outline), 2 * max(1, round(0.06 * primitive.font_size)))
        pen.setJoinStyle(QtCore.Qt.PenJoinStyle.RoundJoin)
        pen.setCapStyle(QtCore.Qt.PenCapStyle.RoundCap)
        painter.setPen(pen)
        painter.setBrush(QtCore.Qt.BrushStyle.NoBrush)
        painter.drawPath(path)
    painter.setPen(QtCore.Qt.PenStyle.NoPen)
    painter.setBrush(_color(primitive.fill))
    painter.drawPath(path)


def paint_annotation(painter, primitive):
    """Draw one rectangle, line or text path in the current painter coordinates."""
    if isinstance(primitive, RectanglePrimitive):
        _draw_rectangle(painter, primitive)
    elif isinstance(primitive, LinePrimitive):
        start, end = primitive.xy
        pen = QtGui.QPen(_color(primitive.fill), primitive.width)
        pen.setCapStyle(QtCore.Qt.PenCapStyle.FlatCap)
        painter.setPen(pen)
        painter.setBrush(QtCore.Qt.BrushStyle.NoBrush)
        painter.drawLine(QtCore.QPointF(*start), QtCore.QPointF(*end))
    elif isinstance(primitive, TextPrimitive):
        _draw_text(painter, primitive)
    else:
        raise TypeError(f"Unsupported annotation primitive: {type(primitive)!r}")
