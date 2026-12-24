"""Shared Qt publication drawing and PDF, PNG and SVG output."""

import re
from pathlib import Path

from qtpy import QtCore, QtGui, QtSvg

from ..fileio import publish_file

POINTS_PER_MM = 72.0 / 25.4


def publication_font(settings) -> QtGui.QFont:
    font = QtGui.QFont(settings.font_family) if settings.font_family else QtGui.QFont()
    font.setPixelSize(max(1, round(settings.font_size)))
    return font


def draw_centered_text(painter, rect: QtCore.QRectF, text: str) -> None:
    lines = text.splitlines()
    if not lines:
        return
    metrics = painter.fontMetrics()
    widths = [metrics.horizontalAdvance(line) for line in lines]
    line_height = metrics.height()
    block_width = max(widths)
    top = rect.center().y() - len(lines) * line_height / 2
    right = rect.center().x() + block_width / 2
    for index, (line, width) in enumerate(zip(lines, widths, strict=True)):
        baseline = top + index * line_height + metrics.ascent()
        painter.drawText(QtCore.QPointF(right - width, baseline), line)


def draw_color_bar(
    painter, rect, stops, levels, ticks, title, tick_x, tick_width, label_x, font_height
):
    """Draw a vertical gradient and labelled ticks in typographic points."""
    gradient = QtGui.QLinearGradient(rect.left(), rect.bottom(), rect.left(), rect.top())
    for stop in stops:
        gradient.setColorAt(stop.position, QtGui.QColor(*stop.color))
    painter.fillRect(rect, gradient)
    painter.setPen(QtGui.QPen(QtGui.QColor("black"), 0.5))
    painter.drawRect(rect)

    lower, upper = levels
    span = upper - lower
    for value, label, major in ticks:
        position = 0.5 if span == 0 else (value - lower) / span
        y = rect.bottom() - position * rect.height()
        tick_length = font_height * (0.3 if major else 0.15)
        painter.drawLine(
            QtCore.QPointF(rect.right(), y), QtCore.QPointF(rect.right() + tick_length, y)
        )
        if not major:
            continue
        text_rect = QtCore.QRectF(
            tick_x,
            y - font_height / 2,
            tick_width,
            font_height,
        )
        painter.drawText(
            text_rect,
            QtCore.Qt.AlignmentFlag.AlignLeft | QtCore.Qt.AlignmentFlag.AlignVCenter,
            label,
        )

    painter.save()
    painter.translate(label_x + font_height, rect.center().y())
    painter.rotate(-90)
    label_rect = QtCore.QRectF(
        -rect.height() / 2,
        -font_height,
        rect.height(),
        font_height,
    )
    draw_centered_text(painter, label_rect, title)
    painter.restore()


def _uniform_page_transform(painter, device_width, device_height, layout):
    scale = min(device_width / layout.page_width, device_height / layout.page_height)
    painter.translate(
        (device_width - layout.page_width * scale) / 2,
        (device_height - layout.page_height * scale) / 2,
    )
    painter.scale(scale, scale)


def write_pdf(layout, settings, filename, paint):
    """Render a figure in point coordinates to PDF."""
    writer = QtGui.QPdfWriter(str(Path(filename)))
    writer.setResolution(720)
    writer.setPageSize(
        QtGui.QPageSize(
            QtCore.QSizeF(layout.page_width, layout.page_height),
            QtGui.QPageSize.Unit.Point,
            "EXHALE figure",
            QtGui.QPageSize.SizeMatchPolicy.ExactMatch,
        )
    )
    writer.setPageMargins(QtCore.QMarginsF(0, 0, 0, 0), QtGui.QPageLayout.Unit.Point)
    painter = QtGui.QPainter(writer)
    if not painter.isActive():
        raise OSError(f"Could not create PDF {filename}")
    try:
        rect = writer.pageLayout().paintRectPixels(writer.resolution())
        _uniform_page_transform(painter, rect.width(), rect.height(), layout)
        paint(painter)
    finally:
        painter.end()


def write_png(layout, settings, filename, paint):
    """Render a figure in point coordinates to a raster."""
    scale = settings.dpi / 72.0
    width = max(1, round(layout.page_width * scale))
    height = max(1, round(layout.page_height * scale))
    image = QtGui.QImage(width, height, QtGui.QImage.Format.Format_ARGB32)
    if image.isNull():
        raise OSError("Could not allocate the requested image")
    dots_per_meter = round(settings.dpi / 0.0254)
    image.setDotsPerMeterX(dots_per_meter)
    image.setDotsPerMeterY(dots_per_meter)
    image.fill(QtGui.QColor("white"))
    painter = QtGui.QPainter(image)
    try:
        _uniform_page_transform(painter, width, height, layout)
        paint(painter)
    finally:
        painter.end()
    if not image.save(str(Path(filename)), "PNG"):
        raise OSError(f"Could not create PNG {filename}")


def write_svg(layout, settings, filename, paint):
    """Render a figure in point coordinates to SVG."""
    coordinate_scale = 100
    pixel_scale = settings.dpi / 72.0
    width = max(1, round(layout.page_width * pixel_scale))
    height = max(1, round(layout.page_height * pixel_scale))
    generator = QtSvg.QSvgGenerator()
    generator.setFileName(str(Path(filename)))
    generator.setTitle("EXHALE figure")
    generator.setResolution(settings.dpi)
    generator.setSize(QtCore.QSize(width, height))
    generator.setViewBox(
        QtCore.QRect(
            0,
            0,
            round(layout.page_width * coordinate_scale),
            round(layout.page_height * coordinate_scale),
        )
    )
    painter = QtGui.QPainter(generator)
    if not painter.isActive():
        raise OSError(f"Could not create SVG {filename}")
    try:
        painter.scale(coordinate_scale, coordinate_scale)
        paint(painter)
    finally:
        painter.end()
    path = Path(filename)
    contents = path.read_text(encoding="utf-8")
    contents = re.sub(
        r'(<svg\s+width=")[^"]+("\s+height=")[^"]+("\s)',
        rf"\g<1>{width}px\g<2>{height}px\g<3>",
        contents,
        count=1,
    )
    path.write_text(contents, encoding="utf-8")


def write_figure(layout, settings, filename, paint):
    """Publish a figure atomically using the format chosen in the file dialog."""
    writer = {
        ".pdf": write_pdf,
        ".png": write_png,
        ".svg": write_svg,
    }[Path(filename).suffix.lower()]
    with publish_file(Path(filename), prefix=".figure-") as staging:
        writer(layout, settings, staging, paint)
