"""Crop and render Exhale's axis-aligned, unit-spaced Napari layers."""

from fractions import Fraction

import numpy as np
from qtpy import QtCore

from .. import icons
from ..imaging.scalebar import ScaleBarOverlay, edit_scale_bar
from ..tooltips import PROJECT_SCALE_BAR
from ..widgets import IconToolButton, PlotControls
from .matrix_export_dialog import export_image_dialog
from .view_export import ImageView, export_view


def image_bounds(helper):
    """Locate the image edges in canvas coordinates, ignoring decorative shapes."""
    layer = next(
        (layer for layer in helper.user_layers() if getattr(layer.data, "ndim", None) == 2), None
    )
    if layer is None:
        return QtCore.QRectF()
    camera = helper.viewer.scene.camera
    y, x = camera.center[-2:]
    height, width = layer.data.shape
    h, w = helper.qtwidget.canvas.size
    zoom = camera.zoom
    return QtCore.QRectF(
        w / 2 - (x + 0.5) * zoom, h / 2 - (y + 0.5) * zoom, width * zoom, height * zoom
    )


def visible_pixels(helper):
    """Include partially visible edge pixels and exclude the canvas outside the image."""
    bounds = image_bounds(helper)
    h, w = helper.qtwidget.canvas.size
    visible = bounds.intersected(QtCore.QRectF(0, 0, w, h))
    if visible.isEmpty():
        raise ValueError("There is no image in the current view.")
    zoom = helper.viewer.scene.camera.zoom
    local = visible.translated(-bounds.topLeft())
    # Avoid adding a whole pixel for floating point error at an integer edge.
    edges = np.round(np.array(local.getCoords()) / zoom, 8)
    left, top = np.floor(edges[:2]).astype(int)
    right, bottom = np.ceil(edges[2:]).astype(int)
    return QtCore.QRect(left, top, right - left, bottom - top)


def render_pixels(helper, region):
    """Render one physical pixel per source pixel and restore the live camera."""
    widget = helper.qtwidget
    camera = helper.viewer.scene.camera
    center, zoom = camera.center, camera.zoom
    dpr = widget.devicePixelRatioF()
    # Napari truncates the logical canvas size. Pad to integral logical AND
    # physical dimensions, then discard the extra pixels on the right and bottom.
    step = Fraction(dpr).limit_denominator(120).numerator
    h, w = region.height(), region.width()
    height, width = ((n + step - 1) // step * step for n in (h, w))
    try:
        camera.center = (region.y() + (height - 1) / 2, region.x() + (width - 1) / 2)
        camera.zoom = 1 / dpr
        rgba = widget.screenshot(size=(height, width), flash=False)
        if rgba.shape[:2] != (height, width):
            raise RuntimeError("The viewer could not render the requested image dimensions.")
        return np.ascontiguousarray(rgba[:h, :w])
    finally:
        camera.center = center
        camera.zoom = zoom


class ViewerControls(PlotControls):
    """Shared plot actions and live scale bar for both embedded viewers."""

    def __init__(self, window, host, fit, save, plot_type):
        self.plot_type = plot_type
        self.scale_button = IconToolButton(icons.IconName.ADJUSTMENTS, host)
        self.scale_button.setToolTip(PROJECT_SCALE_BAR)
        self.scale_button.setEnabled(False)
        self.scale_button.clicked.connect(lambda: edit_scale_bar(window, plot_type))
        super().__init__(host, fit, save, self.scale_button)
        self.window = window
        self.overlay = None
        self.save_button = save

    def attach(self, helper):
        camera = helper.viewer.scene.camera

        def geometry():
            return (
                self.window.project_data.image_defaults.for_plot(self.plot_type),
                image_bounds(helper),
                camera.zoom,
            )

        self.overlay = ScaleBarOverlay(self.canvas, geometry, self.buttons[0])
        camera.events.zoom.connect(self.overlay.refresh)
        camera.events.center.connect(self.overlay.refresh)
        self.window.scaleBarChanged.connect(self.overlay.refresh)
        self.place()

    def refresh(self):
        self.scale_button.setEnabled(self.save_button.isEnabled())
        if self.overlay is not None:
            self.overlay.update()


def export_napari_view(window, helper, basename):
    """Collect publication options before rendering the current viewport."""
    if helper is None or not helper.user_layers():
        return
    try:
        region = visible_pixels(helper)
    except ValueError as exc:
        window.show_error("Cannot export view", str(exc))
        return
    project = window.project_data
    spec = ImageView(region.width(), region.height(), project.image_defaults, plot_type=basename)

    def render(publication, settings, filename):
        export_view(spec, render_pixels(helper, region), publication, settings, filename)

    export_image_dialog(window, spec, basename, render)
