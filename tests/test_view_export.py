"""Publication size, cropping and reversible editing for viewer exports."""

import os
from types import SimpleNamespace
from unittest.mock import Mock

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
from PIL import Image
from qtpy import QtCore, QtWidgets

from exhale.analysis.matrix_export_dialog import MatrixExportDialog
from exhale.analysis.napari_export import render_pixels, visible_pixels
from exhale.analysis.view_export import ImageView, export_composition, export_view, view_layout
from exhale.data.elementsettings import ElementSettings
from exhale.data.imagesettings import ImageSettings, Scalebars
from exhale.data.plotsettings import MatrixPlotSettings, MatrixPublicationSettings
from exhale.data.source_refs import ElementRef
from exhale.imaging.imagecomposer import ImageComposer

_APP = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


def test_dialog_tracks_automatic_dimensions_and_only_commits_on_accept():
    defaults = ImageSettings("")
    spec = ImageView(1800, 900, defaults)
    publication = MatrixPublicationSettings()
    settings = MatrixPlotSettings()
    dialog = MatrixExportDialog(publication, settings, spec)
    assert dialog.widthMm.value() == 152.4
    assert dialog.heightMm.value() == 76.2
    dialog.dpi.setValue(600)
    assert dialog.widthMm.value() == 76.2
    dialog.automaticWidth.setChecked(False)
    dialog.widthMm.setValue(100)
    assert dialog.heightMm.value() == 50
    dialog.scale_controls.showBar.setChecked(False)
    dialog.reject()
    assert defaults.scalebar == Scalebars.LL
    assert settings == MatrixPlotSettings()
    dialog.accept()
    assert defaults.scalebar == Scalebars.NONE
    assert settings.width_mm == 100 and settings.height_mm is None
    assert settings.dpi == 600


def test_native_raster_and_vector_scale_bar(tmp_path):
    defaults = ImageSettings("")
    spec = ImageView(301, 201, defaults)
    publication = MatrixPublicationSettings()
    settings = MatrixPlotSettings()
    data = np.random.default_rng(42).integers(256, size=(201, 301, 4), dtype=np.uint8)
    data[:, :, 3] = 255
    for extension in ("png", "pdf", "svg", "tif", "jpg"):
        export_view(spec, data, publication, settings, tmp_path / f"view.{extension}")
    with Image.open(tmp_path / "view.png") as image:
        assert image.size == (301, 201)
        assert image.info["dpi"][0] == pytest.approx(300, abs=0.1)
        rgb = np.asarray(image.convert("RGB"))
        np.testing.assert_array_equal(rgb[:60], data[:60, :, :3])
        assert np.any(rgb[-90:] != data[-90:, :, :3])
    for extension in ("tif", "jpg"):
        with Image.open(tmp_path / f"view.{extension}") as image:
            assert image.size == (301, 201)
            assert image.info["dpi"][0] == pytest.approx(300, abs=0.1)
    svg = (tmp_path / "view.svg").read_text()
    assert "<image " in svg and "<path " in svg
    assert (tmp_path / "view.pdf").read_bytes().startswith(b"%PDF")


def test_fixed_page_preserves_the_crop_aspect_and_physical_dimensions():
    spec = ImageView(500, 250, ImageSettings(""))
    settings = MatrixPlotSettings(width_mm=101.6, height_mm=76.2)
    layout = view_layout(spec, MatrixPublicationSettings(), settings)
    assert layout.page_width == pytest.approx(288)
    assert layout.page_height == pytest.approx(216)
    assert layout.image.getRect() == pytest.approx((0, 36, 288, 144))


def test_camera_restored_after_render_failure_and_empty_view_rejected():
    camera = SimpleNamespace(center=(0, 123, 321), zoom=3)
    widget = Mock()
    widget.canvas.size = (100, 100)
    widget.devicePixelRatioF.return_value = 1.5
    widget.screenshot.side_effect = RuntimeError("Render failed")
    helper = SimpleNamespace(
        qtwidget=widget,
        viewer=SimpleNamespace(scene=SimpleNamespace(camera=camera)),
        user_layers=lambda: [SimpleNamespace(data=np.zeros((10, 10)))],
    )
    with pytest.raises(ValueError, match="no image"):
        visible_pixels(helper)
    with pytest.raises(RuntimeError, match="Render failed"):
        render_pixels(helper, QtCore.QRect(0, 0, 9, 7))
    assert camera.center == (0, 123, 321)
    assert camera.zoom == 3


def test_composition_crops_native_panel_and_preserves_fixed_page(tmp_path):
    image = ImageSettings("Pair")
    image.panelLabels = image.elementLabels = False
    image.scalebar = Scalebars.NONE
    composer = ImageComposer()
    for slot in range(2):
        data = np.arange(120 * 200, dtype=float).reshape(120, 200)
        image.elements[slot] = ElementSettings(ElementRef(str(slot), "map"), data=data)
    description = composer.describe(image)
    mapping = description.mapping
    region = QtCore.QRect(mapping.x + 10, mapping.y + 10, 200, 100)
    spec = ImageView(region.width(), region.height(), image, image_local=True, composition=True)
    settings = MatrixPlotSettings(width_mm=50.8, height_mm=50.8, dpi=100)
    for ext in ("png", "svg", "pdf"):
        export_composition(
            spec, composer, region, MatrixPublicationSettings(), settings, tmp_path / f"crop.{ext}"
        )
    with Image.open(tmp_path / "crop.png") as output:
        assert output.size == (200, 200)
        pixels = np.asarray(output.convert("RGB"))
        assert (pixels[:50] == 255).all() and (pixels[150:] == 255).all()
        assert pixels[60, 50, 0] < pixels[120, 50, 0]
        assert (pixels[50:150, :, 2] == 0).all()
    assert (tmp_path / "crop.svg").read_text().count("<image ") == 1
    assert (tmp_path / "crop.pdf").read_bytes().startswith(b"%PDF")


def test_composition_export_matches_pillow_and_never_moves_bar_to_element(tmp_path):
    image = ImageSettings("Pair")
    image.dpi = 100
    image.scalebar = Scalebars.LL
    composer = ImageComposer()
    for slot in range(2):
        data = np.random.default_rng(slot).random((150, 210))
        image.elements[slot] = ElementSettings(ElementRef(str(slot), "map"), data=data)
    description = composer.describe(image)
    original = composer.compose(image)
    settings = MatrixPlotSettings(dpi=image.dpi)
    publication = MatrixPublicationSettings(image.font_family)
    _, x, y, w, h = description.element_regions[0]
    for region in (QtCore.QRect(0, 0, *description.size), QtCore.QRect(x, y, w, h)):
        spec = ImageView(region.width(), region.height(), image, image_local=True, composition=True)
        for ext in ("png", "tif"):
            path = tmp_path / f"composition.{ext}"
            export_composition(spec, composer, region, publication, settings, path)
            left, top, width, height = region.getRect()
            with Image.open(path) as output:
                np.testing.assert_array_equal(
                    np.asarray(output), original[top : top + height, left : left + width]
                )


def test_composition_point_size_tracks_drawn_width_and_is_reversible():
    image = ImageSettings("Test")
    image.font_ratio = 0.025
    spec = ImageView(800, 400, image, image_local=True, composition=True)
    settings = MatrixPlotSettings(width_mm=85)
    dialog = MatrixExportDialog(MatrixPublicationSettings(), settings, spec)
    assert dialog.fontSize.value() == 6.0
    dialog.widthMm.setValue(170)
    assert dialog.fontSize.value() == 12.0
    dialog.fontSize.setValue(16)
    dialog.widthMm.setValue(85)
    assert dialog.fontSize.value() == 8.0
    dialog.dpi.setValue(600)
    assert dialog.fontSize.value() == 8.0
    dialog.reject()
    assert image.font_ratio == 0.025
    dialog.accept()
    assert image.font_ratio == pytest.approx(8 / (85 * 72 / 25.4))


def test_plot_scale_visibility_is_independent_and_survives_corner_changes():
    defaults = ImageSettings("")
    spec = ImageView(800, 400, defaults, plot_type="element-clusters")
    dialog = MatrixExportDialog(MatrixPublicationSettings(), MatrixPlotSettings(), spec)
    dialog.scale_controls.showBar.setChecked(False)
    assert defaults.for_plot("element-clusters").scalebar == Scalebars.LL
    dialog.accept()
    assert defaults.for_plot("element-clusters").scalebar == Scalebars.NONE
    assert defaults.for_plot("element-maps").scalebar == Scalebars.LL
    assert defaults.for_plot("segmentation").scalebar == Scalebars.LL
    defaults.setScalebar(Scalebars.UR)
    assert defaults.for_plot("element-clusters").scalebar == Scalebars.NONE
    assert defaults.for_plot("segmentation").scalebar == Scalebars.UR
