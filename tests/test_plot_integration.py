"""Main-window integration for the pyqtgraph image and histogram widgets."""

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import h5py
import numpy as np
from PIL import Image
from qtpy import QtCore, QtWidgets

from exhale.analysis.controller import AnalysisController
from exhale.data.elementsettings import Normalizers
from exhale.data.imagesettings import ImageSettings, Layouts, Scalebars
from exhale.imaging.histogramwidget import HistogramWidget
from exhale.imaging.imagecanvas import ImageCanvas
from exhale.imaging.imagecomposer import ColoredRasterPrimitive, LinePrimitive
from exhale.imaging.listwidgets import ElementListWidget
from exhale.imaging.scalebar import ScaleBarControls
from exhale.main_window import MainWindow


class PlotIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.data = np.arange(1, 21, dtype=np.float64).reshape(4, 5)
        self.filename = str(Path(self.temp.name) / "elements.h5")
        with h5py.File(self.filename, "w") as handle:
            handle.attrs["default"] = "entry"
            handle.create_dataset("entry/plotselect/Fe", data=self.data)
        with patch.object(AnalysisController, "setup", lambda controller, **_kwargs: None):
            self.window = MainWindow(initialize_analysis_view=False)
        self.addCleanup(self.dispose)
        self.window.source_manager.open_files([self.filename])

    def dispose(self):
        self.window.source_manager.close_source_handles()
        self.window.deleteLater()
        self.app.sendPostedEvents(None, QtCore.QEvent.DeferredDelete)

    def select_element(self):
        item = self.window.elementList.topLevelItem(0)
        self.window.elementList.setCurrentItem(item)
        self.app.processEvents()
        return item.data(0, ElementListWidget.ELEMENT_REF_ROLE)

    def test_generated_ui_uses_new_widgets(self):
        self.assertIsInstance(self.window.elementPlot, ImageCanvas)
        self.assertIsInstance(self.window.elementHistogramPlot, HistogramWidget)

    def test_element_selection_populates_image_histogram_and_markers(self):
        ref = self.select_element()
        element = self.window.project_data.element_settings[ref]
        np.testing.assert_allclose(
            self.window.elementPlot.image_item.image, element.transformedData()
        )
        self.assertEqual(self.window.elementHistogramPlot.limits, tuple(element.trfRange))
        x, counts = self.window.elementHistogramPlot.curve.getData()
        self.assertEqual(len(x), 257)
        self.assertEqual(int(np.sum(counts)), self.data.size)

        new_minimum = float(sum(element.trfRange) / 2)
        self.window.elementHistogramPlot.minimum_marker.setValue(new_minimum)
        self.assertAlmostEqual(element.trfRange[0], new_minimum)
        self.assertAlmostEqual(self.window.elementNormalizeMin.value(), new_minimum)

    def test_transformation_minimum_accepts_zero_below_data_range(self):
        ref = self.select_element()
        element = self.window.project_data.element_settings[ref]
        self.assertGreater(element.dataRange[0], 0)

        self.window.elementNormalizeMin.setValue(0)

        self.assertEqual(element.trfRange[0], 0)
        self.assertEqual(self.window.elementNormalizeMin.value(), 0)
        self.assertEqual(self.window.elementHistogramPlot.limits[0], 0)

        self.window.elementNormalizer.setCurrentIndex(Normalizers.LOG.value)
        self.window.elementNormalizeMin.setValue(0)
        self.assertEqual(element.trfRange[0], 0)
        self.assertEqual(self.window.elementHistogramPlot.limits[0], 0)

    def test_plot_export_uses_visible_normalized_pixels_and_local_composition_settings(self):
        ref = self.select_element()
        window = self.window
        canvas = window.elementPlot
        project = window.project_data
        project.image_defaults.plot_scale_bars["element-maps"] = False
        path = Path(self.temp.name) / "crop.png"

        def edit(dialog):
            dialog.dpi.setValue(400)
            dialog.accept()
            return dialog.result()

        with (
            patch.object(
                window.project_manager, "default_export_directory", return_value=self.temp.name
            ),
            patch.object(window, "askFileName", return_value=str(path)),
            patch.object(window, "show_error") as error,
            patch.object(QtWidgets.QDialog, "exec", edit),
            patch.object(canvas.view_box, "viewRect", return_value=QtCore.QRectF(1.2, 1, 2.8, 2)),
        ):
            canvas.export_button.click()
            error.assert_not_called()
        with Image.open(path) as output:
            self.assertEqual(output.size, (3, 2))
            expected = np.round(canvas.image_item.image[1:3, 1:4] * 255).astype(np.uint8)
            np.testing.assert_array_equal(np.asarray(output)[:, :, 0], expected)

        window.image_controller.create_image("Figure")
        window.imageList.setCurrentItem(window.imageList.topLevelItem(0))
        image = window.image_controller.current_image
        image.setElement(0, project.element_settings[ref], "Fe")
        window.image_controller.update_composed_image(reset_view=True)
        path = path.with_suffix(".svg")

        def edit_local(dialog):
            dialog.dpi.setValue(200)
            dialog.automaticWidth.setChecked(False)
            dialog.widthMm.setValue(120)
            dialog.fontSize.setValue(15)
            dialog.accept()
            return dialog.result()

        with (
            patch.object(
                window.project_manager, "default_export_directory", return_value=self.temp.name
            ),
            patch.object(window, "askFileName", return_value=str(path)),
            patch.object(window, "show_error") as error,
            patch.object(QtWidgets.QDialog, "exec", edit_local),
        ):
            canvas.export_button.click()
            error.assert_not_called()
        self.assertEqual(image.dpi, 200)
        self.assertEqual(image.width_mm, 120)
        self.assertAlmostEqual(image.font_ratio, 15 / (120 * 72 / 25.4))
        self.assertEqual(project.matrix_plot_settings["image_view"].dpi, 400)
        self.assertNotEqual(project.matrix_publication_settings.font_size, 15)
        svg = path.read_text()
        self.assertEqual(svg.count("<image "), 2)
        self.assertIn("<path ", svg)

    def test_image_scope_toggle_preserves_single_map_editor(self):
        window = self.window
        window.image_controller.create_image("Figure")
        ref = self.select_element()
        for show_all in (True, False):
            window.showImagesFromAllSamples.setChecked(show_all)
            self.assertIsNone(window.imageList.currentItem())
            self.assertIsNone(window.image_controller.current_image)
            self.assertEqual(window.element_controller.current_element.ref, ref)
            self.assertIsNotNone(window.elementPlot.image_item.image)

    def test_scale_bar_scope_follows_the_displayed_image(self):
        ref = self.select_element()
        window = self.window
        defaults = window.project_data.image_defaults
        canvas = window.elementPlot
        self.assertIs(canvas.scale_settings, defaults)

        def edit(dialog):
            controls = dialog.findChild(ScaleBarControls)
            controls.position.setCurrentIndex(controls.position.findData(Scalebars.UR))
            controls.backgroundEnabled.setChecked(True)
            return QtWidgets.QDialog.Accepted

        with patch.object(QtWidgets.QDialog, "exec", edit):
            canvas.scale_button.click()
        self.assertEqual(defaults.scalebar, Scalebars.UR)
        self.assertEqual(defaults.scalebarBgAlpha, 0.5)
        window.image_controller.create_image("Figure")
        window.imageList.setCurrentItem(window.imageList.topLevelItem(0))
        image = window.image_controller.current_image
        self.assertEqual(image.scalebar, Scalebars.UR)
        image.setElement(0, window.project_data.element_settings[ref], "Fe")
        window.image_controller.update_composed_image()
        self.assertFalse(canvas.scale_button.isHidden())
        self.assertIsNone(canvas.scale_settings)

        def has_bar():
            return any(
                isinstance(p, LinePrimitive) for p in canvas.composition_description.primitives
            )

        self.assertTrue(has_bar())

        def hide(dialog):
            dialog.findChild(ScaleBarControls).showBar.setChecked(False)
            return QtWidgets.QDialog.Accepted

        with patch.object(QtWidgets.QDialog, "exec", hide):
            canvas.scale_button.click()
        self.assertEqual(image.scalebar, Scalebars.NONE)
        self.assertFalse(has_bar())
        self.assertEqual(defaults.scalebar, Scalebars.UR)
        window.image_controller.apply_project_defaults()
        self.assertTrue(has_bar())
        self.assertEqual(image.scalebar, Scalebars.UR)

    def test_composed_image_and_hover_use_canvas_coordinates(self):
        ref = self.select_element()
        element = self.window.project_data.element_settings[ref]
        image = ImageSettings("Composed")
        image.layout = Layouts.MERGED
        image.scalebar = Scalebars.NONE
        image.panelLabels = False
        image.elementLabels = False
        image.elements[0] = element.copy()
        self.window.project_data.images[1] = image
        self.window.imageList.addImage(1, image)
        self.window.imageList.setCurrentItem(self.window.imageList.topLevelItem(0))
        self.app.processEvents()

        description = self.window.elementPlot.composition_description
        shown = next(
            primitive.array
            for primitive in reversed(description.primitives)
            if isinstance(primitive, ColoredRasterPrimitive)
        )
        self.assertEqual(shown.ndim, 2)
        mapping = self.window.image_controller.composer.coord_mapping
        self.window.elementPlot.pixelHovered.emit((mapping.x, mapping.y))
        popup = self.window.image_controller._pixel_tooltip
        tooltip = popup.text()
        self.assertIn("Pos (0, 0)", tooltip)
        self.assertIn(f"{self.data[0, 0]:.4g}", tooltip)
        self.assertTrue(popup.isVisible())
        self.window.elementPlot.pixelHovered.emit(None)
        self.assertFalse(popup.isVisible())

    def test_single_element_hover_shows_position_and_abundance(self):
        self.select_element()
        self.window.project_data.abundance_units = "µg/cm²"

        self.window.elementPlot.pixelHovered.emit((2, 1))
        popup = self.window.image_controller._pixel_tooltip
        tooltip = popup.text()
        self.assertIn("Pos (2, 1)", tooltip)
        self.assertIn(f"{self.data[1, 2]:.4g} µg/cm²", tooltip)
        self.assertTrue(popup.isVisible())
        loop = QtCore.QEventLoop()
        QtCore.QTimer.singleShot(1200, loop.quit)
        loop.exec()
        self.assertTrue(popup.isVisible())

    def test_layout_and_element_changes_retain_composed_image_frame(self):
        ref = self.select_element()
        sample, channel = self.window.project_data.channel_for_ref(ref)
        image = ImageSettings(
            "Composed", sample_id=sample.sample_id, sample_source_ids=sample.asset_ids
        )
        image.layout = Layouts.MERGED
        image.scalebar = Scalebars.NONE
        image.panelLabels = False
        image.elementLabels = False
        image.setElement(0, self.window.project_data.element_settings[ref], channel.key)
        self.window.project_data.images[1] = image
        self.window.imageList.addImage(1, image)
        self.window.imageElementBoxes[0].combo.addItem("Fe", ref)
        self.window.image_controller.show_image(1)
        self.window.image_controller.update_composed_image(reset_view=True)
        self.app.processEvents()
        self.assertTrue(self.window.imageElementBoxes[0].edit.isEnabled())
        self.assertFalse(self.window.imageElementBoxes[1].edit.isEnabled())

        canvas = self.window.elementPlot
        canvas._zoom(0.5)
        frame = image.frame
        self.assertIsNotNone(frame)
        with patch.object(
            self.window.image_controller.composer,
            "display_composed_image",
            wraps=self.window.image_controller.composer.display_composed_image,
        ) as render:
            self.window.composeLayoutCB.setCurrentIndex(Layouts.IL.value)
            self.app.processEvents()
        render.assert_called_once()
        self.assertTrue(canvas.view_box.viewRect().contains(canvas.view_box.full_image_rect))
        self.assertEqual(image.frame, frame)

        canvas._zoom(0.5)
        frame = image.frame
        self.assertIsNotNone(frame)
        with patch.object(
            self.window.image_controller.composer,
            "display_composed_image",
            wraps=self.window.image_controller.composer.display_composed_image,
        ) as render:
            self.window.imageElementBoxes[0].combo.setCurrentIndex(0)
            self.app.processEvents()
        render.assert_called_once()
        self.assertIsNone(canvas.image_item.image)
        self.assertFalse(self.window.imageElementBoxes[0].edit.isEnabled())

        combo = self.window.imageElementBoxes[0].combo
        combo.setCurrentIndex(combo.findData(ref))
        self.app.processEvents()
        self.assertTrue(canvas.view_box.viewRect().contains(canvas.view_box.full_image_rect))
        self.assertEqual(image.frame, frame)

        canvas._pan(x_fraction=1)
        self.assertNotEqual(image.frame, frame)
        canvas.fit_button.click()
        self.assertIsNone(image.frame)

    def test_image_element_override_is_explicit_and_reversible(self):
        ref = self.select_element()
        sample, channel = self.window.project_data.channel_for_ref(ref)
        global_settings = self.window.project_data.element_settings[ref]
        image = ImageSettings(
            "Composed", sample_id=sample.sample_id, sample_source_ids=sample.asset_ids
        )
        image.setElement(0, global_settings, channel.key)
        self.window.project_data.images[1] = image
        self.window.imageList.addImage(1, image)
        self.window.imageElementBoxes[0].combo.addItem("Fe", ref)
        self.window.image_controller.show_image(1)
        self.window.image_controller.update_composed_image()
        composed = self.window.elementPlot.composition_description

        self.window.imageElementBoxes[0].edit.click()
        self.assertEqual(self.window.imageElementBoxes[0].edit.text(), "Adjust")
        self.assertIs(self.window.image_controller.current_image, image)
        self.assertIsNotNone(self.window.elementPlot.composition_description)
        self.assertEqual(self.window.elementPlot.composition_description.size, composed.size)
        self.assertFalse(self.window.elementSettingsPanel.isHidden())
        self.assertFalse(self.window.showSingleElementButton.isHidden())
        self.assertFalse(self.window.showSingleElementButton.isChecked())
        self.assertIs(image.elements[0], global_settings)
        self.assertEqual(self.window.imageChannelNameLabel.text(), "Fe:")
        self.assertEqual(self.window.imageSettingsScopeCombo.currentText(), "Element map settings")
        scene_item_ids = [id(item) for item in self.window.elementPlot._composition_items]
        sample_gamma = global_settings.gamma + 0.25
        with patch.object(
            self.window.image_controller.composer,
            "display_composed_image",
            wraps=self.window.image_controller.composer.display_composed_image,
        ) as render:
            self.window.gammaValue.setValue(sample_gamma)
        render.assert_called_once()
        self.assertEqual(global_settings.gamma, sample_gamma)
        self.assertEqual(
            [id(item) for item in self.window.elementPlot._composition_items], scene_item_ids
        )

        description = self.window.elementPlot.composition_description
        _slot, x, y, width, height = description.element_regions[0]
        self.window.imageHeaderBox.edit.click()
        self.window.elementPlot.pixelClicked.emit((x + width // 2, y + height // 2))
        self.assertTrue(self.window.imageElementBoxes[0].edit.isChecked())
        self.assertIs(self.window.element_controller.current_element, image.elements[0])

        self.window.showSingleElementButton.click()
        self.assertEqual(self.window.elementPlot.image_item.image.ndim, 2)
        self.assertIs(self.window.image_controller.current_image, image)
        self.window.showSingleElementButton.click()
        self.assertIsNotNone(self.window.elementPlot.composition_description)

        self.window.imageSettingsScopeCombo.setCurrentIndex(1)
        self.assertIsNot(image.elements[0], global_settings)
        self.assertIn(0, image.element_overrides)
        self.assertEqual(
            self.window.imageSettingsScopeCombo.currentText(), "Image-specific settings"
        )

        self.window.gammaValue.setValue(global_settings.gamma + 0.5)
        self.assertNotEqual(image.elements[0].gamma, global_settings.gamma)

        self.window.imageSettingsScopeCombo.setCurrentIndex(0)
        self.assertIs(image.elements[0], global_settings)
        self.assertNotIn(0, image.element_overrides)

        self.window.showSingleElementButton.click()
        self.assertEqual(self.window.elementPlot.image_item.image.ndim, 2)
        self.window.imageHeaderBox.edit.click()
        self.assertIsNone(self.window.element_controller.current_element)
        self.assertTrue(self.window.elementSettingsPanel.isHidden())
        self.assertIsNotNone(self.window.elementPlot.composition_description)
        self.assertTrue(self.window.showSingleElementButton.isChecked())


if __name__ == "__main__":
    unittest.main()
