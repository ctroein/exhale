"""Edit project-owned settings for publication figure exports."""

from __future__ import annotations

import math
from copy import copy
from dataclasses import replace

from qtpy import QtCore, QtGui, QtWidgets

from ..data.plotsettings import IMAGE_VIEW, MatrixPlotSettings, MatrixPublicationSettings
from ..imaging.scalebar import ScaleBarControls
from ..project.projectmanager import EXPORT_DIRECTORY_SETTING
from .chart_export import Chart, chart_layout, export_chart
from .component_export import ComponentMap, component_layout
from .figure_export import POINTS_PER_MM
from .matrix_export_dialog_ui import Ui_MatrixExportDialog
from .matrixpdf import minimum_matrix_dimensions_mm
from .matrixplots import MATRIX_PALETTES, MatrixPlotSpec
from .view_export import ImageView, view_layout


class MatrixExportDialog(QtWidgets.QDialog, Ui_MatrixExportDialog):
    """Edit shared typography and settings for one publication figure."""

    def __init__(
        self,
        publication_settings: MatrixPublicationSettings,
        plot_settings: MatrixPlotSettings,
        spec: MatrixPlotSpec | ComponentMap | Chart | ImageView,
        parent=None,
        *,
        palettes=MATRIX_PALETTES,
        fixed_decimals: int | None = None,
    ):
        super().__init__(parent)
        self.setupUi(self)
        self._publication_settings = publication_settings
        self._plot_settings = plot_settings
        self._spec = spec
        self._fixed_decimals = fixed_decimals

        for palette in palettes:
            self.palette.addItem(palette.name, palette.key)
        for name, key in (("Right", "right"), ("Left", "left"), ("Hidden", "hidden")):
            self.colorBarPosition.addItem(name, key)

        family = publication_settings.font_family or QtWidgets.QApplication.font().family()
        self.fontFamily.setCurrentFont(QtGui.QFont(family))
        self.fontSize.setValue(publication_settings.font_size)
        self._load_dimension(self.widthMm, self.automaticWidth, plot_settings.width_mm)
        self._load_dimension(self.heightMm, self.automaticHeight, plot_settings.height_mm)
        self.palette.setCurrentIndex(self.palette.findData(plot_settings.palette))
        self.colorBarPosition.setCurrentIndex(
            self.colorBarPosition.findData(plot_settings.color_bar_position)
        )
        self.showValues.setChecked(plot_settings.show_values)
        if isinstance(spec, ImageView):
            self.setWindowTitle("Export current view")
            self.appearanceGroup.setTitle(
                "Image scale bar" if spec.image_local else "Project scale bar"
            )
            for control in (
                self.paletteLabel,
                self.palette,
                self.colorBarLabel,
                self.colorBarPosition,
            ):
                control.hide()
            self.scale_controls = ScaleBarControls(spec.calibration, self, plot_type=spec.plot_type)
            if spec.composition:
                self._font_ratio = spec.calibration.font_ratio
                self.fontSize.setRange(0.1, 10000)
                self.fontSize.setKeyboardTracking(False)
            self.appearanceLayout.addWidget(self.scale_controls, 0, 0, 1, 2)
            self._scale_edited = False
            self.scale_controls.changed.connect(self._scale_changed)
        elif isinstance(spec, Chart):
            self.setWindowTitle(spec.title)
            self.appearanceGroup.setVisible(spec.density is not None)
            self.paletteLabel.hide()
            self.palette.hide()
        elif isinstance(spec, ComponentMap):
            self.setWindowTitle("Export component plot")
        if not isinstance(spec, MatrixPlotSpec):
            for control in (self.showValues, self.decimals, self.decimalsLabel, self.cellBorders):
                control.hide()
        elif spec.secondary_values is not None:
            self.decimals.setMinimum(0)
        self.decimals.setValue(plot_settings.decimals if fixed_decimals is None else fixed_decimals)
        self.cellBorders.setChecked(plot_settings.cell_borders)
        self.dpi.setValue(plot_settings.dpi)

        self.automaticWidth.toggled.connect(self.widthMm.setDisabled)
        self.automaticHeight.toggled.connect(self.heightMm.setDisabled)
        self.showValues.toggled.connect(self._set_decimals_enabled)
        self.fontFamily.currentFontChanged.connect(self._update_dimension_minima)
        self.fontSize.valueChanged.connect(self._update_dimension_minima)
        self.colorBarPosition.currentIndexChanged.connect(self._update_dimension_minima)
        self.showValues.toggled.connect(self._update_dimension_minima)
        self.decimals.valueChanged.connect(self._update_dimension_minima)
        if isinstance(spec, ImageView):
            for signal in (
                self.automaticWidth.toggled,
                self.automaticHeight.toggled,
                self.widthMm.valueChanged,
                self.heightMm.valueChanged,
                self.dpi.valueChanged,
            ):
                signal.connect(self._update_dimension_minima)
        self._set_decimals_enabled(plot_settings.show_values)
        self._update_dimension_minima()

    @staticmethod
    def _load_dimension(spin_box, automatic, value: float | None) -> None:
        automatic.setChecked(value is None)
        spin_box.setDisabled(value is None)
        if value is not None:
            spin_box.setValue(value)

    def _set_decimals_enabled(self, enabled: bool) -> None:
        self.decimals.setEnabled(enabled and self._fixed_decimals is None)
        self.decimalsLabel.setEnabled(enabled and self._fixed_decimals is None)

    def _update_dimension_minima(self, *_unused) -> None:
        publication = MatrixPublicationSettings(
            font_family=self.fontFamily.currentFont().family(),
            font_size=self.fontSize.value(),
        )
        settings = replace(
            self._plot_settings,
            color_bar_position=self.colorBarPosition.currentData(),
        )
        if isinstance(self._spec, ImageView):
            self._update_image_dimensions(publication, settings)
            return
        if not isinstance(self._spec, MatrixPlotSpec):
            layout_for = chart_layout if isinstance(self._spec, Chart) else component_layout
            layout = layout_for(self._spec, publication, settings, minimum=True)
            minimum_width = max(10, layout.page_width / POINTS_PER_MM)
            minimum_height = max(10, layout.page_height / POINTS_PER_MM)
        else:
            spec = replace(
                self._spec,
                show_values=self.showValues.isChecked(),
                decimals=self.decimals.value(),
            )
            minimum_width, minimum_height = minimum_matrix_dimensions_mm(
                spec, publication, settings
            )
        self.widthMm.setMinimum(math.ceil(minimum_width * 10) / 10)
        self.heightMm.setMinimum(math.ceil(minimum_height * 10) / 10)

    def _scale_changed(self):
        self._scale_edited = True
        self._update_dimension_minima()

    def _update_image_dimensions(self, publication, settings):
        """Show the actual automatic page size as DPI or the other dimension changes."""
        calibration = copy(self._spec.calibration)
        self.scale_controls.store(calibration)
        spec = replace(self._spec, calibration=calibration)
        minimum = view_layout(spec, publication, settings, minimum=True)
        with QtCore.QSignalBlocker(self.widthMm), QtCore.QSignalBlocker(self.heightMm):
            for spin, automatic, points in (
                (self.widthMm, self.automaticWidth, minimum.page_width),
                (self.heightMm, self.automaticHeight, minimum.page_height),
            ):
                if automatic.isChecked():
                    spin.setMinimum(0)
                else:
                    spin.setRange(max(10, math.ceil(points / POINTS_PER_MM * 10) / 10), 2000)
            settings.width_mm = None if self.automaticWidth.isChecked() else self.widthMm.value()
            settings.height_mm = None if self.automaticHeight.isChecked() else self.heightMm.value()
            settings.dpi = self.dpi.value()
            layout = view_layout(spec, publication, settings)
            if spec.composition:
                width = layout.image.width()
                if self.sender() is self.fontSize:
                    self._font_ratio = min(1.0, self.fontSize.value() / width)
                with QtCore.QSignalBlocker(self.fontSize):
                    self.fontSize.setMaximum(max(0.1, width))
                    self.fontSize.setValue(self._font_ratio * width)
            if settings.width_mm is None:
                self.widthMm.setMaximum(max(2000, layout.page_width / POINTS_PER_MM))
                self.widthMm.setValue(layout.page_width / POINTS_PER_MM)
            if settings.height_mm is None:
                self.heightMm.setMaximum(max(2000, layout.page_height / POINTS_PER_MM))
                self.heightMm.setValue(layout.page_height / POINTS_PER_MM)

    def accept(self) -> None:
        """Commit the controls to their project-owned settings."""
        self._publication_settings.font_family = self.fontFamily.currentFont().family()
        self._publication_settings.font_size = self.fontSize.value()
        self._plot_settings.width_mm = (
            None if self.automaticWidth.isChecked() else self.widthMm.value()
        )
        self._plot_settings.height_mm = (
            None if self.automaticHeight.isChecked() else self.heightMm.value()
        )
        if isinstance(self._spec, ImageView) and self._spec.composition:
            self._spec.calibration.font_ratio = self._font_ratio
        if isinstance(self._spec, ImageView) and self._scale_edited:
            self.scale_controls.store(self._spec.calibration)
        if isinstance(self._spec, (MatrixPlotSpec, ComponentMap)):
            self._plot_settings.palette = self.palette.currentData()
        if isinstance(self._spec, (MatrixPlotSpec, ComponentMap)) or (
            isinstance(self._spec, Chart) and self._spec.density is not None
        ):
            self._plot_settings.color_bar_position = self.colorBarPosition.currentData()
        if isinstance(self._spec, MatrixPlotSpec):
            self._plot_settings.show_values = self.showValues.isChecked()
            if self._fixed_decimals is None:
                self._plot_settings.decimals = self.decimals.value()
            self._plot_settings.cell_borders = self.cellBorders.isChecked()
        self._plot_settings.dpi = self.dpi.value()
        super().accept()


def export_chart_dialog(window, spec, key):
    """Configure a scree or scatter figure and export it to the project directory."""
    settings = window.project_data.matrix_plot_settings[key]
    publication = window.project_data.matrix_publication_settings
    dialog = MatrixExportDialog(publication, settings, spec, window)
    if dialog.exec() != QtWidgets.QDialog.Accepted:
        return
    window.project_state_manager.project_changed()
    directory = window.project_manager.default_export_directory()
    if directory is None:
        return
    filename = window.askFileName(
        spec.title,
        filter="PDF document (*.pdf);;PNG image (*.png);;SVG image (*.svg)",
        settingname=EXPORT_DIRECTORY_SETTING,
        save=True,
        directory=directory,
        defaultfilename=key.replace("_", "-") + ".pdf",
    )
    if filename:
        try:
            export_chart(spec, publication, settings, filename)
        except (OSError, RuntimeError, ValueError) as error:
            window.show_error("Exporting plot failed", str(error))


def export_image_dialog(window, spec, basename, render, *, extra_formats=False):
    """Edit the current composition or shared project settings before rendering."""
    image = spec.calibration
    project = window.project_data
    if spec.image_local:
        publication = MatrixPublicationSettings(image.font_family)
        settings = MatrixPlotSettings(
            width_mm=image.width_mm, height_mm=image.height_mm, dpi=image.dpi
        )
    else:
        settings = project.matrix_plot_settings[IMAGE_VIEW]
        publication = project.matrix_publication_settings
    dialog = MatrixExportDialog(publication, settings, spec, window)
    result = dialog.exec()
    dialog.deleteLater()
    if result != QtWidgets.QDialog.Accepted:
        return
    if spec.image_local:
        image.font_family = publication.font_family
        image.width_mm = settings.width_mm
        image.height_mm = settings.height_mm
        image.dpi = settings.dpi
    window.scaleBarChanged.emit(image)
    formats = "PDF document (*.pdf);;PNG image (*.png);;SVG image (*.svg)"
    if extra_formats:
        formats += ";;TIFF image (*.tif *.tiff);;JPEG image (*.jpg *.jpeg)"
    directory = window.project_manager.default_export_directory()
    if directory is None:
        return
    filename = window.askFileName(
        "Export current view",
        filter=formats,
        settingname=EXPORT_DIRECTORY_SETTING,
        save=True,
        directory=directory,
        defaultfilename=basename + ".pdf",
    )
    if filename:
        try:
            render(publication, settings, filename)
        except Exception as exc:
            window.show_error("Exporting the current view failed", str(exc))
