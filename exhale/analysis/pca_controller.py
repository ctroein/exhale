"""Element PCA input capture, display, and export for one sample."""

from concurrent.futures import CancelledError
from dataclasses import asdict, dataclass
from json import dumps
from pathlib import Path

import numpy as np
import pandas as pd
import pyqtgraph as pg
from qtpy import QtCore, QtWidgets
from tifffile import imwrite

from .. import icons
from ..data.matrixpalettes import MATRIX_PALETTES
from ..data.plotsettings import PCA_MAP, PCA_SCREE, PcaSettings
from ..data.source_refs import ElementRef
from ..fileio import publish_file
from ..imaging.imagecanvas import ImageViewBox
from ..project.projectmanager import EXPORT_DIRECTORY_SETTING
from ..tooltips import PCA_SCREENSHOT, SCATTER_FIT
from ..widgets import IconToolButton, PlotControls
from .chart_export import Chart
from .component_export import ComponentMap, export_component
from .correlationwidgets import PlotColorBar, matrix_color_map, plot_background
from .matrix_export_dialog import MatrixExportDialog, export_chart_dialog
from .pca import element_pca
from .tablemodel import DataFrameTableModel


@dataclass(frozen=True)
class _PcaInput:
    """Snapshot the settings and stable identities for a result."""

    sample_id: str
    sample_name: str
    settings: PcaSettings
    units: str
    keys: tuple[str, ...]
    labels: tuple[str, ...]
    refs: tuple[ElementRef, ...]
    clustering_method: str = ""
    clustering_options: str = ""


class _PcaWorker(QtCore.QThread):
    """Read captured maps and run the complete decomposition away from Qt."""

    def __init__(self, inputs, sources, parent):
        super().__init__(parent)
        self.inputs = inputs
        self.sources = sources
        self.result = None
        self.error = None
        self.cancelled = False

    def run(self):
        try:
            arrays = []
            for source in self.sources:
                if self.isInterruptionRequested():
                    return
                arrays.append(source > 0 if self.inputs.settings.cluster_masks else source.array())
            self.result = element_pca(
                tuple(arrays), self.inputs.settings, cancelled=self.isInterruptionRequested
            )
        except CancelledError:
            return
        except Exception as error:
            self.error = str(error)


class _LoadingsModel(DataFrameTableModel):
    """Align the bounded coefficients while retaining raw values for export."""

    def data(self, index, role=QtCore.Qt.DisplayRole):
        if index.isValid() and index.column() > 0:
            if role == QtCore.Qt.TextAlignmentRole:
                return QtCore.Qt.AlignRight | QtCore.Qt.AlignVCenter
            if role == QtCore.Qt.DisplayRole:
                return f"{self.table.iat[index.row(), index.column()]:.6f}"
        return super().data(index, role)


class PcaController(QtCore.QObject):
    """Present loadings and component maps for the current sample."""

    def __init__(self, window):
        super().__init__(window)
        self.window = window
        self.worker = self.result = self.inputs = None
        self._pending = False
        self.table = _LoadingsModel(window.pcaLoadings)
        window.pcaLoadings.setModel(self.table)
        window.pcaLoadings.verticalHeader().hide()
        window.pcaLoadings.horizontalHeader().setSectionResizeMode(
            QtWidgets.QHeaderView.ResizeToContents
        )

        for palette in MATRIX_PALETTES:
            window.pcaPalette.addItem(palette.name, palette.key)
        self.map_view = ImageViewBox()
        self.map_view.disableAutoRange()
        self.map_plot = self._plot(window.pcaMapHost, viewBox=self.map_view)
        self.map_plot.hideAxis("left")
        self.map_plot.hideAxis("bottom")
        self.map_image = pg.ImageItem(axisOrder="row-major")
        self.map_plot.addItem(self.map_image)
        self.map_colorbar = PlotColorBar(
            values=(-1.0, 1.0),
            colorMap=matrix_color_map(MATRIX_PALETTES[0].color_stops),
            interactive=False,
            colorMapMenu=False,
        )
        self.map_colorbar.setImageItem(self.map_image, insert_in=self.map_plot.getPlotItem())
        self.map_colorbar.hide()
        window.pcaPalette.currentIndexChanged.connect(self._change_palette)
        self.fit_button = IconToolButton(icons.IconName.MAXIMIZE, self.map_plot)
        self.fit_button.setToolTip(SCATTER_FIT)
        self.fit_button.clicked.connect(self._fit_map)
        self.screenshot_button = IconToolButton(icons.IconName.SCREENSHOT, self.map_plot)
        self.screenshot_button.setToolTip(PCA_SCREENSHOT)
        self.screenshot_button.clicked.connect(self._export_plot)
        self.map_controls = PlotControls(
            self.map_plot, self.fit_button, self.screenshot_button, view=self.map_view
        )

        self.scree_plot = self._plot(window.pcaScreeHost)
        self.scree_controls = PlotControls(
            self.scree_plot, window.pcaExportScree, view=self.scree_plot.getViewBox()
        )
        self.scree_plot.setMouseEnabled(x=False, y=False)
        self.scree_plot.getAxis("bottom").enableAutoSIPrefix(False)
        window.pcaLogScale.toggled.connect(self._show_scree)
        self.scree_plot.setLabel("bottom", "Component")
        self.scree_curve = self.scree_plot.plot(symbol="o", symbolSize=6)
        self.reload_appearance()

        window.pcaSample.currentIndexChanged.connect(self.invalidate)
        window.pcaUseMasks.toggled.connect(self._settings_changed)
        window.pcaScale.toggled.connect(self._settings_changed)
        window.pcaCenter.toggled.connect(self._settings_changed)
        window.tabWidget.currentChanged.connect(self._run_if_visible)
        window.correlationModes.currentChanged.connect(self._run_if_visible)
        window.pcaComponent.currentIndexChanged.connect(self._show_component)
        window.pcaExportTable.clicked.connect(self.export_table)
        window.pcaExportScree.clicked.connect(self._export_scree)
        window.pcaExportMap.clicked.connect(self.export_map)
        window.channelsChanged.connect(self.refresh_samples)
        window.clusteringResultsChanged.connect(self._clusters_changed)
        self.refresh_samples()

    @staticmethod
    def _plot(host, **kwargs):
        plot = pg.PlotWidget(host, **kwargs)
        plot.getPlotItem().hideButtons()
        plot.setMenuEnabled(False)
        layout = QtWidgets.QVBoxLayout(host)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(plot)
        return plot

    def _fit_map(self):
        if self.map_view.full_image_rect is not None:
            self.map_view.setRange(self.map_view.full_image_rect, padding=0)

    def _change_palette(self, index):
        self.map_colorbar.setColorMap(matrix_color_map(MATRIX_PALETTES[index].color_stops))

        settings = self.window.project_data.matrix_plot_settings[PCA_MAP]
        key = MATRIX_PALETTES[index].key
        if settings.palette != key:
            settings.palette = key
            self.window.project_state_manager.project_changed()

    def _export_plot(self):
        result = self.result
        index = self.window.pcaComponent.currentIndex()
        if result is None or index < 0:
            return
        project = self.window.project_data
        settings = project.matrix_plot_settings[PCA_MAP]
        publication = project.matrix_publication_settings
        spec = self._map_spec(index)
        dialog = MatrixExportDialog(publication, settings, spec, self.window)
        if dialog.exec() != QtWidgets.QDialog.Accepted:
            return
        self.window.pcaPalette.setCurrentIndex(self.window.pcaPalette.findData(settings.palette))
        self.window.project_state_manager.project_changed()
        filename = self._export_path(
            "Export component plot",
            f"pc-{index + 1}.pdf",
            "PDF document (*.pdf);;PNG image (*.png);;SVG image (*.svg)",
        )
        if not filename or result is not self.result:
            return
        try:
            export_component(spec, publication, settings, filename)
        except (OSError, RuntimeError, ValueError) as error:
            self.window.show_error("Exporting component plot failed", str(error))

    def reload_appearance(self):
        palette = QtWidgets.QApplication.palette()
        for plot in (self.map_plot, self.scree_plot):
            plot.setBackground(plot_background(palette))
            for side in ("left", "bottom"):
                axis = plot.getAxis(side)
                axis.setPen(palette.text().color())
                axis.setTextPen(palette.text().color())
        color = palette.text().color()
        self.fit_button.reload_icon()
        self.screenshot_button.reload_icon()
        margin = self.map_plot.fontMetrics().height() // 2
        self.map_colorbar.layout.setContentsMargins(0, margin, 0, margin)
        self.map_colorbar.getAxis("right").setLabel("Component score", color=color.name())
        for side in ("left", "right", "top", "bottom"):
            axis = self.map_colorbar.getAxis(side)
            axis.setPen(color)
            axis.setTextPen(color)
        self.scree_curve.setPen(color)
        self.scree_curve.setSymbolPen(color)
        self.scree_curve.setSymbolBrush(color)

    def refresh_samples(self):
        """Keep the selected sample when available and restore the project PCA options."""
        window = self.window
        project = window.project_data
        palette = project.matrix_plot_settings[PCA_MAP].palette
        window.pcaPalette.setCurrentIndex(max(0, window.pcaPalette.findData(palette)))
        combo = window.pcaSample
        selected = combo.currentData()
        with (
            QtCore.QSignalBlocker(combo),
            QtCore.QSignalBlocker(window.pcaUseMasks),
            QtCore.QSignalBlocker(window.pcaScale),
            QtCore.QSignalBlocker(window.pcaCenter),
        ):
            combo.clear()
            for sample in project.samples.values():
                combo.addItem(sample.name, sample.sample_id)
            combo.setCurrentIndex(max(0, combo.findData(selected)) if combo.count() else -1)
            settings = project.pca_settings
            window.pcaUseMasks.setChecked(settings.cluster_masks)
            window.pcaScale.setChecked(settings.scale)
            window.pcaCenter.setChecked(settings.center)
        self.invalidate()

    def _settings_changed(self):
        window = self.window
        window.project_data.pca_settings = PcaSettings(
            center=window.pcaCenter.isChecked(),
            scale=window.pcaScale.isChecked(),
            cluster_masks=window.pcaUseMasks.isChecked(),
        )
        window.project_state_manager.project_changed()
        self.invalidate()

    def _clusters_changed(self):
        if self.window.project_data.pca_settings.cluster_masks:
            self.invalidate()

    def invalidate(self):
        """Clear scores from previous inputs and discard any calculation in flight."""
        if self.worker is not None:
            self.worker.cancelled = True
            self.worker.requestInterruption()
        self.result = self.inputs = None
        window = self.window
        window.pcaComponent.clear()
        window.pcaComponent.setEnabled(False)
        window.pcaComponentStats.clear()
        window.pcaStatus.clear()
        window.pcaExportTable.setEnabled(False)
        window.pcaExportScree.setEnabled(False)
        window.pcaExportMap.setEnabled(False)
        self.map_view.full_image_rect = None
        self.fit_button.hide()
        self.screenshot_button.hide()
        self.map_image.clear()
        self.map_colorbar.hide()
        self.scree_curve.hide()
        self.scree_curve.setData([], [])
        self.scree_plot.getAxis("bottom").setTicks([])
        self.scree_plot.setLabel("left", "")
        self.table.set_table(None)
        self._pending = window.pcaSample.currentData() is not None
        self._run_if_visible()

    def shutdown(self):
        """Finish outstanding reads before project source handles close."""
        self._pending = False
        if self.worker is not None:
            self.worker.cancelled = True
            self.worker.requestInterruption()
            self.worker.wait()

    def _run_if_visible(self):
        """Coalesce edits during a calculation and defer hidden tabs until activation."""
        window = self.window
        if (
            not self._pending
            or self.worker is not None
            or window.tabWidget.currentWidget() is not window.correlationsTab
            or window.correlationModes.currentWidget() is not window.elementPcaTab
        ):
            return
        self._pending = False
        project = window.project_data
        try:
            sample = project.samples[window.pcaSample.currentData()]
            channels = sorted(
                sample.effective_channels(project.project_channels).values(),
                key=lambda channel: (channel.name.casefold(), channel.key.casefold()),
            )
            if len(channels) < 2:
                raise ValueError("Select at least two elements for this sample.")
            settings = project.pca_settings
            refs = tuple(channel.ref for channel in channels)
            method = options = ""
            if settings.cluster_masks:
                clusters = project.clustering_result(
                    sample.sample_id, project.analysis_clustering_method
                )
                if clusters is None:
                    raise ValueError("Run the clustering method selected for analysis first.")
                masks = clusters.label_maps()
                sources = tuple(masks.get(ref) for ref in refs)
                missing = [
                    channel.name
                    for channel, source in zip(channels, sources, strict=True)
                    if source is None
                ]
                if missing:
                    raise ValueError(f"Cluster masks missing for {', '.join(missing)}.")
                method = clusters.method_id
                options = dumps(asdict(clusters.parameters), sort_keys=True)
            else:
                missing = [channel.name for channel in channels if not channel.available]
                if missing:
                    raise ValueError(f"Element maps unavailable for {', '.join(missing)}.")
                sources = tuple(sample.channels[channel.key].data_source for channel in channels)
        except (ValueError, KeyError) as error:
            window.pcaStatus.setText(str(error))
            return
        inputs = _PcaInput(
            sample.sample_id,
            sample.name,
            settings,
            "cluster presence" if settings.cluster_masks else project.abundance_units,
            tuple(channel.key for channel in channels),
            tuple(channel.name for channel in channels),
            refs,
            method,
            options,
        )
        self.worker = _PcaWorker(inputs, sources, self)
        window.pcaStatus.setText("Calculating components…")
        self.worker.finished.connect(self._finished)
        self.worker.start()

    @QtCore.Slot()
    def _finished(self):
        worker = self.worker
        self.worker = None
        worker.deleteLater()
        window = self.window
        if worker.cancelled:
            self._run_if_visible()
            return
        if worker.result is None:
            window.pcaStatus.setText(worker.error or "PCA stopped.")
            return
        self.inputs, self.result = worker.inputs, worker.result
        result = self.result
        components = [f"PC {index + 1}" for index in range(len(result.explained))]
        table = pd.DataFrame(result.loadings, columns=components)
        table.insert(0, "Element", self.inputs.labels)
        self.table.set_table(table)
        with QtCore.QSignalBlocker(window.pcaComponent):
            window.pcaComponent.clear()
            window.pcaComponent.addItems(components)
        window.pcaComponent.setEnabled(True)
        window.pcaExportTable.setEnabled(True)
        window.pcaExportScree.setEnabled(True)
        window.pcaExportMap.setEnabled(True)
        self._show_scree()
        self._show_component()
        self._fit_map()
        self.fit_button.show()
        self.screenshot_button.show()
        excluded = result.scores[0].size - result.valid_pixels
        notes = []
        if excluded:
            notes.append(f"Pixels excluded due to non-finite values: {excluded:,}")
        if self.inputs.settings.scale and result.constant.any():
            constant = [
                name for name, flag in zip(self.inputs.labels, result.constant, strict=True) if flag
            ]
            notes.append("Scale 1 for constant maps: " + ", ".join(constant))
        window.pcaStatus.setText("\n".join(notes))

    def _export_scree(self):
        if self.result is None:
            return
        values = self.result.explained * 100.0
        chart = Chart(
            np.arange(1, len(values) + 1),
            values,
            "Component",
            self._fraction_label() + " (%)",
            scree=True,
            log_y=self.window.pcaLogScale.isChecked(),
        )
        export_chart_dialog(self.window, chart, PCA_SCREE)

    def _show_scree(self):
        if self.result is None:
            return
        values = self.result.explained * 100.0
        components = np.arange(1, len(values) + 1)
        self.scree_curve.show()
        self.scree_plot.setLabel("left", self._fraction_label(), units="%")
        self.scree_plot.getAxis("bottom").setTicks([[(int(i), str(i)) for i in components]])
        log = self.window.pcaLogScale.isChecked()
        self.scree_plot.setLogMode(x=False, y=log)
        self.scree_curve.setData(
            components, np.where(values > 0, values, np.nan) if log else values
        )
        # A single positive component has no log span. Auto-ranging would
        # reuse the previous linear span as a number of decades.
        if log:
            positive = np.log10(values[values > 0])
            low, high = positive.min(), positive.max()
            if high == low:
                low -= 0.5
                high += 0.5
        else:
            low, high = 0, values.max()
        self.scree_plot.setRange(xRange=(1, len(values)), yRange=(low, high), padding=0.05)

    def _fraction_label(self):
        return "Explained variance" if self.inputs.settings.center else "Squared signal"

    def _map_spec(self, index):
        values = self.result.scores[index]
        return ComponentMap(values, float(np.nanmax(np.abs(values))) or 1.0)

    def _show_component(self):
        index = self.window.pcaComponent.currentIndex()
        if self.result is None or index < 0:
            return
        spec = self._map_spec(index)
        values, extent = spec.values, spec.extent
        self.map_image.setImage(values, autoLevels=False, levels=(-extent, extent))
        self.map_colorbar.setLevels((-extent, extent))
        self.map_view.full_image_rect = self.map_image.boundingRect()
        ticks = spec.ticks
        self.map_colorbar.getAxis("right").setTicks([ticks])
        metrics = self.map_plot.fontMetrics()
        digit = metrics.horizontalAdvance("0")
        width = max(metrics.horizontalAdvance(label) for _, label in ticks)
        self.map_colorbar.set_label_spacing(1.5 * digit, width + metrics.height() + 2 * digit / 3)
        self.map_colorbar.show()
        coherence = self.result.morans_i[index]
        moran = f"{coherence:.3f}" if np.isfinite(coherence) else "undefined"
        self.window.pcaComponentStats.setText(
            f"{self.result.explained[index]:.1%} {self._fraction_label().lower()}, Moran’s I {moran}"
        )

    def _export_path(self, title, filename, file_filter):
        window = self.window
        directory = window.project_manager.default_export_directory()
        if directory is None:
            return None
        return window.askFileName(
            title,
            filter=file_filter,
            settingname=EXPORT_DIRECTORY_SETTING,
            directory=directory,
            save=True,
            defaultfilename=filename,
        )

    def _metadata(self):
        inputs = self.inputs
        return dict(
            sample_id=inputs.sample_id,
            sample=inputs.sample_name,
            input_units=inputs.units,
            **asdict(inputs.settings),
            valid_pixels=self.result.valid_pixels,
            fraction_type=self._fraction_label(),
            clustering_method=inputs.clustering_method,
            clustering_options=inputs.clustering_options,
        )

    def export_table(self):
        result = self.result
        if result is None:
            return
        filename = self._export_path("Export PCA loadings", "pca-loadings.csv", "CSV file (*.csv)")
        if not filename or self.result is not result:
            return
        inputs = self.inputs
        rows = [
            (
                index + 1,
                key,
                label,
                ref.source_id,
                ref.item_id,
                value,
                result.origin[element],
                result.scale[element],
                result.explained[index],
                result.morans_i[index],
            )
            for index, loading in enumerate(result.loadings.T)
            for element, (key, label, ref, value) in enumerate(
                zip(inputs.keys, inputs.labels, inputs.refs, loading, strict=True)
            )
        ]
        table = pd.DataFrame(
            rows,
            columns=(
                "component",
                "element_key",
                "element",
                "source_id",
                "source_item",
                "loading",
                "origin",
                "scale_factor",
                "explained_fraction",
                "morans_i",
            ),
        ).assign(**self._metadata())
        try:
            with publish_file(Path(filename), prefix=".pca-") as staging:
                table.to_csv(staging, index=False)
        except (OSError, ValueError) as error:
            self.window.show_error("Exporting PCA loadings failed", str(error))

    def export_map(self):
        result = self.result
        index = self.window.pcaComponent.currentIndex()
        if result is None or index < 0:
            return
        filename = self._export_path(
            "Export component map", f"pc-{index + 1}.tif", "TIFF image (*.tif *.tiff)"
        )
        if not filename or self.result is not result:
            return
        inputs = self.inputs
        metadata = self._metadata() | {
            "component": index + 1,
            "elements": [
                {
                    "key": key,
                    **ref.to_json(),
                    "loading": float(loading),
                    "origin": float(origin),
                    "scale_factor": float(scale),
                }
                for key, ref, loading, origin, scale in zip(
                    inputs.keys,
                    inputs.refs,
                    result.loadings[:, index],
                    result.origin,
                    result.scale,
                    strict=True,
                )
            ],
        }
        try:
            with publish_file(Path(filename), prefix=".pca-") as staging:
                imwrite(staging, result.scores[index], photometric="minisblack", metadata=metadata)
        except (OSError, ValueError) as error:
            self.window.show_error("Exporting the PCA map failed", str(error))
