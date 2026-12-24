"""Inspect and export morphology from the clustering result displayed on the map."""

from concurrent.futures import CancelledError
from json import dumps
from pathlib import Path

import pandas as pd
import pyqtgraph as pg
from qtpy import QtCore, QtWidgets

from ..fileio import publish_file
from ..project.projectmanager import EXPORT_DIRECTORY_SETTING
from ..tooltips import (
    CLUSTER_MORPHOLOGY_DIALOG,
    MORPHOLOGY_CLUSTER_COLUMNS,
    MORPHOLOGY_SUMMARY_COLUMNS,
    apply_tooltips,
)
from .cluster_morphology import (
    BOUNDS_COLUMNS,
    MEASUREMENT_COLUMNS,
    cluster_compartments,
    measure_morphology,
    summarize_morphology,
)
from .cluster_morphology_dialog_ui import Ui_ClusterMorphologyDialog
from .correlationwidgets import plot_background
from .tablemodel import DataFrameTableModel, fit_table_columns

TABLE_HEADINGS = (
    "Cluster",
    "Area (px²)",
    "Mean abundance",
    "Eccentricity",
    "Solidity",
    "Nuclei",
    "Perinuclear",
    "Extracellular",
)


class _MorphologyWorker(QtCore.QThread):
    """Read published label maps and their saved abundance without copying image arrays."""

    def __init__(self, elements, nuclei, ring_width_px, parent):
        super().__init__(parent)
        self.elements = elements
        self.nuclei = nuclei
        self.ring_width_px = ring_width_px
        self.records = None
        self.error = None

    def run(self):
        records = {}
        element = None
        try:
            if self.isInterruptionRequested():
                return
            compartments = cluster_compartments(self.nuclei, self.ring_width_px)
            for key, channel in self.elements.items():
                if self.isInterruptionRequested():
                    return
                element = channel.name
                labels = channel.cluster_labels
                records[key] = measure_morphology(
                    labels,
                    channel.raw,
                    cancelled=self.isInterruptionRequested,
                    compartments=(
                        compartments
                        if compartments is not None and compartments.shape == labels.shape
                        else None
                    ),
                )
        except CancelledError:
            return
        except Exception as error:
            self.error = str(error) if element is None else f"{element}: {error}"
        else:
            self.records = records


class ClusterMorphologyDialog(QtWidgets.QDialog, Ui_ClusterMorphologyDialog):
    """Show sample-wide summaries and emit the bounds of the cluster to locate."""

    measured = QtCore.Signal(object)
    locate_cluster = QtCore.Signal(object, object)
    clear_location = QtCore.Signal()

    def __init__(
        self, window, result, sample_name, method_name, ref, records, *, region_input, nuclei
    ):
        super().__init__(window)
        self.setupUi(self)
        self.window = window
        self.result = result
        self.region_input = region_input
        self.nuclei_shape = None if nuclei is None or not nuclei.any() else nuclei.shape
        self.sample_name = sample_name
        self.units = window.project_data.abundance_units
        self.setWindowTitle(f"Cluster morphology ({sample_name}, {method_name})")
        self.refs = dict(zip(result.xrf_sample.elements, result.element_refs, strict=True))
        self.elements = {
            key: channel
            for key, channel in result.xrf_sample.elements.items()
            if channel.cluster_labels is not None
        }
        self.keys = tuple(self.elements)
        self.preferred_ref = ref
        self.records = None
        self.worker = None
        self.closed = False

        self.summary_model = DataFrameTableModel(self, header_tooltips=MORPHOLOGY_SUMMARY_COLUMNS)
        self.cluster_model = DataFrameTableModel(self, header_tooltips=MORPHOLOGY_CLUSTER_COLUMNS)
        self.cluster_proxy = QtCore.QSortFilterProxyModel(self)
        self.cluster_proxy.setSourceModel(self.cluster_model)
        self.cluster_proxy.setSortRole(QtCore.Qt.UserRole)
        self.morphologySummary.setModel(self.summary_model)
        self.morphologyClusters.setModel(self.cluster_proxy)
        self.morphologyClusters.setSortingEnabled(True)
        self.morphologyClusters.sortByColumn(0, QtCore.Qt.AscendingOrder)
        for table in (self.morphologySummary, self.morphologyClusters):
            table.verticalHeader().hide()
            header = table.horizontalHeader()
            header.setSectionResizeMode(QtWidgets.QHeaderView.Interactive)
            header.setDefaultAlignment(QtCore.Qt.AlignLeft | QtCore.Qt.AlignVCenter)
            table.viewport().installEventFilter(self)
            table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
            table.setSelectionMode(QtWidgets.QAbstractItemView.SingleSelection)
        self.morphologySummary.selectionModel().selectionChanged.connect(self._show_element)
        self.morphologyClusters.selectionModel().selectionChanged.connect(self._locate)
        self.morphologySplitter.setStretchFactor(1, 1)
        self.morphologySplitter.setSizes([185, 395])
        self.morphologyDetails.setSizes([720, 300])
        self._show_region_status()

        self.plot = pg.PlotWidget(parent=self.morphologyPlotHost)
        self.morphologyPlotLayout.addWidget(self.plot)
        self.plot.setLabel("bottom", "Cluster area", units="px²")
        self.plot.setLabel("left", "Mean abundance", units=self.units or None)
        self.scatter = pg.ScatterPlotItem(size=5, pen=None)
        self.plot.addItem(self.scatter)
        self.reload_appearance()
        apply_tooltips(self, CLUSTER_MORPHOLOGY_DIALOG)

        self.morphologyExport.clicked.connect(self._export)
        self.morphologyButtons.rejected.connect(self.reject)
        self.finished.connect(self._close)
        self.morphologyExport.setEnabled(False)
        if records is None:
            self.morphologyStatus.setText("Measuring cluster morphology…")
            self.worker = _MorphologyWorker(self.elements, nuclei, self.region_input[1], self)
            self.worker.finished.connect(self._measured)
            self.worker.start()
        else:
            self._show_records(records)

    def eventFilter(self, watched, event):
        if event.type() == QtCore.QEvent.Resize:
            for table in (self.morphologySummary, self.morphologyClusters):
                if watched is table.viewport():
                    fit_table_columns(table)
                    break
        return super().eventFilter(watched, event)

    def reload_appearance(self):
        """Use the analysis plot colors for the current Qt palette."""
        palette = QtWidgets.QApplication.palette()
        self.plot.setBackground(plot_background(palette))
        self.scatter.setBrush(palette.text().color())
        for side in ("left", "bottom"):
            axis = self.plot.getAxis(side)
            axis.setPen(palette.text().color())
            axis.setTextPen(palette.text().color())

    def select_element(self, ref):
        """Match the element shown in Clustering when it has saved labels."""
        self.preferred_ref = ref
        if self.records is not None:
            for index, key in enumerate(self.keys):
                if self.refs[key] == ref:
                    self.morphologySummary.selectRow(index)
                    return
            self.morphologySummary.clearSelection()

    def shutdown(self):
        """Wait for the background reader before releasing the project."""
        if not self.closed:
            self.reject()
        if self.worker is not None:
            self.worker.wait()

    def _close(self):
        self.closed = True
        if self.worker is None:
            self.deleteLater()
        else:
            self.worker.requestInterruption()

    def _measured(self):
        worker, self.worker = self.worker, None
        worker.deleteLater()
        if self.closed:
            self.deleteLater()
        elif worker.error:
            self.morphologyStatus.setText("Cluster measurements failed.")
            self.window.show_error("Could not measure cluster morphology", worker.error)
        else:
            self.measured.emit(worker.records)
            self._show_records(worker.records)

    def _show_records(self, records):
        self.records = records
        self.summary_model.set_table(
            summarize_morphology((self.elements[key].name, records[key]) for key in self.keys)
        )
        fit_table_columns(self.morphologySummary)
        self.morphologyExport.setEnabled(any(not table.empty for table in records.values()))
        self.select_element(self.preferred_ref)
        if self._selected_key() is None:
            self._show_element()

    def _selected_key(self):
        rows = self.morphologySummary.selectionModel().selectedRows()
        return self.keys[rows[0].row()] if rows else None

    def _show_element(self):
        self.clear_location.emit()
        key = self._selected_key()
        self._show_region_status(key)
        if key is None:
            self.cluster_model.set_table(None)
            self.scatter.clear()
            self.morphologyStatus.setText("Select an element with saved cluster labels.")
            return
        table = self.records[key]
        self.cluster_model.set_table(
            table[list(MEASUREMENT_COLUMNS)].set_axis(TABLE_HEADINGS, axis="columns")
        )
        fit_table_columns(self.morphologyClusters)
        points = table.dropna(subset=["mean_abundance"])
        self.scatter.setData(points["area_px"].to_numpy(), points["mean_abundance"].to_numpy())
        self.plot.enableAutoRange()
        count = len(table)
        name = self.elements[key].name
        self.morphologyStatus.setText(f"{name} ({count} {'cluster' if count == 1 else 'clusters'})")

    def _show_region_status(self, key=None):
        reference, ring_width = self.region_input
        if reference is None:
            text = (
                "In Segmentation, mark a nucleus mask as “Reviewed for training and analysis” "
                "to calculate region fractions."
            )
        elif self.nuclei_shape is None:
            text = "The selected nucleus mask contains no nuclei."
        elif key is not None and self.elements[key].cluster_labels.shape != self.nuclei_shape:
            text = "The nucleus mask and cluster map have different dimensions."
        else:
            text = (
                "Uses the nucleus mask marked “Reviewed for training and analysis” in Segmentation."
            )
            if ring_width:
                text += (
                    f" Rings extend {ring_width} px outside nuclei, as set in Region measurements."
                )
            else:
                text += " Set a ring width in Region measurements to include rings."
        self.morphologyRegionStatus.setText(text)

    def _locate(self):
        rows = self.morphologyClusters.selectionModel().selectedRows()
        key = self._selected_key()
        if not rows or key is None:
            self.clear_location.emit()
            return
        row = self.cluster_proxy.mapToSource(rows[0]).row()
        bounds = self.records[key].iloc[row][list(BOUNDS_COLUMNS)]
        self.locate_cluster.emit(self.refs[key], tuple(bounds))

    def _export(self):
        directory = self.window.project_manager.default_export_directory()
        if directory is None:
            return
        filename = self.window.askFileName(
            "Export cluster morphology",
            filter="CSV file (*.csv)",
            settingname=EXPORT_DIRECTORY_SETTING,
            directory=directory,
            save=True,
            defaultfilename="cluster-morphology.csv",
        )
        if not filename or self.closed:
            return
        tables = [
            self.records[key][list(MEASUREMENT_COLUMNS)].assign(
                element=self.elements[key].name,
                element_key=key,
                source_id=self.refs[key].source_id,
                source_item=self.refs[key].item_id,
            )
            for key in self.keys
            if not self.records[key].empty
        ]
        table = pd.concat(tables, ignore_index=True).assign(
            sample=self.sample_name,
            sample_id=self.result.sample_id,
            clustering_method=self.result.method_id,
            clustering_options=dumps(self.result.parameters.method_options, sort_keys=True),
            abundance_units=self.units,
        )
        reference, ring_width = self.region_input
        if reference is not None:
            table = table.assign(
                segmentation_id=reference.candidate_id,
                segmentation_revision=reference.revision_id,
                nuclei_expansion_px=reference.postprocessing.expansion,
                nuclei_minimum_area_px=reference.postprocessing.minimum_area,
                ring_width_px=ring_width,
            )
        try:
            with publish_file(Path(filename), prefix=".morphology-") as staged:
                table.to_csv(staged, index=False)
        except OSError as error:
            self.window.show_error("Could not export cluster morphology", str(error))
