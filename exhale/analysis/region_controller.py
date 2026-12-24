"""Reviewed-nucleus measurements, background execution, and table export."""

from concurrent.futures import CancelledError
from dataclasses import asdict, dataclass
from json import dumps
from pathlib import Path

from qtpy import QtCore, QtWidgets

from ..data.segmentation import RegionMeasurementSettings
from ..data.segmentationref import SegmentationReference
from ..data.source_refs import ElementRef
from ..fileio import publish_file
from ..project.projectmanager import EXPORT_DIRECTORY_SETTING
from .region_measurements import measure_regions
from .tablemodel import DataFrameTableModel, fit_table_columns


@dataclass(frozen=True)
class _RegionInput:
    """Hold input identities with the readers and labels for one run."""

    reference: SegmentationReference
    sample_name: str
    settings: RegionMeasurementSettings
    units: str
    keys: tuple[str, ...]
    names: tuple[str, ...]
    refs: tuple[ElementRef, ...]
    clustering_method: str = ""
    clustering_options: str = ""
    annotation_id: str = ""
    annotation_name: str = ""
    annotation_reference: SegmentationReference | None = None


class _RegionWorker(QtCore.QThread):
    """Measure captured arrays and hand completed tables back to the Qt thread."""

    def __init__(self, inputs, nuclei, sources, clusters, annotation, parent):
        super().__init__(parent)
        self.inputs = inputs
        self.nuclei = nuclei
        self.sources = sources
        self.clusters = clusters
        self.annotation = annotation
        self.table = None
        self.error = None
        self.cancelled = False

    def run(self):
        try:
            maps = []
            for key, source, clusters in zip(
                self.inputs.keys, self.sources, self.clusters, strict=True
            ):
                if self.isInterruptionRequested():
                    return
                maps.append((key, source.array(), clusters))
            self.table = measure_regions(
                self.nuclei,
                tuple(maps),
                self.inputs.settings.ring_width_px,
                cancelled=self.isInterruptionRequested,
                annotation=self.annotation,
            )
        except CancelledError:
            return
        except Exception as error:
            self.error = str(error)


class RegionMeasurementController(QtCore.QObject):
    """Own transient measurements and keep their input revisions available for export."""

    def __init__(self, window):
        super().__init__(window)
        self.window = window
        self.worker = None
        self._pending = False
        self.inputs = None
        self.element_keys = None
        self.table = DataFrameTableModel(
            window.regionMeasurementsTable,
            header_tooltips={
                "Valid pixels": "Pixels with a finite abundance value for this element.",
                "Clusters": "Distinct clusters overlapping this region by at least one pixel.",
                "Cluster pixels": "Pixels in this region belonging to a cluster of this element.",
                "Cluster mean abundance": "Mean abundance over valid cluster pixels in this region.",
                "Annotation overlap": "Fraction of the nucleus covered by the largest overlapping label.",
            },
        )
        view = window.regionMeasurementsTable
        view.setModel(self.table)
        view.horizontalHeader().setSectionResizeMode(QtWidgets.QHeaderView.Interactive)
        view.horizontalHeader().setDefaultAlignment(QtCore.Qt.AlignLeft | QtCore.Qt.AlignVCenter)
        view.viewport().installEventFilter(self)
        view.verticalHeader().hide()
        window.regionSample.currentIndexChanged.connect(self._sample_changed)
        window.regionAnnotation.currentIndexChanged.connect(self.invalidate)
        window.regionRingWidth.valueChanged.connect(self._settings_changed)
        window.regionCountClusters.toggled.connect(self._settings_changed)
        window.tabWidget.currentChanged.connect(self._measure_if_visible)
        window.correlationModes.currentChanged.connect(self._measure_if_visible)
        window.regionExport.clicked.connect(self.export)
        window.channelsChanged.connect(self.refresh_samples)
        window.segmentationResultsChanged.connect(self._segmentation_changed)
        window.clusteringResultsChanged.connect(self._clustering_changed)
        window.regionAnnotationsChanged.connect(self._refresh_annotations)
        self.refresh_samples()

    def eventFilter(self, watched, event):
        if event.type() == QtCore.QEvent.Resize:
            fit_table_columns(self.window.regionMeasurementsTable)
        return super().eventFilter(watched, event)

    def refresh_samples(self):
        """Restore project options and keep the selected sample when available."""
        window = self.window
        project = window.project_data
        combo = window.regionSample
        selected = combo.currentData()
        with (
            QtCore.QSignalBlocker(combo),
            QtCore.QSignalBlocker(window.regionRingWidth),
            QtCore.QSignalBlocker(window.regionCountClusters),
        ):
            combo.clear()
            for sample in project.samples.values():
                combo.addItem(sample.name, sample.sample_id)
            combo.setCurrentIndex(max(0, combo.findData(selected)) if combo.count() else -1)
            settings = project.region_measurement_settings
            window.regionRingWidth.setValue(settings.ring_width_px)
            window.regionCountClusters.setChecked(settings.count_clusters)
        self._sample_changed()

    def _sample_changed(self):
        self._refresh_annotations(invalidate=False)
        self.invalidate()

    def _refresh_annotations(self, *, invalidate=True):
        window = self.window
        project = window.project_data
        sample_id = window.regionSample.currentData()
        sample = project.samples.get(sample_id)
        combo = window.regionAnnotation
        selected = combo.currentData()
        with QtCore.QSignalBlocker(combo):
            combo.clear()
            combo.addItem("None", None)
            if sample is not None:
                for annotation in sample.region_annotations.values():
                    combo.addItem(annotation.name, f"tiff:{annotation.annotation_id}")
                history = project.segmentation_histories.get(sample_id)
                if history is not None:
                    for candidate in history.candidates.values():
                        if candidate is not history.reviewed:
                            combo.addItem(
                                f"Mask: {candidate.name or candidate.result.method_id}",
                                f"segmentation:{candidate.candidate_id}",
                            )
            combo.setCurrentIndex(max(0, combo.findData(selected)))
        combo.setEnabled(combo.count() > 1)
        if invalidate and combo.currentData() != selected:
            self.invalidate()

    def _settings_changed(self):
        window = self.window
        project = window.project_data
        previous_width = project.region_measurement_settings.ring_width_px
        settings = RegionMeasurementSettings(
            window.regionRingWidth.value(), window.regionCountClusters.isChecked()
        )
        project.region_measurement_settings = settings
        window.project_state_manager.project_changed()
        self.invalidate()
        if settings.ring_width_px != previous_width:
            window.regionRingWidthChanged.emit()

    def _segmentation_changed(self):
        self._refresh_annotations(invalidate=False)
        inputs = self.worker.inputs if self.worker is not None else self.inputs
        if inputs is None:
            # A previously missing reviewed mask may now be available.
            self.invalidate()
            return
        project = self.window.project_data
        history = project.segmentation_histories.get(inputs.reference.sample_id)
        reviewed = None if history is None else history.reviewed
        annotation_ref = inputs.annotation_reference
        if not inputs.reference.matches(reviewed) or (
            annotation_ref is not None
            and not project.segmentation_reference_is_current(
                annotation_ref, annotation_ref.candidate_id
            )
        ):
            self.invalidate()

    def _clustering_changed(self):
        if self.window.regionCountClusters.isChecked():
            self.invalidate()

    def invalidate(self):
        """Clear stale measurements and discard any worker output in flight."""
        self.inputs = None
        self.element_keys = None
        self.table.set_table(None)
        if self.worker is not None:
            self.worker.cancelled = True
            self.worker.requestInterruption()
        window = self.window
        window.regionMeasurementStatus.clear()
        window.regionExport.setEnabled(False)
        self._pending = window.regionSample.currentData() is not None
        self._measure_if_visible()

    def shutdown(self):
        """Finish any reads before the project closes its sources."""
        self._pending = False
        if self.worker is not None:
            self.worker.cancelled = True
            self.worker.requestInterruption()
            self.worker.wait()

    def _measure_if_visible(self):
        """Start only the latest requested measurement when the tab needs it."""
        window = self.window
        if (
            not self._pending
            or self.worker is not None
            or window.tabWidget.currentWidget() is not window.correlationsTab
            or window.correlationModes.currentWidget() is not window.regionMeasurementsTab
        ):
            return
        self._pending = False
        project = window.project_data
        try:
            sample = project.samples[window.regionSample.currentData()]
            history = project.segmentation_histories.get(sample.sample_id)
            candidate = None if history is None else history.reviewed
            if candidate is None:
                raise ValueError("Mark a segmentation as reviewed for this sample first.")
            reference = project.segmentation_reference(sample.sample_id, candidate.candidate_id)
            nuclei = project.resolve_segmentation_reference(reference)
            annotation_labels = annotation_reference = None
            annotation_id = annotation_name = ""
            selection = window.regionAnnotation.currentData()
            if selection is not None:
                kind, annotation_id = selection.split(":", 1)
                if kind == "tiff":
                    annotation = sample.region_annotations[annotation_id]
                    annotation_name, annotation_labels = annotation.name, annotation.labels
                else:
                    annotation_reference = project.segmentation_reference(
                        sample.sample_id, annotation_id
                    )
                    annotation_labels = project.resolve_segmentation_reference(annotation_reference)
                    saved_mask = history.candidates[annotation_id]
                    annotation_name = saved_mask.name or saved_mask.result.method_id
            channels = sorted(
                sample.effective_channels(project.project_channels).values(),
                key=lambda channel: (channel.name.casefold(), channel.key.casefold()),
            )
            if not channels:
                raise ValueError("Select at least one element map for this sample.")
            unavailable = [channel.name for channel in channels if not channel.available]
            if unavailable:
                raise ValueError(f"Element maps unavailable for {', '.join(unavailable)}.")
            keys = tuple(channel.key for channel in channels)
            refs = tuple(channel.ref for channel in channels)
            names = tuple(channel.name for channel in channels)
            sources = tuple(sample.channels[key].data_source for key in keys)
            settings = project.region_measurement_settings
            clusters = (None,) * len(keys)
            method = options = ""
            if settings.count_clusters:
                result = project.clustering_result(
                    sample.sample_id, project.analysis_clustering_method
                )
                if result is None:
                    raise ValueError("Run the clustering method selected for analysis first.")
                by_ref = result.label_maps()
                clusters = tuple(by_ref.get(ref) for ref in refs)
                missing = [name for name, mask in zip(names, clusters, strict=True) if mask is None]
                if missing:
                    raise ValueError(f"Cluster masks missing for {', '.join(missing)}.")
                method = result.method_id
                options = dumps(asdict(result.parameters), sort_keys=True)
        except (ValueError, KeyError) as error:
            window.regionMeasurementStatus.setText(str(error))
            return
        inputs = _RegionInput(
            reference,
            sample.name,
            settings,
            project.abundance_units,
            keys,
            names,
            refs,
            method,
            options,
            annotation_id,
            annotation_name,
            annotation_reference,
        )
        self.worker = _RegionWorker(inputs, nuclei, sources, clusters, annotation_labels, self)
        window.regionMeasurementStatus.setText("Measuring regions…")
        self.worker.finished.connect(self._finished)
        self.worker.start()

    @QtCore.Slot()
    def _finished(self):
        worker = self.worker
        self.worker = None
        worker.deleteLater()
        window = self.window
        if worker.cancelled:
            self._measure_if_visible()
            return
        if worker.error is not None:
            window.regionMeasurementStatus.setText(worker.error)
            return
        self.inputs = worker.inputs
        table = worker.table.copy(deep=False)
        self.element_keys = table["Element"]
        table["Element"] = table["Element"].map(
            dict(zip(self.inputs.keys, self.inputs.names, strict=True))
        )
        self.table.set_table(table)
        fit_table_columns(window.regionMeasurementsTable)
        window.regionExport.setEnabled(True)
        nuclei = table["Nucleus ID"].nunique()
        window.regionMeasurementStatus.setText(
            f"{nuclei:,} nuclei · {len(self.inputs.keys)} elements · {self.inputs.units}"
        )

    def export(self):
        """Write measurement data with the exact source identities and analysis parameters."""
        if self.inputs is None:
            return
        inputs = self.inputs
        table = self.table.table
        window = self.window
        directory = window.project_manager.default_export_directory()
        if directory is None:
            return
        filename = window.askFileName(
            "Export region measurements",
            filter="CSV file (*.csv)",
            settingname=EXPORT_DIRECTORY_SETTING,
            directory=directory,
            save=True,
            defaultfilename="region-measurements.csv",
        )
        if not filename or self.inputs is not inputs:
            return
        reference = inputs.reference
        # The measurement table is ordered by stable element keys, even when names coincide.
        keys = self.element_keys
        refs = dict(zip(inputs.keys, inputs.refs, strict=True))
        records = table.assign(
            element_key=keys,
            source_id=keys.map(lambda key: refs[key].source_id),
            source_item=keys.map(lambda key: refs[key].item_id),
            sample_id=reference.sample_id,
            sample=inputs.sample_name,
            segmentation_id=reference.candidate_id,
            segmentation_revision=reference.revision_id,
            nuclei_expansion_px=reference.postprocessing.expansion,
            nuclei_minimum_area_px=reference.postprocessing.minimum_area,
            ring_width_px=inputs.settings.ring_width_px,
            abundance_units=inputs.units,
            clustering_method=inputs.clustering_method,
            clustering_options=inputs.clustering_options,
        )
        if inputs.annotation_id:
            annotation_ref = inputs.annotation_reference
            records = records.assign(
                annotation_id=inputs.annotation_id,
                annotation_name=inputs.annotation_name,
                annotation_source="tiff" if annotation_ref is None else "segmentation",
                annotation_reference=(
                    ""
                    if annotation_ref is None
                    else dumps(annotation_ref.to_json(), sort_keys=True)
                ),
            )
        path = Path(filename)
        try:
            with publish_file(path, prefix=".region-measurements-") as staging:
                records.to_csv(staging, index=False)
        except (OSError, ValueError) as error:
            window.show_error("Exporting region measurements failed", str(error))
