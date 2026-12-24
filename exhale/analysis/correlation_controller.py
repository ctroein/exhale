"""Controller for correlation calculation, caching, and result presentation."""

from __future__ import annotations

from concurrent.futures import CancelledError
from dataclasses import dataclass, replace
from functools import partial
from math import ceil, log10
from time import monotonic

import numpy as np
from qtpy import QtCore, QtWidgets

from ..data.plotsettings import (
    CLUSTER_DISTANCES,
    ELEMENT_CORRELATIONS,
    ELEMENT_SCATTER,
    SAMPLE_SIMILARITIES,
    CorrelationMethod,
    CorrelationRegion,
)
from ..data.segmentationref import SegmentationReference
from ..project.projectmanager import EXPORT_DIRECTORY_SETTING
from .cluster_distances import cluster_distance_matrix, random_placement_statistics
from .correlations import (
    CorrelationMatrix,
    SampleSimilarityMatrix,
    block_shuffle_test,
    correlation_matrix,
    manders_matrix,
    restrict_to_region,
)
from .correlations import sample_similarity_matrix as calculate_sample_similarities
from .correlationwidgets import CorrelationMatrixView, CorrelationPlotWidget
from .matrix_export_dialog import MatrixExportDialog, export_chart_dialog
from .matrixpdf import export_matrix_pdf, export_matrix_png, export_matrix_svg
from .matrixplots import SEQUENTIAL_MATRIX_PALETTES, correlation_matrix_spec, distance_matrix_spec
from .scatter import point_layer, prepare_scatter

_ElementKey = tuple[str, tuple[str, ...], CorrelationMethod, bool, CorrelationRegion]


@dataclass(frozen=True)
class _ElementCacheEntry:
    signature: tuple
    result: CorrelationMatrix


@dataclass(frozen=True)
class _ElementRequest:
    """Capture a sample's map identities and readers for background calculation."""

    cache_key: _ElementKey
    signature: tuple
    sources: tuple
    names: tuple[str, ...]
    show_errors: bool
    cluster_labels: tuple = ()
    nuclei_labels: np.ndarray | None = None
    segmentation_reference: SegmentationReference | None = None


def _region_sources(project, sample, channels, region, *, need_clusters=False):
    """Capture the same selected-channel union or reviewed mask for both views."""
    cluster_labels = ()
    reference = nuclei_labels = None
    if need_clusters or region is CorrelationRegion.CLUSTER_UNION:
        result = project.clustering_result(sample.sample_id, project.analysis_clustering_method)
        labels_by_ref = {} if result is None else result.label_maps()
        cluster_labels = tuple(labels_by_ref.get(channel.ref) for channel in channels)
        missing = [
            channel.name
            for channel, source in zip(channels, cluster_labels, strict=True)
            if source is None
        ]
        if missing:
            raise ValueError(
                f"Missing cluster masks for {', '.join(missing)}. "
                "Run the clustering method selected for analysis."
            )
    if region is CorrelationRegion.REVIEWED_NUCLEI:
        history = project.segmentation_histories.get(sample.sample_id)
        reviewed = None if history is None else history.reviewed
        if reviewed is None:
            raise ValueError("Mark a segmentation as reviewed first.")
        reference = project.segmentation_reference(sample.sample_id, reviewed.candidate_id)
        nuclei_labels = project.resolve_segmentation_reference(reference)
    return cluster_labels, reference, nuclei_labels


def _region_mask(region, cluster_labels, nuclei_labels):
    """Build the spatial selection in the calculation worker."""
    if region is CorrelationRegion.FULL_MAP:
        return None
    if region is CorrelationRegion.REVIEWED_NUCLEI:
        return nuclei_labels > 0
    mask = np.zeros(cluster_labels[0].shape, dtype=bool)
    for labels in cluster_labels:
        if labels.shape != mask.shape:
            raise ValueError("Cluster masks have different dimensions.")
        mask |= labels > 0
    return mask


class _ElementCorrelationWorker(QtCore.QThread):
    """Read captured element maps and compute the requested matrix."""

    def __init__(self, request: _ElementRequest, parent):
        super().__init__(parent)
        self.request = request
        self.result = None
        self.error = None

    def run(self):
        arrays = []
        _, keys, method, use_masks, region = self.request.cache_key
        try:
            for source in self.request.sources:
                if self.isInterruptionRequested():
                    return
                arrays.append(source > 0 if use_masks else source.array())
            if use_masks and any(array.shape != arrays[0].shape for array in arrays):
                raise ValueError("Cluster masks have different dimensions.")
            region_mask = _region_mask(
                region, self.request.cluster_labels, self.request.nuclei_labels
            )
            names = self.request.names
            options = dict(region_mask=region_mask, cancelled=self.isInterruptionRequested)
            result = (
                manders_matrix(tuple(arrays), self.request.cluster_labels, names, keys, **options)
                if method is CorrelationMethod.MANDERS
                else correlation_matrix(tuple(arrays), names, keys, method=method, **options)
            )
            self.result = replace(
                result,
                cluster_masks=use_masks,
                region=region,
                segmentation_reference=self.request.segmentation_reference,
            )
        except CancelledError:
            return
        except Exception as error:
            self.error = str(error)


class _BlockShuffleWorker(QtCore.QThread):
    """Run a block-shuffle test on the captured scatter pair."""

    def __init__(self, sources, block_size, parent):
        super().__init__(parent)
        self.sources = sources
        self.block_size = block_size
        self.result = None
        self.error = None
        self.cancelled = False

    def run(self):
        try:
            self.result = block_shuffle_test(
                *(source.array() for source in self.sources),
                self.block_size,
                cancelled=self.isInterruptionRequested,
            )
        except CancelledError:
            return
        except Exception as error:
            self.error = str(error)


class _NullWorker(QtCore.QThread):
    """Compute null statistics from private array snapshots without accessing Qt widgets."""

    completed = QtCore.Signal(object, object, object)
    progress = QtCore.Signal(object, int, int)

    def __init__(self, signature, counts, masks, observed, parent):
        super().__init__(parent)
        self.signature = signature
        self.progress_counts = (0, 1000)
        self._last_progress_time = float("-inf")
        self.counts = np.array(counts, copy=True)
        self.observed = np.array(observed, copy=True)
        self.masks = tuple(np.array(mask, copy=True) for mask in masks)
        for array in (self.counts, self.observed, *self.masks):
            array.setflags(write=False)

    def _report_progress(self, completed: int, total: int) -> None:
        """Keep current progress and send at most four UI updates per second."""
        self.progress_counts = (completed, total)
        now = monotonic()
        if now - self._last_progress_time >= 0.25:
            self._last_progress_time = now
            self.progress.emit(self.signature, completed, total)

    def run(self):
        try:
            result = random_placement_statistics(
                self.counts,
                self.masks,
                observed=self.observed,
                cancelled=self.isInterruptionRequested,
                progress=self._report_progress,
            )
        except CancelledError:
            return
        except Exception as error:
            self.completed.emit(self.signature, None, str(error))
        else:
            self.completed.emit(self.signature, result, None)


class _SimilarityWorker(QtCore.QThread):
    """Compute missing fingerprints from captured map sources."""

    def __init__(self, inputs, keys, parent):
        super().__init__(parent)
        self.inputs = inputs
        self.keys = keys
        self.entries = {}
        self.result = None
        self.error = None
        self.cancelled = False

    def run(self):
        matrices = []
        try:
            for sample_id, _, signature, sources, cached in self.inputs:
                if self.isInterruptionRequested():
                    return
                if cached is None:
                    result = correlation_matrix(
                        tuple(source.array() for source in sources),
                        tuple(item[2] for item in signature),
                        self.keys,
                    )
                    cached = _ElementCacheEntry(signature, result)
                    self.entries[
                        sample_id,
                        self.keys,
                        CorrelationMethod.PEARSON,
                        False,
                        CorrelationRegion.FULL_MAP,
                    ] = cached
                matrices.append(cached.result)
            if not self.isInterruptionRequested():
                self.result = calculate_sample_similarities(
                    matrices,
                    tuple(item[1] for item in self.inputs),
                    tuple(item[0] for item in self.inputs),
                )
        except Exception as error:
            self.error = str(error)


class CorrelationController(QtCore.QObject):
    """Own the independent relationship analyses and their session caches."""

    SAMPLE_ID_ROLE = QtCore.Qt.UserRole
    _scatter_ready = QtCore.Signal(int, object, object, object)

    def __init__(self, window):
        super().__init__(window)
        self.window = window
        self._element_cache: dict[_ElementKey, _ElementCacheEntry] = {}
        self._element_worker = None
        self._element_request = None
        self._block_worker = None
        self._similarity_cache: dict[tuple, SampleSimilarityMatrix] = {}
        self._similarity_worker = None
        self._similarity_request = None
        self._similarity_running = None
        self._distance_cache: dict[tuple, object] = {}
        self._null_cache: dict[tuple, object] = {}
        self._null_workers = {}
        self._distance_request = None
        self._distance_generation = 0
        self.element_matrix = CorrelationMatrixView(
            window.elementCorrelationPlotHost,
            window.showElementCorrelationValues,
            window.elementCorrelationDecimals,
            window.elementCorrelationDecimalsLabel,
            window.elementCorrelationCellBorders,
            window.copyElementCorrelationTable,
            window.elementCorrelationPalette,
            window.project_data.matrix_plot_settings[ELEMENT_CORRELATIONS],
            export_button=window.saveElementCorrelationPlot,
            spec_factory=self._element_spec,
        )
        self.scatter_plot = self._install_plot(window.elementScatterPlotHost)
        self.scatter_plot.install_controls(window.saveElementScatterPlot)
        self._scatter_pool = QtCore.QThreadPool(self)
        self._scatter_pool.setMaxThreadCount(1)
        self._scatter_generation = 0
        self._scatter_result = None
        self._scatter_ready.connect(self._display_scatter)
        view = self.scatter_plot.scatter_plot.getViewBox()
        view.sigRangeChanged.connect(self._render_points)
        view.sigResized.connect(self._render_points)
        window.elementScatterTrend.toggled.connect(self._update_trend)
        window.saveElementScatterPlot.setEnabled(False)
        self.similarity_matrix = CorrelationMatrixView(
            window.sampleSimilarityPlotHost,
            window.showSampleSimilarityValues,
            window.sampleSimilarityDecimals,
            window.sampleSimilarityDecimalsLabel,
            window.sampleSimilarityCellBorders,
            window.copySampleSimilarityTable,
            window.sampleSimilarityPalette,
            window.project_data.matrix_plot_settings[SAMPLE_SIMILARITIES],
            export_button=window.saveSampleSimilarityPlot,
        )
        self.distance_matrix = CorrelationMatrixView(
            window.clusterDistancePlotHost,
            window.showClusterDistanceValues,
            window.clusterDistanceDecimals,
            window.clusterDistanceDecimalsLabel,
            window.clusterDistanceCellBorders,
            window.copyClusterDistanceTable,
            window.clusterDistancePalette,
            window.project_data.matrix_plot_settings[CLUSTER_DISTANCES],
            export_button=window.saveClusterDistancePlot,
            palettes=SEQUENTIAL_MATRIX_PALETTES,
            spec_factory=self._distance_spec,
        )

        self._similarity_placeholder = QtWidgets.QLabel(
            "Computing sample similarities…", window.sampleSimilarityPlotHost
        )
        self._similarity_placeholder.setAlignment(QtCore.Qt.AlignCenter)
        window.sampleSimilarityPlotHost.layout().addWidget(self._similarity_placeholder)
        self._similarity_placeholder.hide()

        self._distance_placeholder = QtWidgets.QLabel(
            "Computing random-placement statistics…", window.clusterDistancePlotHost
        )
        self._distance_placeholder.setAlignment(QtCore.Qt.AlignCenter)
        window.clusterDistancePlotHost.layout().addWidget(self._distance_placeholder)
        self._distance_placeholder.hide()

        excluded_header = window.sampleSimilarityExcluded.header()
        excluded_header.setSectionResizeMode(0, QtWidgets.QHeaderView.Stretch)
        excluded_header.setSectionResizeMode(1, QtWidgets.QHeaderView.ResizeToContents)

    @staticmethod
    def _install_plot(host):
        plot = CorrelationPlotWidget(host)
        plot_layout = QtWidgets.QVBoxLayout(host)
        plot_layout.setContentsMargins(0, 0, 0, 0)
        plot_layout.addWidget(plot)
        return plot

    def setup(self) -> None:
        window = self.window
        window.calculateSampleSimilarities.hide()
        window.correlationModes.currentChanged.connect(self._analysis_tab_changed)
        window.tabWidget.currentChanged.connect(self._main_tab_changed)
        window.elementCorrelationSample.currentIndexChanged.connect(self._element_sample_changed)
        selector = window.elementCorrelationMethod
        selector.addItem("Pearson", CorrelationMethod.PEARSON.value)
        selector.addItem("Spearman", CorrelationMethod.SPEARMAN.value)
        selector.addItem("Split", CorrelationMethod.SPLIT.value)
        selector.addItem("Manders", CorrelationMethod.MANDERS.value)
        for region in CorrelationRegion:
            window.elementCorrelationRegion.addItem(region.label, region.value)
            window.elementScatterRegion.addItem(region.label, region.value)
        window.elementScatterRegion.currentIndexChanged.connect(self._scatter_region_changed)
        window.elementCorrelationRegion.currentIndexChanged.connect(self._element_options_changed)
        window.elementScatterBlockTest.clicked.connect(self._start_block_shuffle)
        for combo in (window.elementScatterSample, window.elementScatterX, window.elementScatterY):
            combo.currentIndexChanged.connect(self._cancel_block_shuffle)
        window.elementScatterBlockSize.valueChanged.connect(self._cancel_block_shuffle)
        selector.currentIndexChanged.connect(self._element_options_changed)
        window.elementCorrelationMasks.toggled.connect(self._element_options_changed)
        window.elementScatterSample.currentIndexChanged.connect(self._scatter_sample_changed)
        window.clusterDistanceSample.currentIndexChanged.connect(self._distance_sample_changed)
        window.clusterDistanceMinimum.valueChanged.connect(self._distance_options_changed)
        window.showClusterDistanceValues.toggled.connect(self._distance_options_changed)
        window.clusterDistanceValue.currentIndexChanged.connect(self._distance_presentation_changed)
        window.clusterDistanceRadius.valueChanged.connect(self._distance_presentation_changed)
        window.clusterDistanceSecondary.toggled.connect(self._distance_presentation_changed)
        window.elementScatterX.currentIndexChanged.connect(self._update_scatter)
        window.elementScatterY.currentIndexChanged.connect(self._update_scatter)
        window.elementScatterPresentation.currentIndexChanged.connect(
            self._scatter_presentation_changed
        )
        window.elementScatterBins.valueChanged.connect(self._update_scatter)
        window.sampleSimilaritySamples.itemSelectionChanged.connect(self._sample_selection_changed)
        window.sampleSimilarityCohort.setEnabled(False)
        window.sampleSimilarityCohort.clicked.connect(self._open_cohort)
        window.saveElementCorrelationPlot.clicked.connect(self._export_element_matrix)
        window.saveElementScatterPlot.clicked.connect(self._export_scatter)
        window.saveSampleSimilarityPlot.clicked.connect(
            partial(
                self.export_matrix,
                self.similarity_matrix,
                SAMPLE_SIMILARITIES,
                "sample-similarities.pdf",
            )
        )
        window.saveClusterDistancePlot.clicked.connect(
            partial(
                self.export_matrix,
                self.distance_matrix,
                CLUSTER_DISTANCES,
                "cluster-distances.pdf",
            )
        )
        self.element_matrix.pairActivated.connect(self._show_pair)
        window.channelsChanged.connect(self.refresh_samples)
        window.clusteringResultsChanged.connect(self._clustering_results_changed)
        window.segmentationResultsChanged.connect(self._segmentation_region_changed)
        self._scatter_presentation_changed(update=False)
        self.refresh_samples()

    def clear_project(self) -> None:
        self._cancel_element_calculation()
        self._element_cache.clear()
        self._cancel_similarity()
        self._similarity_cache.clear()
        self._cancel_null_workers()
        self._distance_cache.clear()
        self._null_cache.clear()
        self.element_matrix.set_result(None)
        self.similarity_matrix.set_result(None)
        self.window.sampleSimilarityCohort.setEnabled(False)
        self.distance_matrix.set_result(None)
        self.element_matrix.reload_settings()
        self.similarity_matrix.reload_settings()
        self.distance_matrix.reload_settings()
        self.scatter_plot.clear_scatter()
        self.window.elementCorrelationStatus.clear()
        self.window.elementScatterStatus.clear()
        self.window.sampleSimilarityStatus.clear()
        self.window.clusterDistanceStatus.clear()
        self.refresh_samples()

    def reload_appearance(self) -> None:
        self.element_matrix.reload_appearance()
        self.scatter_plot.reload_appearance()
        self.similarity_matrix.reload_appearance()
        self.distance_matrix.reload_appearance()

    def refresh_samples(self) -> None:
        """Refresh each analysis' sample choices without coupling their selections."""
        window = self.window
        self._cancel_block_shuffle()
        self._reset_scatter()
        self.element_matrix.reload_settings()
        self.similarity_matrix.reload_settings()
        self.distance_matrix.reload_settings()
        element_settings = window.project_data.matrix_plot_settings[ELEMENT_CORRELATIONS]
        with (
            QtCore.QSignalBlocker(window.elementCorrelationMethod),
            QtCore.QSignalBlocker(window.elementCorrelationRegion),
        ):
            selector = window.elementCorrelationMethod
            selector.setCurrentIndex(selector.findData(element_settings.correlation_method.value))
            selector = window.elementCorrelationRegion
            selector.setCurrentIndex(selector.findData(element_settings.correlation_region.value))
            self._sync_mask_input(element_settings)
        with QtCore.QSignalBlocker(window.elementScatterRegion):
            region = window.project_data.matrix_plot_settings[ELEMENT_SCATTER].correlation_region
            window.elementScatterRegion.setCurrentIndex(
                window.elementScatterRegion.findData(region.value)
            )
        self._sync_block_test()
        distance_settings = window.project_data.matrix_plot_settings[CLUSTER_DISTANCES]
        with (
            QtCore.QSignalBlocker(window.clusterDistanceValue),
            QtCore.QSignalBlocker(window.clusterDistanceRadius),
            QtCore.QSignalBlocker(window.clusterDistanceSecondary),
        ):
            units = window.project_data.image_defaults.resolution[1]
            window.clusterDistanceValue.setItemText(0, f"Physical distance ({units})")
            window.clusterDistanceValue.setCurrentIndex(
                4
                if distance_settings.distance_coincidence
                else 3
                if distance_settings.distance_percentile
                else 2
                if distance_settings.normalize_to_random
                else int(distance_settings.distance_pixels)
            )
            window.clusterDistanceSecondary.setChecked(
                distance_settings.distance_secondary == "observed"
            )
            window.clusterDistanceRadius.setValue(distance_settings.coincidence_radius_px)
        self._update_distance_controls(distance_settings)
        selected_element_sample = window.elementCorrelationSample.currentData()
        selected_scatter_sample = window.elementScatterSample.currentData()
        selected_distance_sample = window.clusterDistanceSample.currentData()
        selected_similarity_ids = {
            item.data(0, self.SAMPLE_ID_ROLE)
            for item in window.sampleSimilaritySamples.selectedItems()
        }
        had_similarity_items = window.sampleSimilaritySamples.topLevelItemCount() > 0
        samples = list(window.project_data.samples.values())

        for combo, selected in (
            (window.elementCorrelationSample, selected_element_sample),
            (window.elementScatterSample, selected_scatter_sample),
            (window.clusterDistanceSample, selected_distance_sample),
        ):
            with QtCore.QSignalBlocker(combo):
                combo.clear()
                for sample in samples:
                    combo.addItem(sample.name, sample.sample_id)
                index = combo.findData(selected)
                combo.setCurrentIndex(index if index >= 0 else (0 if samples else -1))

        with QtCore.QSignalBlocker(window.sampleSimilaritySamples):
            window.sampleSimilaritySamples.clear()
            for sample in samples:
                item = QtWidgets.QTreeWidgetItem(window.sampleSimilaritySamples, [sample.name])
                item.setData(0, self.SAMPLE_ID_ROLE, sample.sample_id)
                item.setSelected(
                    sample.sample_id in selected_similarity_ids or not had_similarity_items
                )
        self._sample_selection_changed(recalculate=False)
        self._refresh_scatter_elements()
        if not (
            self._correlations_visible()
            and window.correlationModes.currentWidget() is window.elementCorrelationTab
        ):
            self._cancel_element_calculation()
        self._update_current_if_visible()

    def _correlations_visible(self) -> bool:
        return self.window.tabWidget.currentWidget() is self.window.correlationsTab

    def _main_tab_changed(self) -> None:
        self._update_current_if_visible()

    def _update_current_if_visible(self) -> None:
        if self._correlations_visible():
            self._analysis_tab_changed()

    def _analysis_tab_changed(self) -> None:
        if not self._correlations_visible():
            return
        current = self.window.correlationModes.currentWidget()
        if current is self.window.elementCorrelationTab:
            self.calculate_elements(show_errors=False)
        elif current is self.window.elementScatterTab:
            self._update_scatter()
        elif current is self.window.sampleSimilarityTab:
            self.calculate_samples(show_errors=False)
        elif current is self.window.clusterDistanceTab:
            self.calculate_distances(show_errors=False)

    def _element_sample_changed(self) -> None:
        if (
            self._correlations_visible()
            and self.window.correlationModes.currentWidget() is self.window.elementCorrelationTab
        ):
            self.calculate_elements(show_errors=False)

    def _element_options_changed(self) -> None:
        window = self.window
        selector = window.elementCorrelationMethod
        settings = self.window.project_data.matrix_plot_settings[ELEMENT_CORRELATIONS]
        settings.correlation_method = CorrelationMethod(selector.currentData())
        settings.correlation_region = CorrelationRegion(
            window.elementCorrelationRegion.currentData()
        )
        if self.sender() is window.elementCorrelationMasks:
            settings.correlation_masks = window.elementCorrelationMasks.isChecked()
        self._sync_mask_input(settings)
        self.window.project_state_manager.project_changed()
        self._element_sample_changed()

    def _sync_mask_input(self, settings):
        checkbox = self.window.elementCorrelationMasks
        supported = settings.correlation_method is not CorrelationMethod.MANDERS
        with QtCore.QSignalBlocker(checkbox):
            checkbox.setChecked(supported and settings.correlation_masks)
        checkbox.setEnabled(supported)

    def _segmentation_region_changed(self):
        settings = self.window.project_data.matrix_plot_settings[ELEMENT_CORRELATIONS]
        if settings.correlation_region is CorrelationRegion.REVIEWED_NUCLEI:
            self._element_sample_changed()

        if self._scatter_region() is CorrelationRegion.REVIEWED_NUCLEI:
            self._update_scatter()

    def _scatter_region(self):
        return CorrelationRegion(self.window.elementScatterRegion.currentData())

    def _sync_block_test(self):
        full = self._scatter_region() is CorrelationRegion.FULL_MAP
        self.window.elementScatterBlockTest.setEnabled(full and self._block_worker is None)
        self.window.elementScatterBlockSize.setEnabled(full)

    def _scatter_region_changed(self):
        self._cancel_block_shuffle()
        self._sync_block_test()
        settings = self.window.project_data.matrix_plot_settings[ELEMENT_SCATTER]
        settings.correlation_region = self._scatter_region()
        self.window.project_state_manager.project_changed()
        self._update_scatter()

    def _scatter_sample_changed(self) -> None:
        self._refresh_scatter_elements()
        if self._correlations_visible():
            self._update_scatter()

    def _distance_sample_changed(self) -> None:
        if (
            self._correlations_visible()
            and self.window.correlationModes.currentWidget() is self.window.clusterDistanceTab
        ):
            self.calculate_distances(show_errors=False)

    def _clustering_results_changed(self) -> None:
        if self._scatter_region() is CorrelationRegion.CLUSTER_UNION:
            self._update_scatter()
        self._element_cache = {
            key: entry
            for key, entry in self._element_cache.items()
            if not (
                key[3]
                or key[2] is CorrelationMethod.MANDERS
                or key[4] is CorrelationRegion.CLUSTER_UNION
            )
        }
        settings = self.window.project_data.matrix_plot_settings[ELEMENT_CORRELATIONS]
        if (
            settings.correlation_masks
            or settings.correlation_method is CorrelationMethod.MANDERS
            or settings.correlation_region is CorrelationRegion.CLUSTER_UNION
        ):
            self._cancel_element_calculation()
            self.element_matrix.set_result(None)
            self._element_sample_changed()
        self._cancel_null_workers()
        self._distance_cache.clear()
        self._null_cache.clear()
        if (
            self._correlations_visible()
            and self.window.correlationModes.currentWidget() is self.window.clusterDistanceTab
        ):
            self.calculate_distances(show_errors=False)

    def _distance_options_changed(self) -> None:
        if (
            self._correlations_visible()
            and self.window.correlationModes.currentWidget() is self.window.clusterDistanceTab
        ):
            self.calculate_distances(show_errors=False)

    def _distance_presentation_changed(self) -> None:
        settings = self.window.project_data.matrix_plot_settings[CLUSTER_DISTANCES]
        mode = self.window.clusterDistanceValue.currentIndex()
        settings.distance_pixels = mode == 1
        settings.normalize_to_random = mode == 2
        settings.distance_percentile = mode == 3
        settings.distance_coincidence = mode == 4
        settings.coincidence_radius_px = self.window.clusterDistanceRadius.value()
        self._update_distance_controls(settings)
        settings.distance_secondary = (
            "observed" if self.window.clusterDistanceSecondary.isChecked() else "none"
        )
        settings.show_secondary = settings.distance_secondary != "none"
        self._distance_options_changed()

    def _update_distance_controls(self, settings):
        self.window.clusterDistanceRadiusLabel.setVisible(settings.distance_coincidence)
        self.window.clusterDistanceRadius.setVisible(settings.distance_coincidence)
        help_view = self.window.clusterDistanceHelp
        parts = ["directionHelp"]
        if settings.distance_coincidence:
            parts.append("coincidenceHelp")
        elif settings.normalize_to_random or settings.distance_percentile:
            parts.extend(
                ("nullHelp", "percentileHelp" if settings.distance_percentile else "normalizedHelp")
            )
        else:
            parts.append("distanceHelp")
        text = "\n\n".join(help_view.property(name) for name in parts)
        if help_view.toPlainText() != text:
            help_view.setPlainText(text)

    def _distance_spec(self, values, labels, **options):
        settings = self.window.project_data.matrix_plot_settings[CLUSTER_DISTANCES]
        result = self.distance_matrix.result
        options["show_secondary"] = settings.distance_secondary != "none"
        spec = distance_matrix_spec(
            values,
            labels,
            units=(
                result.units
                if result is not None
                else self.window.project_data.image_defaults.resolution[1]
            ),
            standard_deviations=None if result is None else result.standard_deviations,
            normalized=bool(result is not None and result.normalized),
            **options,
        )
        if result is not None and result.coincidence_radius_px is not None:
            return replace(
                spec,
                levels=(0.0, 100.0),
                color_bar_label=result.coincidence_label,
                secondary_values=None,
                show_secondary=False,
            )
        if result is not None and result.percentile:
            return replace(
                spec,
                levels=(0.0, 100.0),
                color_bar_label="Null-model percentile (%)",
                decimals=max(0, ceil(log10(result.simulations)) - 2),
                secondary_values=None,
                show_secondary=False,
            )
        return spec

    def _cancel_null_workers(self) -> None:
        """Invalidate pending results and request cooperative cancellation."""
        self._distance_generation += 1
        self._distance_request = None
        for worker in self._null_workers.values():
            worker.requestInterruption()
        self.window.clusterDistancePlotHost.unsetCursor()
        self._distance_placeholder.hide()
        self.distance_matrix.plot.show()

    def shutdown(self) -> None:
        """Stop workers before destroying their Qt owners."""
        self._reset_scatter()
        self._scatter_pool.waitForDone()
        self._cancel_element_calculation()
        if self._element_worker is not None:
            self._element_worker.wait()
        if self._block_worker is not None:
            self._cancel_block_shuffle()
            self._block_worker.wait()
        self._cancel_similarity()
        if self._similarity_worker is not None:
            self._similarity_worker.wait()
        self._cancel_null_workers()
        for worker in tuple(self._null_workers.values()):
            worker.wait()

    def _null_progress(self, signature, completed: int, total: int) -> None:
        """Update the placeholder only for the currently requested calculation."""
        if signature[0] != self._distance_generation or signature != self._distance_request:
            return
        self._distance_placeholder.setText(
            f"Computing random-placement statistics…\n{completed:,} / {total:,}"
        )

    def _null_completed(self, signature, result, error) -> None:
        """Use a worker result only if its project generation and request still match.

        A completed calculation may still be cached when another distance view
        has since been requested within the same project generation.
        """
        if signature[0] != self._distance_generation:
            return
        if result is not None:
            self._null_cache[signature] = result
        if signature != self._distance_request:
            return
        self.window.clusterDistancePlotHost.unsetCursor()
        if error is not None:
            self._distance_calculation_failed(error, False)
        else:
            self.calculate_distances(show_errors=False)

    def _null_finished(self) -> None:
        worker = self.sender()
        self._null_workers.pop(worker.signature, None)
        worker.deleteLater()

    def calculate_distances(self, *, show_errors=True) -> None:
        """Show cached distances, starting null calculations asynchronously when needed."""
        self._distance_request = None
        self.window.clusterDistancePlotHost.unsetCursor()
        self._distance_placeholder.hide()
        self.distance_matrix.plot.show()
        sample_id = self.window.clusterDistanceSample.currentData()
        result = self.window.project_data.clustering_result(
            sample_id, self.window.project_data.analysis_clustering_method
        )
        if result is None:
            self._distance_calculation_failed(
                "Run element clustering for the selected sample first.", show_errors
            )
            return
        resolution, units = self.window.project_data.image_defaults.resolution
        self.window.clusterDistanceValue.setItemText(0, f"Physical distance ({units})")
        channels = tuple(result.xrf_sample.elements.values())
        keys = tuple(str(ref) for ref in result.element_refs)
        signature = (self._distance_generation, sample_id, id(result.xrf_sample), keys)
        settings = self.window.project_data.matrix_plot_settings[CLUSTER_DISTANCES]
        radius = settings.coincidence_radius_px if settings.distance_coincidence else None
        observed_key = signature if radius is None else (*signature, radius)
        try:
            observed = self._distance_cache.get(observed_key)
            if observed is None:
                observed = cluster_distance_matrix(
                    channels,
                    tuple(channel.name for channel in channels),
                    keys,
                    resolution=1.0,
                    units="px",
                    coincidence_radius_px=radius,
                )
                self._distance_cache[observed_key] = observed
            indices = np.flatnonzero(observed.counts >= self.window.clusterDistanceMinimum.value())
            if len(indices) < 2:
                self._distance_calculation_failed(
                    "At least two elements meet the cluster count minimum.", show_errors
                )
                return
            needs_null = radius is None and (
                settings.normalize_to_random or settings.distance_percentile
            )
            self.window.clusterDistanceSecondary.setEnabled(
                radius is None and not settings.distance_percentile
            )
            decimals_enabled = (
                not settings.distance_percentile
                and self.window.showClusterDistanceValues.isChecked()
            )
            with QtCore.QSignalBlocker(self.window.clusterDistanceDecimals):
                self.window.clusterDistanceDecimals.setValue(
                    1 if settings.distance_percentile else settings.decimals
                )
            self.window.clusterDistanceDecimals.setEnabled(decimals_enabled)
            self.window.clusterDistanceDecimalsLabel.setEnabled(decimals_enabled)
            null = self._null_cache.get(signature)
            if needs_null and null is None:
                self._distance_request = signature
                self.distance_matrix.set_result(None)
                self.distance_matrix.plot.hide()
                self._distance_placeholder.show()
                self.window.clusterDistanceStatus.setText("Computing random-placement statistics…")
                self.window.clusterDistancePlotHost.setCursor(QtCore.Qt.BusyCursor)
                if signature not in self._null_workers:
                    masks = tuple(
                        channel.cluster_labels
                        for channel in channels
                        if channel.cluster_labels is not None
                    )
                    worker = _NullWorker(
                        signature, observed.counts, masks, observed.values, self.window
                    )
                    worker.progress.connect(self._null_progress)
                    worker.completed.connect(self._null_completed)
                    worker.finished.connect(self._null_finished)
                    self._null_workers[signature] = worker
                    worker.start()
                self._null_progress(signature, *self._null_workers[signature].progress_counts)
                return
            scale = np.full(
                observed.values.shape,
                1.0 if radius is not None or settings.distance_pixels else float(resolution),
            )
            if radius is None and settings.normalize_to_random:
                scale = np.divide(
                    1.0,
                    null.means,
                    out=np.full_like(null.means, np.nan),
                    where=np.isfinite(null.means) & (null.means > 0),
                )
            spread = observed.standard_deviations
            selection = np.ix_(indices, indices)
            matrix = replace(
                observed,
                labels=tuple(channels[index].name for index in indices),
                keys=tuple(keys[index] for index in indices),
                counts=observed.counts[indices],
                values=(
                    null.percentiles
                    if radius is None and settings.distance_percentile
                    else observed.values * scale
                )[selection],
                variances=(np.square(spread * scale))[selection],
                standard_deviations=(spread * scale)[selection],
                units=""
                if settings.normalize_to_random
                else "px"
                if settings.distance_pixels
                else units,
                normalized=radius is None and settings.normalize_to_random,
                percentile=radius is None and settings.distance_percentile,
                simulations=0 if null is None else null.simulations,
                random_expectations=None if null is None else null.means[selection] * resolution,
            )
        except (RuntimeError, ValueError, KeyError) as error:
            self._distance_calculation_failed(str(error), show_errors)
            return
        self.distance_matrix.set_result(matrix)
        self.window.clusterDistanceStatus.setText(
            f"{len(indices)} elements; {np.count_nonzero(matrix.counts)} with detected clusters"
        )

    def _distance_calculation_failed(self, message: str, show_error: bool) -> None:
        self._distance_placeholder.hide()
        self.distance_matrix.plot.show()
        self.window.clusterDistancePlotHost.unsetCursor()
        self.distance_matrix.set_result(None)
        self.window.clusterDistanceStatus.setText(message)
        if show_error:
            self._show_input_error(message)

    def _scatter_presentation_changed(self, _index=None, *, update=True) -> None:
        density = self.window.elementScatterPresentation.currentIndex() == 1
        self.window.elementScatterBins.setEnabled(density)
        self.window.elementScatterBinsLabel.setEnabled(density)
        if update:
            self._update_scatter()

    def _refresh_scatter_elements(self) -> None:
        sample = self.window.project_data.samples.get(
            self.window.elementScatterSample.currentData()
        )
        channels = (
            sorted(
                self._effective_channels(sample).values(),
                key=lambda channel: (channel.name.casefold(), channel.key.casefold()),
            )
            if sample is not None
            else []
        )
        combos = (self.window.elementScatterX, self.window.elementScatterY)
        previous = tuple(combo.currentData() for combo in combos)
        for combo_index, combo in enumerate(combos):
            with QtCore.QSignalBlocker(combo):
                combo.clear()
                for channel in channels:
                    combo.addItem(channel.name, channel.key)
                index = combo.findData(previous[combo_index])
                if index < 0 and channels:
                    index = min(combo_index, len(channels) - 1)
                combo.setCurrentIndex(index)

    def _selected_similarity_samples(self):
        project_data = self.window.project_data
        return [
            project_data.samples[item.data(0, self.SAMPLE_ID_ROLE)]
            for item in self.window.sampleSimilaritySamples.selectedItems()
            if item.data(0, self.SAMPLE_ID_ROLE) in project_data.samples
        ]

    def _effective_channels(self, sample):
        return {
            key: channel
            for key, channel in sample.effective_channels(
                self.window.project_data.project_channels
            ).items()
            if channel.available
        }

    def _common_keys(self, samples) -> tuple[str, ...]:
        if not samples:
            return ()
        key_sets = [set(self._effective_channels(sample)) for sample in samples]
        return tuple(sorted(set.intersection(*key_sets), key=str.casefold))

    def _sample_selection_changed(self, *, recalculate=True) -> None:
        samples = self._selected_similarity_samples()
        common = self._common_keys(samples)
        effective = [self._effective_channels(sample) for sample in samples]
        all_keys = {key for channels in effective for key in channels}
        excluded_keys = sorted(all_keys - set(common), key=str.casefold)
        self.window.sampleSimilaritySummary.setText(
            f"{len(common)} common elements; {len(excluded_keys)} excluded"
            if samples
            else "Select at least two samples"
        )
        excluded_list = self.window.sampleSimilarityExcluded
        excluded_list.clear()
        project_channels = self.window.project_data.project_channels
        for key in excluded_keys:
            name = project_channels[key].name if key in project_channels else key
            available_count = sum(key in channels for channels in effective)
            QtWidgets.QTreeWidgetItem(excluded_list, (name, f"{available_count}/{len(samples)}"))
        if (
            recalculate
            and self._correlations_visible()
            and self.window.correlationModes.currentWidget() is self.window.sampleSimilarityTab
        ):
            self.calculate_samples(show_errors=False)

    def _channel_arrays(self, sample, keys: tuple[str, ...]):
        arrays = []
        for key in keys:
            channel = sample.channels[key]
            if channel.data_source is None:
                raise RuntimeError(f"Element {key!r} has no available source data")
            arrays.append(channel.data_source.array())
        return tuple(arrays)

    def calculate_elements(self, *, show_errors=True) -> None:
        sample = self.window.project_data.samples.get(
            self.window.elementCorrelationSample.currentData()
        )
        if sample is None:
            self._element_calculation_failed("Select a sample first.", show_errors)
            return
        project = self.window.project_data
        settings = project.matrix_plot_settings[ELEMENT_CORRELATIONS]
        method = settings.correlation_method
        use_masks = settings.correlation_masks and method is not CorrelationMethod.MANDERS
        region = settings.correlation_region
        available = (
            sample.effective_channels(project.project_channels)
            if use_masks
            else self._effective_channels(sample)
        )
        channels = sorted(
            available.values(),
            key=lambda channel: (channel.name.casefold(), channel.key.casefold()),
        )
        if len(channels) < 2:
            self._element_calculation_failed(
                "At least two selected and available elements are required.", show_errors
            )
            return
        keys = tuple(channel.key for channel in channels)
        labels = tuple(channel.name for channel in channels)
        try:
            cluster_labels, reference, nuclei_labels = _region_sources(
                project,
                sample,
                channels,
                region,
                need_clusters=use_masks or method is CorrelationMethod.MANDERS,
            )
        except ValueError as error:
            self._element_calculation_failed(str(error), show_errors)
            return
        sources = (
            cluster_labels if use_masks else tuple(sample.channels[key].data_source for key in keys)
        )
        if any(source is None for source in sources):
            self._element_calculation_failed(
                "An element has no available source data.", show_errors
            )
            return
        signature = tuple(
            (channel.key, channel.ref, channel.name, id(source))
            for channel, source in zip(channels, sources, strict=True)
        )
        if cluster_labels or reference is not None:
            signature += (tuple(id(mask) for mask in cluster_labels), reference)
        cache_key = (sample.sample_id, keys, method, use_masks, region)
        cached = self._element_cache.get(cache_key)
        if cached is not None and cached.signature == signature:
            self._cancel_element_calculation()
            self._show_element_result(cached.result)
            return
        if (
            use_masks
            or method is not CorrelationMethod.PEARSON
            or region is not CorrelationRegion.FULL_MAP
        ):
            previous = self._element_request
            if previous is not None and (previous.cache_key, previous.signature) == (
                cache_key,
                signature,
            ):
                return
            self._cancel_element_calculation()
            self._element_request = _ElementRequest(
                cache_key,
                signature,
                sources,
                labels,
                show_errors,
                cluster_labels,
                nuclei_labels,
                reference,
            )
            self.element_matrix.set_result(None)
            self.window.elementCorrelationStatus.setText("Computing element correlations…")
            if self._element_worker is None:
                self._start_element_calculation()
            return
        self._cancel_element_calculation()
        try:
            result = correlation_matrix(self._channel_arrays(sample, keys), labels, keys)
        except (OSError, RuntimeError, ValueError, KeyError) as error:
            self._element_calculation_failed(str(error), show_errors)
            return
        self._element_cache[cache_key] = _ElementCacheEntry(signature, result)
        self._show_element_result(result)

    def _start_element_calculation(self):
        worker = _ElementCorrelationWorker(self._element_request, self)
        self._element_worker = worker
        worker.finished.connect(self._element_finished)
        worker.start()

    @QtCore.Slot()
    def _element_finished(self):
        worker = self._element_worker
        self._element_worker = None
        worker.deleteLater()
        request = self._element_request
        if request is None:
            return
        if worker.request is not request:
            self._start_element_calculation()
            return
        self._element_request = None
        if worker.error is not None:
            self._element_calculation_failed(worker.error, request.show_errors)
        elif worker.result is not None:
            self._element_cache[request.cache_key] = _ElementCacheEntry(
                request.signature, worker.result
            )
            self._show_element_result(worker.result)

    def _cancel_element_calculation(self):
        self._element_request = None
        if self._element_worker is not None:
            self._element_worker.requestInterruption()

    def _show_element_result(self, result):
        size = len(result.keys)
        counts = result.counts[np.triu_indices(size, 1)]
        self.element_matrix.set_result(result)
        self.window.elementCorrelationStatus.setText(
            f"{size} elements; {int(counts.min())}–{int(counts.max())} pixels"
        )

    def _element_calculation_failed(self, message: str, show_error: bool) -> None:
        self._cancel_element_calculation()
        self.element_matrix.set_result(None)
        self.window.elementCorrelationStatus.setText(message)
        if show_error:
            self._show_input_error(message)

    def calculate_samples(self, *, show_errors=True) -> None:
        samples = self._selected_similarity_samples()
        if len(samples) < 2:
            self._sample_calculation_failed("Select at least two samples.", show_errors)
            return
        keys = self._common_keys(samples)
        if len(keys) < 3:
            self._sample_calculation_failed(
                "At least three selected and available elements common to every sample are required.",
                show_errors,
            )
            return
        inputs = []
        for sample in samples:
            effective = self._effective_channels(sample)
            sources = tuple(sample.channels[key].data_source for key in keys)
            signature = tuple(
                (key, effective[key].ref, effective[key].name, id(source))
                for key, source in zip(keys, sources, strict=True)
            )
            inputs.append((sample.sample_id, sample.name, signature, sources))
        signature = tuple(item[:3] for item in inputs)
        result = self._similarity_cache.get(signature)
        if result is not None:
            self._cancel_similarity()
            self._show_similarity_result(result, len(samples), len(keys))
            return

        self._similarity_request = (signature, inputs, keys, show_errors)
        self.similarity_matrix.set_result(None)
        self.window.sampleSimilarityCohort.setEnabled(False)
        self.similarity_matrix.plot.hide()
        self._similarity_placeholder.show()
        self.window.sampleSimilarityStatus.clear()
        if self._similarity_worker is None:
            self._start_similarity()

    def _start_similarity(self):
        request = self._similarity_request
        if request is None:
            return
        signature, inputs, keys, _ = request
        captured = []
        for sample_id, name, fingerprint, sources in inputs:
            cached = self._element_cache.get(
                (sample_id, keys, CorrelationMethod.PEARSON, False, CorrelationRegion.FULL_MAP)
            )
            if cached is not None and cached.signature != fingerprint:
                cached = None
            captured.append((sample_id, name, fingerprint, sources, cached))
        worker = _SimilarityWorker(captured, keys, self)
        self._similarity_worker = worker
        self._similarity_running = signature
        worker.finished.connect(self._similarity_finished)
        worker.start()

    @QtCore.Slot()
    def _similarity_finished(self):
        worker = self._similarity_worker
        signature = self._similarity_running
        self._similarity_worker = self._similarity_running = None
        worker.deleteLater()
        if not worker.cancelled:
            self._element_cache.update(worker.entries)
            if worker.result is not None:
                self._similarity_cache[signature] = worker.result
        request = self._similarity_request
        if request is None:
            return
        if request[0] != signature or worker.cancelled:
            self._start_similarity()
            return
        self._similarity_request = None
        if worker.error is not None:
            self._sample_calculation_failed(worker.error, request[3])
        else:
            self._show_similarity_result(worker.result, len(request[1]), len(request[2]))

    def _cancel_similarity(self):
        self._similarity_request = None
        if self._similarity_worker is not None:
            self._similarity_worker.cancelled = True
            self._similarity_worker.requestInterruption()
        self._similarity_placeholder.hide()
        self.similarity_matrix.plot.show()

    def _show_similarity_result(self, result, sample_count, element_count):
        self._similarity_placeholder.hide()
        self.similarity_matrix.plot.show()
        self.similarity_matrix.set_result(result)
        self.window.sampleSimilarityCohort.setEnabled(True)
        self.window.sampleSimilarityStatus.setText(
            f"{sample_count} samples; {element_count} common elements; "
            f"{len(result.feature_labels)} fingerprint entries"
        )

    def _sample_calculation_failed(self, message: str, show_error: bool) -> None:
        self._cancel_similarity()
        self.similarity_matrix.set_result(None)
        self.window.sampleSimilarityCohort.setEnabled(False)
        self.window.sampleSimilarityStatus.setText(message)
        if show_error:
            self._show_input_error(message)

    def _open_cohort(self):
        result = self.similarity_matrix.result
        if result is None:
            return
        from .cohort_dialog import CohortDialog

        dialog = CohortDialog(self.window, result)
        dialog.exec()
        dialog.deleteLater()

    def _reset_scatter(self):
        self._scatter_generation += 1
        self._scatter_pool.clear()
        self._scatter_result = None
        self.window.elementScatterTrend.setEnabled(True)
        self.scatter_plot.clear_scatter()
        self.window.saveElementScatterPlot.setEnabled(False)
        self.window.elementScatterStatus.clear()

    def _queue_scatter(self, calculate, rect=None):
        """Keep at most one pending calculation and ignore superseded results."""
        self._scatter_pool.clear()
        self._scatter_generation += 1
        generation = self._scatter_generation

        def run():
            try:
                result = calculate()
            except Exception as error:
                self._scatter_ready.emit(generation, rect, None, str(error))
            else:
                self._scatter_ready.emit(generation, rect, result, None)

        self._scatter_pool.start(run)

    def _update_scatter(self):
        window = self.window
        if (
            not self._correlations_visible()
            or window.correlationModes.currentWidget() is not window.elementScatterTab
        ):
            return
        self._reset_scatter()
        sample = window.project_data.samples.get(window.elementScatterSample.currentData())
        if sample is None:
            window.elementScatterStatus.setText("Select a sample first.")
            return
        effective = self._effective_channels(sample)
        keys = (window.elementScatterX.currentData(), window.elementScatterY.currentData())
        if any(key not in effective for key in keys):
            window.elementScatterStatus.setText("Select two available elements.")
            return
        sources = tuple(sample.channels[key].data_source for key in keys)
        labels = tuple(effective[key].name for key in keys)
        bins = (
            window.elementScatterBins.value()
            if window.elementScatterPresentation.currentIndex() == 1
            else None
        )
        window.elementScatterStatus.setText("Preparing plot…")
        region = self._scatter_region()
        try:
            clusters, _, nuclei = _region_sources(
                window.project_data, sample, tuple(effective.values()), region
            )
        except ValueError as error:
            window.elementScatterStatus.setText(str(error))
            return

        def calculate():
            arrays = tuple(source.array() for source in sources)
            mask = _region_mask(region, clusters, nuclei)
            if mask is not None:
                arrays = restrict_to_region(arrays, mask)
            return prepare_scatter(*arrays, labels, bins)

        self._queue_scatter(calculate)

    def _render_points(self):
        """Repaint the visible cloud after zoom or resize without rereading maps."""
        if self._scatter_result is None or self.scatter_plot.point_image is None:
            return
        view = self.scatter_plot.scatter_plot.getViewBox()
        rect = view.viewRect()
        width, height = round(view.width()), round(view.height())
        if rect.isEmpty() or min(width, height) < 1:
            return
        chart = self._scatter_result.chart
        self._queue_scatter(lambda: point_layer(chart, rect, width, height), rect)

    @QtCore.Slot(int, object, object, object)
    def _display_scatter(self, generation, rect, result, error):
        if generation != self._scatter_generation:
            return
        if error is not None:
            self.window.elementScatterStatus.setText(error)
            return
        if rect is None:
            self.scatter_plot.show_scatter_result(result)
            self._scatter_result = result
            self.window.elementScatterTrend.setEnabled(result.trend is not None)
            self._update_trend()
            if self.scatter_plot.point_image is not None:
                self._render_points()
                return
        else:
            layer = self.scatter_plot.point_image
            layer.setImage(result, autoLevels=False)
            layer.setRect(rect)
        data = self._scatter_result
        value = f"{data.correlation:.6g}" if np.isfinite(data.correlation) else "undefined"
        self.window.elementScatterStatus.setText(
            f"Pearson correlation: {value}\n{data.count:,} pixels"
        )
        self.window.saveElementScatterPlot.setEnabled(True)

    def _update_trend(self):
        if self._scatter_result is not None:
            self.scatter_plot.set_trend(
                self._scatter_result.trend if self.window.elementScatterTrend.isChecked() else None
            )

    def _start_block_shuffle(self):
        if self._block_worker is not None:
            return
        window = self.window
        sample = window.project_data.samples.get(window.elementScatterSample.currentData())
        keys = (window.elementScatterX.currentData(), window.elementScatterY.currentData())
        if sample is None or keys[0] == keys[1] or None in keys:
            window.elementScatterBlockStatus.setText("Select two different elements in one sample.")
            return
        channels = self._effective_channels(sample)
        if any(key not in channels for key in keys):
            window.elementScatterBlockStatus.setText("Select two available elements.")
            return
        sources = tuple(sample.channels[key].data_source for key in keys)
        if any(source is None for source in sources):
            window.elementScatterBlockStatus.setText("An element has no available source data.")
            return
        self._block_worker = _BlockShuffleWorker(
            sources, window.elementScatterBlockSize.value(), self
        )
        window.elementScatterBlockTest.setEnabled(False)
        window.elementScatterBlockStatus.setText("Shuffling blocks…")
        self._block_worker.finished.connect(self._block_shuffle_finished)
        self._block_worker.start()

    def _cancel_block_shuffle(self):
        if self._block_worker is not None:
            self._block_worker.cancelled = True
            self._block_worker.requestInterruption()
        self.window.elementScatterBlockStatus.clear()

    @QtCore.Slot()
    def _block_shuffle_finished(self):
        worker = self._block_worker
        self._block_worker = None
        worker.deleteLater()
        self._sync_block_test()
        if worker.cancelled:
            return
        if worker.result is None:
            self.window.elementScatterBlockStatus.setText(worker.error or "Block shuffle stopped.")
            return
        result = worker.result
        self.window.elementScatterBlockStatus.setText(
            f"r = {result.correlation:.4g}, p = {result.p_value:.4g} (positive association)\n"
            f"{result.blocks:,} blocks of {worker.block_size} × {worker.block_size} px"
        )

    def _show_pair(self, row: int, column: int) -> None:
        result = self.element_matrix.result
        if (
            result is None
            or row == column
            or not (0 <= row < len(result.keys))
            or not (0 <= column < len(result.keys))
        ):
            return
        sample_id = self.window.elementCorrelationSample.currentData()
        with QtCore.QSignalBlocker(self.window.elementScatterSample):
            self.window.elementScatterSample.setCurrentIndex(
                self.window.elementScatterSample.findData(sample_id)
            )
        self._refresh_scatter_elements()
        self.window.elementScatterX.setCurrentIndex(
            self.window.elementScatterX.findData(result.keys[column])
        )
        self.window.elementScatterY.setCurrentIndex(
            self.window.elementScatterY.findData(result.keys[row])
        )
        selector = self.window.elementScatterRegion
        selector.setCurrentIndex(selector.findData(result.region.value))
        self.window.correlationModes.setCurrentWidget(self.window.elementScatterTab)

    def _export_scatter(self):
        spec = self.scatter_plot.scatter_chart
        if spec is None:
            self._show_input_error("There is no scatter plot to export.")
            return
        export_chart_dialog(self.window, spec, ELEMENT_SCATTER)

    def _element_spec(self, values, labels, **options):
        result = self.element_matrix.result
        return correlation_matrix_spec(
            values,
            labels,
            color_bar_label=result.label,
            nonnegative=result.method is CorrelationMethod.MANDERS,
            **options,
        )

    def _export_element_matrix(self):
        result = self.element_matrix.result
        stem = "element-correlations"
        if result is not None:
            if result.cluster_masks:
                stem += "-cluster-masks"
            if result.method is not CorrelationMethod.PEARSON:
                stem += f"-{result.method.value}"
            if result.region is not CorrelationRegion.FULL_MAP:
                stem += f"-{result.region.value}"
        self.export_matrix(self.element_matrix, ELEMENT_CORRELATIONS, f"{stem}.pdf")

    def export_matrix(self, matrix, settings_key: str, default_filename: str) -> None:
        """Configure a matrix and export it through the renderer for its file type."""
        if matrix.result is None:
            self._show_input_error("There is no matrix to export.")
            return
        project_data = self.window.project_data
        settings = project_data.matrix_plot_settings[settings_key]
        spec = matrix.make_spec()
        dialog = MatrixExportDialog(
            project_data.matrix_publication_settings,
            settings,
            spec,
            self.window,
            palettes=matrix.palettes,
            fixed_decimals=spec.decimals if getattr(matrix.result, "percentile", False) else None,
        )
        if dialog.exec() != QtWidgets.QDialog.DialogCode.Accepted:
            return
        matrix.reload_settings()
        self.window.project_state_manager.project_changed()

        directory = self.window.project_manager.default_export_directory()
        if directory is None:
            return
        filename = self.window.askFileName(
            "Export matrix",
            filter="PDF document (*.pdf);;PNG image (*.png);;SVG image (*.svg)",
            settingname=EXPORT_DIRECTORY_SETTING,
            save=True,
            directory=directory,
            defaultfilename=default_filename,
        )
        if filename is None:
            return
        spec = matrix.make_spec()
        try:
            if filename.lower().endswith(".pdf"):
                outcome = export_matrix_pdf(
                    spec,
                    project_data.matrix_publication_settings,
                    settings,
                    filename,
                )
            elif filename.lower().endswith(".svg"):
                outcome = export_matrix_svg(
                    spec,
                    project_data.matrix_publication_settings,
                    settings,
                    filename,
                )
            else:
                outcome = export_matrix_png(
                    spec,
                    project_data.matrix_publication_settings,
                    settings,
                    filename,
                )
        except (OSError, RuntimeError, ValueError) as error:
            self._show_input_error(f"The matrix could not be exported.\n\n{error}")
            return
        adjustments = list(outcome.adjustments)
        if adjustments:
            QtWidgets.QMessageBox.information(
                self.window,
                "Matrix export adjusted",
                "The matrix was exported with these temporary adjustments:\n\n"
                + "\n".join(adjustments),
            )

    def _show_input_error(self, message: str) -> None:
        QtWidgets.QMessageBox.warning(
            self.window, "Cannot calculate relationships", message, QtWidgets.QMessageBox.Ok
        )
