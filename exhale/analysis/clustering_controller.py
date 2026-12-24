"""Method-based clustering queues and a two-overlay, single-element viewer."""

from copy import copy, deepcopy
from time import strftime

from qtpy import QtCore, QtGui, QtWidgets

from .. import icons
from ..data.clustering import (
    CLUSTERING_OPTION_DEFAULTS,
    DEFAULT_CLUSTERING_METHOD,
    TEXTURE_HYSTERESIS_METHOD,
    clustering_job,
)
from ..data.projectdata import SegmentationLayerSettings
from ..data.source_refs import SourceUnavailableError
from ..tooltips import CLUSTERING_BLENDING
from .cluster_morphology_dialog import ClusterMorphologyDialog
from .clusteringbatch import ClusteringBatchWorker
from .clusteringmethods import CLUSTERING_METHODS, RUNNABLE_METHODS
from .layerwidgets import LayerColorEditor
from .napari_export import ViewerControls, export_napari_view


class ClusteringController(QtCore.QObject):
    """Publish independent sample/method results while allowing completed-data inspection."""

    def __init__(self, window):
        super().__init__(window)
        self.window = window
        self.naparihelper = None
        self.worker = self.thread = None
        self._shown_result = None
        self._view_key = None
        self._generation = 0
        self._preview_settings = {}
        self._display_settings = None
        self._morphology_dialog = None
        self._morphology_cache = {}
        self._morphology_marker = None
        self._refresh_method_choices()
        window.clusteringMinimum.valueChanged.connect(self._minimum_changed)
        self._option_widgets = {
            "low_percentile": window.clusteringLowPercentile,
            "high_percentile": window.clusteringHighPercentile,
            "texture_percentile": window.clusteringTexturePercentile,
            "texture_sigma": window.clusteringTextureSigma,
            "histogram_bins": window.clusteringHistogramBins,
        }
        for widget in self._option_widgets.values():
            widget.valueChanged.connect(self._method_options_changed)
        self.color_editor = LayerColorEditor(parent=window.clusteringColorHost)
        window.clusteringColorLayout.addWidget(self.color_editor.color_button)
        self.color_editor.changed.connect(self._presentation_changed)
        self.map_color_editor = LayerColorEditor(parent=window.clusteringMapColorHost)
        window.clusteringMapColorLayout.addWidget(self.map_color_editor.color_button)
        self.map_color_editor.changed.connect(self._presentation_changed)
        self.view_controls = ViewerControls(
            window, window.clusteringNapariWidget, window.clusteringFit, window.clusteringSaveView, "element-clusters"
        )
        window.clusteringSampleComboBox.currentIndexChanged.connect(self.sample_changed)
        window.clusteringMethodCombo.currentIndexChanged.connect(self.method_changed)
        window.clusteringUseForAnalysis.clicked.connect(self._select_for_analysis)
        window.clusteringElementCombo.currentIndexChanged.connect(self._element_changed)
        window.clusteringMapVisible.toggled.connect(self._visibility_changed)
        window.clusteringClustersVisible.toggled.connect(self._visibility_changed)
        window.clusteringOpacity.valueChanged.connect(self._opacity_changed)
        window.clusteringBlending.clicked.connect(self._blending_changed)
        window.clusteringRemove.clicked.connect(self.remove_result)
        window.clusteringRun.clicked.connect(self.run)
        window.clusteringBatch.clicked.connect(self.run_batch)
        window.clusteringAbort.clicked.connect(self.abort)
        window.clusteringExport.clicked.connect(self.export_results)
        window.clusteringMorphology.clicked.connect(self.show_morphology)
        window.clusteringSaveView.clicked.connect(self.save_current_view)
        window.clusteringFit.clicked.connect(self.fit_view)
        window.channelsChanged.connect(self.refresh_samples)
        window.clusteringResultsChanged.connect(self.refresh_analysis_marker)
        window.clusteringResultsChanged.connect(self._prune_morphology_cache)
        window.segmentationResultsChanged.connect(self._morphology_regions_changed)
        window.regionRingWidthChanged.connect(self._morphology_regions_changed)
        window.tabWidget.currentChanged.connect(self._tab_changed)
        window.clusteringMorphology.setEnabled(False)
        self.set_busy(False)

    def _select_for_analysis(self):
        project = self.window.project_data
        project.analysis_clustering_method = self.current_method_id()
        self._reset_progress()
        self.window.project_state_manager.project_changed()
        self.window.clusteringResultsChanged.emit()

    def refresh_analysis_marker(self):
        selector = self.window.clusteringMethodCombo
        selected = self.window.project_data.analysis_clustering_method
        for index in range(selector.count()):
            selector.setItemIcon(
                index,
                icons.icon(icons.IconName.CHECKMARK)
                if selector.itemData(index) == selected
                else QtGui.QIcon(),
            )
        self.window.clusteringUseForAnalysis.setEnabled(
            self.worker is None
            and self.current_method_id() != selected
            and self._method_result_count() > 0
        )

    def _refresh_method_choices(self):
        project = self.window.project_data
        selector = self.window.clusteringMethodCombo
        with QtCore.QSignalBlocker(selector):
            selector.clear()
            for method in CLUSTERING_METHODS:
                selector.addItem(method.name, method.method_id)
            index = selector.findData(project.clustering_method)
            selector.setCurrentIndex(
                index if index >= 0 else selector.findData(DEFAULT_CLUSTERING_METHOD)
            )

    def _configure_options(self):
        method = self.current_method_id()
        available = method in RUNNABLE_METHODS
        window = self.window
        window.clusteringMinimumLabel.setVisible(available)
        window.clusteringMinimum.setVisible(available)
        texture = method == TEXTURE_HYSTERESIS_METHOD
        window.clusteringTextureOptions.setVisible(texture)
        window.clusteringHistogramOptions.setVisible(available and not texture)
        if available:
            parameters = CLUSTERING_OPTION_DEFAULTS[method] | (
                window.project_data.clustering_settings.parameters(method).method_options
            )
            with QtCore.QSignalBlocker(window.clusteringMinimum):
                window.clusteringMinimum.setValue(parameters["min_cluster_size"])
            for name in CLUSTERING_OPTION_DEFAULTS[method]:
                with QtCore.QSignalBlocker(self._option_widgets[name]):
                    self._option_widgets[name].setValue(parameters[name])
        self._update_run_controls()

    def _method_options_changed(self):
        method = self.current_method_id()
        if method not in RUNNABLE_METHODS:
            return
        overrides = {
            name: widget.value()
            for name, widget in self._option_widgets.items()
            if name in CLUSTERING_OPTION_DEFAULTS[method]
            and widget.value() != CLUSTERING_OPTION_DEFAULTS[method][name]
        }
        settings = self.window.project_data.clustering_settings.method_options
        if overrides:
            settings[method] = overrides
        else:
            settings.pop(method, None)
        self.window.project_state_manager.project_changed()
        self._reset_progress()
        self._update_run_controls()
        self.show_result()

    def _minimum_changed(self):
        method = self.current_method_id()
        if method in RUNNABLE_METHODS:
            self.window.project_data.clustering_settings.minimum_sizes[method] = (
                self.window.clusteringMinimum.value()
            )
            self.window.project_state_manager.project_changed()
            self._reset_progress()
            self.show_result()

    def _method_result_count(self):
        method = self.current_method_id()
        return sum(
            method in results for results in self.window.project_data.clustering_results.values()
        )

    def remove_result(self):
        count = self._method_result_count()
        if not count or self.worker is not None:
            return
        method = self.window.clusteringMethodCombo.currentText()
        if (
            QtWidgets.QMessageBox.question(
                self.window,
                "Delete clustering results and settings",
                f"Delete all {method} clustering results and settings across all samples?\n\n"
                f"{count} samples have results.",
                QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No,
                QtWidgets.QMessageBox.No,
            )
            != QtWidgets.QMessageBox.Yes
        ):
            return
        method_id = self.current_method_id()
        self.window.project_data.remove_clustering_method(method_id)
        self._preview_settings = {
            key: value for key, value in self._preview_settings.items() if key[1] != method_id
        }
        self._display_settings = None
        self._configure_options()
        self._reset_progress()
        self.window.project_state_manager.project_changed()
        self.window.clusteringResultsChanged.emit()
        self.show_result()

    def current_method_id(self):
        return self.window.clusteringMethodCombo.currentData()

    def _sample(self):
        return self.window.project_data.samples.get(
            self.window.clusteringSampleComboBox.currentData()
        )

    def _result(self):
        return self.window.project_data.clustering_result(
            self.window.clusteringSampleComboBox.currentData(), self.current_method_id()
        )

    def _tab_changed(self):
        if self.window.tabWidget.currentWidget() is not self.window.clusteringTab:
            return
        if self.naparihelper is None:
            from .. import appearance
            from .naparihelper import NapariHelper

            self.naparihelper = NapariHelper(
                "dark" if appearance.is_dark() else "light",
                self.window.project_data.abundance_units,
            )
            self.naparihelper.set_info_widget(self.window.clusteringInfo)
            layout = QtWidgets.QVBoxLayout(self.window.clusteringNapariWidget)
            layout.setContentsMargins(0, 0, 0, 0)
            layout.addWidget(self.naparihelper.qtwidget)
            self.view_controls.attach(self.naparihelper)
        self.show_result()

    def refresh_samples(self):
        """Restore project method and retain independent sample/element selections."""
        selector = self.window.clusteringSampleComboBox
        selected = selector.currentData()
        self._refresh_method_choices()
        self.refresh_analysis_marker()
        with QtCore.QSignalBlocker(selector):
            selector.clear()
            for sample in self.window.project_data.samples.values():
                selector.addItem(sample.name, sample.sample_id)
            selector.setCurrentIndex(
                max(0, selector.findData(selected)) if selector.count() else -1
            )
        self.sample_changed()

    def method_changed(self):
        self.window.project_data.clustering_method = self.current_method_id()
        self.refresh_analysis_marker()
        self.sample_changed()
        self.window.project_state_manager.project_changed()

    def sample_changed(self):
        """Restore the selected sample’s element choices and method controls."""
        sample = self._sample()
        combo = self.window.clusteringElementCombo
        previous = combo.currentData()
        channels = []
        if sample is not None:
            effective = sample.effective_channels(self.window.project_data.project_channels)
            refs = {channel.ref for channel in effective.values()}
            result = self._result()
            if result is not None:
                refs.update(result.element_refs)
            channels = sorted(
                (channel for channel in sample.channels.values() if channel.ref in refs),
                key=lambda channel: (channel.name.casefold(), channel.key.casefold()),
            )
        with QtCore.QSignalBlocker(combo):
            combo.clear()
            for channel in channels:
                combo.addItem(channel.name, channel.ref)
            combo.setCurrentIndex(max(0, combo.findData(previous)) if channels else -1)
        self._configure_options()
        self._reset_progress()
        self.show_result()

    def _element_changed(self):
        self._reset_progress()
        self.show_result()

    def show_result(self, *_unused):
        """Reuse two pooled overlays; element changes leave camera position unchanged."""
        result = self._result()
        self.window.clusteringMorphology.setEnabled(
            result is not None
            and any(
                channel.cluster_labels is not None
                for channel in result.xrf_sample.elements.values()
            )
        )
        dialog = self._morphology_dialog
        if dialog is not None and dialog.result is not result:
            dialog.reject()
        self.window.clusteringRemove.setEnabled(
            self.worker is None and self._method_result_count() > 0
        )
        if (
            self.naparihelper is None
            or self.window.tabWidget.currentWidget() is not self.window.clusteringTab
        ):
            return
        self._clear_morphology_marker()
        sample = self._sample()
        ref = self.window.clusteringElementCombo.currentData()
        if self._morphology_dialog is not None and (
            self._view_key is None or self._view_key[2] != ref
        ):
            self._morphology_dialog.select_element(ref)
        helper = self.naparihelper
        helper.abundance_units = self.window.project_data.abundance_units
        if sample is None or ref is None:
            helper.set_sample(None)
            self._shown_result = result
            self.color_editor.bind(helper, None)
            self.map_color_editor.bind(helper, None)
            self._sync_display_controls()
            return
        channel = None
        if result is not None and ref in result.element_refs:
            channel = tuple(result.xrf_sample.elements.values())[result.element_refs.index(ref)]
        try:
            settings = self.window.element_controller.ensure_settings(ref)
            data = settings.transformedData()
        except (SourceUnavailableError, KeyError, RuntimeError, ValueError):
            data = None if channel is None else channel.raw
        if data is None:
            helper.set_sample(None)
            self.window.clusteringInfo.setPlainText("The selected element map is unavailable.")
        else:
            from ..xrf_refcopy.xrf_element_channel import ElementChannel
            from ..xrf_refcopy.xrf_sample_class import XRFSample

            display = XRFSample(sample.name) if result is None else copy(result.xrf_sample)
            name = self.window.clusteringElementCombo.currentText()
            display.elements = {name: channel or ElementChannel(name, data)}
            display.nuclei = display.tissue = None
            key = (sample.sample_id, self.current_method_id(), ref)
            if key != self._view_key:
                self.color_editor.bind(helper, None)
                self.map_color_editor.bind(helper, None)
            helper.set_sample(
                display,
                (data,),
                (str(ref),),
                fit=self._view_key is None or self._view_key[0] != sample.sample_id,
            )
            for layer in helper.user_layers():
                layer.visible = True
                if layer.metadata.get("exhale_role") == "element_clusters":
                    layer.opacity = 0.6
                    layer.editable = False
                    helper.set_label_presentation(layer, helper.LABEL_CATEGORICAL, (1, 0, 0, 1), 0)
                elif layer.metadata.get("exhale_role") == "element_map":
                    helper.set_image_color(layer, (0, 1, 0, 1))
            state = (
                result.layer_settings if result is not None else self._preview_settings.get(key[:2])
            )
            if self._display_settings is None:
                self._display_settings = SegmentationLayerSettings()
                if state is not None:
                    for layer in helper.user_layers():
                        saved = state.layers.get(
                            layer.metadata["exhale_role"],
                            state.layers.get(helper.layer_identity(layer)),
                        )
                        if saved is not None:
                            self._display_settings.layers[layer.metadata["exhale_role"]] = saved
            helper.apply_layer_settings(
                SegmentationLayerSettings(
                    layers={
                        helper.layer_identity(layer): self._display_settings.layers[role]
                        for layer in helper.user_layers()
                        if (role := layer.metadata.get("exhale_role"))
                        in self._display_settings.layers
                    }
                )
            )
            self._view_key = key
            count = 0 if channel is None or channel.cluster_df is None else len(channel.cluster_df)
            changed = (
                self.current_method_id() in RUNNABLE_METHODS
                and result is not None
                and result.parameters
                != self.window.project_data.clustering_settings.parameters(self.current_method_id())
            )
            self.window.clusteringInfo.setPlainText(
                "Not clustered"
                if channel is None
                else f"Clusters: {count}"
                + ("\nSettings changed; rerun to update." if changed else "")
            )
        self._shown_result = result
        cluster_layer = next(
            (
                layer
                for layer in helper.user_layers()
                if layer.metadata.get("exhale_role") == "element_clusters"
            ),
            None,
        )
        self.color_editor.bind(helper, cluster_layer)
        self.map_color_editor.bind(helper, self._map_layer())
        self._sync_display_controls()

    def _map_layer(self):
        return (
            next(
                (
                    layer
                    for layer in self.naparihelper.user_layers()
                    if layer.metadata.get("exhale_role") == "element_map"
                ),
                None,
            )
            if self.naparihelper
            else None
        )

    def _sync_display_controls(self):
        window = self.window
        for checkbox, layer in (
            (window.clusteringMapVisible, self._map_layer()),
            (window.clusteringClustersVisible, self.color_editor.layer),
        ):
            with QtCore.QSignalBlocker(checkbox):
                checkbox.setChecked(layer is not None and self.naparihelper.layer_visible(layer))
            checkbox.setEnabled(layer is not None)
        with QtCore.QSignalBlocker(window.clusteringOpacity):
            layer = self.color_editor.layer
            window.clusteringOpacity.setValue(60 if layer is None else round(layer.opacity * 100))
        window.clusteringOpacity.setEnabled(layer is not None)
        additive = (
            layer is not None
            and self.naparihelper.layer_blending(layer) == self.naparihelper.BLENDING_ADD
        )
        window.clusteringBlending.setEnabled(layer is not None)
        window.clusteringBlending.setChecked(additive)
        window.clusteringBlending.set_icon_name(
            icons.IconName.LAYERS_ADD if additive else icons.IconName.LAYERS
        )
        window.clusteringBlending.setToolTip(CLUSTERING_BLENDING["add" if additive else "normal"])
        window.clusteringExport.setEnabled(self._result() is not None)
        window.clusteringSaveView.setEnabled(self._map_layer() is not None or layer is not None)
        self.view_controls.refresh()

    def _visibility_changed(self):
        if self.naparihelper is None:
            return
        for checkbox, layer in (
            (self.window.clusteringMapVisible, self._map_layer()),
            (self.window.clusteringClustersVisible, self.color_editor.layer),
        ):
            if layer is not None:
                self.naparihelper.set_layer_visible(layer, checkbox.isChecked())
        self._presentation_changed()

    def _blending_changed(self):
        """Toggle cluster compositing without changing the map presentation."""
        layer = self.color_editor.layer
        if layer is None:
            return
        helper = self.naparihelper
        mode = (
            helper.BLENDING_NORMAL
            if helper.layer_blending(layer) == helper.BLENDING_ADD
            else helper.BLENDING_ADD
        )
        helper.set_layer_blending(layer, mode)
        helper.set_layer_visible(layer, True)
        self._presentation_changed()

    def _opacity_changed(self, percent):
        if self.color_editor.layer is not None:
            self.naparihelper.set_layer_opacity(self.color_editor.layer, percent)
            self._presentation_changed()

    def _presentation_changed(self):
        if self.naparihelper is None or self._view_key is None:
            return
        captured = self.naparihelper.layer_settings()
        state = SegmentationLayerSettings(
            layers={
                layer.metadata["exhale_role"]: captured.layers[
                    self.naparihelper.layer_identity(layer)
                ]
                for layer in self.naparihelper.user_layers()
            }
        )
        if self._display_settings is None:
            self._display_settings = SegmentationLayerSettings()
        self._display_settings.layers.update(state.layers)
        state = self._display_settings
        result = self._result()
        owner = (
            result.layer_settings
            if result is not None
            else self._preview_settings.setdefault(self._view_key[:2], SegmentationLayerSettings())
        )
        owner.layers = dict(state.layers)
        owner.order = state.order
        self._sync_display_controls()
        if result is not None:
            self.window.project_state_manager.project_changed()

    def _update_run_controls(self, busy=None):
        if busy is None:
            busy = self.worker is not None
        method = self.current_method_id()
        runnable = not busy and method in RUNNABLE_METHODS
        self.window.clusteringMinimum.setEnabled(runnable)
        for widget in self._option_widgets.values():
            widget.setEnabled(runnable)
        valid = self._percentiles_valid()
        self.window.clusteringRun.setEnabled(runnable and valid)
        self.window.clusteringBatch.setEnabled(runnable and valid)

    def _percentiles_valid(self):
        return (
            self.current_method_id() != TEXTURE_HYSTERESIS_METHOD
            or self.window.clusteringLowPercentile.value()
            < self.window.clusteringHighPercentile.value()
        )

    def _reset_progress(self):
        if self.worker is None:
            bar = self.window.clusteringProgress
            bar.setRange(0, 1)
            bar.setValue(0)
            bar.setFormat(
                "Ready"
                if self._percentiles_valid()
                else "Low percentile must be below high percentile"
            )

    def set_busy(self, busy):
        self.refresh_analysis_marker()
        self._update_run_controls(busy)
        self.window.clusteringMethodCombo.setEnabled(not busy)
        self.window.clusteringAbort.setEnabled(busy)
        self.window.clusteringRemove.setEnabled(not busy and self._method_result_count() > 0)
        bar = self.window.clusteringProgress
        bar.setTextVisible(True)
        if busy:
            bar.setRange(0, 1)
            bar.setValue(0)
            bar.setFormat("Starting…")
        elif bar.value() < 0:
            self._reset_progress()

    def _append_status(self, text):
        self.window.clusteringStatus.appendPlainText(strftime("[%T] ") + text)

    def run(self):
        """Cluster all enabled maps of the selected sample."""
        sample = self._sample()
        if sample is None:
            self.window.show_error("Select a sample first.")
            return
        job = clustering_job(self.window.project_data, sample)
        if not job.refs:
            self.window.show_error("Enable at least one sample element first.")
            return
        self.start((job,))

    def run_batch(self):
        """Cluster all enabled maps across the project's samples."""
        project = self.window.project_data
        jobs = tuple(clustering_job(project, sample) for sample in project.samples.values())
        if not any(job.refs for job in jobs):
            self.window.show_error("Enable at least one sample element first.")
            return
        self.start(jobs)

    def start(self, jobs):
        """Capture queue inputs and publish each finished sample without changing selection."""
        method = self.current_method_id()
        jobs = tuple(job for job in jobs if job.refs)
        if not jobs or method not in RUNNABLE_METHODS:
            return
        if (
            self.worker is not None
            or self.window.analysis_controller.worker is not None
            or self.window.analysis_controller.batch.active
        ):
            self.window.show_error("Another analysis is running.")
            return
        if not self.window.project_manager.require_project_directory(
            "Element clusters are stored in the project directory."
        ):
            return
        project = self.window.project_data
        generation = self._generation
        parameters = project.clustering_settings.parameters(method)
        previous_results = {}
        for job in jobs:
            previous = project.clustering_result(job.sample_id, method)
            if previous is not None and set(previous.element_refs) <= {
                channel.ref for channel in project.samples[job.sample_id].channels.values()
            }:
                previous_results[job.sample_id] = previous
        worker = ClusteringBatchWorker(
            jobs,
            project.sources,
            method,
            parameters,
            self.window.project_dir,
            previous_results=previous_results,
        )
        thread = QtCore.QThread(self.window)
        worker.moveToThread(thread)
        failures = []

        def publish(result):
            if generation != self._generation or project is not self.window.project_data:
                return
            sample = project.samples.get(result.sample_id)
            if sample is None or not set(result.element_refs) <= {
                c.ref for c in sample.channels.values()
            }:
                return
            previous = project.clustering_result(result.sample_id, result.method_id)
            state = (
                previous.layer_settings
                if previous is not None
                else self._preview_settings.get(
                    (result.sample_id, result.method_id), SegmentationLayerSettings()
                )
            )
            result.layer_settings = deepcopy(state)
            project.set_clustering_result(result)
            self.window.project_state_manager.project_changed()
            self.window.clusteringResultsChanged.emit()
            if (
                self.window.clusteringSampleComboBox.currentData() == result.sample_id
                and self.current_method_id() == result.method_id
            ):
                self.show_result()

        def started(index, job):
            if generation == self._generation:
                self.window.clusteringProgress.setFormat(
                    f"{job.sample_name}: {index + 1} of {len(jobs)}"
                )

        def sample_failed(job, details):
            if generation == self._generation:
                failures.append(f"{job.sample_name}: {details}")
                self._append_status(failures[-1])

        def failed(details):
            if generation == self._generation and details:
                failures.append(details)

        def finished():
            if generation != self._generation:
                return
            self.worker = self.thread = None
            self.set_busy(False)
            self.window.clusteringProgress.setFormat(
                "Stopped" if worker._abort else "Finished with errors" if failures else "Done"
            )
            if failures:
                self.window.show_error("Element clustering failed", "\n\n".join(failures))

        worker.progress.connect(
            lambda message: self._append_status(message) if generation == self._generation else None
        )

        def work_progress(completed, total, message):
            if generation == self._generation:
                bar = self.window.clusteringProgress
                bar.setRange(0, total)
                bar.setValue(completed)
                bar.setFormat(message + " — %p%")

        worker.work_progress.connect(work_progress)
        worker.sample_started.connect(started)
        worker.sample_finished.connect(publish)
        worker.sample_failed.connect(sample_failed)
        worker.failed.connect(failed)
        worker.finished.connect(thread.quit, QtCore.Qt.DirectConnection)
        worker.failed.connect(thread.quit, QtCore.Qt.DirectConnection)
        thread.finished.connect(worker.deleteLater)
        thread.finished.connect(finished)
        thread.finished.connect(thread.deleteLater)
        thread.started.connect(worker.run)
        self.worker, self.thread = worker, thread
        self.window.clusteringStatus.clear()
        self.set_busy(True)
        thread.start()

    def abort(self):
        if self.worker is not None:
            self.worker.abort()

    def shutdown(self):
        """Stop the queue and invalidate pending callbacks before releasing source data."""
        for dialog in self.window.findChildren(ClusterMorphologyDialog):
            dialog.shutdown()
        if self.worker is not None:
            self._generation += 1
            self.worker.abort()
            self.thread.wait()
            self.worker = self.thread = None

    def clear_project(self):
        """Clear transient choices and pooled display state without publishing late work."""
        self._generation += 1
        self.shutdown()
        self.worker = self.thread = None
        self._shown_result = self._view_key = None
        self._preview_settings.clear()
        self._morphology_cache.clear()
        self._display_settings = None
        self.map_color_editor.bind(self.naparihelper, None)
        self.color_editor.bind(self.naparihelper, None)
        if self.naparihelper is not None:
            self.naparihelper.reset_initial_fit()
            self.naparihelper.set_sample(None)
        self.set_busy(False)
        self.refresh_samples()

    def fit_view(self):
        if self.naparihelper is not None:
            self.naparihelper.viewer.reset_view(margin=0)

    def show_morphology(self):
        """Open a modeless inspector for the sample and clustering method on display."""
        result = self._result()
        if result is None or not self.window.clusteringMorphology.isEnabled():
            return
        if self._morphology_dialog is None:
            key = (result.sample_id, result.method_id)
            region_input = self._morphology_region_input(result.sample_id)
            reference, _width = region_input
            project = self.window.project_data
            nuclei = (
                None if reference is None else project.resolve_segmentation_reference(reference)
            )
            saved_result, saved_regions, cached = self._morphology_cache.get(
                key, (None, None, None)
            )
            dialog = ClusterMorphologyDialog(
                self.window,
                result,
                self._sample().name,
                self.window.clusteringMethodCombo.currentText(),
                self.window.clusteringElementCombo.currentData(),
                cached if saved_result is result and saved_regions == region_input else None,
                region_input=region_input,
                nuclei=nuclei,
            )
            dialog.measured.connect(
                lambda records: self._morphology_cache.update(
                    {key: (result, region_input, records)}
                )
            )
            dialog.locate_cluster.connect(self._locate_cluster)
            dialog.clear_location.connect(self._clear_morphology_marker)
            dialog.finished.connect(self._morphology_closed)
            self._morphology_dialog = dialog
        self._morphology_dialog.show()
        self._morphology_dialog.raise_()
        self._morphology_dialog.activateWindow()

    def _morphology_region_input(self, sample_id):
        project = self.window.project_data
        history = project.segmentation_histories.get(sample_id)
        if history is None or history.reviewed is None:
            return None, 0
        return (
            project.segmentation_reference(sample_id, history.reviewed.candidate_id),
            project.region_measurement_settings.ring_width_px,
        )

    def _morphology_regions_changed(self):
        dialog = self._morphology_dialog
        if dialog is not None and dialog.region_input != self._morphology_region_input(
            dialog.result.sample_id
        ):
            dialog.reject()

    def _prune_morphology_cache(self):
        project = self.window.project_data
        self._morphology_cache = {
            key: cached
            for key, cached in self._morphology_cache.items()
            if project.clustering_result(*key) is cached[0]
        }

    def _morphology_closed(self):
        self._morphology_dialog = None
        self._clear_morphology_marker()

    def _clear_morphology_marker(self):
        if self._morphology_marker is not None:
            self.naparihelper.viewer.layers.remove(self._morphology_marker)
            self._morphology_marker = None

    def _locate_cluster(self, ref, bounds):
        window = self.window
        combo = window.clusteringElementCombo
        index = combo.findData(ref)
        if index < 0:
            return
        window.tabWidget.setCurrentWidget(window.clusteringTab)
        combo.setCurrentIndex(index)
        self._clear_morphology_marker()
        top, left, bottom, right = bounds
        # Label pixels are centered on integer coordinates in the viewer.
        center = ((top + bottom - 1) / 2, (left + right - 1) / 2)
        rectangle = [(top - 2.5, left - 2.5), (bottom + 1.5, right + 1.5)]
        helper = self.naparihelper
        self._morphology_marker = helper.viewer.add_shapes(
            [rectangle],
            shape_type="rectangle",
            name="Located cluster",
            edge_color="white",
            face_color="transparent",
            edge_width=0.5,
            metadata={helper.ACTIVE_KEY: False},
        )
        self._morphology_marker.editable = False
        view = window.clusteringNapariWidget
        helper.viewer.camera.center = center
        helper.viewer.camera.zoom = min(
            8, 0.6 * view.height() / (bottom - top + 4), 0.6 * view.width() / (right - left + 4)
        )

    def reload_morphology_appearance(self):
        """Refresh the open inspector after an application theme change."""
        if self._morphology_dialog is not None:
            self._morphology_dialog.reload_appearance()

    def save_current_view(self):
        export_napari_view(self.window, self.naparihelper, "element-clusters")

    def export_results(self):
        result = self._result()
        if result is None:
            return
        directory = self.window.project_manager.default_export_directory()
        if directory is None:
            return
        directory = QtWidgets.QFileDialog.getExistingDirectory(
            self.window, "Choose export directory", directory
        )
        if directory:
            try:
                result.xrf_sample.export_results(directory)
            except Exception as error:
                self.window.show_error("Export failed", str(error))
