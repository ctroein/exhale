"""Headless regression tests for file handling.

Run: QT_QPA_PLATFORM=offscreen python -m unittest discover -s tests -v
Napari initialization is skipped; real Qt controls and source readers are used.
"""

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import tempfile
import unittest
from csv import DictReader
from pathlib import Path
from time import monotonic
from types import SimpleNamespace
from unittest.mock import Mock, patch

import h5py
import numpy as np
from PIL import Image
from qtpy import QtCore, QtTest, QtWidgets

from exhale import icons
from exhale.analysis.controller import AnalysisController
from exhale.analysis.correlations import correlation_matrix
from exhale.analysis.segmentationio import result_relative_path, save_segmentation
from exhale.data.elementsettings import ElementSettings, ElementSettingsDefaults, Normalizers
from exhale.data.imagesettings import ImageSettings, Layouts
from exhale.data.plotsettings import ELEMENT_CORRELATIONS, CorrelationMethod, CorrelationRegion
from exhale.data.projectdata import (
    LayerPresentation,
    SampleChannelState,
    SegmentationLayerSettings,
    SegmentationParameters,
    SegmentationResult,
)
from exhale.data.segmentation import SegmentationOutput
from exhale.data.segmentationediting import SegmentationEditSession
from exhale.data.source_refs import SourceUnavailableError, open_source
from exhale.imaging.listwidgets import ElementListWidget, SampleElementCheckDelegate
from exhale.main_window import ACTIVE_TAB_SETTINGS_KEY, SPLITTER_SETTINGS_PREFIX, MainWindow
from exhale.project import projectio
from exhale.project.projectmanager import EXPORT_DIRECTORY_SETTING
from exhale.project.projectstatemanager import PROJECT_SAVE_ON_EXIT_KEY
from exhale.widgets import IconCheckDelegate, ItemTreeWidget


class SourceLifecycleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.data = np.arange(1, 13, dtype=np.uint16).reshape(3, 4)
        self.h5 = str(Path(self.temp.name) / "elements.h5")
        with h5py.File(self.h5, "w") as f:
            f.attrs["default"] = "entry"
            group = f.create_group("entry/plotselect")
            group.create_dataset("Fe", data=self.data)
            group.create_dataset("Zn", data=self.data * 2)
        self.tiff = str(Path(self.temp.name) / "image.tiff")
        Image.fromarray(self.data).save(self.tiff)
        self.multichannel_tiff = str(Path(self.temp.name) / "rgb-image.tiff")
        rgb_data = np.stack((self.data, self.data * 2, self.data * 3), axis=-1).astype(np.uint8)
        Image.fromarray(rgb_data).save(self.multichannel_tiff)
        with patch.object(AnalysisController, "setup", lambda controller, **_kwargs: None):
            self.win = MainWindow(initialize_analysis_view=False)
        self.addCleanup(self.dispose_window)

    def dispose_window(self):
        self.win.source_manager.close_source_handles()
        self.win.deleteLater()
        self.app.sendPostedEvents(None, QtCore.QEvent.DeferredDelete)

    def test_hdf5_nan_values_allow_dirty_state_comparison(self):
        filename = str(Path(self.temp.name) / "partly-missing.h5")
        with h5py.File(filename, "w") as handle:
            handle.attrs["default"] = "entry"
            data = np.array([[1.0, np.nan], [2.0, 3.0]])
            handle.create_dataset("entry/plotselect/Fe", data=data)

        self.win.source_manager.open_files([filename])
        ref = next(iter(self.win.project_data.samples.values())).channels["Fe"].ref
        settings = self.win.element_controller.ensure_settings(ref)

        self.assertTrue(np.isfinite(settings.trfRange).all())
        self.assertTrue(self.win.project_state_manager.compare_now())

    def test_segmentation_pages_reserve_their_full_height_before_first_visit(self):
        tabs = self.win.analysisProcessingTabs
        with QtCore.QSignalBlocker(tabs):
            for index in range(tabs.count()):
                tabs.setTabEnabled(index, True)
            self.win.resize(1400, 950)
            self.win.tabWidget.setCurrentWidget(self.win.analysisTab)
            self.win.show()
            self.app.processEvents()
            self.app.processEvents()
            initial_height = tabs.height()
            initial_layers_height = self.win.analysisLayersWidget.height()
            initial_hints = [tabs.widget(i).sizeHint().height() for i in range(tabs.count())]
            for index in (1, 2, 0, 1):
                tabs.setCurrentIndex(index)
                self.app.processEvents()
                self.app.processEvents()
                self.assertEqual(tabs.height(), initial_height)
                self.assertEqual(self.win.analysisLayersWidget.height(), initial_layers_height)
                self.assertEqual(tabs.widget(index).sizeHint().height(), initial_hints[index])
            controls_height = self.win.analysisControlsWidget.height()
            self.win.resize(1400, 1150)
            self.app.processEvents()
            self.assertEqual(self.win.analysisControlsWidget.height(), controls_height)
            self.assertGreater(self.win.analysisLayersWidget.height(), initial_layers_height)

    def test_tabs_and_file_actions(self):
        for name in (
            "sampleTree",
            "channelList",
            "elementList",
            "imageList",
            "sampleSimilaritySamples",
            "sampleSimilarityExcluded",
            "analysisLayerList",
        ):
            view = getattr(self.win, name)
            self.assertIsInstance(view, ItemTreeWidget)
            self.assertEqual(view.rootIsDecorated(), name == "sampleTree")
        tabs = self.win.tabWidget
        self.assertEqual(
            [tabs.tabText(i) for i in range(tabs.count())],
            ["Project data", "Element maps", "Element clusters", "Segmentation", "Relationships"],
        )
        self.assertEqual(tabs.currentIndex(), 0)
        tabs.setCurrentWidget(self.win.analysisTab)
        self.assertIs(tabs.currentWidget(), self.win.analysisTab)
        with patch.object(self.win, "askFileName", return_value=[self.h5]):
            self.win.actionOpenFile.trigger()
        self.assertTrue(self.win.project_data.sources[self.h5].is_open)
        self.assertEqual(self.win.loadedFileComboBox.count(), 1)

    def test_delete_samples_and_files_as_one_selection(self):
        self.win.source_manager.open_files([self.h5, self.tiff])
        self.win.show()
        tree = self.win.sampleTree
        tree.setFocus()
        self.app.processEvents()
        tree.clearSelection()
        self.assertFalse(self.win.removeButton.isEnabled())
        first, second = (tree.topLevelItem(i) for i in range(2))
        remaining_id = second.data(0, self.win.project_tab.NODE_ID_ROLE)
        for item in (first.child(0), first, second.child(0)):
            item.setSelected(True)
        with patch.object(
            QtWidgets.QMessageBox, "question", return_value=QtWidgets.QMessageBox.No
        ) as confirm:
            self.win.removeButton.click()
            confirm.assert_called_once()
            self.assertIn("1 sample and 1 additional file", confirm.call_args.args[2])
            self.assertEqual(len(self.win.project_data.assets), 2)
            confirm.return_value = QtWidgets.QMessageBox.Yes
            QtTest.QTest.keyClick(tree, QtCore.Qt.Key_Delete)
            self.assertEqual(confirm.call_count, 2)
        self.assertEqual(list(self.win.project_data.samples), [remaining_id])
        self.assertFalse(self.win.project_data.assets)
        self.assertTrue(Path(self.h5).exists() and Path(self.tiff).exists())

    def test_element_selection_help_is_shared(self):
        with patch.object(QtWidgets.QMessageBox, "information") as information:
            self.win.sampleElementsHelp.click()
            self.win.projectElementsHelp.click()

        self.assertEqual(information.call_count, 2)
        first = information.call_args_list[0].args
        second = information.call_args_list[1].args
        self.assertEqual(first, second)
        self.assertEqual(first[1], "Element selection")
        self.assertIn("Sample elements in Element maps", first[2])

    def test_element_correlations_reuse_the_session_cache(self):
        self.win.source_manager.open_files([self.h5])
        sample_id = next(iter(self.win.project_data.samples))
        for key in ("Fe", "Zn"):
            self.win.project_data.add_project_channel_from_sample(sample_id, key)

        with patch(
            "exhale.analysis.correlation_controller.correlation_matrix",
            wraps=correlation_matrix,
        ) as calculate:
            self.win.channelsChanged.emit()
            self.assertIsNone(self.win.correlation_controller.element_matrix.result)
            self.win.correlation_controller.calculate_elements()
            result = self.win.correlation_controller.element_matrix.result
            self.win.correlation_controller.calculate_elements()

        self.assertEqual(calculate.call_count, 1)
        self.assertEqual(result.values.shape, (2, 2))
        np.testing.assert_allclose(result.values, np.ones((2, 2)))

        self.win.correlation_controller.element_matrix.copy_table()
        self.assertEqual(
            QtWidgets.QApplication.clipboard().text(),
            "\tFe\tZn\nFe\t1\t1\nZn\t1\t1",
        )

    def test_element_correlation_method_switch_keeps_the_correct_result(self):
        self.win.source_manager.open_files([self.h5])
        project = self.win.project_data
        sample_id = next(iter(project.samples))
        for key in ("Fe", "Zn"):
            project.add_project_channel_from_sample(sample_id, key)
        self.win.channelsChanged.emit()
        self.win.correlationModes.setCurrentWidget(self.win.elementCorrelationTab)
        self.win.tabWidget.setCurrentWidget(self.win.correlationsTab)
        controller = self.win.correlation_controller
        pearson_result = controller.element_matrix.result
        self.assertIs(pearson_result.method, CorrelationMethod.PEARSON)

        selector = self.win.elementCorrelationMethod
        spearman = selector.findData(CorrelationMethod.SPEARMAN.value)
        pearson = selector.currentIndex()

        def wait_for_calculation():
            deadline = monotonic() + 5.0
            while controller._element_worker is not None and monotonic() < deadline:
                QtTest.QTest.qWait(10)
            self.assertIsNone(controller._element_worker)

        selector.setCurrentIndex(spearman)
        self.assertIsNone(controller.element_matrix.result)
        selector.setCurrentIndex(pearson)
        wait_for_calculation()
        self.assertIs(controller.element_matrix.result, pearson_result)

        selector.setCurrentIndex(spearman)
        wait_for_calculation()
        result = controller.element_matrix.result
        self.assertIs(result.method, CorrelationMethod.SPEARMAN)
        self.assertEqual(controller.element_matrix.make_spec().color_bar_label, "Spearman ρ")
        self.assertIs(
            project.matrix_plot_settings[ELEMENT_CORRELATIONS].correlation_method,
            CorrelationMethod.SPEARMAN,
        )

        selector.setCurrentIndex(selector.findData(CorrelationMethod.SPLIT.value))
        wait_for_calculation()
        result = controller.element_matrix.result
        self.assertIs(result.method, CorrelationMethod.SPLIT)
        self.assertTrue(np.isnan(result.values.diagonal()).all())
        self.assertEqual(controller.element_matrix.make_spec().color_bar_label, result.method.label)
        controller.element_matrix.copy_table()
        self.assertEqual(
            QtWidgets.QApplication.clipboard().text(),
            f"{result.method.label}\tFe\tZn\nFe\t\t1\nZn\t1\t",
        )

        self.win.correlation_controller._show_pair(0, 1)
        self.assertIs(self.win.correlationModes.currentWidget(), self.win.elementScatterTab)
        self.assertEqual(self.win.elementScatterX.currentData(), "Zn")
        self.assertEqual(self.win.elementScatterY.currentData(), "Fe")

        self.win.correlationModes.setCurrentWidget(self.win.sampleSimilarityTab)
        self.assertIs(self.win.correlation_controller.element_matrix.result, result)

    def test_scatter_renders_latest_pair_and_toggles_trend_without_recalculation(self):
        window = self.win
        controller = window.correlation_controller
        self.addCleanup(controller.shutdown)
        window.source_manager.open_files([self.h5])
        sample_id = next(iter(window.project_data.samples))
        for key in ("Fe", "Zn"):
            window.project_data.add_project_channel_from_sample(sample_id, key)
        window.channelsChanged.emit()
        window.show()
        window.tabWidget.setCurrentWidget(window.correlationsTab)
        window.correlationModes.setCurrentWidget(window.elementScatterTab)
        window.elementScatterTrend.setChecked(True)
        for mode in (1, 0):
            window.elementScatterPresentation.setCurrentIndex(mode)
            deadline = monotonic() + 5
            while not window.saveElementScatterPlot.isEnabled() and monotonic() < deadline:
                QtTest.QTest.qWait(10)
            self.assertTrue(
                window.saveElementScatterPlot.isEnabled(), window.elementScatterStatus.text()
            )
            plot = controller.scatter_plot
            self.assertEqual(plot.scatter_chart.density is not None, bool(mode))
            self.assertEqual(plot.scatter_chart.trend.label, "Pearson r = 1")
            self.assertIn("12 pixels", window.elementScatterStatus.text())
        self.assertIsNotNone(plot.point_image.image)
        self.assertGreater(plot.scatter_plot.viewRange()[0][1], 12)
        result = controller._scatter_result
        window.elementScatterTrend.click()
        self.assertIsNone(plot.scatter_chart.trend)
        self.assertIs(controller._scatter_result, result)

    def test_element_cluster_mask_input_tracks_the_analysis_method(self):
        from exhale.data.projectdata import ClusteringParameters, ClusteringResult
        from exhale.xrf_refcopy.xrf_sample_class import XRFSample

        self.win.source_manager.open_files([self.h5])
        project = self.win.project_data
        sample = next(iter(project.samples.values()))
        keys = ("Fe", "Zn")
        for key in keys:
            project.add_project_channel_from_sample(sample.sample_id, key)
        self.win.channelsChanged.emit()
        self.win.correlationModes.setCurrentWidget(self.win.elementCorrelationTab)
        self.win.tabWidget.setCurrentWidget(self.win.correlationsTab)
        self.win.elementCorrelationMasks.setChecked(True)
        controller = self.win.correlation_controller
        self.assertIsNone(controller.element_matrix.result)
        self.assertIn("Missing cluster masks", self.win.elementCorrelationStatus.text())

        xrf_sample = XRFSample(sample.name)
        for index, key in enumerate(keys):
            xrf_sample.add_element(key, self.data)
            mask = self.data <= 6 if index == 0 else self.data > 6
            xrf_sample.elements[key].cluster_labels = np.where(mask, self.data, 0)
        project.set_clustering_result(
            ClusteringResult(
                sample.sample_id,
                tuple(sample.channels[key].ref for key in keys),
                ClusteringParameters(),
                xrf_sample,
                method_id="otsu",
            )
        )
        project.analysis_clustering_method = "otsu"
        self.win.clusteringResultsChanged.emit()

        def wait_for_calculation():
            deadline = monotonic() + 5.0
            while controller._element_worker is not None and monotonic() < deadline:
                QtTest.QTest.qWait(10)
            self.assertIsNone(controller._element_worker)

        wait_for_calculation()
        result = controller.element_matrix.result
        self.assertTrue(result.cluster_masks)
        np.testing.assert_allclose(result.values, [[1.0, -1.0], [-1.0, 1.0]])

        method = self.win.elementCorrelationMethod
        method.setCurrentIndex(method.findData(CorrelationMethod.MANDERS.value))
        region = self.win.elementCorrelationRegion
        region.setCurrentIndex(region.findData(CorrelationRegion.REVIEWED_NUCLEI.value))
        self.assertIsNone(controller.element_matrix.result)
        self.assertIn("reviewed", self.win.elementCorrelationStatus.text())
        labels = (self.data <= 6).astype(np.uint32)
        candidate = project.add_segmentation_candidate(
            SegmentationResult(
                sample.sample_id,
                "stardist",
                sample.channels["Fe"].ref,
                SegmentationParameters(),
                SegmentationOutput(labels, "model", "1"),
            )
        )
        project.segmentation_histories[sample.sample_id].set_reviewed(candidate.candidate_id)
        project.add_segmentation_candidate(
            SegmentationResult(
                sample.sample_id,
                "stardist",
                sample.channels["Fe"].ref,
                SegmentationParameters(),
                SegmentationOutput(1 - labels, "model", "1"),
            )
        )
        self.win.segmentationResultsChanged.emit()
        wait_for_calculation()
        result = controller.element_matrix.result
        self.assertEqual(result.segmentation_reference.candidate_id, candidate.candidate_id)
        self.assertEqual(controller.element_matrix.make_spec().levels, (0.0, 1.0))
        np.testing.assert_allclose(result.values, [[1.0, 0.0], [1.0, 0.0]])

        controller._show_pair(0, 1)
        scatter_region = self.win.elementScatterRegion
        self.assertEqual(scatter_region.currentData(), CorrelationRegion.REVIEWED_NUCLEI.value)

        def wait_for_scatter(count):
            deadline = monotonic() + 5.0
            while controller._scatter_result is None and monotonic() < deadline:
                QtTest.QTest.qWait(10)
            self.assertEqual(controller._scatter_result.count, count)
            self.assertFalse(self.win.elementScatterBlockTest.isEnabled())

        wait_for_scatter(6)
        scatter_region.setCurrentIndex(
            scatter_region.findData(CorrelationRegion.CLUSTER_UNION.value)
        )
        wait_for_scatter(12)
        self.assertEqual(region.currentData(), CorrelationRegion.REVIEWED_NUCLEI.value)
        self.win.correlationModes.setCurrentWidget(self.win.elementCorrelationTab)
        wait_for_calculation()

        project.analysis_clustering_method = "triangle"
        self.win.clusteringResultsChanged.emit()
        self.assertIsNone(controller.element_matrix.result)
        self.assertIn("Missing cluster masks", self.win.elementCorrelationStatus.text())

        self.win.correlationModes.setCurrentWidget(self.win.elementScatterTab)
        self.assertIn("Missing cluster masks", self.win.elementScatterStatus.text())
        scatter_region.setCurrentIndex(scatter_region.findData(CorrelationRegion.FULL_MAP.value))
        self.win.elementScatterX.setCurrentIndex(self.win.elementScatterX.findData("Fe"))
        self.win.elementScatterY.setCurrentIndex(self.win.elementScatterY.findData("Zn"))
        self.win.elementScatterBlockSize.setValue(1)
        self.win.elementScatterBlockTest.click()
        deadline = monotonic() + 5.0
        while controller._block_worker is not None and monotonic() < deadline:
            QtTest.QTest.qWait(10)
        self.assertIn("p = 0.005", self.win.elementScatterBlockStatus.text())

    def test_region_measurements_export_the_reviewed_revision_and_source(self):
        self.win.source_manager.open_files([self.h5])
        project = self.win.project_data
        sample = next(iter(project.samples.values()))
        ref = sample.channels["Fe"].ref
        project.add_project_channel_from_sample(sample.sample_id, "Fe")
        self.win.channelsChanged.emit()

        nuclei = np.zeros(self.data.shape, dtype=np.uint32)
        nuclei[0, 0] = 4
        reviewed = project.add_segmentation_candidate(
            SegmentationResult(
                sample.sample_id,
                "stardist",
                ref,
                SegmentationParameters(),
                SegmentationOutput(nuclei, "model", "1"),
            )
        )
        history = project.segmentation_histories[sample.sample_id]
        history.set_reviewed(reviewed.candidate_id)
        active = project.add_segmentation_candidate(
            SegmentationResult(
                sample.sample_id,
                "stardist",
                ref,
                SegmentationParameters(),
                SegmentationOutput(np.fliplr(nuclei), "model", "1"),
            )
        )
        self.assertIs(history.active, active)
        self.win.regionRingWidth.setValue(0)
        controller = self.win.region_controller
        self.addCleanup(controller.shutdown)
        self.assertIsNone(controller.worker)
        self.assertIsNone(controller.inputs)
        self.win.tabWidget.setCurrentWidget(self.win.correlationsTab)
        self.win.correlationModes.setCurrentWidget(self.win.regionMeasurementsTab)
        deadline = monotonic() + 5.0
        while controller.worker is not None and monotonic() < deadline:
            QtTest.QTest.qWait(10)
        self.assertIsNone(controller.worker)
        self.assertTrue(self.win.regionExport.isEnabled())
        output = Path(self.temp.name) / "regions.csv"
        with (
            patch.object(
                self.win.project_manager, "default_export_directory", return_value=self.temp.name
            ),
            patch.object(self.win, "askFileName", return_value=str(output)),
        ):
            controller.export()
        with output.open() as handle:
            (row,) = DictReader(handle)
        self.assertEqual(row["Nucleus ID"], "4")
        self.assertEqual(float(row["Mean abundance"]), 1.0)
        self.assertEqual(row["segmentation_revision"], reviewed.revision_id)
        self.assertEqual(row["source_id"], ref.source_id)
        self.assertEqual(row["source_item"], ref.item_id)
        history.set_reviewed(active.candidate_id)
        self.win.segmentationResultsChanged.emit()
        self.assertFalse(self.win.regionExport.isEnabled())
        self.win.regionRingWidth.setValue(2)
        self.win.regionRingWidth.setValue(3)
        deadline = monotonic() + 5.0
        while controller.worker is not None and monotonic() < deadline:
            QtTest.QTest.qWait(10)
        self.assertEqual(controller.inputs.reference.revision_id, active.revision_id)
        self.assertEqual(controller.inputs.settings.ring_width_px, 3)
        self.assertTrue(self.win.regionExport.isEnabled())

    def test_distance_help_follows_measure(self):
        for index in (0, 1, 2, 3, 4):
            self.win.clusterDistanceValue.setCurrentIndex(index)
            text = self.win.clusterDistanceHelp.toPlainText()
            self.assertTrue(text.startswith("Rows show source elements"))
            self.assertEqual("random arrangements" in text, index in (2, 3))
            self.assertEqual("percentile" in text, index == 3)
            self.assertIn("centroid", text)

    def test_sample_similarity_shows_placeholder_until_background_result(self):
        files = []
        for index in range(2):
            filename = str(Path(self.temp.name) / f"similarity-{index}.h5")
            with h5py.File(filename, "w") as handle:
                handle.attrs["default"] = "entry"
                group = handle.create_group("entry/plotselect")
                for key, values in (
                    ("Fe", self.data),
                    ("Zn", self.data * 2),
                    ("P", self.data.T.reshape(3, 4)),
                ):
                    group.create_dataset(key, data=values)
            files.append(filename)
        self.win.source_manager.open_files(files)
        sample_id = next(iter(self.win.project_data.samples))
        for key in ("Fe", "Zn", "P"):
            self.win.project_data.add_project_channel_from_sample(sample_id, key)
        self.win.channelsChanged.emit()

        controller = self.win.correlation_controller
        self.addCleanup(controller.shutdown)
        controller.calculate_samples(show_errors=False)
        self.assertIsNone(controller.similarity_matrix.result)
        self.assertFalse(controller._similarity_placeholder.isHidden())
        worker = controller._similarity_worker
        self.assertTrue(worker.wait(5000))
        self.app.processEvents()
        result = controller.similarity_matrix.result
        self.assertEqual(result.values.shape, (2, 2))
        self.assertTrue(controller._similarity_placeholder.isHidden())
        controller.calculate_samples(show_errors=False)
        self.assertIs(controller.similarity_matrix.result, result)
        self.assertIsNone(controller._similarity_worker)

        from exhale.analysis.cohort_dialog import CohortDialog

        self.assertTrue(self.win.sampleSimilarityCohort.isEnabled())
        dialog = CohortDialog(self.win, result)
        self.addCleanup(dialog.close)
        self.assertEqual(dialog._table_model.rowCount(), 3)
        dialog.cohortGroups.item(0, 1).setText("Control")
        dialog.cohortGroups.item(1, 1).setText("Treatment")
        self.assertFalse(self.win.project_data.sample_groups)
        dialog.cohortSaveGroups.click()
        self.assertEqual(
            self.win.project_data.sample_groups,
            dict(zip(result.sample_ids, ("Control", "Treatment"), strict=True)),
        )
        dialog.cohortMantel.click()
        self.assertTrue(dialog.worker.wait(5000))
        self.app.processEvents()
        self.assertTrue(dialog.cohortExport.isEnabled())
        self.assertEqual(dialog._table_model.table.iloc[0]["Permutations"], 6)
        output = Path(self.temp.name) / "cohort.csv"
        with (
            patch.object(
                self.win.project_manager, "default_export_directory", return_value=self.temp.name
            ),
            patch.object(self.win, "askFileName", return_value=str(output)),
        ):
            dialog.cohortExport.click()
        with output.open() as handle:
            (row,) = DictReader(handle)
        self.assertEqual(row["first_sample_id"], result.sample_ids[0])
        self.assertEqual(row["second_sample_id"], result.sample_ids[1])
        self.assertEqual(row["Permutations"], "6")

    def test_element_pca_exports_loadings_and_the_selected_component(self):
        from tifffile import TiffFile

        self.win.source_manager.open_files([self.h5])
        project = self.win.project_data
        sample = next(iter(project.samples.values()))
        for key in ("Fe", "Zn"):
            project.add_project_channel_from_sample(sample.sample_id, key)
        self.win.channelsChanged.emit()
        self.assertIsNone(self.win.pca_controller.worker)
        self.assertIsNone(self.win.pca_controller.result)
        self.win.tabWidget.setCurrentWidget(self.win.correlationsTab)
        self.win.correlationModes.setCurrentWidget(self.win.elementPcaTab)
        controller = self.win.pca_controller
        self.addCleanup(controller.shutdown)
        self.assertTrue(controller.worker.wait(5000))
        self.app.processEvents()
        self.assertEqual(self.win.pcaComponent.count(), 2)
        self.assertEqual(controller.table.rowCount(), 2)
        self.assertIn("squared signal", self.win.pcaComponentStats.text())
        self.assertEqual(self.win.pcaStatus.text(), "")
        loading = controller.table.index(0, 1)
        self.assertRegex(loading.data(), r"^-?0\.\d{6}$")
        self.win.pcaLoadings.setCurrentIndex(loading)
        self.win.pcaLoadings.copy()
        self.assertEqual(float(self.app.clipboard().text()), controller.result.loadings[0, 0])
        self.win.pcaLogScale.click()
        # The two proportional maps give only one nonzero component.
        y_min, y_max = controller.scree_plot.viewRange()[1]
        self.assertLess(y_max - y_min, 2)
        self.assertTrue(y_min < 2 < y_max)
        self.win.pcaPalette.setCurrentIndex(1)
        self.assertIsNotNone(controller.result)

        output = Path(self.temp.name)
        with (
            patch.object(
                self.win.project_manager, "default_export_directory", return_value=self.temp.name
            ),
            patch.object(
                self.win,
                "askFileName",
                side_effect=[
                    str(output / "pca.csv"),
                    str(output / "pc-2.tif"),
                    str(output / "plot.png"),
                    str(output / "scree.svg"),
                ],
            ),
        ):
            self.win.pcaExportTable.click()
            self.win.pcaComponent.setCurrentIndex(1)
            self.win.pcaExportMap.click()
            QtCore.QTimer.singleShot(0, lambda: self.app.activeModalWidget().accept())
            controller.screenshot_button.click()
            QtCore.QTimer.singleShot(0, lambda: self.app.activeModalWidget().accept())
            self.win.pcaExportScree.click()

        self.assertIn("Squared signal (%)", (output / "scree.svg").read_text())

        with Image.open(output / "plot.png") as screenshot:
            self.assertEqual(screenshot.format, "PNG")

        with (output / "pca.csv").open() as handle:
            rows = list(DictReader(handle))
        self.assertEqual(len(rows), 4)
        self.assertEqual(rows[0]["source_item"], sample.channels["Fe"].ref.item_id)
        self.assertEqual(rows[0]["fraction_type"], "Squared signal")
        with TiffFile(output / "pc-2.tif") as handle:
            np.testing.assert_array_equal(handle.asarray(), controller.result.scores[1])
            self.assertIn('"component": 2', handle.pages[0].description)
        self.win.pcaCenter.setChecked(True)
        self.assertIsNone(controller.result)
        self.assertFalse(self.win.pcaExportMap.isEnabled())
        self.assertTrue(project.pca_settings.center)
        self.assertFalse(controller.scree_curve.isVisible())
        self.win.pcaScale.toggle()
        self.win.pcaCenter.toggle()
        deadline = monotonic() + 5.0
        while controller.worker is not None and monotonic() < deadline:
            QtTest.QTest.qWait(10)
        self.assertEqual(controller.inputs.settings, project.pca_settings)
        self.assertTrue(controller.scree_curve.isVisible())

    def test_active_tab_is_restored_from_global_settings_without_dirtying_project(self):
        settings = self.win.settings
        had_value = settings.contains(ACTIVE_TAB_SETTINGS_KEY)
        previous = settings.value(ACTIVE_TAB_SETTINGS_KEY)
        self.addCleanup(
            lambda: (
                settings.setValue(ACTIVE_TAB_SETTINGS_KEY, previous)
                if had_value
                else settings.remove(ACTIVE_TAB_SETTINGS_KEY)
            )
        )
        settings.setValue(ACTIVE_TAB_SETTINGS_KEY, self.win.dataTab.objectName())

        self.win._restore_active_tab()

        self.assertIs(self.win.tabWidget.currentWidget(), self.win.dataTab)
        self.assertFalse(self.win.project_state_manager.is_dirty)

    def test_all_main_window_splitters_are_saved_as_application_state(self):
        settings = self.win.settings
        expected_names = {
            "project_data",
            "splitter",
            "analysis",
            "analysis_right",
            "clustering",
            "clustering_right",
            "element_correlations",
            "element_pca",
            "element_scatter",
            "sample_similarities",
            "cluster_distances",
        }
        self.assertEqual(set(self.win._splitter_initializers), expected_names)
        previous = {}
        for name in expected_names:
            key = f"{SPLITTER_SETTINGS_PREFIX}/{name}"
            previous[key] = (settings.contains(key), settings.value(key))

        def restore_settings():
            for initializer in self.win._splitter_initializers.values():
                initializer.initialized = False
            for key, (existed, value) in previous.items():
                if existed:
                    settings.setValue(key, value)
                else:
                    settings.remove(key)

        self.addCleanup(restore_settings)
        for index, initializer in enumerate(self.win._splitter_initializers.values(), start=1):
            initializer.initialized = True
            initializer.splitter.setSizes(
                [index * (pane + 1) * 100 for pane in range(initializer.splitter.count())]
            )

        self.win._save_splitter_states()

        for name, initializer in self.win._splitter_initializers.items():
            key = f"{SPLITTER_SETTINGS_PREFIX}/{name}"
            self.assertEqual(settings.value(key), initializer.splitter.saveState())

    def test_tiff_decoder_dependency_error_is_explained_and_import_is_rolled_back(self):
        error = ValueError("<COMPRESSION.LZW: 5> requires the 'imagecodecs' package")

        with (
            patch("exhale.data.source_refs.LoadedSource.load_array", side_effect=error),
            patch.object(QtWidgets.QMessageBox, "warning") as warning,
            patch.object(
                self.win.project_data,
                "register_source",
                wraps=self.win.project_data.register_source,
            ) as register_source,
        ):
            self.win.source_manager.open_files([self.tiff])

        register_source.assert_called_once()
        self.assertNotIn(self.tiff, self.win.project_data.assets)
        self.assertFalse(self.win.project_data.samples)
        _parent, title, message = warning.call_args.args
        self.assertEqual(title, "Cannot read TIFF file")
        self.assertIn("optional Python package imagecodecs", message)
        self.assertIn(self.tiff, message)
        self.assertNotIn("Traceback", message)

    def test_unreadable_tiff_does_not_block_enabling_hdf5_element(self):
        self.win.source_manager.open_files([self.h5])
        tiff_source = open_source(self.tiff)
        tiff_sample = self.win.project_data.register_source(tiff_source)
        tiff_channel = next(iter(tiff_sample.channels.values()))
        self.win.project_data.add_project_channel(tiff_channel.key, tiff_channel.name)
        tiff_source.load_array = Mock(
            side_effect=ValueError("<COMPRESSION.LZW: 5> requires the 'imagecodecs' package")
        )
        tiff_channel.data_source.release_cache()
        self.win.project_tab.refresh_channels()
        hdf5_item = next(
            self.win.channelList.topLevelItem(row)
            for row in range(self.win.channelList.topLevelItemCount())
            if self.win.channelList.topLevelItem(row).data(0, ElementListWidget.CHANNEL_KEY_ROLE)
            == "Fe"
        )

        with patch.object(QtWidgets.QMessageBox, "warning") as warning:
            hdf5_item.setCheckState(0, QtCore.Qt.CheckState.Checked)
            self.assertIn("Fe", self.win.project_data.project_channels)
            hdf5_item.setCheckState(0, QtCore.Qt.CheckState.Unchecked)

        self.assertNotIn("Fe", self.win.project_data.project_channels)
        self.assertTrue(self.win.element_controller.has_settings_failure(tiff_channel.ref))
        warning.assert_called_once()

    def test_image_element_is_suspended_and_restored_with_channel_selection(self):
        self.win.source_manager.open_files([self.h5])
        sample = self.win.element_controller.current_sample()
        channels = sample.channels
        settings = {
            key: self.win.element_controller.ensure_settings(channel.ref)
            for key, channel in channels.items()
        }
        for key, channel in channels.items():
            self.win.project_data.add_project_channel(key, channel.name, settings[key])

        image = ImageSettings(
            "Composed", sample_id=sample.sample_id, sample_source_ids=sample.asset_ids
        )
        image.setElement(0, settings["Fe"], "Fe")
        image.createElementOverride(0).name = "Image iron"
        image.setElement(1, settings["Zn"], "Zn")
        self.win.project_data.images = {1: image}
        self.win.element_controller.effective_channels_changed()

        self.win.project_data.remove_project_channel("Fe")
        self.win.element_controller.effective_channels_changed()

        self.assertNotIn(0, image.elements)
        suspended, key, overridden = image.suspended_elements[0]
        self.assertEqual((suspended.name, key, overridden), ("Image iron", "Fe", True))
        for box in self.win.imageElementBoxes:
            self.assertEqual(
                self.win.image_controller.combo_index_for_data(box.combo, settings["Fe"].ref),
                -1,
            )
        serialized = projectio._imagesettings_to_json(1, image)
        self.assertNotIn("suspended_elements", serialized)
        restored = projectio._imagesettings_from_json(serialized, self.win.project_data)
        self.assertNotIn(0, restored.elements)
        self.assertIs(restored.elements[1], settings["Zn"])
        self.assertFalse(restored.suspended_elements)

        self.win.project_data.add_project_channel("Fe", "Fe", settings["Fe"])
        self.win.element_controller.effective_channels_changed()

        self.assertEqual(image.elements[0].name, "Image iron")
        self.assertIn(0, image.element_overrides)
        self.assertNotIn(0, image.suspended_elements)

        self.win.project_data.remove_project_channel("Fe")
        self.win.element_controller.effective_channels_changed()
        image.setElement(0, settings["Zn"], "Zn")
        self.win.project_data.add_project_channel("Fe", "Fe", settings["Fe"])
        self.win.element_controller.effective_channels_changed()

        self.assertIs(image.elements[0], settings["Zn"])
        self.assertNotIn(0, image.suspended_elements)

    def test_committing_unchanged_sample_path_closes_editor_without_reopening(self):
        self.win.source_manager.open_files([self.h5])
        tree = self.win.sampleTree
        file_item = tree.topLevelItem(0).child(0)
        source = self.win.project_data.assets[self.h5].source
        handle = source.handle

        tree.setCurrentItem(file_item)
        tree.editItem(file_item, 0)
        self.app.processEvents()
        editor = tree.findChild(QtWidgets.QLineEdit)
        self.assertIsNotNone(editor)
        QtTest.QTest.keyClick(editor, QtCore.Qt.Key_Return)
        QtTest.QTest.qWait(10)

        file_item = tree.topLevelItem(0).child(0)
        self.assertEqual(file_item.text(0), Path(self.h5).name)
        self.assertIs(source.handle, handle)

    def test_sample_tree_shows_dimensions_and_override_counts(self):
        self.win.source_manager.open_files([self.h5, self.tiff, self.multichannel_tiff])
        tree = self.win.sampleTree
        hdf5_sample = tree.topLevelItem(0)
        hdf5_file = hdf5_sample.child(0)
        tiff_sample = tree.topLevelItem(1)
        tiff_file = tiff_sample.child(0)
        multichannel_tiff_file = tiff_sample.child(1)

        self.assertEqual(tree.headerItem().text(1), "Size")
        self.assertEqual(self.win.channelList.headerItem().text(1), "In samples")
        self.assertEqual(hdf5_sample.text(1), "4×3")
        self.assertEqual(hdf5_sample.text(2), "0/2")
        self.assertEqual(hdf5_file.childCount(), 0)
        self.assertEqual(tiff_file.childCount(), 0)
        self.assertEqual(tiff_file.text(2), "image")
        self.assertEqual(
            hdf5_file.icon(0).cacheKey(), icons.icon(icons.IconName.FILE_DATA).cacheKey()
        )
        self.assertEqual(
            tiff_file.icon(0).cacheKey(), icons.icon(icons.IconName.ELEMENT).cacheKey()
        )
        self.assertEqual(
            multichannel_tiff_file.icon(0).cacheKey(),
            icons.icon(icons.IconName.FILE_MULTICHANNEL_IMAGE).cacheKey(),
        )
        self.assertEqual(self.win.projectDataSplitter.count(), 2)
        self.assertIs(self.win.projectDataSplitter.widget(1), self.win.channelsPane)

        sample_id = hdf5_sample.data(0, self.win.project_tab.NODE_ID_ROLE)
        self.win.loadedFileComboBox.setCurrentIndex(self.win.loadedFileComboBox.findData(sample_id))
        self.win.project_data.override_sample_channel(sample_id, "Fe")
        self.win.project_tab.refresh_map_counts()
        self.assertEqual(hdf5_sample.text(2), "1/2 (+1 -0)")
        self.win.show()
        self.app.processEvents()
        self.assertFalse(tree.viewport().grab().isNull())

        project_item = next(
            self.win.channelList.topLevelItem(row)
            for row in range(self.win.channelList.topLevelItemCount())
            if self.win.channelList.topLevelItem(row).data(0, ElementListWidget.CHANNEL_KEY_ROLE)
            == "Fe"
        )
        project_item.setCheckState(0, QtCore.Qt.CheckState.Checked)
        self.assertEqual(hdf5_sample.text(2), "1/2")
        self.assertEqual(project_item.text(1), "1/2")
        self.assertEqual(
            project_item.toolTip(1),
            "Available: 1/2 samples\nProject default: included\nSample exclusions: 0",
        )
        self.assertEqual(
            tiff_sample.toolTip(2),
            "Project elements: 4 included, 1 unavailable, 0 excluded.\nExtra elements: 0 included.",
        )
        sample_item = next(
            self.win.elementList.topLevelItem(row)
            for row in range(self.win.elementList.topLevelItemCount())
            if self.win.elementList.topLevelItem(row).data(0, ElementListWidget.CHANNEL_KEY_ROLE)
            == "Fe"
        )
        self.assertTrue(sample_item.data(0, ElementListWidget.SAMPLE_PROJECT_ENABLED_ROLE))
        self.win.project_data.skip_sample_channel(sample_id, "Fe")
        self.win.project_tab.refresh_map_counts()
        self.assertEqual(hdf5_sample.text(2), "0/2 (+0 -1)")
        self.assertEqual(
            hdf5_sample.toolTip(2),
            "Project elements: 0 included, 4 unavailable, 1 excluded.\nExtra elements: 0 included.",
        )

    def test_sample_element_state_cycles_only_when_its_indicator_is_clicked(self):
        self.win.source_manager.open_files([self.h5])
        element_list = self.win.elementList
        element_list.setCurrentItem(element_list.topLevelItem(0))
        item = element_list.currentItem()
        sample_id = self.win.project_tab.selected_sample_id()
        key = item.data(0, ElementListWidget.CHANNEL_KEY_ROLE)
        initial = self.win.project_data.sample_channel_state(sample_id, key)
        delegate = element_list.itemDelegate()
        self.assertIsInstance(delegate, SampleElementCheckDelegate)
        self.assertEqual(item.checkState(0), QtCore.Qt.CheckState.PartiallyChecked)
        self.assertTrue(item.icon(0).isNull())
        index = element_list.indexFromItem(item)
        option = QtWidgets.QStyleOptionViewItem()
        option.rect = element_list.visualRect(index)
        option.widget = element_list
        delegate.initStyleOption(option, index)
        option = delegate._style_option(option, index)

        QtTest.QTest.mouseClick(
            element_list.viewport(),
            QtCore.Qt.MouseButton.LeftButton,
            pos=delegate.indicator_rect(option, index).center(),
        )
        cycled = self.win.project_data.sample_channel_state(sample_id, key)
        self.assertNotEqual(cycled, initial)

        item = element_list.currentItem()
        row_rect = element_list.visualItemRect(item)
        QtTest.QTest.mouseClick(
            element_list.viewport(),
            QtCore.Qt.MouseButton.LeftButton,
            pos=QtCore.QPoint(row_rect.right() - 2, row_rect.center().y()),
        )
        self.assertEqual(self.win.project_data.sample_channel_state(sample_id, key), cycled)

    def test_reloading_icons_does_not_replace_project_files(self):
        self.win.source_manager.open_files([self.h5])

        with patch.object(self.win.source_manager, "replace_project_asset_path") as replace:
            icons.initialize()
            self.win.project_tab.reload_icons()
            self.app.processEvents()

        replace.assert_not_called()

    def test_refresh_preserves_existing_expansion_and_expands_new_samples(self):
        self.win.source_manager.open_files([self.h5])
        tree = self.win.sampleTree
        original_sample_id = tree.topLevelItem(0).data(0, self.win.project_tab.NODE_ID_ROLE)
        tree.topLevelItem(0).setExpanded(True)

        self.win.source_manager.open_files([self.tiff])

        items = {
            tree.topLevelItem(row).data(0, self.win.project_tab.NODE_ID_ROLE): tree.topLevelItem(
                row
            )
            for row in range(tree.topLevelItemCount())
        }
        self.assertTrue(items[original_sample_id].isExpanded())
        new_sample_id = next(sample_id for sample_id in items if sample_id != original_sample_id)
        self.assertTrue(items[new_sample_id].isExpanded())

    def test_space_toggles_all_selected_project_elements(self):
        self.win.source_manager.open_files([self.h5])
        element_list = self.win.project_tab.channelList
        self.assertEqual(
            element_list.selectionMode(),
            QtWidgets.QAbstractItemView.SelectionMode.ExtendedSelection,
        )
        for row in range(element_list.topLevelItemCount()):
            element_list.topLevelItem(row).setSelected(True)
        element_list.setCurrentItem(
            element_list.topLevelItem(0), 0, QtCore.QItemSelectionModel.SelectionFlag.NoUpdate
        )

        QtTest.QTest.keyClick(element_list, QtCore.Qt.Key_Space)
        self.assertEqual(set(self.win.project_data.project_channels), {"Fe", "Zn"})
        self.assertTrue(
            all(
                element_list.topLevelItem(row).checkState(0) == QtCore.Qt.CheckState.Checked
                for row in range(element_list.topLevelItemCount())
            )
        )

        QtTest.QTest.keyClick(element_list, QtCore.Qt.Key_Space)
        self.assertFalse(self.win.project_data.project_channels)

    def test_project_element_indicator_updates_project_state(self):
        self.win.source_manager.open_files([self.h5])
        self.win.show()
        self.app.processEvents()
        element_list = self.win.project_tab.channelList
        item = element_list.topLevelItem(0)
        delegate = element_list.itemDelegateForColumn(0)
        self.assertIsInstance(delegate, IconCheckDelegate)
        self.assertTrue(item.icon(0).isNull())

        index = element_list.indexFromItem(item)
        option = QtWidgets.QStyleOptionViewItem()
        option.rect = element_list.visualRect(index)
        option.widget = element_list
        delegate.initStyleOption(option, index)
        QtTest.QTest.mouseClick(
            element_list.viewport(),
            QtCore.Qt.MouseButton.LeftButton,
            pos=delegate.indicator_rect(option, index).center(),
        )

        key = item.data(0, ElementListWidget.CHANNEL_KEY_ROLE)
        self.assertEqual(item.checkState(0), QtCore.Qt.CheckState.Checked)
        self.assertIn(key, self.win.project_data.project_channels)

    def test_edit_actions_follow_focus_and_copy_table_selection(self):
        import pandas as pd

        window = self.win
        window.show()
        window.activateWindow()
        window.tabWidget.setCurrentWidget(window.correlationsTab)
        window.correlationModes.setCurrentWidget(window.regionMeasurementsTab)
        view = window.regionMeasurementsTable
        window.region_controller.table.set_table(
            pd.DataFrame({"ID": [1, 2], "Element": ["Fe", "Zn"]})
        )
        view.setFocus()
        self.app.processEvents()
        self.assertTrue(window.actionAbout.shortcut().isEmpty())
        self.assertFalse(window.actionCopy.isEnabled())
        QtTest.QTest.keyClick(view, QtCore.Qt.Key_A, QtCore.Qt.ControlModifier)
        self.assertTrue(window.actionCopy.isEnabled())
        self.assertFalse(window.actionCut.isEnabled())
        window.actionCopy.trigger()
        self.assertEqual(self.app.clipboard().text(), "ID\tElement\n1\tFe\n2\tZn")
        view.selectionModel().select(view.model().index(0, 1), QtCore.QItemSelectionModel.Deselect)
        QtTest.QTest.keyClick(view, QtCore.Qt.Key_C, QtCore.Qt.ControlModifier)
        self.assertEqual(self.app.clipboard().text(), "1\t\n2\tZn")
        view.clearSelection()
        view.selectColumn(1)
        window.actionCopy.trigger()
        self.assertEqual(self.app.clipboard().text(), "Element\nFe\nZn")
        window.region_controller.table.set_table(
            pd.DataFrame({"Value": [1.2345678901234567, np.nan, 0.0]})
        )
        self.assertEqual(view.model().index(0, 0).data(), "1.23457")
        view.selectAll()
        window.actionCopy.trigger()
        self.assertEqual(self.app.clipboard().text(), "Value\n1.2345678901234567\n\n0.0")
        window.region_controller.table.set_table(pd.DataFrame({"Element": ["Fe"]}))
        view.selectAll()
        window.actionCopy.trigger()
        self.assertEqual(self.app.clipboard().text(), "Fe")
        window.tabWidget.setCurrentWidget(window.projectDataTab)
        window.sampleTree.setFocus()
        self.assertFalse(window.actionCopy.isEnabled())

    def test_edit_actions_respect_editable_and_read_only_text(self):
        window = self.win
        window.show()
        window.activateWindow()
        editor = QtWidgets.QLineEdit("sample", window)
        editor.show()
        editor.setFocus()
        self.app.processEvents()
        window.actionSelectAll.trigger()
        window.actionCut.trigger()
        self.assertEqual(editor.text(), "")
        window.actionPaste.trigger()
        self.assertEqual(editor.text(), "sample")
        window.tabWidget.setCurrentWidget(window.correlationsTab)
        window.correlationModes.setCurrentWidget(window.clusterDistanceTab)
        window.clusterDistanceHelp.setFocus()
        window.actionSelectAll.trigger()
        self.assertTrue(window.actionCopy.isEnabled())
        self.assertFalse(window.actionCut.isEnabled())
        self.assertFalse(window.actionPaste.isEnabled())

    def test_action_icons_have_fallbacks(self):
        for name in (
            "actionOpenFile",
            "actionOpenProject",
            "actionSaveProject",
            "actionSettings",
            "actionAbout",
            "actionQuit",
        ):
            with self.subTest(action=name):
                self.assertFalse(getattr(self.win, name).icon().isNull())

    def test_clearing_project_closes_sources_without_intermediate_ui_refresh(self):
        self.win.source_manager.open_files([self.h5, self.tiff])
        with patch.object(
            self.win.source_manager,
            "close_source_handles",
            wraps=self.win.source_manager.close_source_handles,
        ) as close_all:
            self.win.clear_project()

        close_all.assert_called_once_with()

    def test_new_hdf5_sample_materializes_inherited_channel_before_refresh(self):
        self.win.source_manager.open_files([self.h5])
        first_sample = next(iter(self.win.project_data.samples.values()))
        channel = first_sample.channels["Fe"]
        settings = self.win.element_controller.ensure_settings(channel.ref)
        self.win.project_data.add_project_channel("Fe", channel.name, settings)
        self.win.element_controller.effective_channels_changed()

        second_h5 = str(Path(self.temp.name) / "second.h5")
        with h5py.File(second_h5, "w") as f:
            f.attrs["default"] = "entry"
            group = f.create_group("entry/plotselect")
            group.create_dataset("Fe", data=self.data)
        self.win.source_manager.open_files([second_h5])

        second_sample = self.win.project_data.samples[
            self.win.project_data.assets[second_h5].sample_id
        ]
        self.assertIn(second_sample.channels["Fe"].ref, self.win.project_data.element_settings)

    def test_duplicate_channel_uses_current_error_dialog_without_partial_addition(self):
        self.win.source_manager.open_files([self.h5])
        sample_id = next(iter(self.win.project_data.samples))
        duplicate_h5 = str(Path(self.temp.name) / "duplicate.h5")
        with h5py.File(duplicate_h5, "w") as f:
            f.attrs["default"] = "entry"
            group = f.create_group("entry/plotselect")
            group.create_dataset("Fe", data=self.data)

        with patch.object(self.win, "show_error") as show_error:
            self.win.source_manager.open_files([duplicate_h5], sample_id=sample_id)

        self.assertNotIn(duplicate_h5, self.win.project_data.assets)
        summary, details = show_error.call_args.args[:2]
        self.assertIn("same channel key", summary)
        self.assertIn("Channel key: Fe", details)
        self.assertIn("DuplicateChannelError", details)

    def test_project_tiff_batch_creates_one_sample(self):
        second = str(Path(self.temp.name) / "sample_Zn.tiff")
        Image.fromarray(self.data).save(second)

        self.win.source_manager.open_files([self.tiff, second])

        self.assertEqual(len(self.win.project_data.samples), 1)
        sample = next(iter(self.win.project_data.samples.values()))
        self.assertEqual(sample.asset_ids, [self.tiff, second])
        self.assertEqual(len(sample.channels), 2)
        self.assertEqual(set(self.win.project_data.project_channels), set(sample.channels))

    def test_tiff_channel_already_in_project_is_used_by_new_sample(self):
        first = str(Path(self.temp.name) / "control_Fe_K.tiff")
        second = str(Path(self.temp.name) / "treated_Fe_K.tiff")
        Image.fromarray(self.data).save(first)
        Image.fromarray(self.data).save(second)

        self.win.source_manager.open_files([first])
        self.win.source_manager.open_files([second])

        second_sample = self.win.project_data.samples[
            self.win.project_data.assets[second].sample_id
        ]
        self.assertIn("Fe_K", self.win.project_data.project_channels)
        self.assertIn(
            "Fe_K", second_sample.effective_channels(self.win.project_data.project_channels)
        )

    def test_project_data_resolution_is_used_for_new_images(self):
        self.win.source_manager.open_files([self.h5])
        self.win.image_controller.create_image()
        self.win.project_tab.resolutionValue.setValue(125)
        self.win.project_tab.resolutionUnits.setCurrentText("µm")

        image_id = self.win.imageList.currentItem().data(0, self.win.imageList.IMG_NUM_ROLE)
        self.assertEqual(self.win.project_data.images[image_id].resolution, [125, "µm"])

    def test_project_and_sample_channel_states(self):
        other = str(Path(self.temp.name) / "other" / "elements.h5")
        Path(other).parent.mkdir()
        with h5py.File(other, "w") as f:
            f.attrs["default"] = "entry"
            group = f.create_group("entry/plotselect")
            group.create_dataset("Fe", data=self.data)
            group.create_dataset("Zn", data=self.data * 3)
        self.win.source_manager.open_files([self.h5, other])

        project_list = self.win.project_tab.channelList
        project_order = [
            project_list.topLevelItem(row).data(0, ElementListWidget.CHANNEL_KEY_ROLE)
            for row in range(project_list.topLevelItemCount())
        ]
        fe_item = next(
            project_list.topLevelItem(row)
            for row in range(project_list.topLevelItemCount())
            if project_list.topLevelItem(row).data(0, ElementListWidget.CHANNEL_KEY_ROLE) == "Fe"
        )
        project_list.setCurrentItem(fe_item)
        fe_item.setCheckState(0, QtCore.Qt.CheckState.Checked)

        self.assertIn("Fe", self.win.project_data.project_channels)
        self.assertEqual(len(self.win.project_data.effective_refs()), 2)
        self.assertIs(project_list.currentItem(), fe_item)
        self.assertEqual(
            [
                project_list.topLevelItem(row).data(0, ElementListWidget.CHANNEL_KEY_ROLE)
                for row in range(project_list.topLevelItemCount())
            ],
            project_order,
        )

        first_sample = self.win.project_data.assets[self.h5].sample_id
        self.win.loadedFileComboBox.setCurrentIndex(
            self.win.loadedFileComboBox.findData(first_sample)
        )
        fe_item = next(
            self.win.elementList.topLevelItem(row)
            for row in range(self.win.elementList.topLevelItemCount())
            if self.win.elementList.topLevelItem(row).data(0, ElementListWidget.CHANNEL_KEY_ROLE)
            == "Fe"
        )
        self.assertEqual(
            fe_item.data(0, ElementListWidget.SAMPLE_STATE_ROLE),
            SampleChannelState.INHERIT.value,
        )

        self.win.element_controller.cycle_sample_element_state(fe_item)
        self.win.element_controller.cycle_sample_element_state(fe_item)
        self.assertEqual(len(self.win.project_data.effective_refs()), 1)
        self.assertEqual(
            self.win.project_data.sample_channel_state(first_sample, "Fe"), SampleChannelState.SKIP
        )

        fe_item = next(
            self.win.elementList.topLevelItem(row)
            for row in range(self.win.elementList.topLevelItemCount())
            if self.win.elementList.topLevelItem(row).data(0, ElementListWidget.CHANNEL_KEY_ROLE)
            == "Fe"
        )
        self.win.element_controller.cycle_sample_element_state(fe_item)
        self.win.element_controller.cycle_sample_element_state(fe_item)
        self.assertEqual(len(self.win.project_data.effective_refs()), 2)
        self.assertEqual(
            self.win.project_data.sample_channel_state(first_sample, "Fe"),
            SampleChannelState.OVERRIDE,
        )

    def test_unavailable_source_restores_channel_checkboxes(self):
        self.win.source_manager.open_files([self.h5])
        self.win.loadedFileComboBox.setCurrentIndex(0)
        sample = self.win.element_controller.current_sample()
        element = next(
            self.win.elementList.topLevelItem(row)
            for row in range(self.win.elementList.topLevelItemCount())
            if self.win.elementList.topLevelItem(row).data(0, ElementListWidget.CHANNEL_KEY_ROLE)
            == "Fe"
        )
        project_item = next(
            self.win.project_tab.channelList.topLevelItem(row)
            for row in range(self.win.project_tab.channelList.topLevelItemCount())
            if self.win.project_tab.channelList.topLevelItem(row).data(
                0, ElementListWidget.CHANNEL_KEY_ROLE
            )
            == "Fe"
        )
        ref = element.data(0, ElementListWidget.ELEMENT_REF_ROLE)
        error = SourceUnavailableError(self.win.project_data.sources[ref.source_id])
        with (
            patch.object(self.win.element_controller, "ensure_settings", side_effect=error),
            patch.object(self.win, "show_source_unavailable") as show_error,
        ):
            element.setCheckState(0, QtCore.Qt.CheckState.Checked)
            self.assertNotIn("Fe", sample.channel_overrides)
            self.assertEqual(element.checkState(0), QtCore.Qt.CheckState.PartiallyChecked)

            project_item.setCheckState(0, QtCore.Qt.CheckState.Checked)
            self.assertNotIn("Fe", self.win.project_data.project_channels)
            self.assertEqual(project_item.checkState(0), QtCore.Qt.CheckState.Unchecked)
            self.assertEqual(show_error.call_count, 2)

    def test_analysis_inputs_follow_the_segmentation_sample(self):
        other = str(Path(self.temp.name) / "other.h5")
        with h5py.File(other, "w") as handle:
            handle.attrs["default"] = "entry"
            group = handle.create_group("entry/plotselect")
            group.create_dataset("Cu", data=self.data)
            group.create_dataset("Fe", data=self.data * 2)
        self.win.source_manager.open_files([self.h5, other])
        for key in ("Cu", "Fe", "Zn"):
            sample = next(
                sample
                for sample in self.win.project_data.samples.values()
                if key in sample.channels
            )
            self.win.project_data.add_project_channel_from_sample(sample.sample_id, key)
        self.win.element_controller.effective_channels_changed()

        first_id = self.win.project_data.assets[self.h5].sample_id
        second_id = self.win.project_data.assets[other].sample_id
        self.win.analysisSampleComboBox.setCurrentIndex(
            self.win.analysisSampleComboBox.findData(first_id)
        )
        self.win.analysis_controller.update_channels()
        self.win.clusteringSampleComboBox.setCurrentIndex(
            self.win.clusteringSampleComboBox.findData(first_id)
        )
        self.win.clustering_controller.sample_changed()
        self.assertEqual(
            {self.win.analysisChNuclei.itemText(row) for row in range(1, 3)},
            {"Fe", "Zn"},
        )
        self.assertEqual(self.win.clusteringElementCombo.count(), 2)

        first_ref = self.win.analysisChNuclei.itemData(1)
        self.win.analysisChNuclei.setCurrentIndex(1)
        self.win.loadedFileComboBox.setCurrentIndex(self.win.loadedFileComboBox.findData(second_id))
        self.assertEqual(self.win.analysisSampleComboBox.currentData(), first_id)
        self.assertEqual(self.win.analysisChNuclei.currentData(), first_ref)

        self.win.analysisSampleComboBox.setCurrentIndex(
            self.win.analysisSampleComboBox.findData(second_id)
        )
        self.win.analysis_controller.update_channels()
        self.win.clusteringSampleComboBox.setCurrentIndex(
            self.win.clusteringSampleComboBox.findData(second_id)
        )
        self.win.clustering_controller.sample_changed()

        refs = {
            self.win.clusteringElementCombo.itemData(row)
            for row in range(self.win.clusteringElementCombo.count())
        }
        self.assertEqual({ref.source_id for ref in refs}, {other})
        self.assertEqual(
            {self.win.analysisChNuclei.itemText(row) for row in range(1, 3)},
            {"Cu", "Fe"},
        )
        self.assertEqual(self.win.analysisChNuclei.currentIndex(), 0)
        self.assertNotIn(first_ref, refs)

    def test_analysis_defaults_nuclei_to_phosphorus_channel(self):
        with h5py.File(self.h5, "a") as handle:
            handle["entry/plotselect"].create_dataset("P_K", data=self.data * 3)
        self.win.source_manager.open_files([self.h5])
        sample_id = self.win.project_data.assets[self.h5].sample_id
        for key in ("Fe", "P_K", "Zn"):
            self.win.project_data.add_project_channel_from_sample(sample_id, key)
        self.win.element_controller.effective_channels_changed()
        self.win.analysisSampleComboBox.addItem("elements", sample_id)

        self.win.analysis_controller.update_channels()

        nuclei_ref = self.win.analysisChNuclei.currentData()
        self.assertEqual(nuclei_ref, self.win.project_data.samples[sample_id].channels["P_K"].ref)

        self.win.analysisChNuclei.setCurrentIndex(self.win.analysisChNuclei.findText("Fe"))
        self.win.analysis_controller.update_channels()
        self.assertEqual(self.win.analysisChNuclei.currentText(), "Fe")

    def test_analysis_inputs_are_disabled_while_busy(self):
        self.win.analysis_controller.set_busy(True)
        for widget in (
            self.win.analysisPipelineComboBox,
            self.win.analysisSampleComboBox,
            self.win.analysisChNuclei,
            self.win.analysisOptions,
            self.win.analysis_controller.settings_dialog,
            self.win.analysis_controller.settings_dialog.cellposeMinSize,
        ):
            self.assertFalse(widget.isEnabled())

        self.win.analysis_controller.set_busy(False)
        self.assertTrue(self.win.analysisSampleComboBox.isEnabled())
        self.win.clustering_controller.set_busy(True)
        self.assertFalse(self.win.clusteringRun.isEnabled())
        self.assertFalse(self.win.clusteringMethodCombo.isEnabled())
        self.assertTrue(self.win.clusteringSampleComboBox.isEnabled())
        self.win.clustering_controller.set_busy(False)
        self.assertTrue(self.win.clusteringRun.isEnabled())

    def test_cancel_editing_finish_preserves_mask_and_prevents_run(self):
        self.win.source_manager.open_files([self.h5])
        sample_id = self.win.project_data.assets[self.h5].sample_id
        ref = self.win.project_data.samples[sample_id].channels["Fe"].ref
        project = self.win.project_data
        for count in (7, 5):
            labels = np.zeros((7, 9), dtype=np.uint32)
            labels[:count] = 42
            project.set_segmentation_result(
                SegmentationResult(
                    sample_id,
                    "stardist",
                    ref,
                    SegmentationParameters(),
                    SegmentationOutput(labels, "model", "1"),
                )
            )
        history = project.segmentation_histories[sample_id]
        original, other = history.candidates.values()
        history.activate(original.candidate_id)
        control = self.win.analysis_controller
        control.refresh_samples([("Sample", sample_id)])
        control._refresh_masks()
        session = SegmentationEditSession(original)
        session.select(42)
        session.edit("remove", [(0, 4), (6, 4)], size=3)
        project.segmentation_edit_sessions[sample_id] = session
        control._edit_session = session
        control.naparihelper = Mock()
        with QtCore.QSignalBlocker(self.win.analysisProcessingTabs):
            self.win.analysisProcessingTabs.setCurrentWidget(self.win.analysisEditingPage)
        with patch("exhale.analysis.controller.QtWidgets.QMessageBox") as dialog:
            dialog.return_value.clickedButton.return_value = None
            self.win.analysisMaskCombo.setCurrentIndex(
                self.win.analysisMaskCombo.findData(other.candidate_id)
            )
            self.assertIs(history.active, original)
            self.assertEqual(self.win.analysisMaskCombo.currentData(), original.candidate_id)
            self.assertIs(control._edit_session, session)
            self.assertEqual(session.pending_disconnections, {42})
            method = Mock(unavailable_reason=Mock(return_value=None))
            with (
                patch("exhale.analysis.controller.segmentation_method", return_value=method),
                patch.object(
                    self.win.project_manager, "require_project_directory", return_value=True
                ),
                patch.object(
                    control, "element_settings", return_value=[SimpleNamespace(data=self.data)]
                ),
            ):
                self.win.analysisChNuclei.addItem("Fe", ref)
                self.win.analysisChNuclei.setCurrentIndex(self.win.analysisChNuclei.count() - 1)
                control.run()
            method.create_worker.assert_not_called()
            self.assertIs(history.active, original)
            self.assertIs(control._edit_session, session)
        # Avoid project teardown trying to render this test's mock viewer.
        control.naparihelper = None
        control._edit_session = None

    def test_mask_editor_connections_survive_wrapper_collection(self):
        import gc

        control = self.win.analysis_controller
        gc.collect()
        editor = self.win.analysisMaskName
        self.assertEqual(editor.contextMenuPolicy(), QtCore.Qt.DefaultContextMenu)
        candidate = SimpleNamespace(name="Old name", name_is_custom=False)
        editor.setProperty("candidate_id", "mask")
        with (
            patch.object(
                control, "_history", return_value=SimpleNamespace(candidates={"mask": candidate})
            ),
            patch.object(control, "_mask_name", return_value="Old name"),
        ):
            editor.setText("Renamed mask")
            editor.editingFinished.emit()
        self.assertEqual(candidate.name, "Renamed mask")
        self.assertTrue(candidate.name_is_custom)

    def test_manual_annotation_can_precede_segmentation_and_survives_reload(self):
        self.win.source_manager.open_files([self.h5])
        sample_id = self.win.project_data.assets[self.h5].sample_id
        sample = self.win.project_data.samples[sample_id]
        control = self.win.analysis_controller
        control.refresh_samples([(sample.name, sample_id)])
        self.win.analysisChNuclei.addItem("Fe", sample.channels["Fe"].ref)
        self.win.analysisChNuclei.setCurrentIndex(self.win.analysisChNuclei.count() - 1)
        control._create_mask()
        candidate = control.current_candidate()
        self.assertIsNotNone(candidate)
        self.assertEqual(candidate.result.method_id, "manual")
        self.assertFalse(self.win.analysisCreateMask.isEnabled())
        control._create_mask()
        self.assertIs(control.current_candidate(), candidate)
        self.assertIs(self.win.analysisProcessingTabs.currentWidget(), self.win.analysisEditingPage)
        control._start_editing()
        self.assertTrue(control._edit_session.brush_stroke([("add", [(1, 1)])], size=1))
        self.assertTrue(control._finish_editing(decision="accept"))
        corrected = control.current_candidate()
        self.assertTrue(corrected.result.output.labels.any())
        self.assertEqual(corrected.candidate_id, candidate.candidate_id)
        self.assertNotEqual(corrected.revision_id, candidate.revision_id)
        self.assertEqual(corrected.name, "Manual mask")
        self.assertIsNone(corrected.parent_id)
        self.assertEqual(len(control._history().candidates), 1)
        self.assertTrue(self.win.analysisCreateMask.isEnabled())
        control._start_editing()
        self.assertTrue(control._edit_session.brush_stroke([("add", [(2, 2)])], size=1))
        self.assertTrue(control._finish_editing(decision="accept"))
        latest = control.current_candidate()
        self.assertEqual(latest.candidate_id, corrected.candidate_id)
        self.assertNotEqual(latest.revision_id, corrected.revision_id)
        self.assertEqual(latest.name, "Manual mask")
        self.assertEqual(len(control._history().candidates), 1)
        corrected = latest
        directory = Path(self.temp.name) / "manual-project"
        projectio.save_project(self.win.project_data, directory / "project.xhp")
        restored = type(self.win.project_data)()
        self.addCleanup(restored.clear)
        issues = projectio.load_project(restored, directory / "project.xhp")
        self.assertEqual(issues, [])
        restored_mask = restored.segmentation_histories[sample_id].active
        self.assertEqual(restored_mask.candidate_id, corrected.candidate_id)
        self.assertEqual(restored_mask.provenance[0].method_id, "manual")
        np.testing.assert_array_equal(
            restored_mask.result.output.labels, corrected.result.output.labels
        )

    def test_mask_layer_menu_offers_only_comparisons_that_are_not_displayed(self):
        self.win.source_manager.open_files([self.h5])
        sample_id = self.win.project_data.assets[self.h5].sample_id
        ref = self.win.project_data.samples[sample_id].channels["Fe"].ref
        for labels in ([[0, 1], [0, 0]], [[0, 1], [1, 0]], [[1, 1], [1, 0]]):
            self.win.project_data.set_segmentation_result(
                SegmentationResult(
                    sample_id,
                    "stardist",
                    ref,
                    SegmentationParameters(),
                    SegmentationOutput(np.array(labels, dtype=np.uint32), "model", "1"),
                )
            )
        history = self.win.project_data.segmentation_histories[sample_id]
        active, compared, other = history.candidates.values()
        history.activate(active.candidate_id)
        compared.compare = True
        control = self.win.analysis_controller
        control.refresh_samples([("Sample", sample_id)])
        control._refresh_masks()

        menu = control._layer_submenus["Segmentation masks"]
        control._populate_layer_menu()
        self.assertEqual(len(menu.actions()), 1)
        menu.actions()[0].trigger()
        self.assertTrue(other.compare)
        self.assertIs(history.active, active)
        control._populate_layer_menu()
        self.assertFalse(menu.actions())
        control._remove_comparison(other.candidate_id)
        self.assertFalse(other.compare)
        control._populate_layer_menu()
        self.assertEqual(len(menu.actions()), 1)
        self.assertIs(history.active, active)

    @staticmethod
    def _view_for_export():
        camera = SimpleNamespace(zoom=0.5, center=(0, 199.5, 299.5))
        qt_viewer = Mock()
        qt_viewer.canvas.size = (100, 150)
        qt_viewer.devicePixelRatioF.return_value = 1.0
        qt_viewer.screenshot.return_value = np.full((200, 300, 4), 255, dtype=np.uint8)
        return SimpleNamespace(
            result=object(),
            viewer=SimpleNamespace(scene=SimpleNamespace(camera=camera)),
            qtwidget=qt_viewer,
            user_layers=lambda: (SimpleNamespace(data=np.zeros((400, 600))),),
        )

    def test_current_view_actions_export_the_visible_source_pixels(self):
        for controller in (self.win.analysis_controller, self.win.clustering_controller):
            with self.subTest(controller=type(controller).__name__):
                helper = self._view_for_export()
                controller.naparihelper = helper
                filename = Path(self.temp.name) / "view.png"
                with (
                    patch.object(
                        self.win.project_manager,
                        "default_export_directory",
                        return_value=self.temp.name,
                    ),
                    patch.object(self.win, "askFileName", return_value=str(filename)),
                ):
                    QtCore.QTimer.singleShot(0, lambda: self.app.activeModalWidget().accept())
                    controller.save_current_view()
                helper.qtwidget.screenshot.assert_called_once_with(size=(200, 300), flash=False)
                with Image.open(filename) as image:
                    self.assertEqual(image.size, (300, 200))
                self.assertEqual(helper.viewer.scene.camera.center, (0, 199.5, 299.5))
                self.assertEqual(helper.viewer.scene.camera.zoom, 0.5)

    def test_segmentation_export_uses_edits_before_postprocessing(self):
        labels = np.array([[0, 42], [0, 0]], dtype=np.uint32)
        result = SegmentationResult(
            "sample",
            "stardist",
            None,
            SegmentationParameters(),
            SegmentationOutput(labels, "model", "1"),
        )
        control = self.win.analysis_controller
        control.naparihelper = SimpleNamespace(
            result=result, nuc_layer=SimpleNamespace(data=np.zeros_like(labels))
        )
        for working in (None, np.array([[7, 7], [0, 0]], dtype=np.uint32)):
            with self.subTest(editing=working is not None):
                control._edit_session = None if working is None else SimpleNamespace(labels=working)
                with (
                    patch.object(
                        self.win.project_manager,
                        "default_export_directory",
                        return_value=self.temp.name,
                    ),
                    patch.object(
                        self.win, "askFileName", return_value=str(Path(self.temp.name) / "mask.tif")
                    ),
                    patch("exhale.analysis.controller.imwrite") as write,
                    patch("exhale.analysis.controller.QtWidgets.QMessageBox"),
                ):
                    control.export_results()
                np.testing.assert_array_equal(
                    write.call_args.args[1], labels if working is None else working
                )
        control._edit_session = None

    def test_project_output_choosers_default_to_export_directory(self):
        project_dir = Path(self.temp.name) / "project"
        project_dir.mkdir()
        expected = str(project_dir / "exports")
        self.win.project_dir = project_dir

        self.win.elementPlot.set_image(
            self.data, scale_settings=self.win.project_data.image_defaults
        )
        with patch.object(self.win, "askFileName", return_value=None) as ask:
            QtCore.QTimer.singleShot(0, lambda: self.app.activeModalWidget().accept())
            self.win.image_controller.export_image()
        self.assertEqual(ask.call_args.kwargs["directory"], expected)
        self.assertEqual(ask.call_args.kwargs["settingname"], EXPORT_DIRECTORY_SETTING)

        with patch.object(self.win, "askFileName", return_value=None) as ask:
            from exhale.analysis.scatter import prepare_scatter

            plot = self.win.correlation_controller.scatter_plot
            plot.show_scatter_result(prepare_scatter(self.data, self.data, ("Fe", "Zn")))
            QtCore.QTimer.singleShot(0, lambda: self.app.activeModalWidget().accept())
            self.win.correlation_controller._export_scatter()
        self.assertEqual(ask.call_args.kwargs["directory"], expected)
        self.assertEqual(ask.call_args.kwargs["settingname"], EXPORT_DIRECTORY_SETTING)

        self.win.analysis_controller.naparihelper = self._view_for_export()
        with patch.object(self.win, "askFileName", return_value=None) as ask:
            QtCore.QTimer.singleShot(0, lambda: self.app.activeModalWidget().accept())
            self.win.analysis_controller.save_current_view()
        self.assertEqual(ask.call_args.kwargs["directory"], expected)
        self.assertEqual(ask.call_args.kwargs["settingname"], EXPORT_DIRECTORY_SETTING)

        with patch.object(self.win, "askFileName", return_value=None) as ask:
            self.win.analysis_controller.export_results()
        self.assertEqual(ask.call_args.kwargs["directory"], expected)
        self.assertTrue(ask.call_args.kwargs["save"])
        self.assertTrue(Path(expected).is_dir())

    def test_analysis_requires_a_saved_project(self):
        self.assertIsNone(self.win.project_dir)
        self.win.analysis_controller.worker = None

        with patch.object(
            self.win.project_manager, "require_project_directory", return_value=False
        ) as require_directory:
            self.win.analysis_controller.run()

        require_directory.assert_called_once_with(
            "Segmentation results are stored in the project directory."
        )
        self.assertIsNone(self.win.analysis_controller.worker)

    def test_open_project_selects_xhp_file(self):
        marker = str(Path(self.temp.name) / "chosen-project" / "project.xhp")
        with (
            patch.object(
                QtWidgets.QFileDialog,
                "getOpenFileName",
                return_value=(marker, "Exhale project (project.xhp)"),
            ),
            patch.object(self.win.project_manager, "load_project_file", return_value=True) as load,
        ):
            self.assertTrue(self.win.project_manager.open_project())

        load.assert_called_once_with(marker)

    def test_selecting_sample_prefers_reviewed_mask(self):
        self.win.source_manager.open_files([self.h5, self.tiff])
        project = self.win.project_data
        for sample in project.samples.values():
            for key in sample.channels:
                project.add_project_channel_from_sample(sample.sample_id, key)
        self.win.element_controller.effective_channels_changed()
        first_id = project.assets[self.h5].sample_id
        second_id = project.assets[self.tiff].sample_id
        sample = project.samples[first_id]
        ref = sample.channels["Fe"].ref
        for labels in (np.ones_like(self.data), self.data):
            project.set_segmentation_result(
                SegmentationResult(
                    first_id,
                    "stardist",
                    ref,
                    SegmentationParameters(),
                    SegmentationOutput(labels, "model", "1"),
                )
            )
        history = project.segmentation_histories[first_id]
        reviewed, other = list(history.candidates.values())
        history.set_reviewed(reviewed.candidate_id)
        history.activate(other.candidate_id)
        selector = self.win.analysisSampleComboBox
        selector.setCurrentIndex(selector.findData(second_id))
        self.win.analysis_controller.sample_changed()
        selector.setCurrentIndex(selector.findData(first_id))
        self.win.analysis_controller.sample_changed()
        self.assertEqual(history.active_id, reviewed.candidate_id)
        history.activate(other.candidate_id)
        self.win.analysis_controller.sample_changed()
        self.assertEqual(history.active_id, other.candidate_id)

    def test_selecting_sample_restores_its_segmentation_result(self):
        other = str(Path(self.temp.name) / "other.h5")
        with h5py.File(other, "w") as handle:
            handle.attrs["default"] = "entry"
            group = handle.create_group("entry/plotselect")
            group.create_dataset("Cu", data=self.data)
        self.win.source_manager.open_files([self.h5, other])
        for sample in self.win.project_data.samples.values():
            for key in sample.channels:
                self.win.project_data.add_project_channel_from_sample(sample.sample_id, key)
        self.win.element_controller.effective_channels_changed()

        first_id = self.win.project_data.assets[self.h5].sample_id
        second_id = self.win.project_data.assets[other].sample_id
        sample = self.win.project_data.samples[first_id]
        fe_ref = sample.channels["Fe"].ref
        zn_ref = sample.channels["Zn"].ref
        from exhale.analysis.segmentation_backends import stardist_thresholds

        parameters = SegmentationParameters(
            clip_percentile=99.7, method_options=stardist_thresholds()
        )
        output = SegmentationOutput(np.ones_like(self.data), "model", "1")
        self.win.project_data.set_segmentation_result(
            SegmentationResult(first_id, "stardist", fe_ref, parameters, output)
        )

        class FakeNapariHelper:
            def __init__(self):
                self.result = None
                self.input_map = None
                self.viewer = SimpleNamespace(layers=[])
                self.set_result_calls = 0

            def set_result(
                self,
                result,
                input_map=None,
                reference_maps=(),
                *,
                fit=True,
                comparisons=(),
                label_overlays=(),
                edit_session=None,
            ):
                self.result = result
                self.input_map = input_map
                self.set_result_calls += 1

            def cancel_stroke(self):
                pass

            def set_edit_tool(self, tool):
                self.edit_tool = tool

            def set_brush_size(self, size):
                self.brush_size = size

            def apply_layer_settings(self, settings):
                self.layer_settings_applied = settings

            def user_layers(self):
                return () if self.input_map is None else (object(),)

        controller = self.win.analysis_controller
        controller.naparihelper = FakeNapariHelper()
        self.win.analysisSampleComboBox.setCurrentIndex(
            self.win.analysisSampleComboBox.findData(first_id)
        )
        controller.sample_changed()

        np.testing.assert_array_equal(controller.naparihelper.result.output.labels, output.labels)
        np.testing.assert_array_equal(controller.naparihelper.input_map, self.data)
        self.assertEqual(self.win.analysisChNuclei.currentData(), fe_ref)
        self.assertEqual(controller.segmentation_parameters(), parameters)

        settings = self.win.project_data.element_settings[zn_ref]
        set_result_calls = controller.naparihelper.set_result_calls
        with patch.object(settings, "transformedData", wraps=settings.transformedData) as transform:
            controller.refresh_result_view()
            transform.assert_not_called()
            self.assertEqual(controller.naparihelper.set_result_calls, set_result_calls)

            settings.gamma += 0.1
            controller.refresh_result_view()
            transform.assert_not_called()
            self.assertEqual(controller.naparihelper.set_result_calls, set_result_calls)

        self.win.analysisSampleComboBox.setCurrentIndex(
            self.win.analysisSampleComboBox.findData(second_id)
        )
        controller.sample_changed()

        self.assertIsNone(controller.naparihelper.result)
        self.assertEqual(controller.segmentation_parameters(), parameters)

    def test_project_roundtrip_restores_segmentation_result(self):
        from exhale.xrf_refcopy.xrf_other_channel import NucleiChannel, TissueChannel
        from exhale.xrf_refcopy.xrf_sample_class import XRFSample

        self.win.source_manager.open_files([self.h5])
        sample = next(iter(self.win.project_data.samples.values()))
        for key in sample.channels:
            self.win.project_data.add_project_channel_from_sample(sample.sample_id, key)
        fe_ref = sample.channels["Fe"].ref
        parameters = SegmentationParameters(clip_percentile=99.7)
        xrf_sample = XRFSample(sample.name)
        xrf_sample.nuclei = NucleiChannel(self.data)
        xrf_sample.nuclei.nuclei_labels = np.ones_like(self.data)
        xrf_sample.nuclei.expanded_labels = np.ones_like(self.data)
        xrf_sample.nuclei.membrane_labels = np.zeros_like(self.data)
        xrf_sample.tissue = TissueChannel(self.data)
        xrf_sample.tissue.log_image = self.data.astype(float)
        xrf_sample.tissue.tissue_mask = np.ones_like(self.data, dtype=bool)
        xrf_sample.tissue.tissue_labels = np.ones_like(self.data)
        xrf_sample._processed = True
        xrf_sample._combined = True
        layer_settings = SegmentationLayerSettings(
            order=("role:nuclei_raw",),
            layers={
                "role:nuclei_raw": LayerPresentation(
                    visible=True,
                    opacity=0.7,
                    blending="additive",
                    color=(1.0, 0.0, 0.0, 1.0),
                    gain=2.4,
                )
            },
        )
        self.win.project_data.set_segmentation_result(
            SegmentationResult(
                sample.sample_id,
                "stardist",
                fe_ref,
                parameters,
                SegmentationOutput(xrf_sample.nuclei.nuclei_labels, "model", "1"),
                layer_settings,
            )
        )
        project_dir = Path(self.temp.name) / "segmentation-project"

        save_segmentation(
            self.win.project_data.segmentation_result(sample.sample_id, "stardist").output,
            project_dir / result_relative_path(sample.sample_id),
            method_id="stardist",
        )
        projectio.save_project(self.win.project_data, project_dir / "project.xhp")
        self.win.project_state_manager.mark_saved()
        self.assertTrue(self.win.project_manager.load_project_dir(project_dir))

        restored = self.win.project_data.segmentation_result(sample.sample_id, "stardist")
        self.assertEqual(restored.method_id, "stardist")
        self.assertEqual(restored.parameters, parameters)
        self.assertEqual(restored.input_ref, fe_ref)
        self.assertEqual(restored.layer_settings, layer_settings)
        np.testing.assert_array_equal(
            restored.output.labels,
            xrf_sample.nuclei.nuclei_labels,
        )

    def test_project_save_leaves_existing_segmentation_sidecar_untouched(self):
        self.win.source_manager.open_files([self.h5])
        sample = next(iter(self.win.project_data.samples.values()))
        refs = tuple(channel.ref for channel in sample.channels.values())
        self.win.project_data.set_segmentation_result(
            SegmentationResult(
                sample.sample_id,
                "stardist",
                refs[0],
                SegmentationParameters(),
                SegmentationOutput(np.ones_like(self.data), "model", "1"),
            )
        )
        project_dir = Path(self.temp.name) / "sidecar-project"
        sidecar = project_dir / result_relative_path(sample.sample_id)
        sidecar.parent.mkdir(parents=True)
        sidecar.write_bytes(b"existing segmentation data")

        projectio.save_project(self.win.project_data, project_dir / "project.xhp")

        self.assertEqual(sidecar.read_bytes(), b"existing segmentation data")

    def test_analysis_rejects_an_unavailable_sample_channel(self):
        self.win.source_manager.open_files([self.h5])
        sample = next(iter(self.win.project_data.samples.values()))
        self.win.project_data.add_project_channel_from_sample(sample.sample_id, "Fe")
        self.win.element_controller.effective_channels_changed()
        ref = sample.channels["Fe"].ref
        self.win.project_data.sources[self.h5].close()

        with self.assertRaisesRegex(RuntimeError, "cannot be opened"):
            self.win.analysis_controller.element_settings([ref])

    def test_images_and_image_map_choices_follow_selected_sample(self):
        other = str(Path(self.temp.name) / "other" / "elements.h5")
        Path(other).parent.mkdir()
        with h5py.File(other, "w") as f:
            f.attrs["default"] = "entry"
            group = f.create_group("entry/plotselect")
            group.create_dataset("Fe", data=self.data)
        self.win.source_manager.open_files([self.h5, other])

        project_list = self.win.project_tab.channelList
        fe_item = next(
            project_list.topLevelItem(row)
            for row in range(project_list.topLevelItemCount())
            if project_list.topLevelItem(row).data(0, ElementListWidget.CHANNEL_KEY_ROLE) == "Fe"
        )
        fe_item.setCheckState(0, QtCore.Qt.CheckState.Checked)

        first_id = self.win.project_data.assets[self.h5].sample_id
        second_id = self.win.project_data.assets[other].sample_id
        for sample_id in (first_id, second_id):
            self.win.loadedFileComboBox.setCurrentIndex(
                self.win.loadedFileComboBox.findData(sample_id)
            )
            self.win.image_controller.create_image()
            self.assertEqual(self.win.imageList.topLevelItemCount(), 1)
            image_id = self.win.imageList.currentItem().data(0, self.win.imageList.IMG_NUM_ROLE)
            image = self.win.project_data.images[image_id]
            self.assertEqual(image.name, "New image")
            self.assertFalse(image.elements)
            refs = {
                self.win.imageElementBoxes[0].combo.itemData(row)
                for row in range(1, self.win.imageElementBoxes[0].combo.count())
            }
            expected_source = self.h5 if sample_id == first_id else other
            self.assertEqual({ref.source_id for ref in refs}, {expected_source})
            self.assertEqual(self.win.imageElementBoxes[0].combo.itemText(1), "Fe")
            self.win.imageElementBoxes[0].combo.setCurrentIndex(1)

        self.win.loadedFileComboBox.setCurrentIndex(self.win.loadedFileComboBox.findData(first_id))
        self.assertEqual(self.win.imageElementBoxes[0].combo.currentData().source_id, self.h5)

        images = self.win.imageList
        toggle = self.win.showImagesFromAllSamples
        toggle.setChecked(True)
        self.assertEqual(images.topLevelItemCount(), 2)
        self.assertFalse(images.isColumnHidden(1))
        self.assertNotEqual(images.topLevelItem(0).text(1), images.topLevelItem(1).text(1))
        self.assertEqual(images.currentItem(), images.topLevelItem(0))
        images.setCurrentItem(images.topLevelItem(1))
        self.assertEqual(self.win.loadedFileComboBox.currentData(), second_id)
        self.assertEqual(self.win.imageElementBoxes[0].combo.currentData().source_id, other)
        self.assertEqual(self.win.image_controller.current_image.sample_id, second_id)
        self.win.loadedFileComboBox.setCurrentIndex(self.win.loadedFileComboBox.findData(first_id))
        self.assertEqual(images.topLevelItemCount(), 2)
        self.assertEqual(images.currentItem(), images.topLevelItem(0))
        selected = self.win.image_controller.current_image
        toggle.setChecked(False)
        self.assertTrue(images.isColumnHidden(1))
        self.assertEqual(images.topLevelItemCount(), 1)
        self.assertIs(self.win.image_controller.current_image, selected)
        self.assertEqual(self.win.imageElementBoxes[0].combo.currentData().source_id, self.h5)

        fe_item = next(
            project_list.topLevelItem(row)
            for row in range(project_list.topLevelItemCount())
            if project_list.topLevelItem(row).data(0, ElementListWidget.CHANNEL_KEY_ROLE) == "Fe"
        )
        fe_item.setCheckState(0, QtCore.Qt.CheckState.Unchecked)
        self.win.loadedFileComboBox.setCurrentIndex(self.win.loadedFileComboBox.findData(first_id))
        self.assertIsNone(self.win.imageElementBoxes[0].combo.currentData())
        self.assertEqual(self.win.imageElementBoxes[0].combo.count(), 1)

        fe_item.setCheckState(0, QtCore.Qt.CheckState.Checked)
        self.win.loadedFileComboBox.setCurrentIndex(self.win.loadedFileComboBox.findData(first_id))
        self.assertEqual(self.win.imageElementBoxes[0].combo.currentData().source_id, self.h5)

    def test_image_element_choices_follow_sample_element_order(self):
        self.win.source_manager.open_files([self.h5])
        sample = next(iter(self.win.project_data.samples.values()))
        self.win.project_data.add_project_channel_from_sample(sample.sample_id, "Zn")
        self.win.project_data.override_sample_channel(sample.sample_id, "Fe")

        self.win.element_controller.effective_channels_changed()

        list_refs = [
            self.win.elementList.topLevelItem(row).data(0, ElementListWidget.ELEMENT_REF_ROLE)
            for row in range(self.win.elementList.topLevelItemCount())
            if self.win.elementList.topLevelItem(row).data(0, ElementListWidget.ELEMENT_REF_ROLE)
            in self.win.project_data.effective_refs()
        ]
        combo = self.win.imageElementBoxes[0].combo
        combo_refs = [combo.itemData(row) for row in range(1, combo.count())]
        self.assertEqual(combo_refs, list_refs)
        self.assertEqual(
            [combo.itemText(row) for row in range(1, combo.count())],
            [self.win.project_data.element_settings[ref].name for ref in list_refs],
        )

    def test_project_channel_name_edit_updates_all_matching_maps(self):
        self.win.source_manager.open_files([self.h5])
        self.win.loadedFileComboBox.setCurrentIndex(0)
        item = next(
            self.win.elementList.topLevelItem(row)
            for row in range(self.win.elementList.topLevelItemCount())
            if self.win.elementList.topLevelItem(row).data(0, ElementListWidget.CHANNEL_KEY_ROLE)
            == "Fe"
        )
        self.win.element_controller.cycle_sample_element_state(item)
        item = next(
            self.win.elementList.topLevelItem(row)
            for row in range(self.win.elementList.topLevelItemCount())
            if self.win.elementList.topLevelItem(row).data(0, ElementListWidget.CHANNEL_KEY_ROLE)
            == "Fe"
        )
        self.win.elementList.setCurrentItem(item)

        self.win.elementName.setText("Iron")
        self.win.elementName.editingFinished.emit()

        self.assertEqual(self.win.project_data.project_channels["Fe"].name, "Iron")
        ref = (
            self.win.project_data.samples[self.win.project_data.assets[self.h5].sample_id]
            .channels["Fe"]
            .ref
        )
        self.assertEqual(self.win.project_data.element_settings[ref].name, "Iron")

    def test_close_preserves_materialized_elements_and_image_copies(self):
        self.win.source_manager.open_files([self.h5])
        source = self.win.project_data.sources[self.h5]
        candidate = source.list_elements()[0]
        element = ElementSettings(ref=candidate.ref, data=source.channel_data(candidate.ref))
        self.win.project_data.element_settings[candidate.ref] = element
        image = ImageSettings("Retained image")
        image.elements[0] = element.copy()
        self.assertIs(image.elements[0].data_source, element.data_source)
        self.win.project_data.images[1] = image
        source.close()
        np.testing.assert_array_equal(element.data, self.data)
        np.testing.assert_array_equal(image.elements[0].data, self.data)
        image.elements[0].trfRange[0] = 5
        self.assertNotEqual(element.trfRange[0], 5)
        self.assertIs(self.win.project_data.element_settings[candidate.ref], element)

    def test_refresh_excludes_closed_sources_and_does_not_duplicate(self):
        self.win.source_manager.open_files([self.h5, self.tiff])
        hdf5_sample_id = self.win.project_data.assets[self.h5].sample_id
        self.win.loadedFileComboBox.setCurrentIndex(
            self.win.loadedFileComboBox.findData(hdf5_sample_id)
        )
        self.win.project_data.sources[self.tiff].close()
        for _ in range(2):
            self.win.refresh_project_ui()
            self.assertEqual(self.win.loadedFileComboBox.count(), 2)
            self.assertEqual(self.win.elementList.topLevelItemCount(), 2)
            self.assertEqual(
                self.win.loadedFileComboBox.currentData(),
                hdf5_sample_id,
            )

    def test_project_roundtrip_preserves_source_aliases(self):
        self.win.source_manager.open_files([self.h5, self.tiff])
        self.win.project_data.element_defaults = ElementSettingsDefaults(
            normalizer=Normalizers.SQRT,
            range_mode="percent",
            lower_percentile=8,
            upper_percentile=91,
        )
        self.win.project_data.sources[self.h5].alias = "Scan A"
        self.win.project_data.sources[self.tiff].alias = "Image B"
        project_dir = Path(self.temp.name) / "sources"
        filename = project_dir / "project.xhp"
        projectio.save_project(self.win.project_data, filename)
        self.win.project_state_manager.mark_saved()
        old_sources = list(self.win.project_data.sources.values())
        with patch.object(self.win, "show_error") as error:
            self.assertTrue(self.win.project_manager.load_project_dir(project_dir))
            error.assert_not_called()
        self.assertEqual(self.win.project_dir, project_dir.resolve())
        self.assertTrue(all(not s.is_open for s in old_sources))
        self.assertEqual(self.win.loadedFileComboBox.count(), 2)
        self.assertEqual(self.win.project_data.sources[self.h5].alias, "Scan A")
        self.assertEqual(self.win.project_data.sources[self.tiff].alias, "Image B")
        self.assertEqual(
            self.win.project_data.element_defaults,
            ElementSettingsDefaults(
                normalizer=Normalizers.SQRT,
                range_mode="percent",
                lower_percentile=8,
                upper_percentile=91,
            ),
        )
        self.win.clear_project()
        self.assertFalse(self.win.project_data.sources)
        self.assertFalse(self.win.project_data.element_settings)
        self.assertFalse(self.win.project_data.images)
        self.assertEqual(self.win.elementList.topLevelItemCount(), 0)

    def test_failed_atomic_save_preserves_existing_project_file(self):
        project_dir = Path(self.temp.name) / "atomic"
        project_dir.mkdir()
        project_file = project_dir / "project.xhp"
        project_file.write_text("previous state\n", encoding="utf-8")

        with patch("exhale.project.projectio.os.replace", side_effect=OSError("failed")):
            with self.assertRaises(OSError):
                projectio.save_project(self.win.project_data, project_file)

        self.assertEqual(project_file.read_text(encoding="utf-8"), "previous state\n")
        self.assertEqual(list(project_dir.iterdir()), [project_file])

    def test_project_restores_sample_image_and_independent_settings(self):
        self.win.source_manager.open_files([self.h5])
        source = self.win.project_data.sources[self.h5]
        sample_id = self.win.project_data.assets[self.h5].sample_id
        image = ImageSettings("Element image", sample_id=sample_id, sample_source_ids=[self.h5])
        for slot, candidate in enumerate(source.list_elements()):
            ref = candidate.ref
            _sample, channel = self.win.project_data.channel_for_ref(ref)
            element = ElementSettings(ref=ref, data=source.load_array(ref), name=f"Element {slot}")
            self.win.project_data.element_settings[ref] = element
            self.win.project_data.add_project_channel(channel.key, channel.name, element)
            image.setElement(slot, element, channel.key)
            image.createElementOverride(slot)
            image.elements[slot].name = f"Local {slot}"
            image.elements[slot].trfRange = [2, 9]
        self.win.project_data.images = {1: image}
        project_dir = Path(self.temp.name) / "mixed"
        path = project_dir / "project.xhp"
        projectio.save_project(self.win.project_data, path)
        self.win.project_state_manager.mark_saved()
        with patch.object(self.win, "show_error") as error:
            self.assertTrue(self.win.project_manager.load_project_dir(project_dir))
            error.assert_not_called()
        self.assertEqual(len(self.win.project_data.effective_refs()), 2)
        restored = self.win.project_data.images[1]
        self.assertIs(self.win.image_controller.current_image, restored)
        for slot, element in restored.elements.items():
            combo = self.win.imageElementBoxes[slot].combo
            self.assertTrue(
                any(combo.itemData(row) == element.ref for row in range(1, combo.count()))
            )
            self.assertEqual(combo.currentData(), element.ref)
        for slot, local in restored.elements.items():
            global_element = self.win.project_data.element_settings[local.ref]
            self.assertEqual(local.name, f"Local {slot}")
            self.assertEqual(global_element.name, f"Element {slot}")
            self.assertIsNot(local, global_element)
            self.assertEqual(local.trfRange, [2, 9])
            original_range = global_element.trfRange.copy()
            local.trfRange[0] = 4
            self.assertEqual(global_element.trfRange, original_range)
            np.testing.assert_array_equal(local.data, self.data * (slot + 1))
        self.win.source_manager.close_source_handles()
        for slot, local in restored.elements.items():
            np.testing.assert_array_equal(local.data, self.data * (slot + 1))

    def test_missing_project_file_preserves_channels_and_image_references(self):
        self.win.source_manager.open_files([self.h5])
        source = self.win.project_data.sources[self.h5]
        sample = self.win.project_data.samples[self.win.project_data.assets[self.h5].sample_id]
        ref = source.list_elements()[0].ref
        element = ElementSettings(ref=ref, data=source.channel_data(ref))
        self.win.project_data.set_element_settings(ref, element)
        self.win.project_data.add_project_channel("Fe", "Fe", element)
        image = ImageSettings("Missing", sample_id=sample.sample_id, sample_source_ids=[self.h5])
        image.setElement(0, element, sample.channels["Fe"].key)
        self.win.project_data.images = {1: image}
        project_dir = Path(self.temp.name) / "missing"
        projectio.save_project(self.win.project_data, project_dir / "project.xhp")
        self.win.project_state_manager.mark_saved()
        self.win.source_manager.close_source_handles()
        Path(self.h5).unlink()

        with (
            patch.object(self.win, "show_error") as internal_error,
            patch.object(QtWidgets.QMessageBox, "warning") as warning,
        ):
            self.assertTrue(self.win.project_manager.load_project_dir(project_dir))
        internal_error.assert_not_called()
        self.assertIn("could not be opened", warning.call_args.args[2])
        self.assertIn("FileNotFoundError", warning.call_args.args[2])

        asset = self.win.project_data.assets[self.h5]
        self.assertFalse(asset.is_available)
        self.assertIn("FileNotFoundError", asset.source.open_error)
        self.assertIn("Fe", self.win.project_data.samples[asset.sample_id].channels)
        self.assertEqual(self.win.project_data.images[1].elements[0].ref, ref)
        with self.assertRaisesRegex(RuntimeError, "cannot be opened"):
            self.win.project_data.images[1].elements[0].transformedData()

        item = next(
            self.win.elementList.topLevelItem(row)
            for row in range(self.win.elementList.topLevelItemCount())
            if self.win.elementList.topLevelItem(row).data(0, ElementListWidget.ELEMENT_REF_ROLE)
            == ref
        )
        with patch.object(self.win, "show_source_unavailable") as unavailable:
            self.win.elementList.setCurrentItem(item)
        unavailable.assert_called_once_with(self.h5)

    def test_project_roundtrip_preserves_channel_model_and_explicit_overrides(self):
        self.win.source_manager.open_files([self.h5])
        source = self.win.project_data.sources[self.h5]
        sample = self.win.project_data.samples[self.win.project_data.assets[self.h5].sample_id]
        settings = {}
        for candidate in source.list_elements():
            element = ElementSettings(ref=candidate.ref, data=source.channel_data(candidate.ref))
            self.win.project_data.set_element_settings(candidate.ref, element)
            settings[candidate.name] = element
        self.win.project_data.add_project_channel("Fe", "Iron", settings["Fe"])
        self.win.project_data.add_project_channel("Zn", "Zinc", settings["Zn"])
        self.win.project_data.skip_sample_channel(sample.sample_id, "Fe")
        self.win.project_data.override_sample_channel(
            sample.sample_id, "Zn", name="Local zinc", settings=settings["Zn"]
        )
        self.win.project_data.image_defaults.layout = Layouts.IB
        self.win.project_data.image_defaults.font_ratio = 0.017
        empty_sample = self.win.project_data.create_sample("Empty sample")
        image = ImageSettings("Overrides", sample_id=sample.sample_id, sample_source_ids=[self.h5])
        image.setElement(0, settings["Fe"], "Fe")
        image.setElement(1, settings["Zn"], "Zn")
        image.createElementOverride(1).name = "Image zinc"
        image.frame = (1, 0, 2, 2)
        image.font_ratio = 0.028
        image.channel_panels = True
        self.win.project_data.image_defaults.plot_scale_bars["segmentation"] = False
        image.width_mm = 123.5
        image.height_mm = 80
        image.font_family = "DejaVu Serif"
        self.win.project_data.images = {1: image}
        project_dir = Path(self.temp.name) / "model"
        projectio.save_project(self.win.project_data, project_dir / "project.xhp")
        self.win.project_state_manager.mark_saved()

        self.assertTrue(self.win.project_manager.load_project_dir(project_dir))

        restored = self.win.project_data.samples[sample.sample_id]
        self.assertIsNone(restored.channel_overrides["Fe"])
        self.assertEqual(restored.channel_overrides["Zn"].name, "Local zinc")
        self.assertEqual(self.win.project_data.project_channels["Fe"].name, "Iron")
        self.assertEqual(self.win.project_data.samples[empty_sample.sample_id].name, "Empty sample")
        self.assertEqual(self.win.project_data.image_defaults.layout, Layouts.IB)
        self.assertEqual(self.win.project_data.image_defaults.font_ratio, 0.017)
        restored_image = self.win.project_data.images[1]
        self.assertEqual(restored_image.frame, (1, 0, 2, 2))
        self.assertEqual(restored_image.font_ratio, 0.028)
        self.assertTrue(restored_image.channel_panels)
        self.assertFalse(self.win.project_data.image_defaults.plot_scale_bars["segmentation"])
        self.assertEqual(restored_image.width_mm, 123.5)
        self.assertEqual(restored_image.height_mm, 80)
        self.assertEqual(restored_image.font_family, "DejaVu Serif")
        self.assertNotIn(0, restored_image.elements)
        self.assertEqual(restored_image.suspended_elements[0][1], "Fe")
        self.assertIsNot(
            restored_image.elements[1], self.win.project_data.element_settings[settings["Zn"].ref]
        )
        self.assertEqual(restored_image.elements[1].name, "Image zinc")
        self.assertIn(1, restored_image.element_overrides)

        self.assertTrue(self.win.project_manager.save_project())
        self.assertTrue(self.win.project_manager.load_project_dir(project_dir))
        reloaded_image = self.win.project_data.images[1]
        self.assertNotIn(0, reloaded_image.elements)
        self.assertNotIn(0, reloaded_image.suspended_elements)

    def test_project_reader_defaults_optional_fields_and_skips_broken_objects(self):
        self.win.source_manager.open_files([self.h5])
        source = self.win.project_data.sources[self.h5]
        ref = source.list_elements()[0].ref
        element = ElementSettings(ref=ref, data=source.load_array(ref))
        self.win.project_data.element_settings[ref] = element
        sample_id = self.win.project_data.assets[self.h5].sample_id
        _sample, channel = self.win.project_data.channel_for_ref(ref)
        image = ImageSettings("Strict schema", sample_id=sample_id, sample_source_ids=[self.h5])
        image.setElement(0, element.copy(), channel.key)

        empty_image = ImageSettings("Empty", sample_id=sample_id, sample_source_ids=[self.h5])
        restored_empty = projectio._imagesettings_from_json(
            projectio._imagesettings_to_json(2, empty_image), self.win.project_data
        )
        self.assertEqual(restored_empty.sample_id, sample_id)

        image_state = projectio._imagesettings_to_json(1, image)
        image_state["elements"]["0"]["ref"] = {
            "file": ref.source_id,
            "dataset": ref.item_id,
        }
        with self.assertRaises(KeyError):
            projectio._imagesettings_from_json(image_state, self.win.project_data)

        image_state = projectio._imagesettings_to_json(1, image)
        image_state.pop("clip_colors")
        restored = projectio._imagesettings_from_json(image_state, self.win.project_data)
        self.assertTrue(restored.clipColors)
        self.assertFalse(restored.suspended_elements)

        state = projectio.export_project_state(self.win.project_data)
        state["version"] = projectio.PROJECT_VERSION - 1
        state["element_settings"][0]["path"] = state["element_settings"][0].pop("ref")
        state["images"].append({"id": 9, "name": "Broken image", "sample_id": "missing"})
        self.win.clear_project()
        issues = projectio.load_project_state(self.win.project_data, state, open_files=False)
        self.assertTrue(any("element's settings" in issue for issue in issues))
        self.assertTrue(any("Broken image" in issue for issue in issues))

    def test_project_reader_accepts_older_versions_but_rejects_newer_ones(self):
        state = projectio.export_project_state(self.win.project_data)
        state["version"] = projectio.PROJECT_VERSION - 1
        projectio.validate_project_state(state)

        state["version"] = projectio.PROJECT_VERSION + 1
        with self.assertRaisesRegex(ValueError, "newer than supported"):
            projectio.validate_project_state(state)

        state["version"] = projectio.PROJECT_VERSION
        del state["samples"]
        with self.assertRaisesRegex(ValueError, "samples"):
            projectio.validate_project_state(state)

    def test_loading_an_older_usable_project_marks_it_dirty(self):
        self.win.source_manager.open_files([self.h5])
        state = projectio.export_project_state(self.win.project_data)
        state["version"] = projectio.PROJECT_VERSION - 1
        project_dir = Path(self.temp.name) / "older"
        projectio.save_project_state(state, project_dir / "project.xhp")
        self.win.project_state_manager.mark_saved()

        with (
            patch.object(self.win, "show_error") as error,
            patch.object(QtWidgets.QMessageBox, "warning") as warning,
        ):
            self.assertTrue(self.win.project_manager.load_project_dir(project_dir))

        error.assert_not_called()
        warning.assert_not_called()
        self.assertTrue(self.win.project_state_manager.is_dirty)

    def test_dirty_state_tracks_serialized_state_and_can_return_to_clean(self):
        manager = self.win.project_state_manager
        self.assertFalse(manager.is_dirty)

        self.win.source_manager.open_files([self.h5])
        self.assertTrue(manager.compare_now())
        self.assertTrue(self.win.isWindowModified())

        manager.mark_saved()
        self.assertFalse(manager.is_dirty)
        source = self.win.project_data.sources[self.h5]
        original_alias = source.alias
        source.alias = "Changed"
        manager.project_changed()
        self.assertTrue(manager.compare_now())
        source.alias = original_alias
        manager.project_changed()
        self.assertFalse(manager.compare_now())

    def test_dirty_project_replacement_can_be_cancelled_or_discarded(self):
        manager = self.win.project_state_manager
        self.win.source_manager.open_files([self.h5])
        self.assertTrue(manager.compare_now())

        with patch.object(
            QtWidgets.QMessageBox, "question", return_value=QtWidgets.QMessageBox.Cancel
        ):
            self.assertFalse(manager.prepare_to_leave_project("testing"))
        with patch.object(
            QtWidgets.QMessageBox, "question", return_value=QtWidgets.QMessageBox.Discard
        ):
            self.assertTrue(manager.prepare_to_leave_project("testing"))
        with (
            patch.object(
                QtWidgets.QMessageBox, "question", return_value=QtWidgets.QMessageBox.Save
            ),
            patch.object(self.win.project_manager, "save_project", return_value=True) as save,
        ):
            self.assertTrue(manager.prepare_to_leave_project("testing"))
            save.assert_called_once_with()

    def test_dirty_project_is_saved_on_exit_by_default(self):
        manager = self.win.project_state_manager
        self.win.settings.remove(PROJECT_SAVE_ON_EXIT_KEY)
        self.addCleanup(self.win.settings.remove, PROJECT_SAVE_ON_EXIT_KEY)
        self.win.project_dir = Path(self.temp.name) / "saved-project"
        self.win.source_manager.open_files([self.h5])

        with (
            patch.object(self.win.project_manager, "save_project", return_value=True) as save,
            patch.object(QtWidgets.QMessageBox, "question") as question,
        ):
            self.assertTrue(manager.prepare_to_exit())

        save.assert_called_once_with()
        question.assert_not_called()

    def test_unsaved_project_prompts_before_choosing_save_location(self):
        manager = self.win.project_state_manager
        self.win.settings.remove(PROJECT_SAVE_ON_EXIT_KEY)
        self.addCleanup(self.win.settings.remove, PROJECT_SAVE_ON_EXIT_KEY)
        self.win.source_manager.open_files([self.h5])

        with (
            patch.object(manager, "_ask_unsaved_exit", return_value="cancel"),
            patch.object(self.win.project_manager, "save_project") as save,
        ):
            self.assertFalse(manager.prepare_to_exit())
            save.assert_not_called()

        with (
            patch.object(manager, "_ask_unsaved_exit", return_value="quit"),
            patch.object(self.win.project_manager, "save_project") as save,
        ):
            self.assertTrue(manager.prepare_to_exit())
            save.assert_not_called()

        with (
            patch.object(manager, "_ask_unsaved_exit", return_value="save"),
            patch.object(self.win.project_manager, "save_project", return_value=True) as save,
        ):
            self.assertTrue(manager.prepare_to_exit())
            save.assert_called_once_with()

    def test_quick_quit_does_not_save_dirty_project(self):
        manager = self.win.project_state_manager
        self.win.project_dir = Path(self.temp.name) / "saved-project"
        self.win.source_manager.open_files([self.h5])

        with (
            patch.object(self.win.project_manager, "save_project") as save,
            patch.object(manager, "_ask_unsaved_exit") as question,
        ):
            self.assertTrue(manager.prepare_to_exit(skip_confirmation=True))
        save.assert_not_called()
        question.assert_not_called()

    def test_exit_prompt_remains_available_when_auto_save_is_disabled(self):
        manager = self.win.project_state_manager
        self.win.settings.setValue(PROJECT_SAVE_ON_EXIT_KEY, False)
        self.addCleanup(self.win.settings.remove, PROJECT_SAVE_ON_EXIT_KEY)
        self.win.project_dir = Path(self.temp.name) / "saved-project"
        self.win.source_manager.open_files([self.h5])

        with patch.object(
            QtWidgets.QMessageBox, "question", return_value=QtWidgets.QMessageBox.Cancel
        ):
            self.assertFalse(manager.prepare_to_exit())

    def test_save_removes_project_autosave(self):
        project_dir = Path(self.temp.name) / "autosave"
        project_dir.mkdir()
        self.win.project_dir = project_dir
        self.win.project_state_manager.mark_saved()
        self.win.source_manager.open_files([self.h5])
        manager = self.win.project_state_manager
        self.assertTrue(manager.compare_now())
        autosave = manager.write_autosave()
        self.assertTrue(autosave.is_file())

        self.assertTrue(self.win.project_manager.save_project())
        self.assertFalse(autosave.exists())
        self.assertFalse(manager.is_dirty)

    def test_saving_clean_project_does_not_write_project_file(self):
        from exhale.analysis.segmentationio import save_xrf_sample
        from exhale.xrf_refcopy.xrf_sample_class import XRFSample

        project_dir = Path(self.temp.name) / "clean-project"
        project_dir.mkdir()
        retired = project_dir / "element-clusters" / "old.h5"
        save_xrf_sample(XRFSample("old"), retired, method_id="element-clusters")
        self.win.project_dir = project_dir
        self.win.project_state_manager.mark_saved()

        with patch("exhale.project.projectio.save_project") as save:
            self.assertTrue(self.win.project_manager.save_project())

        save.assert_not_called()
        self.assertFalse(retired.exists())

    def test_returning_to_saved_state_removes_obsolete_autosave(self):
        project_dir = Path(self.temp.name) / "autosave"
        project_dir.mkdir()
        self.win.project_dir = project_dir
        manager = self.win.project_state_manager
        manager.mark_saved()
        saved_layout = self.win.project_data.image_defaults.layout
        changed_layout = next(layout for layout in Layouts if layout != saved_layout)

        self.win.project_data.image_defaults.layout = changed_layout
        self.assertTrue(manager.compare_now())
        autosave = manager.write_autosave()
        self.assertTrue(autosave.is_file())

        self.win.project_data.image_defaults.layout = saved_layout
        self.assertFalse(manager.compare_now())
        self.assertFalse(autosave.exists())

    def test_loading_project_can_recover_autosaved_state(self):
        project_dir = Path(self.temp.name) / "recovery"
        project_dir.mkdir()
        self.win.project_dir = project_dir
        projectio.save_project(self.win.project_data, project_dir / "project.xhp")
        self.win.project_state_manager.mark_saved()

        self.win.source_manager.open_files([self.h5])
        manager = self.win.project_state_manager
        self.assertTrue(manager.compare_now())
        manager.write_autosave()
        manager.mark_saved()

        with patch.object(
            QtWidgets.QMessageBox, "question", return_value=QtWidgets.QMessageBox.Yes
        ):
            self.assertTrue(self.win.project_manager.load_project_dir(project_dir))
        self.assertIn(self.h5, self.win.project_data.sources)
        self.assertTrue(manager.is_dirty)
        self.assertTrue(self.win.isWindowModified())

    def test_duplicate_open_closes_unused_handle(self):
        from exhale.data.source_refs import open_source

        for filename in (self.h5, self.tiff):
            self.win.source_manager.open_files([filename])
            original = self.win.project_data.sources[filename]
            duplicate = open_source(filename)
            with patch("exhale.project.sourcemanager.open_source", return_value=duplicate):
                self.win.source_manager.open_files([filename])
            self.assertFalse(duplicate.is_open)
            self.assertIs(self.win.project_data.sources[filename], original)
            self.assertTrue(original.is_open)
        self.assertEqual(self.win.loadedFileComboBox.count(), 2)

    def test_segmentation_and_clustering_run_and_persist_independently(self):
        self.win.show_error = Mock()
        from exhale.analysis.segmentationio import clustering_relative_path
        from exhale.analysis.segmentationmethods import SegmentationMethod

        self.win.source_manager.open_files([self.h5])
        sample_id = next(iter(self.win.project_data.samples))
        sample = self.win.project_data.samples[sample_id]
        for key in sample.channels:
            self.win.project_data.add_project_channel_from_sample(sample_id, key)
        self.win.element_controller.effective_channels_changed()
        self.win.project_dir = Path(self.temp.name) / "project"
        self.win.project_dir.mkdir()
        clustering = self.win.clustering_controller
        clustering.run()
        deadline = monotonic() + 10
        while clustering.worker is not None and monotonic() < deadline:
            self.app.processEvents()
            QtTest.QTest.qWait(10)
        self.assertIsNone(clustering.worker)
        self.win.show_error.assert_not_called()
        self.assertIn(sample_id, self.win.project_data.clustering_results)
        cluster_result = self.win.project_data.clustering_result(sample_id)
        self.assertIsNone(cluster_result.xrf_sample.nuclei)
        self.assertIsNone(cluster_result.xrf_sample.tissue)
        self.assertFalse(self.win.project_data.segmentation_results)
        sidecar = self.win.project_dir / clustering_relative_path(sample_id)
        timestamp = sidecar.stat().st_mtime_ns

        self.win.analysis_controller.update_channels()
        combo = self.win.analysisChNuclei
        combo.setCurrentIndex(combo.findData(sample.channels["Fe"].ref))
        with (
            patch(
                "exhale.analysis.segmentation_backends.run_segmentation",
                return_value=SegmentationOutput(np.ones_like(self.data), "model", "1"),
            ),
            patch.object(SegmentationMethod, "unavailable_reason", return_value=None),
        ):
            analysis = self.win.analysis_controller
            analysis.run()
            deadline = monotonic() + 10
            while analysis.worker is not None and monotonic() < deadline:
                self.app.processEvents()
                QtTest.QTest.qWait(10)
        self.assertIsNone(analysis.worker)
        self.win.show_error.assert_not_called()
        segmented = self.win.project_data.segmentation_result(sample_id, "stardist")
        self.assertIsNotNone(segmented)
        np.testing.assert_array_equal(segmented.output.labels, np.ones_like(self.data))
        self.assertFalse(hasattr(segmented, "xrf_sample"))
        self.assertIs(self.win.project_data.clustering_result(sample_id), cluster_result)
        self.assertEqual(sidecar.stat().st_mtime_ns, timestamp)

        state = projectio.export_project_state(
            self.win.project_data, project_dir=self.win.project_dir
        )
        restored = type(self.win.project_data)()
        issues = projectio.load_project_state(restored, state, project_dir=self.win.project_dir)
        self.addCleanup(restored.clear)
        self.assertFalse(issues)
        self.assertIn(sample_id, restored.clustering_results)
        self.assertIsNotNone(restored.segmentation_result(sample_id, "stardist"))
        self.assertTrue(restored.clustering_result(sample_id).xrf_sample.is_clustered)
