"""Method ownership, fixed batch inputs, incremental results and failure isolation."""

import json
from dataclasses import replace
from threading import Event
from time import monotonic, sleep
from types import SimpleNamespace
from unittest.mock import Mock, patch
from weakref import WeakKeyDictionary

import h5py
import numpy as np
import pandas as pd
import pytest
from qtpy import QtCore, QtTest, QtWidgets
from tifffile import imread

from exhale import icons
from exhale.analysis.clusteringbatch import ClusteringBatchWorker
from exhale.analysis.clusteringmethods import CLUSTERING_METHODS
from exhale.analysis.controller import AnalysisController
from exhale.analysis.segmentationio import (
    clustering_relative_path,
    save_xrf_sample,
)
from exhale.data.clustering import (
    DEFAULT_CLUSTERING_METHOD,
    OTSU_METHOD,
    TRIANGLE_METHOD,
    clustering_job,
)
from exhale.data.projectdata import ClusteringParameters, ClusteringResult, ProjectData
from exhale.data.source_refs import open_source
from exhale.main_window import MainWindow
from exhale.project import projectio
from exhale.project.projectio import load_project, save_project


@pytest.fixture
def project(tmp_path):
    model = ProjectData()
    for index in range(3):
        path = tmp_path / f"sample{index}.h5"
        with h5py.File(path, "w") as handle:
            handle.attrs["default"] = "entry"
            group = handle.create_group("entry/plotselect")
            for key in ("P", "Fe", "Zn"):
                group[key] = np.arange(96, dtype=float).reshape(8, 12) + index + 1
        sample = model.register_source(open_source(str(path)))
        for key in sample.channels:
            model.add_project_channel_from_sample(sample.sample_id, key)
    yield model
    model.clear()


def jobs(project):
    return tuple(clustering_job(project, sample) for sample in project.samples.values())


@pytest.fixture
def window(project, tmp_path):
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    with patch.object(AnalysisController, "setup", lambda *args, **kwargs: None):
        window = MainWindow(initialize_analysis_view=False)
    window.settings = QtCore.QSettings(str(tmp_path / "settings.ini"), QtCore.QSettings.IniFormat)
    window.settings.setValue("behavior/autosave_project", False)
    window.project_data = project
    window.project_dir = tmp_path / "project"
    window.project_dir.mkdir()
    window.show_error = Mock()
    window.clustering_controller.refresh_samples()
    yield window
    window.clustering_controller.shutdown()
    window.project_state_manager._autosave_timer.stop()
    window.deleteLater()
    app.sendPostedEvents(None, QtCore.QEvent.DeferredDelete)


def wait_until(predicate):
    deadline = monotonic() + 5
    while not predicate() and monotonic() < deadline:
        QtWidgets.QApplication.processEvents()
        QtTest.QTest.qWait(10)
    assert predicate()


def test_jobs_follow_enabled_channels_and_keep_unique_keys_despite_duplicate_names(project):
    sample = next(iter(project.samples.values()))
    project.skip_sample_channel(sample.sample_id, "Zn")
    sample.channels["P"].name = sample.channels["Fe"].name = "Same name"
    job = clustering_job(project, sample)
    assert set(job.keys) == {"P", "Fe"}
    assert len(job.refs) == 2
    method = CLUSTERING_METHODS[0]
    arrays = [project.sources[ref.source_id].load_array(ref) for ref in job.refs]
    result = method.compute(
        arrays, job, ClusteringParameters({"min_cluster_size": 2}), lambda message: None
    )
    assert set(result.elements) == {"P", "Fe"}


def test_single_method_and_sample_selectors_with_embedded_options(window):
    assert not hasattr(window, "clusteringRunSample")
    assert not hasattr(window, "clusteringAnalysisMethod")
    assert not hasattr(window, "clusteringCutoff")
    assert not hasattr(window, "clusteringOptions")
    for method in CLUSTERING_METHODS:
        window.clusteringMethodCombo.setCurrentIndex(
            window.clusteringMethodCombo.findData(method.method_id)
        )
        assert not window.clusteringRun.isHidden()
        assert window.clusteringRun.text() == "Cluster sample"
        assert window.clusteringMinimum.isEnabled()


def test_export_results_writes_only_selected_sample_label_tiffs_and_csvs(window, tmp_path):
    project = window.project_data
    method = CLUSTERING_METHODS[1]
    parameters = project.clustering_settings.parameters(method.method_id)
    outputs = {}
    for job in jobs(project):
        arrays = [project.sources[ref.source_id].load_array(ref) for ref in job.refs]
        output = method.compute(arrays, job, parameters, lambda message: None)
        project.set_clustering_result(
            ClusteringResult(
                job.sample_id, job.refs, parameters, output, method_id=method.method_id
            )
        )
        outputs[job.sample_id] = output
    owner = window.clustering_controller
    owner.refresh_samples()
    methods = window.clusteringMethodCombo
    methods.setCurrentIndex(methods.findData(method.method_id))
    samples = window.clusteringSampleComboBox
    samples.setCurrentIndex(1)
    expected = outputs[samples.currentData()].elements

    directory = tmp_path / "chosen"
    with patch.object(QtWidgets.QFileDialog, "getExistingDirectory", return_value=str(directory)):
        window.clusteringExport.click()
    window.show_error.assert_not_called()
    (export,) = directory.iterdir()
    assert {path.name for path in export.iterdir()} == {"clusters", "tables"}
    assert {path.name for path in (export / "clusters").iterdir()} == {
        f"{key}_cluster_labels.tif" for key in expected
    }
    assert {path.name for path in (export / "tables").iterdir()} == {
        f"{key}_cluster_regions.csv" for key in expected
    }
    for key, channel in expected.items():
        np.testing.assert_array_equal(
            imread(export / "clusters" / f"{key}_cluster_labels.tif"), channel.cluster_labels
        )
        pd.testing.assert_frame_equal(
            pd.read_csv(export / "tables" / f"{key}_cluster_regions.csv"),
            channel.cluster_df,
            check_dtype=False,
        )


def test_method_options_are_project_wide_and_clear_completed_progress(window):
    project = window.project_data
    chooser = window.clusteringMethodCombo
    chooser.setCurrentIndex(chooser.findData(DEFAULT_CLUSTERING_METHOD))
    window.clusteringProgress.setValue(1)
    window.clusteringProgress.setFormat("Done")
    window.clusteringLowPercentile.setValue(90)
    assert window.clusteringProgress.value() == 0
    assert window.clusteringProgress.format() == "Ready"
    window.clusteringLowPercentile.setValue(99)
    assert not window.clusteringRun.isEnabled()
    window.clusteringLowPercentile.setValue(90)
    assert window.clusteringRun.isEnabled()
    chooser.setCurrentIndex(chooser.findData(OTSU_METHOD))
    window.clusteringHistogramBins.setValue(64)
    chooser.setCurrentIndex(chooser.findData(TRIANGLE_METHOD))
    assert window.clusteringHistogramBins.value() == 256
    window.clusteringHistogramBins.setValue(128)
    chooser.setCurrentIndex(chooser.findData(OTSU_METHOD))
    assert window.clusteringHistogramBins.value() == 64

    restored = ProjectData()
    assert not projectio.load_project_state(
        restored, projectio.export_project_state(project), open_files=False
    )
    assert restored.clustering_settings.method_options == {
        DEFAULT_CLUSTERING_METHOD: {"low_percentile": 90},
        OTSU_METHOD: {"histogram_bins": 64},
        TRIANGLE_METHOD: {"histogram_bins": 128},
    }


def test_downstream_method_is_separate_and_layer_names_are_elements(window):
    project = window.project_data
    job = jobs(project)[0]
    arrays = [project.sources[ref.source_id].load_array(ref) for ref in job.refs]
    for method in CLUSTERING_METHODS[1:]:
        output = method.compute(
            arrays,
            job,
            project.clustering_settings.parameters(method.method_id),
            lambda text: None,
        )
        project.set_clustering_result(
            ClusteringResult(
                job.sample_id, job.refs, ClusteringParameters(), output, method_id=method.method_id
            )
        )
    window.clusteringMethodCombo.setCurrentIndex(window.clusteringMethodCombo.findData(OTSU_METHOD))
    consumer = SimpleNamespace(window=window, current_sample=lambda: project.samples[job.sample_id])
    identities = None
    for method_id in (OTSU_METHOD, TRIANGLE_METHOD):
        previously_selected = project.analysis_clustering_method
        window.clusteringMethodCombo.setCurrentIndex(
            window.clusteringMethodCombo.findData(method_id)
        )
        assert project.analysis_clustering_method == previously_selected
        window.clusteringUseForAnalysis.click()
        assert project.analysis_clustering_method == method_id
        assert not window.clusteringUseForAnalysis.isEnabled()
        index = window.clusteringMethodCombo.findData(method_id)
        assert not window.clusteringMethodCombo.itemIcon(index).isNull()
        available = AnalysisController._available_clustering_layers(consumer)
        assert {name for _identity, name, _data in available.values()} == {"Fe", "P", "Zn"}
        if identities is not None:
            assert set(available) == identities
        identities = set(available)
        result = project.clustering_result(job.sample_id, method_id)
        for ref, channel in zip(
            result.element_refs, result.xrf_sample.elements.values(), strict=True
        ):
            assert available[f"clustering:{ref}"][2] is channel.cluster_labels
    assert not hasattr(window, "clusterDistanceMethod")
    for result in project.clustering_results[job.sample_id].values():
        save_xrf_sample(
            result.xrf_sample,
            window.project_dir / clustering_relative_path(job.sample_id, result.method_id),
            method_id=result.method_id,
        )
    path = window.project_dir / "project.xhp"
    save_project(project, path)
    restored = ProjectData()
    try:
        assert not load_project(restored, path)
        assert restored.analysis_clustering_method == TRIANGLE_METHOD
    finally:
        restored.clear()


def test_batch_publishes_each_completed_sample_and_continues_after_a_failure(project, tmp_path):
    queue = jobs(project)
    real_method = CLUSTERING_METHODS[0]
    started, completed, failures = [], [], []
    worker = ClusteringBatchWorker(
        queue,
        project.sources,
        real_method.method_id,
        ClusteringParameters({"min_cluster_size": 2}),
        tmp_path,
    )

    def compute(arrays, job, parameters, callback, *, progress=None, check_cancel=None):
        if job is queue[1]:
            raise ValueError("broken input")
        return real_method.compute(
            arrays, job, parameters, callback, progress=progress, check_cancel=check_cancel
        )

    progress = []
    worker.work_progress.connect(lambda done, total, text: progress.append((done, total, text)))
    worker.sample_started.connect(lambda index, job: started.append(job.sample_id))
    worker.sample_finished.connect(lambda result: completed.append((result, len(started))))
    worker.sample_failed.connect(lambda job, error: failures.append((job.sample_id, error)))
    with patch(
        "exhale.analysis.clusteringbatch.clustering_method",
        return_value=SimpleNamespace(compute=compute),
    ):
        worker.execute()
    assert [result.sample_id for result, _count in completed] == [
        queue[0].sample_id,
        queue[2].sample_id,
    ]
    assert [count for _result, count in completed] == [1, 3]
    assert failures == [(queue[1].sample_id, "broken input")]
    done = [entry[0] for entry in progress]
    total = sum(len(job.refs) + 1 for job in queue)
    assert done == sorted(done)
    assert done[0] == 0 and done[-1] == total
    assert all(entry[1] == total for entry in progress)
    assert any(0 < value < total for value in done)
    assert all(
        (tmp_path / clustering_relative_path(result.sample_id)).is_file()
        for result, _count in completed
    )


def test_cancel_after_one_sample_keeps_it_and_does_not_start_the_next(project, tmp_path):
    queue = jobs(project)
    worker = ClusteringBatchWorker(
        queue,
        project.sources,
        DEFAULT_CLUSTERING_METHOD,
        ClusteringParameters({"min_cluster_size": 2}),
        tmp_path,
    )
    completed = []

    def ready(result):
        completed.append(result.sample_id)
        worker.abort()

    worker.sample_finished.connect(ready)
    with pytest.raises(InterruptedError):
        worker.execute()
    assert completed == [queue[0].sample_id]
    assert not (tmp_path / clustering_relative_path(queue[1].sample_id)).exists()


def test_results_replace_only_their_sample_and_method_and_roundtrip(project, tmp_path):
    job = jobs(project)[0]
    method = CLUSTERING_METHODS[0]
    parameters = ClusteringParameters({"min_cluster_size": 2})
    arrays = [project.sources[ref.source_id].load_array(ref) for ref in job.refs]
    output = method.compute(arrays, job, parameters, lambda message: None)
    first = ClusteringResult(job.sample_id, job.refs, parameters, output)
    alternate = replace(first, method_id=OTSU_METHOD)
    project.set_clustering_result(first)
    project.set_clustering_result(alternate)
    replacement = replace(first, parameters=ClusteringParameters({"min_cluster_size": 3}))
    project.set_clustering_result(replacement)
    assert project.clustering_result(job.sample_id) is replacement
    assert project.clustering_result(job.sample_id, OTSU_METHOD) is alternate
    project.clustering_method = OTSU_METHOD
    for result in (replacement, alternate):
        save_xrf_sample(
            output,
            tmp_path / clustering_relative_path(job.sample_id, result.method_id),
            method_id=result.method_id,
        )
    save_project(project, tmp_path / "project.xhp")
    restored = ProjectData()
    try:
        assert not load_project(restored, tmp_path / "project.xhp")
        assert restored.clustering_method == OTSU_METHOD
        assert set(restored.clustering_results[job.sample_id]) == {
            DEFAULT_CLUSTERING_METHOD,
            OTSU_METHOD,
        }
        assert (
            restored.clustering_result(
                job.sample_id, DEFAULT_CLUSTERING_METHOD
            ).parameters.method_options["min_cluster_size"]
            == 3
        )
    finally:
        restored.clear()


@pytest.mark.parametrize(
    "legacy_method", [None, "intensity-partition", "cutoff-proximity", "tomato", "hdbscan"]
)
def test_open_and_save_discards_unavailable_clustering_methods(window, tmp_path, legacy_method):
    project = window.project_data
    job = jobs(project)[0]
    method = CLUSTERING_METHODS[1]
    parameters = ClusteringParameters({"min_cluster_size": 5})
    arrays = [project.sources[ref.source_id].load_array(ref) for ref in job.refs]
    output = method.compute(arrays, job, parameters, lambda message: None)
    project.set_clustering_result(
        ClusteringResult(job.sample_id, job.refs, parameters, output, method_id=method.method_id)
    )
    saved_path = clustering_relative_path(job.sample_id, method.method_id)
    save_xrf_sample(output, tmp_path / saved_path, method_id=method.method_id)
    state = projectio.export_project_state(project, tmp_path)
    state["clustering_results"][0]["parameters"].update(min_k=3, max_k=10)
    sidecar_dir = tmp_path / "element-clusters"
    if legacy_method is not None:
        sidecar_dir /= legacy_method
    sidecar = sidecar_dir / "old.h5"
    save_xrf_sample(output, sidecar, method_id=legacy_method or "element-clusters")
    unrelated = tmp_path / "element-clusters" / "raw.h5"
    with h5py.File(unrelated, "w") as handle:
        handle["raw"] = [1, 2]
    retired = {
        "sidecar": sidecar.relative_to(tmp_path).as_posix(),
        "parameters": {"min_k": 2},
    }
    state["clustering_results"].append(retired)
    state["clustering_settings"] = {
        "intensity": {"min_k": 2},
        "cutoffs": {job.sample_id: {"Fe": 10}},
        "minimum_sizes": {"tomato": 10, TRIANGLE_METHOD: 8},
    }
    if legacy_method is not None:
        retired["method_id"] = legacy_method
        state["clustering_method"] = legacy_method
        state["analysis_clustering_method"] = legacy_method
    else:
        state.pop("clustering_method")
        state.pop("analysis_clustering_method")
    path = tmp_path / "project.xhp"
    projectio.save_project_state(state, path)
    restored = ProjectData()
    try:
        issues = load_project(restored, path)
        assert any("results from unavailable methods were skipped (1)" in issue for issue in issues)
        assert set(restored.clustering_results[job.sample_id]) == {OTSU_METHOD}
        assert restored.clustering_result(job.sample_id, OTSU_METHOD).parameters == parameters
        assert restored.clustering_settings.minimum_sizes == {TRIANGLE_METHOD: 8}
        window.project_data = restored
        window.clustering_controller.refresh_samples()
        chooser = window.clusteringMethodCombo
        assert [chooser.itemData(i) for i in range(chooser.count())] == [
            method.method_id for method in CLUSTERING_METHODS
        ]
        assert chooser.currentData() == DEFAULT_CLUSTERING_METHOD
        assert restored.analysis_clustering_method == OTSU_METHOD
        with patch.object(projectio, "save_project_state", side_effect=OSError("disk full")):
            with pytest.raises(OSError, match="disk full"):
                save_project(restored, path)
        assert sidecar.is_file()
        save_project(restored, path)
        saved = json.loads(path.read_text(encoding="utf-8"))
        assert [record["method_id"] for record in saved["clustering_results"]] == [OTSU_METHOD]
        assert saved["clustering_results"][0]["parameters"] == {
            "method_options": {"min_cluster_size": 5}
        }
        assert saved["clustering_settings"] == {"minimum_sizes": {TRIANGLE_METHOD: 8}}
        assert not sidecar.exists()
        assert (tmp_path / saved_path).is_file()
        assert unrelated.is_file()
        if legacy_method is not None:
            assert not sidecar_dir.exists()
    finally:
        window.project_data = project
        restored.clear()


def test_analysis_checkmark_follows_first_success_and_deletion(window):
    project = window.project_data
    chooser = window.clusteringMethodCombo
    button = window.clusteringUseForAnalysis

    def check_selection(expected):
        assert project.analysis_clustering_method == expected
        marked = [i for i in range(chooser.count()) if not chooser.itemIcon(i).isNull()]
        assert marked == ([] if expected is None else [chooser.findData(expected)])
        if marked:
            icon = chooser.itemIcon(marked[0])
            assert icon.cacheKey() == icons.icon(icons.IconName.CHECKMARK).cacheKey()

    check_selection(None)
    assert not button.isEnabled()
    for method in (TRIANGLE_METHOD, OTSU_METHOD, DEFAULT_CLUSTERING_METHOD):
        chooser.setCurrentIndex(chooser.findData(method))
        assert not button.isEnabled()
        window.clustering_controller.run()
        wait_until(lambda: window.clustering_controller.worker is None)
        window.show_error.assert_not_called()
        check_selection(TRIANGLE_METHOD)
        assert button.isEnabled() == (method != TRIANGLE_METHOD)

    with patch.object(QtWidgets.QMessageBox, "question", return_value=QtWidgets.QMessageBox.Yes):
        for method, expected in (
            (TRIANGLE_METHOD, DEFAULT_CLUSTERING_METHOD),
            (DEFAULT_CLUSTERING_METHOD, OTSU_METHOD),
            (OTSU_METHOD, None),
        ):
            chooser.setCurrentIndex(chooser.findData(method))
            window.clusteringRemove.click()
            check_selection(expected)
            assert not button.isEnabled()


def test_analysis_selection_survives_until_last_sample_result_is_removed(project):
    first, second, third = jobs(project)
    for job, method in ((first, TRIANGLE_METHOD), (second, TRIANGLE_METHOD), (third, OTSU_METHOD)):
        project.set_clustering_result(
            ClusteringResult(
                job.sample_id, job.refs, ClusteringParameters(), None, method_id=method
            )
        )
    project.remove_sample(first.sample_id)
    assert project.analysis_clustering_method == TRIANGLE_METHOD
    project.remove_asset(second.refs[0].source_id)
    assert project.analysis_clustering_method == OTSU_METHOD
    project.remove_sample(third.sample_id)
    assert project.analysis_clustering_method is None


def test_gui_publishes_finished_jobs_without_stealing_selection_and_stop_keeps_them(window):
    project = window.project_data
    queue = jobs(project)
    selected = queue[-1].sample_id
    window.clusteringSampleComboBox.setCurrentIndex(
        window.clusteringSampleComboBox.findData(selected)
    )
    owner = window.clustering_controller
    second_started = Event()
    real_method = CLUSTERING_METHODS[0]

    def compute(arrays, job, parameters, callback, *, progress=None, check_cancel=None):
        if job is queue[0]:
            return real_method.compute(
                arrays, job, parameters, callback, progress=progress, check_cancel=check_cancel
            )
        second_started.set()
        while True:
            callback("Waiting for cancellation")
            sleep(0.01)

    with patch(
        "exhale.analysis.clusteringbatch.clustering_method",
        return_value=SimpleNamespace(compute=compute),
    ):
        owner.start(queue)
        wait_until(
            lambda: (
                second_started.is_set()
                and project.clustering_result(queue[0].sample_id) is not None
            )
        )
        assert window.clusteringSampleComboBox.currentData() == selected
        assert window.clusteringSampleComboBox.isEnabled()
        assert not window.clusteringMethodCombo.isEnabled()
        owner.abort()
        wait_until(lambda: owner.worker is None)
    assert set(project.clustering_results) == {queue[0].sample_id}
    window.show_error.assert_not_called()


def test_clearing_project_rejects_already_queued_completion(window):
    owner = window.clustering_controller
    owner.start(jobs(window.project_data)[:1])
    assert owner.thread.wait(5000)
    assert not window.project_data.clustering_results
    window.clear_project()
    QtWidgets.QApplication.processEvents()
    assert owner.worker is None and not window.project_data.clustering_results
    window.show_error.assert_not_called()


def test_viewer_colors_and_opacity_follow_element_switches(window):
    from napari.components import ViewerModel

    from exhale.analysis.naparihelper import NapariHelper

    queue = jobs(window.project_data)
    job = queue[0]
    parameters = ClusteringParameters({"min_cluster_size": 2})
    arrays = [window.project_data.sources[ref.source_id].load_array(ref) for ref in job.refs]
    output = CLUSTERING_METHODS[0].compute(arrays, job, parameters, lambda message: None)
    window.project_data.set_clustering_result(
        ClusteringResult(job.sample_id, job.refs, parameters, output)
    )
    helper = NapariHelper.__new__(NapariHelper)
    helper.viewer = ViewerModel()
    helper._image_colors = WeakKeyDictionary()
    helper._label_presentations = WeakKeyDictionary()
    helper._label_color_rng = np.random.default_rng(0)
    helper.info_widget = Mock()
    owner = window.clustering_controller
    owner.naparihelper = helper
    window.tabWidget.setCurrentWidget(window.clusteringTab)
    np.testing.assert_allclose(helper.image_color(owner.map_color_editor.layer), (0, 1, 0, 1))
    mode, color = helper.label_display_mode(owner.color_editor.layer)
    assert mode == helper.LABEL_CATEGORICAL
    np.testing.assert_allclose(color, (1, 0, 0, 1))
    assert not window.clusteringBlending.isChecked()
    window.clusteringBlending.click()
    assert helper.layer_blending(owner.color_editor.layer) == helper.BLENDING_ADD
    helper.set_image_color(owner.map_color_editor.layer, (0, 1, 0, 1))
    helper.set_label_presentation(
        owner.color_editor.layer, helper.LABEL_MONOCHROME, (0, 0, 1, 1), 0
    )
    window.clusteringOpacity.setValue(40)
    owner._presentation_changed()
    window.clusteringElementCombo.setCurrentIndex(1)
    np.testing.assert_allclose(helper.image_color(owner.map_color_editor.layer), (0, 1, 0, 1))
    np.testing.assert_allclose(helper.label_display_mode(owner.color_editor.layer)[1], (0, 0, 1, 1))
    assert window.clusteringOpacity.value() == 40
    assert window.clusteringBlending.isChecked()
    assert helper.layer_blending(owner.color_editor.layer) == helper.BLENDING_ADD
    window.clusteringBlending.click()
    assert helper.layer_blending(owner.color_editor.layer) == helper.BLENDING_NORMAL
    saved = window.project_data.clustering_result(job.sample_id).layer_settings
    assert set(saved.layers) == {"element_map", "element_clusters"}


def test_reset_method_preserves_other_methods_and_roundtrips(project):
    project.clustering_settings.minimum_sizes = {OTSU_METHOD: 20, TRIANGLE_METHOD: 57}
    project.clustering_settings.reset_method(OTSU_METHOD)
    restored = ProjectData()
    try:
        assert not projectio.load_project_state(
            restored, projectio.export_project_state(project), open_files=False
        )
        assert restored.clustering_settings.minimum_sizes == {TRIANGLE_METHOD: 57}
    finally:
        restored.clear()


@pytest.mark.parametrize("method", CLUSTERING_METHODS, ids=lambda method: method.name)
def test_parallel_results_match_serial_with_missing_pixels(method, monkeypatch):
    monkeypatch.setattr("exhale.analysis.clusteringmethods.os.cpu_count", lambda: 4)
    rng = np.random.default_rng(42)
    raw = rng.uniform(0, 0.1, size=(64, 64))
    raw[12:22, 21:29] += 5
    raw[16, 23] = np.nan
    arrays = [raw, raw.T.copy(), np.full_like(raw, np.nan)]
    job = SimpleNamespace(sample_name="test", keys=("P", "Fe", "Zn"), names=("P", "Fe", "Zn"))
    parameters = ClusteringParameters()
    serial = method.compute(arrays, job, parameters, lambda _: None, max_workers=1)
    parallel = method.compute(arrays, job, parameters, lambda _: None, max_workers=3)
    assert tuple(parallel.elements) == job.keys
    assert parallel.elements["P"].cluster_labels[16, 23] == 0
    assert not parallel.elements["Zn"].cluster_labels.any()
    for key in job.keys:
        a, b = serial.elements[key], parallel.elements[key]
        np.testing.assert_array_equal(a.cluster_labels, b.cluster_labels)
        np.testing.assert_array_equal(a.intensity_thresholds, b.intensity_thresholds)
        assert a.cluster_df.equals(b.cluster_df)


def test_batch_reuses_maps_only_with_matching_parameters(project, tmp_path):
    job = jobs(project)[0]
    params = ClusteringParameters(method_options={"min_cluster_size": 3})
    result = []
    first_ref = job.refs[0]
    remaining_refs = job.refs[1:]

    first = replace(job, refs=(first_ref,), keys=job.keys[:1], names=job.names[:1])

    def run(job, parameters, previous_results=None):
        worker = ClusteringBatchWorker(
            (job,),
            project.sources,
            OTSU_METHOD,
            parameters,
            tmp_path,
            previous_results=previous_results,
        )
        worker.sample_finished.connect(result.append)
        worker.execute()

    run(first, params)
    partial = result[-1]
    run(job, params, {job.sample_id: partial})
    complete = result[-1]
    assert complete.element_refs == (first_ref, *remaining_refs)
    first_key = job.keys[0]
    assert complete.xrf_sample.elements[first_key] is partial.xrf_sample.elements[first_key]
    run(job, params, {job.sample_id: complete})
    assert result[-1] is complete

    changed = ClusteringParameters(method_options={"min_cluster_size": 6})
    run(job, changed, {job.sample_id: complete})
    assert result[-1].parameters == changed
    assert result[-1].xrf_sample.elements[first_key] is not complete.xrf_sample.elements[first_key]
