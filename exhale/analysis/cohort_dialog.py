"""Explore and export cohort results from the current sample fingerprints."""

from collections import Counter
from concurrent.futures import CancelledError
from functools import partial
from json import dumps
from pathlib import Path

import pandas as pd
from qtpy import QtCore, QtWidgets

from ..fileio import publish_file
from ..project.projectmanager import EXPORT_DIRECTORY_SETTING
from ..tooltips import COHORT_DIALOG, apply_tooltips
from .cohort import MANTEL_SEED, compare_groups, mantel_test, summarize_pairs
from .cohort_dialog_ui import Ui_CohortDialog
from .tablemodel import DataFrameTableModel


class _CohortWorker(QtCore.QThread):
    """Run a statistical test on a snapshot of the dialog inputs."""

    def __init__(self, calculate, metadata, parent):
        super().__init__(parent)
        self.calculate = calculate
        self.metadata = metadata
        self.table = None
        self.description = ""
        self.error = None
        self.cancelled = False

    def run(self):
        try:
            self.table, self.description = self.calculate(cancelled=self.isInterruptionRequested)
        except CancelledError:
            return
        except Exception as error:
            self.error = str(error)


class CohortDialog(QtWidgets.QDialog, Ui_CohortDialog):
    """Summarize selected samples, compare groups, and test two fingerprints."""

    def __init__(self, window, result):
        super().__init__(window)
        self.setupUi(self)
        self.window = window
        self.project = window.project_data
        self.result = result
        self.worker = None
        self._metadata = {}
        self._working_kind = None
        self._table_model = DataFrameTableModel(self)
        proxy = QtCore.QSortFilterProxyModel(self)
        proxy.setSourceModel(self._table_model)
        proxy.setSortRole(QtCore.Qt.UserRole)
        self.cohortTable.setModel(proxy)
        self.cohortTable.setSortingEnabled(True)
        self.cohortTable.horizontalHeader().setSectionResizeMode(
            QtWidgets.QHeaderView.ResizeToContents
        )
        self.cohortTable.verticalHeader().hide()

        counts = Counter(result.labels)
        self.cohortGroups.setRowCount(len(result.sample_ids))
        self.cohortGroups.verticalHeader().hide()
        self.cohortGroups.horizontalHeader().setStretchLastSection(True)
        for row, (sample_id, label) in enumerate(
            zip(result.sample_ids, result.labels, strict=True)
        ):
            display = label if counts[label] == 1 else f"{label} ({sample_id[:8]})"
            name_item = QtWidgets.QTableWidgetItem(display)
            name_item.setFlags(name_item.flags() & ~QtCore.Qt.ItemIsEditable)
            self.cohortGroups.setItem(row, 0, name_item)
            self.cohortGroups.setItem(
                row, 1, QtWidgets.QTableWidgetItem(self.project.sample_groups.get(sample_id, ""))
            )
            self.cohortFirst.addItem(display, sample_id)
            self.cohortSecond.addItem(display, sample_id)
        self.cohortSecond.setCurrentIndex(1)

        self.cohortSplitter.setStretchFactor(1, 1)
        self.cohortSplitter.setSizes([280, 600])
        self.cohortSaveGroups.clicked.connect(self._save_groups)
        self.cohortSaveGroups.setEnabled(False)
        self.cohortSummary.clicked.connect(self._show_summary)
        self.cohortCompare.clicked.connect(self._compare_groups)
        self.cohortMantel.clicked.connect(self._run_mantel)
        self.cohortGroups.itemChanged.connect(partial(self._invalidate, "groups"))
        self.cohortFirst.currentIndexChanged.connect(partial(self._invalidate, "mantel"))
        self.cohortSecond.currentIndexChanged.connect(partial(self._invalidate, "mantel"))
        self.cohortExport.clicked.connect(self.export)
        self.cohortButtons.rejected.connect(self.reject)
        apply_tooltips(self, COHORT_DIALOG)
        self._show_summary()

    def _assignments(self):
        return {
            sample_id: self.cohortGroups.item(row, 1).text().strip()
            for row, sample_id in enumerate(self.result.sample_ids)
        }

    def _save_groups(self):
        if self.project is not self.window.project_data:
            return
        for sample_id, name in self._assignments().items():
            if name and sample_id in self.project.samples:
                self.project.sample_groups[sample_id] = name
            else:
                self.project.sample_groups.pop(sample_id, None)
        self.window.project_state_manager.project_changed()
        self.cohortSaveGroups.setEnabled(False)

    def _invalidate(self, kind, *_unused):
        if kind == "groups":
            self.cohortSaveGroups.setEnabled(True)
        if self._working_kind != kind:
            return
        self._clear_table()
        self.cohortStatus.clear()
        if self.worker is not None:
            self.worker.cancelled = True
            self.worker.requestInterruption()

    def _clear_table(self):
        self._table_model.set_table(None)
        self._metadata = {}
        self.cohortExport.setEnabled(False)

    def _show_table(self, table, description, metadata):
        self._table_model.set_table(table)
        self.cohortStatus.setText(description)
        self._metadata = metadata
        self.cohortExport.setEnabled(True)

    def _show_summary(self):
        self._working_kind = "summary"
        table = summarize_pairs(self.result)
        self._show_table(
            table,
            f"{len(self.result.sample_ids)} samples · {len(table)} element pairs",
            {"analysis": "pair summary"},
        )

    def _compare_groups(self):
        assignments = self._assignments()

        def run(*, cancelled):
            table = compare_groups(self.result, assignments, cancelled=cancelled)
            tested = int(table["p"].count())
            return table, (
                f"{tested} of {len(table)} pairs tested. Δ mean r is first group minus second."
            )

        self._start(
            "groups",
            run,
            {
                "analysis": "two-sided Mann–Whitney U with BH adjustment",
                "groups_by_sample_id": dumps(assignments, sort_keys=True),
            },
        )

    def _run_mantel(self):
        first, second = self.cohortFirst.currentData(), self.cohortSecond.currentData()
        first_name, second_name = self.cohortFirst.currentText(), self.cohortSecond.currentText()

        def run(*, cancelled):
            result = mantel_test(self.result, first, second, cancelled=cancelled)
            table = pd.DataFrame(
                [
                    {
                        "First sample": first_name,
                        "Second sample": second_name,
                        "Mantel r": result.statistic,
                        "Two-sided p": result.p_value,
                        "Permutations": result.permutations,
                        "Exact": result.exact,
                    }
                ]
            )
            return table, (
                "All element-label permutations tested."
                if result.exact
                else f"Random element-label permutations with seed {MANTEL_SEED}."
            )

        self._start(
            "mantel",
            run,
            {
                "analysis": "two-sided Mantel test",
                "first_sample_id": first,
                "second_sample_id": second,
                "random_seed": MANTEL_SEED,
            },
        )

    def _start(self, kind, calculate, metadata):
        if self.worker is not None:
            return
        self._working_kind = kind
        self._clear_table()
        self.cohortStatus.setText("Calculating…")
        self._set_running(True)
        self.worker = _CohortWorker(calculate, metadata, self)
        self.worker.finished.connect(self._finished)
        self.worker.start()

    def _set_running(self, running):
        for button in (self.cohortSummary, self.cohortCompare, self.cohortMantel):
            button.setEnabled(not running)

    @QtCore.Slot()
    def _finished(self):
        worker = self.worker
        self.worker = None
        worker.deleteLater()
        self._set_running(False)
        if worker.cancelled:
            return
        if worker.error is not None:
            self.cohortStatus.setText(worker.error)
        else:
            self._show_table(worker.table, worker.description, worker.metadata)

    def done(self, result):
        if self.worker is not None:
            self.worker.cancelled = True
            self.worker.requestInterruption()
            self.worker.wait()
        super().done(result)

    def export(self):
        table = self._table_model.table
        if table is None:
            return
        window = self.window
        directory = window.project_manager.default_export_directory()
        if directory is None:
            return
        filename = window.askFileName(
            "Export cohort analysis",
            filter="CSV file (*.csv)",
            settingname=EXPORT_DIRECTORY_SETTING,
            directory=directory,
            save=True,
            defaultfilename="cohort-analysis.csv",
        )
        if not filename:
            return
        records = table.assign(
            **self._metadata,
            selected_samples=dumps(
                dict(zip(self.result.sample_ids, self.result.labels, strict=True))
            ),
            common_element_keys=dumps(self.result.element_keys),
        )
        try:
            with publish_file(Path(filename), prefix=".cohort-analysis-") as staging:
                records.to_csv(staging, index=False)
        except (OSError, ValueError) as error:
            window.show_error("Exporting cohort analysis failed", str(error))
