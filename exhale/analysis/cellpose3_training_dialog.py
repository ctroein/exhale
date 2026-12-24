"""Configure and monitor project-local Cellpose 3 fine-tuning."""

import re
from datetime import datetime
from pathlib import Path

from qtpy import QtCore, QtWidgets

from ..model_settings import model_directory
from ..tooltips import CELLPOSE3_TRAINING_DIALOG, apply_tooltips
from .cellpose3_training import default_validation_count, train_cellpose3, validation_indices
from .cellpose3_training_dialog_ui import Ui_Cellpose3TrainingDialog
from .model_store import CELLPOSE3_MODEL, ensure_model
from .trainingio import reviewed_candidates


class _TrainingWorker(QtCore.QThread):
    """Acquire the base checkpoint and train without blocking the dialog."""

    progress = QtCore.Signal(str)

    def __init__(self, project, model_dir, base_checkpoint, destination, options, parent):
        super().__init__(parent)
        self.project = project
        self.model_dir = model_dir
        self.base_checkpoint = base_checkpoint
        self.destination = destination
        self.options = options
        self.checkpoint = None
        self.error = None
        self.stopped = False

    def run(self):
        try:
            base = self.base_checkpoint
            if base is None:
                self.progress.emit("Preparing the distributed Cellpose 3 checkpoint…")
                base = ensure_model(
                    CELLPOSE3_MODEL, self.model_dir, cancelled=self.isInterruptionRequested
                )
            else:
                self.progress.emit(f"Starting from {base}")
            self.destination.parent.mkdir(parents=True, exist_ok=True)
            self.checkpoint = train_cellpose3(
                self.project,
                base,
                self.destination,
                **self.options,
                callback=self.progress.emit,
                cancelled=self.isInterruptionRequested,
            )
        except InterruptedError:
            self.stopped = True
        except Exception as error:
            self.error = str(error)


class Cellpose3TrainingDialog(QtWidgets.QDialog, Ui_Cellpose3TrainingDialog):
    """Preview reviewed inputs and retain the finished checkpoint for explicit selection."""

    def __init__(self, window):
        super().__init__(window)
        self.setupUi(self)
        self.window = window
        self.project = window.project_data
        self.candidates = reviewed_candidates(self.project)
        self.model_root = Path(window.project_dir) / "models"
        self.base_checkpoint = None
        self.worker = None
        self.checkpoint = None
        self.modelName.setText(datetime.now().strftime("Cellpose 3 %Y-%m-%d %H%M%S"))
        self.trainingSamples.verticalHeader().hide()
        self.trainingSamples.horizontalHeader().setSectionResizeMode(
            QtWidgets.QHeaderView.ResizeToContents
        )
        self.trainingSamples.horizontalHeader().setSectionResizeMode(
            1, QtWidgets.QHeaderView.Stretch
        )
        self.trainingSamples.setRowCount(len(self.candidates))
        self.validationCount.setMaximum(len(self.candidates) - 1)
        self.validationCount.setValue(default_validation_count(len(self.candidates)))
        self.validationCount.valueChanged.connect(self._show_split)
        self._refresh_base_checkpoints()
        self.baseCheckpoint.activated.connect(self._choose_base_checkpoint)
        apply_tooltips(self, CELLPOSE3_TRAINING_DIALOG)
        self._show_split()
        self.startTraining.clicked.connect(self._start)
        self.stopTraining.clicked.connect(self._stop)
        self.useCheckpoint.clicked.connect(self.accept)
        self.closeTraining.rejected.connect(self.reject)
        self._set_running(False)

    def _refresh_base_checkpoints(self):
        chooser = self.baseCheckpoint
        paths = {
            path.resolve(): path.parent.name
            for path in sorted(
                self.model_root.glob("*/model.pt"), key=lambda p: p.parent.name.casefold()
            )
            if path.is_file()
        }
        selected = self.base_checkpoint
        if selected is not None:
            paths.setdefault(selected, f"{selected.parent.name}/{selected.name}")
        with QtCore.QSignalBlocker(chooser):
            chooser.clear()
            chooser.addItem("Distributed model", None)
            for path, name in paths.items():
                chooser.addItem(name, str(path))
                chooser.setItemData(chooser.count() - 1, str(path), QtCore.Qt.ToolTipRole)
            chooser.addItem("Choose checkpoint…", "browse")
            chooser.setCurrentIndex(0 if selected is None else chooser.findData(str(selected)))

    def _choose_base_checkpoint(self, index):
        choice = self.baseCheckpoint.itemData(index)
        if choice == "browse":
            directory = (
                self.base_checkpoint.parent if self.base_checkpoint is not None else self.model_root
            )
            filename = self.window.askFileName(
                "Choose Cellpose 3 base checkpoint",
                filter="Cellpose checkpoints (*.pt *.pth);;All files (*)",
                directory=str(directory if directory.is_dir() else directory.parent),
            )
            if filename:
                self.base_checkpoint = Path(filename).expanduser().resolve()
            self._refresh_base_checkpoints()
        else:
            self.base_checkpoint = None if choice is None else Path(choice)

    def _show_split(self):
        held_out = validation_indices(len(self.candidates), self.validationCount.value(), seed=0)
        for row, candidate in enumerate(self.candidates):
            sample = self.project.samples[candidate.sample_id]
            name = candidate.name or candidate.result.method_id
            for column, value in enumerate(
                (sample.name, name, "Validation" if row in held_out else "Training")
            ):
                self.trainingSamples.setItem(row, column, QtWidgets.QTableWidgetItem(value))

    def _set_running(self, running):
        for widget in (
            self.modelName,
            self.epochs,
            self.batchSize,
            self.learningRate,
            self.validationCount,
            self.baseCheckpoint,
            self.startTraining,
        ):
            widget.setEnabled(not running)
        self.stopTraining.setEnabled(running)
        self.useCheckpoint.setEnabled(not running and self.checkpoint is not None)

    def _start(self):
        name = self.modelName.text().strip()
        if not re.fullmatch(r"[\w-]+(?:[ .][\w-]+)*", name):
            self.window.show_error(
                "Enter a model name using letters, numbers, spaces, dots or hyphens."
            )
            return
        destination = self.model_root / name
        if destination.exists():
            self.window.show_error("A model with that name already exists.", str(destination))
            return
        if self.base_checkpoint is not None and not self.base_checkpoint.is_file():
            self.window.show_error("The base checkpoint is unavailable.", str(self.base_checkpoint))
            return
        self.checkpoint = None
        self.trainingLog.clear()
        options = {
            "epochs": self.epochs.value(),
            "batch_size": self.batchSize.value(),
            "learning_rate": self.learningRate.value(),
            "validation_count": self.validationCount.value(),
        }
        self.worker = _TrainingWorker(
            self.project,
            model_directory(self.window.settings),
            self.base_checkpoint,
            destination,
            options,
            self,
        )
        self.worker.progress.connect(self.trainingLog.appendPlainText)
        self.worker.finished.connect(self._finished)
        self._set_running(True)
        self.worker.start()

    def _stop(self):
        if self.worker is not None and not self.worker.isInterruptionRequested():
            self.worker.requestInterruption()
            self.stopTraining.setEnabled(False)
            self.trainingLog.appendPlainText("Stopping after the current operation…")

    def reject(self):
        if self.worker is not None:
            self._stop()
        else:
            super().reject()

    def shutdown(self):
        """Wait for source reads to finish if the application exits the modal loop."""
        if self.worker is not None:
            self.worker.requestInterruption()
            self.worker.wait()

    def _finished(self):
        worker, self.worker = self.worker, None
        self.checkpoint = worker.checkpoint
        worker.deleteLater()
        self._set_running(False)
        if worker.stopped:
            self.trainingLog.appendPlainText("Training stopped.")
        elif worker.error is not None:
            self.trainingLog.appendPlainText(f"Training failed. {worker.error}")
        else:
            self.trainingLog.appendPlainText(f"Saved {self.checkpoint}")
            self._refresh_base_checkpoints()
