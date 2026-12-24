"""Project-directory selection and persistence policy."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

from qtpy import QtCore, QtWidgets

from .. import application_name
from ..analysis.segmentationio import remove_retired_clustering_sidecars
from ..data.constants import CONCENTRATION_UNITS
from ..data.elementsettings import ElementSettingsDefaults
from ..data.imagesettings import ImageSettings
from ..overridecursor import OverrideCursor
from . import projectio
from .projectstatemanager import PROJECT_AUTOSAVE_FILENAME

PROJECT_FILENAME = "project.xhp"
PROJECT_DIRECTORY_SETTING = "ProjectDirectory"
EXPORT_DIRECTORY_SETTING = "ExportDirectory"
RECENT_PROJECTS_SETTING = "RecentProjects"
MAX_RECENT_PROJECTS = 5


class ProjectManager:
    """Manage the directory associated with the window's current project."""

    def __init__(self, window):
        self.window = window

    def configure_recent_projects(self):
        """Populate the persistent recent-project menu after the window UI exists."""
        self.window.menuRecentProjects.aboutToShow.connect(self.refresh_recent_projects)
        self.refresh_recent_projects()

    def refresh_recent_projects(self):
        menu = self.window.menuRecentProjects
        menu.clear()
        paths = self.window.settings.value(RECENT_PROJECTS_SETTING, [], type=list)
        for filename in paths[:MAX_RECENT_PROJECTS]:
            project = Path(filename)
            directory = project.parent
            label = str(directory)
            if len(label) > 50:
                suffix = Path(directory.name)
                for component in reversed(directory.parts[1:-1]):
                    candidate = Path(component) / suffix
                    if len(str(Path("…") / candidate)) > 50:
                        break
                    suffix = candidate
                label = str(Path("…") / suffix)
            action = menu.addAction(label.replace("&", "&&"))
            action.triggered.connect(
                lambda checked=False, filename=filename: self.load_project_file(filename)
            )
        menu.setEnabled(bool(paths))

    def remember_project(self, directory):
        filename = str((Path(directory) / PROJECT_FILENAME).resolve())
        paths = self.window.settings.value(RECENT_PROJECTS_SETTING, [], type=list)
        paths = [filename] + [path for path in paths if path != filename]
        self.window.settings.setValue(RECENT_PROJECTS_SETTING, paths[:MAX_RECENT_PROJECTS])
        self.refresh_recent_projects()

    def default_dialog_directory(self) -> str:
        if self.window.project_dir is not None:
            return str(self.window.project_dir)
        return self.window.settings.value(PROJECT_DIRECTORY_SETTING, str(Path.home()))

    def remember_directory(self, directory: str | Path) -> None:
        self.window.settings.setValue(PROJECT_DIRECTORY_SETTING, str(Path(directory)))

    def default_export_directory(self) -> str | None:
        """Return the current project's export directory or the remembered fallback."""
        if self.window.project_dir is None:
            return self.window.settings.value(EXPORT_DIRECTORY_SETTING, "")
        directory = Path(self.window.project_dir) / "exports"
        try:
            directory.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            self._show_error("Creating the export directory failed", exc)
            return None
        return str(directory)

    def export_training_data(self) -> None:
        """Export every sample's reviewed mask, regardless of current tab or selection."""
        from ..analysis.trainingio import export_training_data, reviewed_candidates

        try:
            candidates = reviewed_candidates(self.window.project_data)
        except ValueError as error:
            QtWidgets.QMessageBox.warning(self.window, "Training export failed", str(error))
            return
        if not candidates:
            QtWidgets.QMessageBox.information(
                self.window, "Training data", "No masks are marked as reviewed for training."
            )
            return
        default_directory = self.default_export_directory()
        if default_directory is None:
            return
        directory = QtWidgets.QFileDialog.getExistingDirectory(
            self.window, "Choose training export directory", default_directory
        )
        if not directory:
            return
        self.window.settings.setValue(EXPORT_DIRECTORY_SETTING, directory)
        base = Path(directory) / datetime.now().strftime("training_%Y%m%d_%H%M%S")
        destination = base
        number = 2
        while destination.exists():
            destination = base.with_name(f"{base.name}-{number}")
            number += 1
        try:
            count = export_training_data(self.window.project_data, destination)
        except Exception as error:
            QtWidgets.QMessageBox.warning(self.window, "Training export failed", str(error))
            return
        QtWidgets.QMessageBox.information(
            self.window,
            "Training export complete",
            f"Exported reviewed training data for {count} samples to:\n{destination}",
        )

    def train_segmentation_model(self):
        """Fine-tune a local model from this project's reviewed masks."""
        from ..analysis.cellpose3_training_dialog import Cellpose3TrainingDialog
        from ..analysis.segmentationmethods import segmentation_method
        from ..analysis.trainingio import reviewed_candidates

        window = self.window
        analysis = window.analysis_controller
        if (
            analysis.worker is not None
            or analysis.batch.active
            or window.clustering_controller.worker is not None
        ):
            window.show_error("Another analysis is running.")
            return
        reason = segmentation_method("cellpose3").unavailable_reason()
        if reason is not None:
            window.show_error("Cellpose 3 training is unavailable.", reason)
            return
        if not reviewed_candidates(window.project_data):
            window.show_error("Mark a segmentation as reviewed before training.")
            return
        if not self.require_project_directory(
            "Trained models are stored in the project directory."
        ):
            return
        dialog = Cellpose3TrainingDialog(window)
        try:
            if dialog.exec() == QtWidgets.QDialog.Accepted and dialog.checkpoint is not None:
                analysis.select_cellpose3_checkpoint(dialog.checkpoint)
        finally:
            dialog.shutdown()
            dialog.deleteLater()

    def new_project(self) -> bool:
        w = self.window
        if not w.project_state_manager.prepare_to_leave_project("creating a new project"):
            return False
        with w.project_state_manager.suspend_notifications():
            w.clear_project()
            w.project_dir = None
            self.reset_project_defaults()
            w.image_controller.initialize_empty_project()
            w.refresh_project_ui()
        w.project_state_manager.mark_saved()
        w.update_window_title()
        return True

    def reset_project_defaults(self) -> None:
        """Restore the built-in defaults for a newly created project."""
        self.window.project_data.element_defaults = ElementSettingsDefaults()
        self.window.project_data.image_defaults = ImageSettings("")
        self.window.project_data.abundance_units = CONCENTRATION_UNITS

    def open_project(self) -> bool:
        filename, _selected_filter = QtWidgets.QFileDialog.getOpenFileName(
            self.window,
            f"Open {application_name} project",
            self.default_dialog_directory(),
            f"{application_name} project ({PROJECT_FILENAME})",
        )
        if not filename:
            return False
        return self.load_project_file(filename)

    def load_project_file(self, filename: str | Path) -> bool:
        """Load the project identified by an XHP file and use its parent directory."""
        project_file = Path(filename).resolve()
        if project_file.name != PROJECT_FILENAME:
            self._show_error(
                "Opening failed",
                ValueError(f"Select the {PROJECT_FILENAME} file in the project directory"),
            )
            return False
        return self._load_project(project_file.parent, project_file)

    def load_project_dir(self, directory: str | Path) -> bool:
        """Load the standard project file from ``directory``."""
        directory = Path(directory).resolve()
        return self._load_project(directory, directory / PROJECT_FILENAME)

    def _load_project(self, directory: Path, project_file: Path) -> bool:
        """Validate a project, offer autosave recovery, then replace the current model.

        Validation happens before asking to leave the current project. A
        recoverable loading issue is reported after the new model is shown.
        """
        try:
            with OverrideCursor():
                with project_file.open(encoding="utf-8") as stream:
                    saved_state = json.load(stream)
                projectio.validate_project_state(saved_state)
        except Exception as exc:
            self._show_error("Loading failed", exc)
            return False

        if not self.window.project_state_manager.prepare_to_leave_project(
            "opening another project"
        ):
            return False

        state = saved_state
        recovered = False
        autosave_file = directory / PROJECT_AUTOSAVE_FILENAME
        if autosave_file.is_file():
            try:
                with autosave_file.open(encoding="utf-8") as stream:
                    autosaved_state = json.load(stream)
                projectio.validate_project_state(autosaved_state)
            except Exception as exc:
                self._show_error("Loading autosaved project failed", exc)
                autosave_file.unlink(missing_ok=True)
            else:
                if autosaved_state != saved_state:
                    answer = QtWidgets.QMessageBox.question(
                        self.window,
                        "Recover autosaved changes?",
                        f"{application_name} found autosaved changes for this project. "
                        "Recover them?",
                        (
                            QtWidgets.QMessageBox.Yes
                            | QtWidgets.QMessageBox.No
                            | QtWidgets.QMessageBox.Cancel
                        ),
                        QtWidgets.QMessageBox.Yes,
                    )
                    if answer == QtWidgets.QMessageBox.Cancel:
                        return False
                    if answer == QtWidgets.QMessageBox.Yes:
                        state = autosaved_state
                        recovered = True
                    else:
                        autosave_file.unlink(missing_ok=True)
                else:
                    autosave_file.unlink(missing_ok=True)

        manager = self.window.project_state_manager
        progress = QtWidgets.QProgressDialog("Loading project…", "", 0, 0, self.window)
        progress.setWindowTitle("Opening project")
        progress.setWindowModality(QtCore.Qt.WindowModality.ApplicationModal)
        progress.setCancelButton(None)
        progress.setMinimumDuration(0)
        progress.setAutoClose(False)
        progress.setAutoReset(False)

        def update_progress(completed, total, message):
            progress.setLabelText(message)
            progress.setRange(0, total + 1)
            progress.setValue(completed)
            progress.repaint()

        try:
            with manager.suspend_notifications(), OverrideCursor():
                progress.show()
                QtWidgets.QApplication.processEvents(
                    QtCore.QEventLoop.ProcessEventsFlag.ExcludeUserInputEvents
                )
                self.window.clear_project()
                issues = projectio.load_project_state(
                    self.window.project_data,
                    state,
                    project_dir=directory,
                    progress=update_progress,
                )
                self.window.project_dir = directory
                self.remember_directory(directory)
                progress.setLabelText("Updating project views…")
                progress.repaint()
                self.window.refresh_project_ui()
                manager.mark_loaded(saved_state, recovered=recovered)
                self.window.update_window_title()
                progress.setValue(progress.maximum())
        except Exception as exc:
            progress.close()
            self._show_error("Loading failed", exc)
            self.window.refresh_project_ui()
            return False
        finally:
            progress.close()
            progress.deleteLater()

        self.remember_project(directory)
        if issues:
            QtWidgets.QMessageBox.warning(
                self.window,
                "Project loaded with problems",
                "Some project data could not be restored:\n\n" + "\n".join(issues),
            )
        return True

    def require_project_directory(self, explanation: str) -> bool:
        """Ensure the project has a directory, offering to save it when necessary."""
        if self.window.project_dir is not None:
            return True
        dialog = QtWidgets.QMessageBox(self.window)
        dialog.setWindowTitle("Save project first")
        dialog.setIcon(QtWidgets.QMessageBox.Information)
        dialog.setText(explanation)
        dialog.setInformativeText("Choose a project directory before continuing.")
        save_button = dialog.addButton("Save project…", QtWidgets.QMessageBox.AcceptRole)
        dialog.addButton(QtWidgets.QMessageBox.Cancel)
        dialog.setDefaultButton(save_button)
        dialog.exec()
        return dialog.clickedButton() is save_button and self.save_project()

    def save_project(self) -> bool:
        if self.window.project_dir is None:
            return self._save_new_project()
        if not self.window.project_state_manager.compare_now():
            remove_retired_clustering_sidecars(self.window.project_dir)
            return True
        if not self._save_to(self.window.project_dir):
            return False
        self.window.project_state_manager.mark_saved()
        self.window.project_state_manager.discard_autosave()
        self.window.project_state_manager.discard_unsaved_autosave()
        self.window.update_window_title()
        return True

    def _save_new_project(self) -> bool:
        directory = QtWidgets.QFileDialog.getExistingDirectory(
            self.window,
            f"Choose a directory for the {application_name} project",
            self.default_dialog_directory(),
        )
        if not directory:
            return False
        directory = Path(directory).resolve()
        if not self._directory_is_empty_enough(directory):
            answer = QtWidgets.QMessageBox.question(
                self.window,
                "Save into existing directory?",
                f"This directory contains files not managed by {application_name}. "
                "Save the project there anyway?",
                QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No,
                QtWidgets.QMessageBox.No,
            )
            if answer != QtWidgets.QMessageBox.Yes:
                return False
        if not self._save_to(directory):
            return False
        self.window.project_dir = directory
        self.remember_directory(directory)
        self.remember_project(directory)
        self.window.project_state_manager.mark_saved()
        self.window.project_state_manager.discard_autosave(directory)
        self.window.project_state_manager.discard_unsaved_autosave()
        self.window.project_tab.refresh()
        self.window.update_window_title()
        return True

    def _save_to(self, directory: Path) -> bool:
        try:
            directory.mkdir(parents=True, exist_ok=True)
            with OverrideCursor():
                projectio.save_project(self.window.project_data, directory / PROJECT_FILENAME)
        except Exception as exc:
            self._show_error("Saving failed", exc)
            return False
        return True

    @staticmethod
    def _directory_is_empty_enough(directory: Path) -> bool:
        if not directory.exists():
            return True
        if not directory.is_dir():
            return False
        return all(
            entry.name in {PROJECT_FILENAME, PROJECT_AUTOSAVE_FILENAME, ".DS_Store"}
            for entry in directory.iterdir()
        )

    def _show_error(self, title: str, error: Exception) -> None:
        self.window.show_error(title, str(error))
