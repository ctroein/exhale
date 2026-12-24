"""Application-level location for downloaded segmentation model files."""

from pathlib import Path

from qtpy import QtCore

from . import application_name
from .analysis.model_store import MODEL_DIRECTORY_SETTING


def default_model_directory() -> Path:
    """Use the platform's per-user data directory, independently of the launcher."""
    return (
        Path(QtCore.QStandardPaths.writableLocation(QtCore.QStandardPaths.GenericDataLocation))
        / application_name
        / "models"
    )


def model_directory(settings: QtCore.QSettings) -> Path:
    """Read a model location without changing any saved project state."""
    value = settings.value(MODEL_DIRECTORY_SETTING, "", type=str).strip()
    return Path(value).expanduser().resolve() if value else default_model_directory()


def selected_checkpoint(project, project_dir, method_id):
    """Resolve the project's explicit Cellpose 3 choice for the next run."""
    if method_id != "cellpose3" or project.cellpose3_checkpoint is None:
        return None
    path = Path(project.cellpose3_checkpoint).expanduser()
    if not path.is_absolute() and project_dir is not None:
        path = Path(project_dir) / path
    return path
