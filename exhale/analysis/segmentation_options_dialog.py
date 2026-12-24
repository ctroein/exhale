"""Method-specific inference settings and internal preprocessing parameters."""

from qtpy import QtCore, QtWidgets

from ..data.projectdata import SegmentationParameters
from ..tooltips import SEGMENTATION_OPTIONS_DIALOG, apply_tooltips
from .segmentation_backends import stardist_thresholds
from .segmentation_options_dialog_ui import Ui_SegmentationOptionsDialog
from .segmentationmethods import segmentation_method


class SegmentationOptionsDialog(QtWidgets.QDialog, Ui_SegmentationOptionsDialog):
    """Edit inference options without exposing downstream region processing."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setupUi(self)
        self.method_id = "stardist"
        self._stardist_defaults = stardist_thresholds()
        self.probThreshold.setValue(self._stardist_defaults["prob_thresh"])
        self.nmsThreshold.setValue(self._stardist_defaults["nms_thresh"])
        self._clip_percentiles = {
            "stardist": None,
            "cellpose": 99.9,
            "cellpose3": None,
            "monai": 99.9,
            "smp": None,
        }
        self._default_parameters = {}
        for method_id in self._clip_percentiles:
            self.set_method(method_id)
            self._default_parameters[method_id] = self.parameters()
        self.set_method("stardist")
        self.buttonBox.button(QtWidgets.QDialogButtonBox.RestoreDefaults).clicked.connect(
            self.restore_defaults
        )
        self.buttonBox.rejected.connect(self.hide)
        apply_tooltips(self, SEGMENTATION_OPTIONS_DIALOG)

    def restore_defaults(self):
        """Restore the active method's inference and preprocessing defaults."""
        self.set_parameters(self._default_parameters[self.method_id])

    def set_checkpoint(self, path):
        """Show the project checkpoint independently of saved sample options."""
        with QtCore.QSignalBlocker(self.cellpose3Checkpoint):
            self.cellpose3Checkpoint.clear()
            self.cellpose3Checkpoint.addItem("Distributed model", "distributed")
            if path is not None:
                name = path.parent.name if path.name == "model.pt" else path.name
                self.cellpose3Checkpoint.addItem(name, "custom")
                self.cellpose3Checkpoint.setCurrentIndex(1)
            self.cellpose3Checkpoint.addItem("Choose checkpoint…", "browse")
        self.cellpose3Checkpoint.setToolTip(
            SEGMENTATION_OPTIONS_DIALOG["cellpose3Checkpoint"] if path is None else str(path)
        )

    def set_method(self, method_id: str) -> None:
        """Select a method page while preserving the other method’s controls."""
        if method_id not in self._clip_percentiles:
            raise ValueError(f"Unknown segmentation method {method_id!r}")
        self.method_id = method_id
        self.methodOptionsStack.setCurrentWidget(
            {
                "stardist": self.stardistPage,
                "cellpose": self.cellposePage,
                "cellpose3": self.cellpose3Page,
                "monai": self.monaiPage,
                "smp": self.smpPage,
            }[method_id]
        )
        self.setWindowTitle(f"{segmentation_method(method_id).name} options")

    def parameters(self) -> SegmentationParameters:
        """Snapshot controls for the next run and its persisted result."""
        options = {}
        if self.method_id == "stardist":
            for key, spin in (
                ("prob_thresh", self.probThreshold),
                ("nms_thresh", self.nmsThreshold),
            ):
                default = self._stardist_defaults[key]
                value = spin.value()
                # Preserve full model precision when the displayed default is unchanged.
                options[key] = default if value == round(default, spin.decimals()) else value
        if self.method_id == "cellpose":
            options = {
                "min_size": self.cellposeMinSize.value(),
                "flow_threshold": self.flowThreshold.value(),
                "cellprob_threshold": self.cellprobThreshold.value(),
            }
        if self.method_id == "cellpose3":
            options = {
                "min_size": self.cellpose3MinSize.value(),
                "flow_threshold": self.cellpose3FlowThreshold.value(),
                "cellprob_threshold": self.cellpose3CellprobThreshold.value(),
            }
        if self.method_id == "monai":
            options = {
                "seed_threshold": self.monaiSeedThreshold.value(),
                "min_size": self.monaiMinSize.value(),
            }
        if self.method_id == "smp":
            options = {
                "seed_threshold": self.smpSeedThreshold.value(),
                "min_size": self.smpMinSize.value(),
            }
        return SegmentationParameters(
            clip_percentile=self._clip_percentiles[self.method_id],
            method_options=options,
        )

    def set_parameters(self, parameters: SegmentationParameters) -> None:
        """Restore the parameters that produced the displayed sample/method result."""
        self._clip_percentiles[self.method_id] = parameters.clip_percentile
        if self.method_id == "stardist":
            options = parameters.method_options
            self.probThreshold.setValue(
                options.get("prob_thresh", self._stardist_defaults["prob_thresh"])
            )
            self.nmsThreshold.setValue(
                options.get("nms_thresh", self._stardist_defaults["nms_thresh"])
            )
        if self.method_id == "cellpose":
            options = parameters.method_options
            self.cellposeMinSize.setValue(options.get("min_size", 20))
            self.flowThreshold.setValue(options.get("flow_threshold", 0.4))
            self.cellprobThreshold.setValue(options.get("cellprob_threshold", 0.0))
        if self.method_id == "cellpose3":
            options = parameters.method_options
            self.cellpose3MinSize.setValue(options.get("min_size", 15))
            self.cellpose3FlowThreshold.setValue(options.get("flow_threshold", 0.7))
            self.cellpose3CellprobThreshold.setValue(options.get("cellprob_threshold", 0.0))
        if self.method_id == "monai":
            options = parameters.method_options
            self.monaiSeedThreshold.setValue(options.get("seed_threshold", 0.5))
            self.monaiMinSize.setValue(options.get("min_size", 20))
        if self.method_id == "smp":
            options = parameters.method_options
            self.smpSeedThreshold.setValue(options.get("seed_threshold", 0.5))
            self.smpMinSize.setValue(options.get("min_size", 20))
