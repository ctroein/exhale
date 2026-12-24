"""Scale-bar settings and viewport-relative previews for calibrated images."""

from qtpy import QtCore, QtGui, QtWidgets

from ..data.imagesettings import Scalebars
from ..tooltips import SCALE_BAR_CONTROLS, apply_tooltips
from .annotations import paint_annotation
from .imagecomposer import scale_bar_primitives
from .scale_bar_controls_ui import Ui_ScaleBarControls


class ScaleBarControls(QtWidgets.QWidget, Ui_ScaleBarControls):
    """Edit only the scale-bar fields of an image or the project's image defaults."""

    changed = QtCore.Signal()

    def __init__(self, settings, parent=None, *, plot_type=None):
        super().__init__(parent)
        self.setupUi(self)
        self.plot_type = plot_type
        settings = settings.for_plot(plot_type)
        apply_tooltips(self, SCALE_BAR_CONTROLS)
        for corner in Scalebars:
            if corner != Scalebars.NONE:
                self.position.addItem(corner.description, corner)
        self.showBar.setChecked(settings.scalebar != Scalebars.NONE)
        self.position.setCurrentIndex(
            max(
                0,
                self.position.findData(
                    settings.scale_corner
                    if settings.scalebar == Scalebars.NONE
                    else settings.scalebar
                ),
            )
        )
        self.barColor.setColor(settings.scalebarColor)
        self.backgroundColor.setColor(settings.scalebarBgColor)
        self.backgroundEnabled.setChecked(settings.scalebarBgAlpha is not None)
        self._update_enabled()
        self.showBar.toggled.connect(self._update_enabled)
        self.backgroundEnabled.toggled.connect(self._update_enabled)
        for signal in (
            self.showBar.toggled,
            self.position.currentIndexChanged,
            self.barColor.colorChanged,
            self.backgroundColor.colorChanged,
            self.backgroundEnabled.toggled,
        ):
            signal.connect(self.changed)

    def _update_enabled(self):
        visible = self.showBar.isChecked()
        for control in (
            self.positionLabel,
            self.position,
            self.colorLabel,
            self.barColor,
            self.backgroundEnabled,
        ):
            control.setEnabled(visible)
        self.backgroundColor.setEnabled(visible and self.backgroundEnabled.isChecked())

    def store(self, settings):
        corner = self.position.currentData()
        settings.scale_corner = corner
        if self.plot_type is not None:
            settings.plot_scale_bars = {
                **settings.plot_scale_bars,
                self.plot_type: self.showBar.isChecked(),
            }
            if settings.scalebar != Scalebars.NONE:
                settings.setScalebar(corner)
        else:
            settings.setScalebar(corner if self.showBar.isChecked() else Scalebars.NONE)
        settings.setScalebarColors(
            self.barColor.color(),
            self.backgroundColor.color(),
            0.5 if self.backgroundEnabled.isChecked() else None,
        )


def edit_scale_bar(window, plot_type):
    """Preview changes immediately, keeping the target fixed while the dialog is open."""
    dialog = QtWidgets.QDialog(window)
    image = window.project_data.image_defaults
    dialog.setWindowTitle("Scale bar settings")
    dialog.setMinimumWidth(
        dialog.fontMetrics().horizontalAdvance(dialog.windowTitle())
        + 8 * dialog.fontMetrics().height()
    )
    layout = QtWidgets.QVBoxLayout(dialog)
    controls = ScaleBarControls(image, dialog, plot_type=plot_type)
    layout.addWidget(controls)
    buttons = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Close, parent=dialog)
    buttons.rejected.connect(dialog.close)
    layout.addWidget(buttons)

    def changed():
        controls.store(image)
        window.scaleBarChanged.emit(image)

    controls.changed.connect(changed)
    dialog.exec()
    dialog.deleteLater()


class ScaleBarOverlay(QtWidgets.QWidget):
    """Draw over the visible image intersection without intercepting canvas input."""

    def __init__(self, host, geometry_provider, fit_button):
        super().__init__(host)
        self.geometry_provider = geometry_provider
        self.fit_button = fit_button
        self.setAttribute(QtCore.Qt.WA_TransparentForMouseEvents)
        self.setGeometry(host.rect())
        host.installEventFilter(self)
        self.show()

    def eventFilter(self, watched, event):
        if event.type() == QtCore.QEvent.Resize:
            self.setGeometry(watched.rect())
        return False

    def refresh(self, *_):
        self.update()

    def primitives(self):
        geometry = self.geometry_provider()
        if geometry is None:
            return ()
        settings, bounds, zoom = geometry
        visible = QtCore.QRectF(self.rect()).intersected(bounds)
        font = QtGui.QFontInfo(self.font())
        font_size = font.pixelSize()
        if visible.width() < 6 * font_size or visible.height() < 3 * font_size:
            return ()
        # Leave room for the plot actions if the bar shares their corner.
        if settings.scalebar == Scalebars.UR:
            visible.setTop(max(visible.top(), self.fit_button.geometry().bottom() + 1))
        return scale_bar_primitives(
            settings, visible.getRect(), zoom, font_size, qt_text=True, font_family=font.family()
        )

    def paintEvent(self, event):
        primitives = self.primitives()
        if primitives:
            painter = QtGui.QPainter(self)
            try:
                painter.setRenderHint(QtGui.QPainter.Antialiasing)
                for primitive in primitives:
                    paint_annotation(painter, primitive)
            finally:
                painter.end()
