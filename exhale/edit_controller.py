"""Route standard Edit menu commands to the main window's focused control."""

from qtpy import QtCore, QtGui, QtWidgets

from .widgets import ResultTableView


class EditController(QtCore.QObject):
    """Keep menu commands and keyboard shortcuts tied to the same selection."""

    def __init__(self, window):
        super().__init__(window)
        self.window = window
        correlations = window.correlation_controller
        self.matrices = {}
        for matrix in (
            correlations.element_matrix,
            correlations.similarity_matrix,
            correlations.distance_matrix,
        ):
            self.matrices[matrix.plot.matrix_plot] = matrix
            matrix.resultChanged.connect(self.refresh)

        for name in ("Cut", "Copy", "Paste", "SelectAll"):
            action = getattr(window, "action" + name)
            action.setShortcuts(getattr(QtGui.QKeySequence.StandardKey, name))
            method = name[0].lower() + name[1:]
            action.triggered.connect(lambda checked, command=method: self._execute(command))

        window.menuEdit.aboutToShow.connect(self.refresh)
        app = QtWidgets.QApplication.instance()
        app.focusChanged.connect(self._focus_changed)
        app.clipboard().dataChanged.connect(self.refresh)
        self._focus_changed(None, window.focusWidget())
        self.refresh()

    def _target(self, widget):
        """Use the embedded editor for controls which take focus on its behalf."""
        if widget is None or widget.window() is not self.window:
            return None
        if isinstance(widget, QtWidgets.QAbstractSpinBox):
            return widget.findChild(QtWidgets.QLineEdit)
        if isinstance(widget, QtWidgets.QComboBox):
            return widget.lineEdit()
        return widget

    def _focus_changed(self, old, new):
        for widget, entering in ((old, False), (new, True)):
            target = self._target(widget)
            if isinstance(target, ResultTableView):
                signals = (target.selectionModel().selectionChanged, target.model().modelReset)
            elif isinstance(
                target, (QtWidgets.QLineEdit, QtWidgets.QTextEdit, QtWidgets.QPlainTextEdit)
            ):
                signals = (target.selectionChanged, target.textChanged)
            else:
                continue
            for signal in signals:
                if entering:
                    signal.connect(self.refresh)
                else:
                    signal.disconnect(self.refresh)
        if new is not None and new.window() is self.window:
            self.refresh()

    def _execute(self, command):
        target = self._target(self.window.focusWidget())
        if target in self.matrices and command == "copy":
            self.matrices[target].copy_table()
        elif target is not None and hasattr(target, command):
            getattr(target, command)()

    def refresh(self):
        """Enable commands supported by the active editor, table or matrix."""
        window = self.window
        target = self._target(window.focusWidget())
        matrix = self.matrices.get(target)
        copy = cut = paste = select_all = False
        if isinstance(target, (QtWidgets.QLineEdit, QtWidgets.QTextEdit, QtWidgets.QPlainTextEdit)):
            if isinstance(target, QtWidgets.QLineEdit):
                selected = target.hasSelectedText()
                copy = selected and target.echoMode() == QtWidgets.QLineEdit.Normal
                select_all = bool(target.text())
                paste = not target.isReadOnly() and bool(QtWidgets.QApplication.clipboard().text())
            else:
                copy = target.textCursor().hasSelection()
                select_all = not target.document().isEmpty()
                paste = not target.isReadOnly() and target.canPaste()
            cut = copy and not target.isReadOnly()
        elif isinstance(target, QtWidgets.QAbstractItemView):
            select_all = (
                target.selectionMode()
                in (
                    QtWidgets.QAbstractItemView.MultiSelection,
                    QtWidgets.QAbstractItemView.ExtendedSelection,
                    QtWidgets.QAbstractItemView.ContiguousSelection,
                )
                and target.model() is not None
                and target.model().rowCount() > 0
            )
            copy = isinstance(target, ResultTableView) and target.selectionModel().hasSelection()
        elif matrix is not None:
            copy = matrix.result is not None
        window.actionCopy.setText("&Copy matrix" if matrix is not None else "&Copy")
        window.actionCopy.setEnabled(copy)
        window.actionCut.setEnabled(cut)
        window.actionPaste.setEnabled(paste)
        window.actionSelectAll.setEnabled(select_all)
