"""Small reusable Qt widget helpers."""

from qtpy import QtCore, QtGui, QtWidgets

from . import icons


class IconToolButton(QtWidgets.QToolButton):
    """A square icon-only action button aligned with push buttons."""

    def __init__(self, icon_name=None, parent=None):
        if isinstance(icon_name, QtWidgets.QWidget):
            parent = icon_name
            icon_name = None
        super().__init__(parent)
        self.icon_name = icon_name
        self._update_icon_size()
        self.reload_icon()

    def set_icon_name(self, icon_name):
        self.icon_name = icon_name
        self.reload_icon()

    def reload_icon(self):
        self.setIcon(icons.icon(self.icon_name) if self.icon_name is not None else QtGui.QIcon())

    def sizeHint(self):
        option = QtWidgets.QStyleOptionButton()
        option.initFrom(self)
        content = self.fontMetrics().size(QtCore.Qt.TextShowMnemonic, "M")
        size = self.style().sizeFromContents(QtWidgets.QStyle.CT_PushButton, option, content, self)
        return QtCore.QSize(size.height(), size.height())

    def minimumSizeHint(self):
        return self.sizeHint()

    def changeEvent(self, event):
        if event.type() in (QtCore.QEvent.FontChange, QtCore.QEvent.StyleChange):
            self._update_icon_size()
        super().changeEvent(event)

    def _update_icon_size(self):
        extent = self.fontMetrics().height()
        self.setIconSize(QtCore.QSize(extent, extent))


class PlotControls(QtCore.QObject):
    """Overlay actions, ordered from the right edge of a canvas or plot view inward."""

    IDLE_FRAME_OPACITY = 0.60

    def __init__(self, canvas, *buttons, view=None):
        super().__init__(canvas)
        self.canvas = canvas
        self.view = view
        self.buttons = buttons
        host = canvas.viewport() if view is not None else canvas
        for button in buttons:
            button.setParent(host)
            button.setAutoRaise(False)
            button.setFocusPolicy(QtCore.Qt.StrongFocus)
            button.installEventFilter(self)
            button.show()
        host.installEventFilter(self)
        if view is not None:
            view.sigResized.connect(self.place)
        self.place()

    def place(self):
        corner = (
            self.canvas.mapFromScene(self.view.sceneBoundingRect().topRight())
            if self.view is not None
            else QtCore.QPoint(self.canvas.width(), 0)
        )
        right = corner.x() - 6
        for button in self.buttons:
            button.adjustSize()
            right -= button.width()
            button.move(right, corner.y() + 6)
            button.raise_()
            right -= 4

    def _paint_button(self, button):
        """Draw the native frame independently of the centered, opaque icon."""
        option = QtWidgets.QStyleOptionToolButton()
        button.initStyleOption(option)
        icon = button.icon()
        option.icon = QtGui.QIcon()
        option.text = ""
        painter = QtGui.QPainter(button)
        try:
            if not (button.underMouse() or button.hasFocus() or button.isDown()):
                painter.setOpacity(self.IDLE_FRAME_OPACITY)
            button.style().drawComplexControl(
                QtWidgets.QStyle.CC_ToolButton, option, painter, button
            )
            painter.setOpacity(1)
            # Match parity so the two margins are equal on integer pixel grids.
            side = min(button.width(), button.height())
            extent = min(side, button.iconSize().width())
            extent += (side - extent) % 2
            rect = QtCore.QRect(0, 0, extent, extent)
            rect.moveCenter(button.rect().center())
            mode = QtGui.QIcon.Normal if button.isEnabled() else QtGui.QIcon.Disabled
            icon.paint(painter, rect, QtCore.Qt.AlignCenter, mode)
        finally:
            painter.end()

    def eventFilter(self, watched, event):
        kind = event.type()
        if watched in self.buttons:
            if kind == QtCore.QEvent.Paint:
                self._paint_button(watched)
                return True
            if kind in (
                QtCore.QEvent.Enter,
                QtCore.QEvent.Leave,
                QtCore.QEvent.FocusIn,
                QtCore.QEvent.FocusOut,
            ):
                watched.update()
            elif kind in (QtCore.QEvent.FontChange, QtCore.QEvent.StyleChange):
                self.place()
        elif kind in (QtCore.QEvent.Resize, QtCore.QEvent.Show):
            self.place()
        return False


class ContentDoubleSpinBox(QtWidgets.QDoubleSpinBox):
    """Keep Qt's range-, precision- and font-based width instead of expanding in layouts."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setSizePolicy(QtWidgets.QSizePolicy.Policy.Fixed, QtWidgets.QSizePolicy.Policy.Fixed)


class ResultTableView(QtWidgets.QTableView):
    """Support spreadsheet-style copying, including in dialogs without an Edit menu."""

    def keyPressEvent(self, event):
        if event.matches(QtGui.QKeySequence.StandardKey.Copy):
            self.copy()
            event.accept()
            return
        super().keyPressEvent(event)

    def copy(self):
        """Include headings for complete columns unless copying a single cell."""
        cells = {}
        columns = set()
        selection = self.selectedIndexes()
        for index in selection:
            # UserRole retains numeric precision independently of display rounding.
            value = index.data(QtCore.Qt.UserRole)
            cells.setdefault(index.row(), {})[index.column()] = "" if value is None else str(value)
            columns.add(index.column())
        if not cells:
            return
        ordered = sorted(columns)
        text = "\n".join(
            "\t".join(cells[row].get(column, "") for column in ordered) for row in sorted(cells)
        )
        model = self.model()
        if len(selection) > 1 and len(selection) == model.rowCount() * len(ordered):
            headings = (str(model.headerData(column, QtCore.Qt.Horizontal)) for column in ordered)
            text = "\t".join(headings) + "\n" + text
        QtWidgets.QApplication.clipboard().setText(text)


class ItemTreeWidget(QtWidgets.QTreeWidget):
    """Shared native row construction for flat lists and hierarchical views.

    Flat lists hide the header and branch gutter. Hierarchical views enable
    root decoration; views with named columns explicitly show the header.
    Row geometry, decorations and selection drawing belong to the Qt style.
    """

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setHeaderHidden(True)
        self.setRootIsDecorated(False)


class _IconCheckStyle(QtWidgets.QProxyStyle):
    """Use native check-indicator metrics for Exhale's SVG glyphs."""

    def __init__(self, view):
        super().__init__(QtWidgets.QApplication.style().objectName())
        self.setParent(view)
        view.installEventFilter(self)

    def eventFilter(self, watched, event):
        if event.type() in (QtCore.QEvent.Type.PaletteChange, QtCore.QEvent.Type.StyleChange):
            application_style = QtWidgets.QApplication.style().objectName()
            if self.baseStyle().objectName() != application_style:
                base = QtWidgets.QStyleFactory.create(application_style)
                if base is not None:
                    self.setBaseStyle(base)
                    QtWidgets.QApplication.sendEvent(
                        watched, QtCore.QEvent(QtCore.QEvent.StyleChange)
                    )
            # Native styles cache drawing colors in polish(), separately from
            # the widget palette. Application palette changes do not polish
            # per-widget proxy styles automatically.
            self.polish(QtGui.QPalette(watched.palette()))
        return super().eventFilter(watched, event)

    def drawPrimitive(self, element, option, painter, widget=None):
        # The delegate supplies the SVG after the style paints the complete row.
        if element == QtWidgets.QStyle.PrimitiveElement.PE_IndicatorItemViewItemCheck:
            return
        super().drawPrimitive(element, option, painter, widget)


class IconCheckDelegate(QtWidgets.QStyledItemDelegate):
    """Paint Exhale icons in the standard item-view check-indicator rectangle."""

    DEFAULT_ICONS = {
        QtCore.Qt.CheckState.Unchecked: icons.IconName.CHECKBOX,
        QtCore.Qt.CheckState.PartiallyChecked: icons.IconName.CHECKBOX_DEFAULT_MARKED,
        QtCore.Qt.CheckState.Checked: icons.IconName.CHECKBOX_MARKED,
    }

    def __init__(self, parent=None, icon_name_for_state=None):
        super().__init__(parent)
        self._icon_name_for_state = icon_name_for_state
        if isinstance(parent, QtWidgets.QAbstractItemView) and not isinstance(
            parent.style(), _IconCheckStyle
        ):
            indicator_style = _IconCheckStyle(parent)
            parent.setStyle(indicator_style)

    def indicator_icon_name(self, index, state):
        """Return the semantic icon name for one model check state."""
        if self._icon_name_for_state is not None:
            return self._icon_name_for_state(index, state)
        return self.DEFAULT_ICONS[state]

    @staticmethod
    def indicator_rect(option, index):
        """Return the active style's standard check-indicator rectangle."""
        widget = option.widget
        style = widget.style() if widget is not None else QtWidgets.QApplication.style()
        return style.subElementRect(
            QtWidgets.QStyle.SubElement.SE_ItemViewItemCheckIndicator,
            option,
            widget,
        )

    def paint(self, painter, option, index):
        styled = QtWidgets.QStyleOptionViewItem(option)
        self.initStyleOption(styled, index)
        if not (styled.features & QtWidgets.QStyleOptionViewItem.ViewItemFeature.HasCheckIndicator):
            super().paint(painter, option, index)
            return

        indicator_rect = self.indicator_rect(styled, index)
        widget = styled.widget
        style = widget.style() if widget is not None else QtWidgets.QApplication.style()

        style.drawControl(
            QtWidgets.QStyle.ControlElement.CE_ItemViewItem,
            styled,
            painter,
            widget,
        )

        mode = (
            QtGui.QIcon.Mode.Normal
            if styled.state & QtWidgets.QStyle.StateFlag.State_Enabled
            else QtGui.QIcon.Mode.Disabled
        )
        icons.icon(self.indicator_icon_name(index, styled.checkState)).paint(
            painter,
            indicator_rect,
            QtCore.Qt.AlignmentFlag.AlignCenter,
            mode,
            QtGui.QIcon.State.Off,
        )

    def editorEvent(self, event, model, option, index):
        """Cycle checks on label double-clicks and avoid a second indicator toggle."""
        event_type = event.type()
        if event_type == QtCore.QEvent.Type.MouseButtonPress:
            self._double_click_index = None
        if (
            event_type == QtCore.QEvent.Type.MouseButtonRelease
            and getattr(self, "_double_click_index", None) == index
        ):
            self._double_click_index = None
            return True
        if event_type != QtCore.QEvent.Type.MouseButtonDblClick:
            return super().editorEvent(event, model, option, index)
        flags = index.flags()
        if (
            event.button() != QtCore.Qt.MouseButton.LeftButton
            or not flags & QtCore.Qt.ItemFlag.ItemIsEnabled
            or not flags & QtCore.Qt.ItemFlag.ItemIsUserCheckable
            or index.data(QtCore.Qt.ItemDataRole.CheckStateRole) is None
        ):
            return super().editorEvent(event, model, option, index)
        styled = QtWidgets.QStyleOptionViewItem(option)
        self.initStyleOption(styled, index)
        self._double_click_index = QtCore.QPersistentModelIndex(index)
        if self.indicator_rect(styled, index).contains(event.pos()):
            return True
        state = styled.checkState.value
        next_state = (
            (state + 1) % 3
            if flags & QtCore.Qt.ItemFlag.ItemIsUserTristate
            else (0 if state == 2 else 2)
        )
        return model.setData(index, next_state, QtCore.Qt.ItemDataRole.CheckStateRole)


class _SplitterInitializer(QtCore.QObject):
    """Restore or proportion a splitter once its containing widget is shown."""

    def __init__(self, splitter, visible_widget, proportions, saved_state=None):
        super().__init__(splitter)
        self.splitter = splitter
        self.visible_widget = visible_widget
        self.proportions = tuple(proportions)
        self.saved_state = saved_state
        self.initialized = False
        visible_widget.installEventFilter(self)

    def eventFilter(self, watched, event):
        if (
            watched is self.visible_widget
            and event.type() == QtCore.QEvent.Show
            and not self.initialized
        ):
            QtCore.QTimer.singleShot(0, self.initialize)
        return super().eventFilter(watched, event)

    def initialize(self):
        if self.saved_state is not None and self.splitter.restoreState(self.saved_state):
            if all(size > 0 for size in self.splitter.sizes()):
                self.initialized = True
                return

        count = self.splitter.count()
        if len(self.proportions) != count or any(p <= 0 for p in self.proportions):
            raise ValueError("Splitter proportions must be positive and match its panes")
        extent = (
            self.splitter.width()
            if self.splitter.orientation() == QtCore.Qt.Horizontal
            else self.splitter.height()
        )
        available = extent - self.splitter.handleWidth() * (count - 1)
        if available <= 0:
            return

        total = sum(self.proportions)
        sizes = [round(available * proportion / total) for proportion in self.proportions[:-1]]
        sizes.append(available - sum(sizes))
        self.splitter.setSizes(sizes)
        self.initialized = True


def initialize_splitter_on_show(splitter, visible_widget, proportions, saved_state=None):
    """Apply saved state or default proportions after layout is available."""
    return _SplitterInitializer(splitter, visible_widget, proportions, saved_state)
