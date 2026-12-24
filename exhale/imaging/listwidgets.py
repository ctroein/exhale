#!/usr/bin/env python3
"""Element, image, colour, and compact channel controls for the main window."""

import numpy as np
from qtpy import QtCore, QtGui, QtWidgets
from qtpy.QtCore import Qt

from .. import icons
from ..data.imagesettings import ImageSettings
from ..tooltips import (
    IMAGE_BORDER_COLOR,
    IMAGE_ELEMENT_ADJUST,
    IMAGE_ELEMENT_COLOR,
    IMAGE_SHOW_COMPOSED,
)
from ..widgets import IconCheckDelegate, ItemTreeWidget

_GROUP_DIVIDER_ROLE = Qt.UserRole + 13
_SAMPLE_STATE_ROLE = Qt.UserRole + 10
_SAMPLE_DEFERRED_ROLE = Qt.UserRole + 11
_SAMPLE_PROJECT_ENABLED_ROLE = Qt.UserRole + 12


class _GroupDividerMixin:
    """Draw and account for optional dividers above element-list rows."""

    DIVIDER_HEIGHT = 5

    def _style_option(self, option, index):
        option = QtWidgets.QStyleOptionViewItem(option)
        if index.data(_GROUP_DIVIDER_ROLE):
            option.rect.adjust(0, self.DIVIDER_HEIGHT, 0, 0)
        return option

    def paint(self, painter, option, index):
        if index.data(_GROUP_DIVIDER_ROLE):
            painter.save()
            painter.setPen(option.palette.color(QtGui.QPalette.ColorRole.Mid))
            y = option.rect.top() + self.DIVIDER_HEIGHT // 2
            painter.drawLine(option.rect.left() + 4, y, option.rect.right() - 4, y)
            painter.restore()
        super().paint(painter, self._style_option(option, index), index)

    def sizeHint(self, option, index):
        size = super().sizeHint(option, index)
        if index.data(_GROUP_DIVIDER_ROLE):
            size.setHeight(size.height() + self.DIVIDER_HEIGHT)
        return size


class _ElementItemDelegate(_GroupDividerMixin, QtWidgets.QStyledItemDelegate):
    """Draw ordinary element-list rows with optional group dividers."""


class SampleElementCheckDelegate(_GroupDividerMixin, IconCheckDelegate):
    """Render sample-channel states while retaining standard checkbox interaction."""

    def indicator_icon_name(self, index, state):
        if state == Qt.CheckState.Checked:
            return icons.IconName.CHECKBOX_MARKED
        if state == Qt.CheckState.Unchecked:
            return icons.IconName.CHECKBOX_DENIED
        return (
            icons.IconName.CHECKBOX_DEFAULT_MARKED
            if index.data(_SAMPLE_PROJECT_ENABLED_ROLE)
            else icons.IconName.CHECKBOX
        )

    def editorEvent(self, event, model, option, index):
        return super().editorEvent(event, model, self._style_option(option, index), index)


class ExhaleListWidget(ItemTreeWidget):
    "Base class for the lists below"

    itemUnwanted = QtCore.Signal(QtWidgets.QTreeWidgetItem)

    def keyPressEvent(self, event):
        if event.matches(QtGui.QKeySequence.Delete) or event.matches(QtGui.QKeySequence.Backspace):
            event.accept()
            if self.currentItem():
                self.itemUnwanted.emit(self.currentItem())
        else:
            super().keyPressEvent(event)


class ElementListWidget(ExhaleListWidget):
    "List of elements that can be selected, with ElementRef as data"

    ELEMENT_REF_ROLE = Qt.UserRole + 1
    CHANNEL_KEY_ROLE = Qt.UserRole + 2
    ELEMENT_ICON_ROLE = Qt.UserRole + 3
    SAMPLE_STATE_ROLE = _SAMPLE_STATE_ROLE
    SAMPLE_DEFERRED_ROLE = _SAMPLE_DEFERRED_ROLE
    SAMPLE_PROJECT_ENABLED_ROLE = _SAMPLE_PROJECT_ENABLED_ROLE
    stateToggleRequested = QtCore.Signal(QtWidgets.QTreeWidgetItem)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._toggle_selected_checks = False
        self.setItemDelegate(_ElementItemDelegate(self))
        self.setSelectionMode(QtWidgets.QAbstractItemView.SelectionMode.SingleSelection)
        self.itemChanged.connect(self._sample_check_state_changed)

    def enable_multi_check_selection(self):
        """Allow extended selection and toggle all selected checks with Space."""
        self._toggle_selected_checks = True
        self.setSelectionMode(QtWidgets.QAbstractItemView.SelectionMode.ExtendedSelection)

    def keyPressEvent(self, event):
        if (
            self._toggle_selected_checks
            and event.key() == Qt.Key_Space
            and event.modifiers() == Qt.KeyboardModifier.NoModifier
        ):
            current = self.currentItem()
            if current is None:
                super().keyPressEvent(event)
                return
            items = self.selectedItems() or [current]
            state = (
                Qt.CheckState.Checked
                if current.checkState(0) == Qt.CheckState.Unchecked
                else Qt.CheckState.Unchecked
            )
            for item in items:
                item.setCheckState(0, state)
            event.accept()
            return
        super().keyPressEvent(event)

    def addChannel(self, name, key, ref, check_state, *, tristate=False, element_icon=True):
        """Add a project or sample channel with its effective state."""
        item = QtWidgets.QTreeWidgetItem([name])
        if element_icon:
            item.setIcon(0, icons.icon(icons.IconName.ELEMENT))
        item.setData(0, self.ELEMENT_REF_ROLE, ref)
        item.setData(0, self.CHANNEL_KEY_ROLE, key)
        item.setData(0, self.ELEMENT_ICON_ROLE, element_icon)
        item.setToolTip(0, f"Channel key: {key}")
        if tristate:
            item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserTristate)
        item.setCheckState(0, check_state)
        self.addTopLevelItem(item)
        return item

    def addSampleChannel(
        self,
        name,
        key,
        ref,
        state,
        *,
        deferred,
        project_enabled,
        group_divider=False,
    ):
        """Add a sample channel using the shared four-glyph state presentation."""
        item = QtWidgets.QTreeWidgetItem([name])
        item.setData(0, self.ELEMENT_REF_ROLE, ref)
        item.setData(0, self.CHANNEL_KEY_ROLE, key)
        item.setData(0, _GROUP_DIVIDER_ROLE, group_divider)
        self.updateSampleChannel(item, state, deferred=deferred, project_enabled=project_enabled)
        self.addTopLevelItem(item)
        return item

    def use_sample_check_delegate(self):
        """Use standard tristate interaction with sample-state indicator icons."""
        self.setItemDelegate(SampleElementCheckDelegate(self))

    @staticmethod
    def updateSampleChannel(item, state, *, deferred, project_enabled):
        state_name = state.value if hasattr(state, "value") else str(state)
        item.setData(0, ElementListWidget.SAMPLE_STATE_ROLE, state_name)
        item.setData(0, ElementListWidget.SAMPLE_DEFERRED_ROLE, deferred)
        item.setData(0, ElementListWidget.SAMPLE_PROJECT_ENABLED_ROLE, project_enabled)
        item.setFlags(
            item.flags() | Qt.ItemFlag.ItemIsUserCheckable | Qt.ItemFlag.ItemIsUserTristate
        )
        item.setCheckState(0, ElementListWidget._sample_check_state(state_name, deferred))
        item.setIcon(0, QtGui.QIcon())
        item.setToolTip(0, "")

    @staticmethod
    def _sample_check_state(state_name, deferred):
        if deferred:
            return Qt.CheckState.PartiallyChecked
        if state_name == "override":
            return Qt.CheckState.Checked
        return Qt.CheckState.Unchecked

    def _sample_check_state_changed(self, item, _column):
        state_name = item.data(0, self.SAMPLE_STATE_ROLE)
        if state_name is not None and item.checkState(0) != self._sample_check_state(
            state_name,
            bool(item.data(0, self.SAMPLE_DEFERRED_ROLE)),
        ):
            self.stateToggleRequested.emit(item)

    def reload_icons(self):
        for row in range(self.topLevelItemCount()):
            item = self.topLevelItem(row)
            state = item.data(0, self.SAMPLE_STATE_ROLE)
            if state is None and item.data(0, self.ELEMENT_ICON_ROLE):
                item.setIcon(0, icons.icon(icons.IconName.ELEMENT))
        self.viewport().update()


class _SampleNameDelegate(QtWidgets.QStyledItemDelegate):
    """Only the image name is editable in the Images list."""

    def createEditor(self, parent, option, index):
        return None


class ImageListWidget(ExhaleListWidget):
    "List of images with editable names and an integer as data"

    IMG_NUM_ROLE = Qt.UserRole + 3

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setSelectionMode(QtWidgets.QAbstractItemView.SelectionMode.SingleSelection)
        self.setDragDropMode(QtWidgets.QAbstractItemView.DragDropMode.InternalMove)
        self.setDefaultDropAction(Qt.MoveAction)
        self.setDragEnabled(True)
        self.setAcceptDrops(True)
        self.setDropIndicatorShown(True)
        self.setHeaderLabels(["Image", "Sample"])
        self.header().setStretchLastSection(False)
        self.header().setSectionResizeMode(QtWidgets.QHeaderView.ResizeMode.Stretch)
        self.setColumnHidden(1, True)
        self.setItemDelegateForColumn(1, _SampleNameDelegate(self))

    def addImage(self, num: int, imageSettings: ImageSettings, sample_name=""):
        "Add image to this list by id and settings object"
        item = QtWidgets.QTreeWidgetItem([imageSettings.name, sample_name])
        item.setIcon(0, icons.icon(icons.IconName.IMAGE))
        item.setData(0, ImageListWidget.IMG_NUM_ROLE, num)
        item.setFlags(
            Qt.ItemFlag.ItemIsSelectable
            | Qt.ItemFlag.ItemIsEditable
            | Qt.ItemFlag.ItemIsDragEnabled
            | Qt.ItemFlag.ItemIsEnabled
            | Qt.ItemFlag.ItemNeverHasChildren
        )
        self.addTopLevelItem(item)
        self.setCurrentItem(item)

    def reload_icons(self):
        icon = icons.icon(icons.IconName.IMAGE)
        for row in range(self.topLevelItemCount()):
            self.topLevelItem(row).setIcon(0, icon)


class ColorButton(QtWidgets.QPushButton):
    "A blank button with a color and associated color picker"

    colorChanged = QtCore.Signal(list)  # RGB in [0-1]*3

    def __init__(self, text=" ", parent=None):
        super().__init__(text, parent)
        self.setMinimumWidth(15)
        self.setMaximumWidth(30)
        self.setSizePolicy(
            QtWidgets.QSizePolicy.Policy.Preferred, QtWidgets.QSizePolicy.Policy.Preferred
        )
        self.dialog = QtWidgets.QColorDialog()

        def picked():
            self.setColor(self.dialog.currentColor())

        def pick():
            self.dialog.open(picked)

        self.clicked.connect(pick)

    def paintEvent(self, event):
        super().paintEvent(event)
        option = QtWidgets.QStyleOptionButton()
        self.initStyleOption(option)
        contents = self.style().subElementRect(QtWidgets.QStyle.SE_PushButtonContents, option, self)
        # A swatch is data, not a themed button background. Native Windows
        # styles may ignore QPalette.Button when drawing the button itself.
        painter = QtGui.QPainter(self)
        painter.fillRect(contents, self.palette().brush(QtGui.QPalette.Button))

    def color(self):
        color = self.palette().color(QtGui.QPalette.ColorRole.Button)
        return [color.redF(), color.greenF(), color.blueF()]

    def setColor(self, color):
        if isinstance(color, np.ndarray) or isinstance(color, list):
            color = QtGui.QColor.fromRgbF(*map(float, color))
        pal = self.palette()
        pal.setColor(QtGui.QPalette.ColorRole.Button, color)
        self.setPalette(pal)
        self.dialog.setCurrentColor(color)
        self.colorChanged.emit([color.redF(), color.greenF(), color.blueF()])


class ImageElementBoxBase(QtWidgets.QHBoxLayout):
    "Base class for a row of widgets describing an element in an image"

    colorChanged = QtCore.Signal(list)  # RGB in [0-1]*3

    def __init__(self, rgb):
        "Create common widgets but don't add them"
        super().__init__()
        self.colorButton = ColorButton()
        self.colorButton.colorChanged.connect(self.colorChanged.emit)
        self.edit = QtWidgets.QPushButton("Adjust")
        self.edit.setToolTip(IMAGE_ELEMENT_ADJUST)
        self.edit.setCheckable(True)
        self.setColor(rgb)

    def setColor(self, color):
        self.colorButton.setColor(color)

    def setWidgetsEnabled(self, enabled: bool):
        "Enable/disable all the widgets"
        self.colorButton.setEnabled(enabled)
        self.edit.setEnabled(enabled)


class ImageHeaderBox(ImageElementBoxBase):
    "A row of widgets for border color and 'show' button"

    def __init__(self, rgb=None):
        if rgb is None:
            rgb = np.zeros(3)
        super().__init__(rgb)
        self.colorButton.setToolTip(IMAGE_BORDER_COLOR)
        self.border = QtWidgets.QSpinBox()
        self.border.setRange(0, 30)
        self.addWidget(self.colorButton, 0)
        self.addWidget(QtWidgets.QLabel("Border"), 5)
        self.addWidget(self.border, 5)
        self.addWidget(QtWidgets.QLabel("px"), 0)
        self.addStretch(10)
        self.edit.setText("Show image")
        self.edit.setToolTip(IMAGE_SHOW_COMPOSED)

    def setWidgetsEnabled(self, enabled: bool):
        super().setWidgetsEnabled(enabled)
        self.border.setEnabled(enabled)


class ImageElementBox(ImageElementBoxBase):
    "A row of widgets describing an element in an image"

    def __init__(self, rgb):
        super().__init__(rgb)
        self.colorButton.setToolTip(IMAGE_ELEMENT_COLOR)
        self.combo = QtWidgets.QComboBox()
        self.combo.addItem("(none)", userData=None)
        self.addWidget(self.colorButton, 0)
        self.addWidget(self.combo, 10)
        self.addWidget(self.edit, 0)

    def setWidgetsEnabled(self, enabled: bool):
        super().setWidgetsEnabled(enabled)
        self.combo.setEnabled(enabled)
