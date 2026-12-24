"""Controller for composed-image editing, display, and export."""

from __future__ import annotations

from functools import partial

from qtpy import QtCore, QtGui, QtWidgets

from ..analysis.matrix_export_dialog import export_image_dialog
from ..analysis.view_export import ImageView, export_composition, export_view
from ..data.imagesettings import Colorschemes, ImageSettings, Layouts
from ..data.source_refs import SourceUnavailableError
from ..tooltips import IMAGE_SETTINGS_DIALOG, apply_tooltips
from .image_settings_dialog import ImageSettingsDialog
from .imagecomposer import ImageComposer, _array_to_rgba
from .listwidgets import ElementListWidget, ImageElementBox, ImageHeaderBox, ImageListWidget
from .scalebar import ScaleBarControls, edit_scale_bar


class ImageController:
    """Own the Element maps tab's composed-image state and behavior."""

    def __init__(self, window):
        self.window = window
        self.current_image = None
        self.composer = ImageComposer()
        self._pixel_tooltip = QtWidgets.QLabel(window, QtCore.Qt.WindowType.ToolTip)
        self._pixel_tooltip.setTextFormat(QtCore.Qt.TextFormat.PlainText)
        self._pixel_tooltip.setAttribute(QtCore.Qt.WidgetAttribute.WA_ShowWithoutActivating)
        self._pixel_tooltip.setAttribute(QtCore.Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self._pixel_tooltip.setPalette(QtWidgets.QToolTip.palette())
        self._pixel_tooltip.setForegroundRole(QtGui.QPalette.ColorRole.ToolTipText)
        self._pixel_tooltip.setBackgroundRole(QtGui.QPalette.ColorRole.ToolTipBase)
        self._pixel_tooltip.setAutoFillBackground(True)
        self._pixel_tooltip.setMargin(4)
        self._pixel_tooltip.hide()

        dialog = ImageSettingsDialog(window)
        self.settings_dialog = dialog
        self.panel_labels = dialog.composePanelLabels
        self.element_labels = dialog.composeElementLabels
        self.colored_element_labels = dialog.composeElementLabelsColored
        self.panel_label_color = dialog.composePanelLabelColor
        apply_tooltips(dialog, IMAGE_SETTINGS_DIALOG)
        defaults = QtWidgets.QMenu(window.composeSettings)
        defaults.addAction("Apply project defaults", self.apply_project_defaults)
        defaults.addAction("Use as project defaults", self.use_as_project_defaults)
        window.composeSettings.setMenu(defaults)

    def setup(self) -> None:
        """Build image controls and connect their behavior."""
        window = self.window
        window.imageSettingsScopeCombo.currentIndexChanged.connect(self._set_image_element_scope)
        window.imageChannelNameLabel.hide()
        window.imageSettingsScopeCombo.hide()
        window.showSingleElementButton.hide()
        window.showSingleElementButton.toggled.connect(self._toggle_single_element)

        window.imageElementButtonGroup = QtWidgets.QButtonGroup(window)
        header = ImageHeaderBox()
        window.imageElementBox.addLayout(header)
        window.imageElementButtonGroup.addButton(header.edit, -1)
        header.border.valueChanged.connect(self._border_width_changed)
        header.colorChanged.connect(self._border_color_changed)
        window.imageHeaderBox = header
        window.imageElementBoxes = []
        image_element_grid = QtWidgets.QGridLayout()
        window.imageElementBox.addLayout(image_element_grid)
        for slot in range(ImageSettings.MAX_ELEMENTS):
            box = ImageElementBox(Colorschemes(0).colors()[slot])
            window.imageElementBoxes.append(box)
            image_element_grid.addLayout(box, slot, 0)
            window.imageElementButtonGroup.addButton(box.edit, slot)
            box.combo.currentIndexChanged.connect(partial(self._element_changed, slot))
            box.colorChanged.connect(partial(self._color_changed, slot))
        window.imageElementBox.addWidget(header.edit)

        plot_pane = window.splitter.indexOf(window.verticalLayoutWidget)
        window.splitter.setCollapsible(plot_pane, False)
        window.verticalLayoutWidget.setMinimumWidth(window.elementSettingsPanel.sizeHint().width())

        self.set_controls_enabled(False)
        window.element_controller.set_controls_enabled(False)
        window.imageElementButtonGroup.buttonClicked.connect(self._edit_image_element)
        window.addImageButton.clicked.connect(self.create_image)
        window.deleteImageButton.clicked.connect(self._delete_image)
        window.showImagesFromAllSamples.toggled.connect(lambda: self.refresh_list(keep_editor=True))
        window.imageList.itemChanged.connect(self._rename_image)
        window.imageList.currentItemChanged.connect(self._image_selected)

        window.composeLayoutCB.currentIndexChanged.connect(self._layout_changed)
        for layout in Layouts:
            window.composeLayoutCB.addItem(layout.description)
        window.composeColors.currentIndexChanged.connect(self._colors_changed)
        for colorscheme in Colorschemes:
            window.composeColors.addItem(colorscheme.description)
        for signal in (
            self.panel_labels.toggled,
            self.element_labels.toggled,
            window.composePanels.currentIndexChanged,
            self.colored_element_labels.toggled,
            self.panel_label_color.colorChanged,
        ):
            signal.connect(self._presentation_changed)

        window.elementPlot.view_box.frameChanged.connect(self._frame_changed)
        window.elementPlot.scale_button.clicked.connect(self._edit_scale_bar)
        window.scaleBarChanged.connect(self._refresh_scale_bar)
        window.elementPlot.pixelHovered.connect(self._mouse_over_plot)
        window.elementPlot.pixelClicked.connect(self._plot_clicked)
        window.elementPlot.export_button.clicked.connect(self.export_image)
        window.elementList.model().dataChanged.connect(self.sync_element_choices)
        window.channelsChanged.connect(self.sync_element_choices)
        self.initialize_empty_project()

    def shutdown(self) -> None:
        self.settings_dialog.close()

    @staticmethod
    def combo_index_for_data(combo, target):
        return next(
            (index for index in range(combo.count()) if combo.itemData(index) == target),
            -1,
        )

    def set_controls_enabled(self, enabled: bool) -> None:
        window = self.window
        for widget in (
            window.composeLayoutCB,
            window.composeColors,
            window.composeSettings,
            window.composePanelsLabel,
            window.composePanels,
        ):
            widget.setEnabled(enabled)
        window.imageHeaderBox.setWidgetsEnabled(enabled)
        for box in window.imageElementBoxes:
            box.setWidgetsEnabled(enabled)
        self.update_show_buttons()

    def update_show_buttons(self) -> None:
        window = self.window
        active_slots = set() if self.current_image is None else set(self.current_image.elements)
        controls_enabled = window.composeLayoutCB.isEnabled()
        for slot, box in enumerate(window.imageElementBoxes):
            box.edit.setEnabled(controls_enabled and slot in active_slots)

    def store_settings(self, image: ImageSettings) -> None:
        window = self.window
        image.setColorscheme(Colorschemes(window.composeColors.currentIndex()))
        image.setLayout(Layouts(window.composeLayoutCB.currentIndex()))
        image.setLabels(self.panel_labels.isChecked(), self.element_labels.isChecked())
        image.setPanelLabelColor(self.panel_label_color.color())
        image.setElementBorders(window.composePanels.currentIndex() == 0)
        image.channel_panels = window.composePanels.currentIndex() == 1
        image.setElementLabelsColored(self.colored_element_labels.isChecked())

    def _frame_changed(self, frame):
        image = self.current_image
        if image is not None and image.frame != frame:
            image.frame = frame
            self.update_composed_image()
            self.window.project_state_manager.project_changed()

    def _edit_scale_bar(self):
        canvas = self.window.elementPlot
        if canvas.composition_description is None:
            edit_scale_bar(self.window, "element-maps")
            return
        image = self.current_image
        dialog = self.settings_dialog
        width = (
            canvas.view_box.width()
            * canvas.view_box.full_image_rect.width()
            / canvas.view_box.viewRect().width()
        )
        if width <= 0:
            return
        dialog.labelSize.setMaximum(width)
        dialog.labelSize.setValue(image.font_ratio * width)
        controls = ScaleBarControls(image, dialog)
        dialog.scaleLayout.addWidget(controls)

        def change_size(value):
            image.font_ratio = value / width
            self.window.scaleBarChanged.emit(image)

        def change_bar():
            controls.store(image)
            self.window.scaleBarChanged.emit(image)

        dialog.labelSize.valueChanged.connect(change_size)
        controls.changed.connect(change_bar)
        try:
            dialog.exec()
        finally:
            dialog.labelSize.valueChanged.disconnect(change_size)
            dialog.scaleLayout.removeWidget(controls)
            controls.setParent(None)
            controls.deleteLater()

    def _update_panel_controls(self):
        enabled = self.current_image is not None and self.current_image.layout != Layouts.MERGED
        for widget in (
            self.window.composePanels,
            self.window.composePanelsLabel,
            self.panel_labels,
            self.panel_label_color,
            self.element_labels,
        ):
            widget.setEnabled(enabled)
        self.colored_element_labels.setEnabled(enabled and self.element_labels.isChecked())

    def _refresh_scale_bar(self, settings):
        canvas = self.window.elementPlot
        if canvas.composition_description is not None:
            if settings is None or settings is self.current_image:
                self.update_composed_image()
        else:
            canvas.scale_overlay.update()

    def apply_project_defaults(self) -> None:
        if self.current_image is None:
            return
        self.current_image.applyPresentationFrom(self.window.project_data.image_defaults)
        item = self.window.imageList.currentItem()
        if item is not None:
            self.show_image(item.data(0, ImageListWidget.IMG_NUM_ROLE))
            self.update_composed_image(reset_view=True)
        self.window.project_state_manager.project_changed()

    def use_as_project_defaults(self) -> None:
        if self.current_image is None:
            return
        self.window.project_data.image_defaults.applyPresentationFrom(self.current_image)
        self.window.scaleBarChanged.emit(self.window.project_data.image_defaults)

    def _add_image_row(self, image_id, image):
        samples = self.window.loadedFileComboBox
        label = samples.itemText(samples.findData(image.sample_id))
        self.window.imageList.addImage(image_id, image, label)

    def refresh_list(self, *, keep_editor=False) -> None:
        """A scope change should leave the active element or image editor untouched."""
        window = self.window
        images = window.imageList
        show_all = window.showImagesFromAllSamples.isChecked()
        sample_id = window.loadedFileComboBox.currentData()
        current = images.currentItem()
        selected_id = current.data(0, ImageListWidget.IMG_NUM_ROLE) if current else None
        with QtCore.QSignalBlocker(images):
            images.clear()
            images.setHeaderHidden(not show_all)
            images.setColumnHidden(1, not show_all)
            selected = None
            for image_id, image in sorted(window.project_data.images.items()):
                if image.sample_id is None or (not show_all and image.sample_id != sample_id):
                    continue
                self._add_image_row(image_id, image)
                if image.sample_id == sample_id and (
                    image_id == selected_id or (selected is None and not keep_editor)
                ):
                    selected = images.currentItem()
            images.setCurrentItem(selected)

        if keep_editor:
            return
        if selected is not None:
            self._image_selected(selected, None)
        else:
            self.current_image = None
            self.set_controls_enabled(False)
            window.elementPlot.clear_image()

    def create_image(self, name=None) -> None:
        sample = self.window.element_controller.current_sample()
        if sample is None:
            return
        images = self.window.project_data.images
        image_id = max(images) + 1 if images else 1
        image = self.window.project_data.image_defaults.copyForSample(
            "New image" if name is None or isinstance(name, bool) else name,
            sample.sample_id,
            sample.asset_ids,
        )
        images[image_id] = image
        self._add_image_row(image_id, image)

    def sample_element_for_slot(self, image, slot):
        sample = self.window.project_data.samples[image.sample_id]
        key = image.channel_keys[slot]
        return self.window.element_controller.ensure_settings(sample.channels[key].ref)

    def update_composed_image(self, reset_view=False) -> None:
        image = self.current_image
        if image is None:
            return
        if (
            self.window.element_controller.current_element is not None
            and self.window.showSingleElementButton.isChecked()
        ):
            self.window.element_controller.display_current_element(reset_view=reset_view)
            return
        try:
            self.composer.display_composed_image(
                self.window.elementPlot, image, reset_view=reset_view
            )
        except SourceUnavailableError as exc:
            self.window.elementPlot.clear_image()
            self.window.show_source_unavailable(exc.source_id)
        except (OSError, RuntimeError) as exc:
            self.window.elementPlot.clear_image()
            self.window.show_error("Cannot compose image", str(exc))

    def update_picker_colors(self) -> None:
        for slot, color in enumerate(self.current_image.colors()):
            box = self.window.imageElementBoxes[slot]
            with QtCore.QSignalBlocker(box):
                box.setColor(color)

    def show_image(self, image_id) -> None:
        window = self.window
        image = window.project_data.images[image_id]
        self.current_image = image
        window.element_controller.current_element = None
        self.clear_show_buttons()
        window.elementList.setCurrentItem(None)
        self.set_controls_enabled(True)
        window.element_controller.set_controls_enabled(False)

        for control, value in (
            (window.composeLayoutCB, image.layout.value),
            (window.composeColors, image.colorscheme.value),
            (window.composePanels, 1 if image.channel_panels else 0 if image.elementBorders else 2),
        ):
            with QtCore.QSignalBlocker(control):
                control.setCurrentIndex(value)
        for control, value in (
            (self.panel_labels, image.panelLabels),
            (self.element_labels, image.elementLabels),
            (self.colored_element_labels, image.elementLabelsColored),
        ):
            with QtCore.QSignalBlocker(control):
                control.setChecked(value)
        self._update_panel_controls()
        with QtCore.QSignalBlocker(self.panel_label_color):
            self.panel_label_color.setColor(image.panelLabelColor)
        with QtCore.QSignalBlocker(window.imageHeaderBox):
            window.imageHeaderBox.setColor(image.borderColor)
            window.imageHeaderBox.border.setValue(image.borderWidth)
        self.update_picker_colors()

        for slot, box in enumerate(window.imageElementBoxes):
            index = 0
            if slot in image.elements:
                ref = image.elements[slot].ref
                for candidate in range(1, box.combo.count()):
                    if box.combo.itemData(candidate) == ref:
                        index = candidate
                        break
            with QtCore.QSignalBlocker(box.combo):
                box.combo.setCurrentIndex(index)
        self.update_show_buttons()

    def clear_show_buttons(self) -> None:
        group = self.window.imageElementButtonGroup
        group.setExclusive(False)
        for button in group.buttons():
            button.setChecked(False)
        group.setExclusive(True)

    def select_element(self, slot=-1, *, reset_view=False) -> None:
        self.window.element_controller.select_image_element(slot, reset_view=reset_view)

    def _element_changed(self, slot, index) -> None:
        image = self.current_image
        if image is None:
            return
        box = self.window.imageElementBoxes[slot]
        if index == 0:
            image.setElement(slot, None)
        else:
            ref = box.combo.itemData(index)
            try:
                self.window.element_controller.ensure_settings(ref)
            except SourceUnavailableError as exc:
                previous = image.elements.get(slot)
                previous_ref = None if previous is None else previous.ref
                previous_index = self.combo_index_for_data(box.combo, previous_ref)
                with QtCore.QSignalBlocker(box.combo):
                    box.combo.setCurrentIndex(max(0, previous_index))
                self.window.show_source_unavailable(exc.source_id)
                return
            sample, channel = self.window.project_data.channel_for_ref(ref)
            if sample.sample_id != image.sample_id:
                raise ValueError("Image element belongs to a different sample")
            image.setElement(slot, self.window.project_data.element_settings[ref], channel.key)
        self.update_show_buttons()
        self.select_element(-1, reset_view=True)

    def _set_image_element_scope(self, index) -> None:
        image = self.current_image
        slot = self.window.imageElementButtonGroup.checkedId()
        if image is None or slot < 0 or slot not in image.elements:
            return
        if index == 0 and slot in image.element_overrides:
            image.revertElementOverride(slot, self.sample_element_for_slot(image, slot))
        elif index == 1 and slot not in image.element_overrides:
            image.createElementOverride(slot)
        self.select_element(slot)

    def _toggle_single_element(self, checked) -> None:
        if self.current_image is None or self.window.element_controller.current_element is None:
            return
        if checked:
            self.window.element_controller.display_current_element(reset_view=True)
        else:
            self.update_composed_image(reset_view=True)

    def _color_changed(self, slot, color) -> None:
        if self.current_image is None:
            return
        self.current_image.setColor(slot, color)
        with QtCore.QSignalBlocker(self.window.composeColors):
            self.window.composeColors.setCurrentIndex(self.current_image.colorscheme.value)
        self.update_composed_image()

    def _border_width_changed(self, value) -> None:
        if self.current_image is not None:
            self.current_image.setBorderWidth(value)
            self.update_composed_image()

    def _border_color_changed(self, color) -> None:
        if self.current_image is not None:
            self.current_image.setBorderColor(color)
            self.update_composed_image()

    def _edit_image_element(self) -> None:
        if self.current_image is not None:
            self.select_element(self.window.imageElementButtonGroup.checkedId())

    def _delete_image(self) -> None:
        item = self.window.imageList.currentItem()
        if item is None:
            return
        image_id = item.data(0, ImageListWidget.IMG_NUM_ROLE)
        image = self.window.project_data.images[image_id]
        answer = QtWidgets.QMessageBox.question(
            self.window, "Delete image", f"Do you want to delete image '{image.name}'?"
        )
        if answer == QtWidgets.QMessageBox.StandardButton.Yes:
            self.window.elementPlot.clear_image()
            del self.window.project_data.images[image_id]
            self.current_image = None
            self.window.imageList.takeTopLevelItem(self.window.imageList.indexOfTopLevelItem(item))

    def _rename_image(self, item, _column) -> None:
        image_id = item.data(0, ImageListWidget.IMG_NUM_ROLE)
        if image_id in self.window.project_data.images:
            self.window.project_data.images[image_id].name = item.text(0)

    def _layout_changed(self) -> None:
        if self.current_image is not None:
            self.current_image.setLayout(Layouts(self.window.composeLayoutCB.currentIndex()))
            self._update_panel_controls()
            self.select_element(-1, reset_view=True)

    def _colors_changed(self) -> None:
        if self.current_image is not None:
            self.current_image.setColorscheme(
                Colorschemes(self.window.composeColors.currentIndex())
            )
            self.select_element(-1)
            self.update_picker_colors()

    def _presentation_changed(self) -> None:
        if self.current_image is not None:
            self.store_settings(self.current_image)
            self._update_panel_controls()
            self.select_element(-1)

    def _image_selected(self, current, _previous) -> None:
        if current is not None:
            image_id = current.data(0, ImageListWidget.IMG_NUM_ROLE)
            sample_id = self.window.project_data.images[image_id].sample_id
            samples = self.window.loadedFileComboBox
            if sample_id is not None and samples.currentData() != sample_id:
                # A normal sample change rebuilds the list containing this very item.
                with QtCore.QSignalBlocker(samples):
                    samples.setCurrentIndex(samples.findData(sample_id))
                self.window.element_controller.refresh_sample_elements()
            self.show_image(image_id)
            self.update_composed_image(reset_view=True)

    def _mouse_over_plot(self, canvas_pixel) -> None:
        if canvas_pixel is None:
            self._pixel_tooltip.hide()
            return
        if self.window.elementPlot.composition_description is None:
            element = self.window.element_controller.current_element
            if element is None:
                self._pixel_tooltip.hide()
                return
            x, y = canvas_pixel
            if y >= element.data.shape[0] or x >= element.data.shape[1]:
                self._pixel_tooltip.hide()
                return
            info = (
                f"Pos ({x}, {y}):\n"
                f"{element.name}: {element.data[y, x]:.4g} "
                f"{self.window.project_data.abundance_units}"
            )
            self._show_pixel_tooltip(info)
            return
        image = self.current_image
        if image is None:
            self._pixel_tooltip.hide()
            return
        coordinates = self.composer.map_coordinates(*canvas_pixel)
        if coordinates is None:
            self._pixel_tooltip.hide()
            return
        x, y = coordinates
        info = f"Pos ({x}, {y}):\n" + "\n".join(
            f"{element.name}: {element.data[y, x]:.4g} {self.window.project_data.abundance_units}"
            for element in image.elements.values()
            if y < element.data.shape[0] and x < element.data.shape[1]
        )
        self._show_pixel_tooltip(info)

    def _show_pixel_tooltip(self, text: str) -> None:
        tooltip = self._pixel_tooltip
        tooltip.setPalette(QtWidgets.QToolTip.palette())
        tooltip.setFont(QtWidgets.QToolTip.font())
        tooltip.setText(text)
        tooltip.adjustSize()
        cursor = QtGui.QCursor.pos()
        position = cursor + QtCore.QPoint(16, 16)
        screen = QtGui.QGuiApplication.screenAt(cursor)
        if screen is not None:
            bounds = screen.availableGeometry()
            if position.x() + tooltip.width() > bounds.right():
                position.setX(cursor.x() - tooltip.width() - 16)
            if position.y() + tooltip.height() > bounds.bottom():
                position.setY(cursor.y() - tooltip.height() - 16)
            position.setX(max(bounds.left(), position.x()))
            position.setY(max(bounds.top(), position.y()))
        tooltip.move(position)
        tooltip.show()

    def _plot_clicked(self, canvas_pixel) -> None:
        description = self.window.elementPlot.composition_description
        if canvas_pixel is None or description is None:
            return
        slot = description.element_at(*canvas_pixel)
        if slot is not None:
            self.window.imageElementBoxes[slot].edit.click()

    def export_image(self) -> None:
        """Export the visible panel layout or the displayed, normalized single map."""
        canvas = self.window.elementPlot
        bounds = canvas.view_box.full_image_rect
        if bounds is None:
            return
        visible = canvas.view_box.viewRect().intersected(bounds)
        if visible.isEmpty():
            return
        left, top, right, bottom = (round(v, 8) for v in visible.getCoords())
        region = QtCore.QRectF(
            QtCore.QPointF(left, top), QtCore.QPointF(right, bottom)
        ).toAlignedRect()
        description = canvas.composition_description
        if description is None:
            image = canvas.scale_settings
            element = self.window.element_controller.current_element
            name = element.name if element is not None else "Element map"
            spec = ImageView(
                region.width(),
                region.height(),
                image,
                plot_type="element-maps",
            )
            pixels = canvas.image_item.image

            def render(publication, settings, filename):
                x, y, w, h = region.getRect()
                crop = pixels[y : y + h, x : x + w]
                export_view(
                    spec,
                    _array_to_rgba(crop) if crop.ndim == 2 else crop,
                    publication,
                    settings,
                    filename,
                )

        else:
            image = self.current_image
            name = image.name
            region = QtCore.QRect(0, 0, *description.size)
            spec = ImageView(
                region.width(), region.height(), image, image_local=True, composition=True
            )

            def render(publication, settings, filename):
                export_composition(spec, self.composer, region, publication, settings, filename)

        export_image_dialog(
            self.window,
            spec,
            name.replace("/", "_").replace("\\", "_"),
            render,
            extra_formats=True,
        )

    def sync_element_choices(self) -> None:
        window = self.window
        sample = window.element_controller.current_sample()
        available_refs = set()
        if sample is not None:
            available_refs = {
                channel.ref
                for channel in sample.effective_channels(
                    window.project_data.project_channels
                ).values()
                if channel.ref in window.project_data.element_settings
            }
        ordered_refs = [
            window.elementList.topLevelItem(row).data(0, ElementListWidget.ELEMENT_REF_ROLE)
            for row in range(window.elementList.topLevelItemCount())
            if window.elementList.topLevelItem(row).data(0, ElementListWidget.ELEMENT_REF_ROLE)
            in available_refs
        ]
        for slot, box in enumerate(window.imageElementBoxes):
            combo = box.combo
            with QtCore.QSignalBlocker(combo):
                selected_ref = None
                if self.current_image is not None and slot in self.current_image.elements:
                    selected_ref = self.current_image.elements[slot].ref
                combo.clear()
                combo.addItem("(none)", userData=None)
                for ref in ordered_refs:
                    combo.addItem(window.project_data.element_settings[ref].name, userData=ref)
                selected_index = self.combo_index_for_data(combo, selected_ref)
                combo.setCurrentIndex(selected_index if selected_index >= 0 else 0)

    def initialize_empty_project(self) -> None:
        self.current_image = None
        self.window.project_data.images.clear()
        self.window.imageList.clear()

    def rename_channel_key(self, asset_id, old_key, new_key) -> None:
        for image in self.window.project_data.images.values():
            for slot, element in image.elements.items():
                if element.ref.source_id == asset_id and image.channel_keys.get(slot) == old_key:
                    image.channel_keys[slot] = new_key
            for slot, (element, key, overridden) in list(image.suspended_elements.items()):
                if element.ref.source_id == asset_id and key == old_key:
                    image.suspended_elements[slot] = (element, new_key, overridden)

    def remove_asset_references(self, asset_id, refs) -> None:
        for image in self.window.project_data.images.values():
            for slot in [slot for slot, element in image.elements.items() if element.ref in refs]:
                image.setElement(slot, None)
            for slot, (element, _key, _overridden) in list(image.suspended_elements.items()):
                if element.ref in refs:
                    del image.suspended_elements[slot]
            image.sample_source_ids = tuple(
                value for value in image.sample_source_ids if value != asset_id
            )

    def remove_sample_images(self, sample_id) -> None:
        self.window.project_data.images = {
            image_id: image
            for image_id, image in self.window.project_data.images.items()
            if image.sample_id != sample_id
        }

    def clear_project(self) -> None:
        self.current_image = None
        self.window.imageList.clear()
        self.window.elementPlot.clear_image()
        self.set_controls_enabled(False)
