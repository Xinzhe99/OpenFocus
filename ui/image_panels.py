from dataclasses import dataclass
import math
from typing import Optional

from PyQt6.QtCore import QEvent, QPointF, QRect, QRectF, QSignalBlocker, QSize, QTimer, Qt
from PyQt6.QtGui import QColor, QIcon, QImage, QKeySequence, QPainter, QPen, QPixmap, QPolygonF, QShortcut
from PyQt6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QFormLayout,
    QLabel,
    QPushButton,
    QSizePolicy,
    QSlider,
    QStackedWidget,
    QStyle,
    QStyleOptionButton,
    QStylePainter,
    QWidget,
)

from locales import trans
from ui._qt_builders import button_bar, make_button, make_hbox, make_vbox
from utils.design_tokens import RADIUS, SPACE, WEIGHT, palette, ui_font_sizes
from widgets.magnifier_label import MagnifierLabel
from widgets.sharpness_curve import SharpnessCurveWidget
from widgets.wipe_compare import WipeCompareWidget, wipe_tooltip


def _panel_qss(theme: str) -> str:
    """Title bar, canvas and control bar for one image panel."""
    import ui.styles as styles

    t = palette(theme)
    caption_pt = ui_font_sizes(styles.CURRENT_FONT_SIZE)["caption"]
    return styles._rules([
        ("QWidget#panelRoot", f"background-color: {t['bg']};"),
        ("QLabel#panelTitle", f"background-color: {t['surface']}; color: {t['textMuted']}; border-bottom: 1px solid {t['border']}; font-size: {caption_pt}pt; font-weight: {WEIGHT['semibold']}; padding-left: {SPACE['md']}px;"),
        ("QLabel#panelTitleText", f"background: transparent; color: {t['textMuted']}; border: none; font-size: {caption_pt}pt; font-weight: {WEIGHT['semibold']};"),
        ("QLabel#panelCanvas, QLabel#panelCanvasHint, QWidget#livePreviewPage", f"background-color: {t['canvas']}; color: {t['canvasText']};"),
        ("QLabel#exposureReferenceBadge", f"font-size: {caption_pt}pt; font-weight: {WEIGHT['regular']};"),
        ("QWidget#panelTitleBar", f"background-color: {t['surface']}; border-bottom: 1px solid {t['border']};"),
        ("QWidget#panelControlBar", f"background-color: {t['surface']}; border-top: 1px solid {t['border']};"),
        ("QLabel#livePreviewStatus", f"background-color: {t['surface']}; color: {t['textMuted']}; border-top: 1px solid {t['border']}; padding: 4px {SPACE['md']}px;"),
        ("QPushButton#zoomBarButton", f"background-color: transparent; color: {t['textMuted']}; border: 1px solid {t['border']}; border-radius: 12px; min-width: 26px; height: 24px; padding: 0 7px; font-size: {caption_pt}pt; font-weight: {WEIGHT['semibold']};"),
        ("QPushButton#zoomBarButton:hover", f"background-color: {t['surfaceHover']}; color: {t['text']}; border-color: {t['borderStrong']};"),
        ("QPushButton#zoomBarButton:checked", f"background-color: {t['accentSoft']}; color: {t['accentSoftText']}; border-color: {t['accentSoftText']};"),
        ("QPushButton#zoomBarButton:disabled", f"color: {t['textFaint']}; border-color: {t['border']}; background-color: transparent;"),
        ("QPushButton#zoomReadoutButton", f"background-color: transparent; color: {t['textMuted']}; border: 1px solid transparent; border-radius: {RADIUS['sm']}px; padding: 2px 6px; min-width: 48px; font-size: {caption_pt}pt; font-weight: {WEIGHT['medium']};"),
        ("QPushButton#zoomReadoutButton:hover:enabled", f"background-color: {t['surfaceHover']}; color: {t['text']};"),
        ("QPushButton#zoomReadoutButton:disabled", f"color: {t['textFaint']};"),
        ("QSlider#resultZoomSlider", "min-height: 20px;"),
        ("QSlider#resultZoomSlider::groove:horizontal", f"height: 4px; background-color: {t['border']}; border-radius: 2px;"),
        ("QSlider#resultZoomSlider::sub-page:horizontal", f"background-color: {t['accent']}; border-radius: 2px;"),
        ("QSlider#resultZoomSlider::handle:horizontal", f"background-color: {t['surface']}; border: 1.5px solid {t['borderStrong']}; width: 12px; height: 12px; margin: -5px 0; border-radius: 6px;"),
        ("QSlider#resultZoomSlider::handle:horizontal:hover", f"border-color: {t['accent']};"),
        ("QSlider#resultZoomSlider::handle:horizontal:disabled", f"background-color: {t['surface']}; border-color: {t['border']};"),
        ("QPushButton#panelToggle", f"background-color: transparent; color: {t['textMuted']}; border: 1px solid transparent; border-radius: {RADIUS['sm']}px; padding: 2px {SPACE['sm']}px;"),
        ('QPushButton#panelToggle[compactToggle="true"]', "padding: 2px 4px;"),
        ("QPushButton#panelToggle:hover", f"background-color: {t['surfaceHover']};"),
        ("QPushButton#panelToggle:checked", f"background-color: {t['accentSoft']}; color: {t['accentSoftText']}; border-color: {t['accentSoftText']};"),
        ("QPushButton#panelToggle:disabled", f"color: {t['textFaint']};"),
    ])


def apply_panel_theme(widget, theme: str) -> None:
    """Re-apply the panel stylesheet after a theme switch."""
    widget.setStyleSheet(_panel_qss(theme))
    for bar in ([widget] if isinstance(widget, _ResultZoomBar) else widget.findChildren(_ResultZoomBar)):
        bar.apply_theme(theme)


@dataclass
class SourcePanel:
    widget: QWidget
    title: QLabel
    image_label: MagnifierLabel
    exposure_reference_badge: QLabel
    control_bar: QWidget
    slider: QSlider
    info_label: QLabel
    roi_btn: QPushButton
    sharpness_curve: "SharpnessCurveWidget"
    show_aligned_btn: QPushButton
    align_area_btn: QPushButton
    clear_align_area_btn: QPushButton
    fusion_mask_btn: QPushButton
    fusion_mask_editor: QWidget


@dataclass
class ResultPanel:
    widget: QWidget
    title: QLabel
    image_label: MagnifierLabel
    control_bar: QWidget
    slider: QSlider
    info_label: QLabel
    view_stack: QStackedWidget
    live_preview_page: "_LiveFusionPreviewPage"
    wipe_widget: WipeCompareWidget
    wipe_bar: QWidget
    btn_wipe: QPushButton
    chk_wipe_follow_left: QCheckBox
    slider_wipe_left: QSlider
    lbl_wipe_left_index: QLabel
    combo_wipe_left: QComboBox
    combo_wipe_right: QComboBox
    gallery_showcase_page: object = None


class ROICoordinatesDialog(QDialog):
    """Compact on-demand dialog for exact ROI pixel coordinates."""

    MIN_ROI_SIZE = 5

    def __init__(self, frame_width: int, frame_height: int, rect: Optional[QRectF] = None, parent=None):
        super().__init__(parent)
        from ui.context_help import register_help_target
        from widgets.stepper import StepperSpinBox

        self._frame_width = max(1, int(frame_width))
        self._frame_height = max(1, int(frame_height))
        self._min_w = min(self.MIN_ROI_SIZE, self._frame_width)
        self._min_h = min(self.MIN_ROI_SIZE, self._frame_height)
        self.setObjectName("roiCoordinatesDialog")
        self.setWindowTitle(trans.t("roi_coordinates_dialog_title"))
        self.setModal(True)

        root = make_vbox(self, margins=SPACE["lg"], spacing=SPACE["md"])
        form = QFormLayout()
        form.setContentsMargins(0, 0, 0, 0)
        form.setHorizontalSpacing(SPACE["md"])
        form.setVerticalSpacing(SPACE["sm"])

        init_x, init_y, init_w, init_h = map(int, rect.getRect()) if rect is not None else (0, 0, self._frame_width, self._frame_height)
        init_x = max(0, min(init_x, self._frame_width - self._min_w))
        init_y = max(0, min(init_y, self._frame_height - self._min_h))
        init_w = max(self._min_w, min(init_w, self._frame_width - init_x))
        init_h = max(self._min_h, min(init_h, self._frame_height - init_y))

        for attr, suffix, key, lo, hi, val in (
            ("spin_x", "X", "roi_input_x", 0, max(0, self._frame_width - self._min_w), init_x),
            ("spin_y", "Y", "roi_input_y", 0, max(0, self._frame_height - self._min_h), init_y),
            ("spin_w", "W", "roi_input_width", self._min_w, max(self._min_w, self._frame_width - init_x), init_w),
            ("spin_h", "H", "roi_input_height", self._min_h, max(self._min_h, self._frame_height - init_y), init_h),
        ):
            field = StepperSpinBox(self, minimum=lo, maximum=hi, step=1, decimals=0, value=val)
            label_text = trans.t(key)
            field.setObjectName(f"roiCoordinate{suffix}")
            field.setFixedWidth(132)
            if (line_edit := field.lineEdit()) is not None:
                line_edit.setTextMargins(6, 0, 2, 0)
            field.setAccessibleName(label_text)
            field.setToolTip(label_text)
            register_help_target(field, "result_canvas")
            caption = QLabel(f"{label_text}:")
            caption.setBuddy(field)
            form.addRow(caption, field)
            setattr(self, attr, field)

        self.spin_x.valueChanged.connect(self._sync_bounds)
        self.spin_y.valueChanged.connect(self._sync_bounds)
        root.addLayout(form)

        buttons, (self.btn_cancel, self.btn_ok) = button_bar((
            (trans.t("btn_cancel"), self.reject, {"object_name": "secondaryButton"}),
            (trans.t("btn_ok"), self.accept, {"object_name": "primaryButton"}),
        ), spacing=SPACE["sm"])
        self.btn_ok.setDefault(True)
        root.addLayout(buttons)

        register_help_target(self, "result_canvas")
        self.adjustSize()
        self.setMinimumWidth(max(300, self.sizeHint().width()))

    def _sync_bounds(self, *_args) -> None:
        x, y = int(round(self.spin_x.value())), int(round(self.spin_y.value()))
        for spin, min_sz, limit in ((self.spin_w, self._min_w, self._frame_width - x), (self.spin_h, self._min_h, self._frame_height - y)):
            bound = max(min_sz, limit)
            with QSignalBlocker(spin):
                spin.setMaximum(bound)
                if int(round(spin.value())) > bound:
                    spin.setValue(bound)

    def roi_rect(self) -> QRectF:
        for spin in (self.spin_x, self.spin_y, self.spin_w, self.spin_h):
            spin.interpretText()
        self._sync_bounds()
        clamp = lambda val, lo, hi: max(lo, min(int(round(val)), hi))
        x = clamp(self.spin_x.value(), 0, self._frame_width - self._min_w)
        y = clamp(self.spin_y.value(), 0, self._frame_height - self._min_h)
        w = clamp(self.spin_w.value(), self._min_w, self._frame_width - x)
        h = clamp(self.spin_h.value(), self._min_h, self._frame_height - y)
        return QRectF(x, y, w, h)


class _LiveFusionPreviewPage(QWidget):
    """Fit the current focus or reconstruction map in the output panel."""

    def __init__(self):
        super().__init__()
        self.setObjectName("livePreviewPage")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground)
        self._image = QImage()
        self._gray = None
        self._progress = None
        self.status = QLabel()
        self.status.setObjectName("livePreviewStatus")
        self.status.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.status.setWordWrap(True)
        self.status.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        layout = make_vbox(self, margins=0, spacing=0)
        layout.addStretch(1)
        layout.addWidget(self.status)
        trans.languageChanged.connect(self._update_status)

    def show_frame(self, gray, width, height, done, total, blending):
        from core.fusion_live_preview import PREVIEW_MODE_RGB

        if blending == PREVIEW_MODE_RGB:
            self._image = QImage(gray, width, height, width * 3, QImage.Format.Format_BGR888)
        else:
            self._image = QImage(gray, width, height, width, QImage.Format.Format_Grayscale8)
        self._gray = gray
        self._progress = done, total, blending
        self._update_status()
        self.update()

    def clear(self):
        self._image, self._gray, self._progress = QImage(), None, None
        self.status.clear()
        self.update()

    def _update_status(self):
        from core.fusion_live_preview import PREVIEW_MODE_TILES

        if self._progress is None:
            return
        done, total, mode = self._progress
        key = "render_live_tiles" if mode == PREVIEW_MODE_TILES else ("render_live_blend" if mode else "render_live_preview")
        self.status.setText(trans.t(key).format(done=done, total=total))

    def paintEvent(self, event):  # noqa: N802
        super().paintEvent(event)
        if self._image.isNull():
            return
        bounds = self.rect().adjusted(0, 0, 0, -self.status.height())
        target = QRect(bounds)
        target.setSize(self._image.size().scaled(bounds.size(), Qt.AspectRatioMode.KeepAspectRatio))
        target.moveCenter(bounds.center())
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        painter.drawImage(target, self._image)


def _draw_fit_window_pixmap(color_hex: str) -> QPixmap:
    """Render a crisp monochrome four-way fit-to-window icon for HiDPI displays."""
    pm = QPixmap(28, 28)
    pm.setDevicePixelRatio(2.0)
    pm.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pm)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    col = QColor(color_hex)
    painter.setPen(QPen(col, 1.35, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
    painter.setBrush(col)
    c = 7.0
    painter.drawLine(QPointF(c, 3.3), QPointF(c, 10.7))
    painter.drawLine(QPointF(3.3, c), QPointF(10.7, c))
    painter.setPen(Qt.PenStyle.NoPen)
    for pts in (
        ((c, 1.2), (c - 2.1, 3.8), (c + 2.1, 3.8)),
        ((c, 12.8), (c - 2.1, 10.2), (c + 2.1, 10.2)),
        ((1.2, c), (3.8, c - 2.1), (3.8, c + 2.1)),
        ((12.8, c), (10.2, c - 2.1), (10.2, c + 2.1)),
    ):
        painter.drawPolygon(QPolygonF([QPointF(x, y) for x, y in pts]))
    painter.end()
    return pm


def _make_fit_window_icon(theme: str) -> QIcon:
    """Build a multi-state monochrome icon matching Normal/Checked/Disabled panel states."""
    t = palette(theme)
    icon = QIcon()
    normal_pm, active_pm, disabled_pm = (_draw_fit_window_pixmap(t[k]) for k in ("textMuted", "accentSoftText", "textFaint"))
    icon.addPixmap(normal_pm, QIcon.Mode.Normal, QIcon.State.Off)
    icon.addPixmap(active_pm, QIcon.Mode.Normal, QIcon.State.On)
    icon.addPixmap(disabled_pm, QIcon.Mode.Disabled, QIcon.State.Off)
    icon.addPixmap(disabled_pm, QIcon.Mode.Disabled, QIcon.State.On)
    return icon


class _ResultZoomBar(QWidget):
    """Zoom controls whose signal connections follow the widget lifetime."""

    _SLIDER_MAX = 1000

    def __init__(self, image_label, *, panel="result"):
        super().__init__()
        self._image_label = image_label
        self._zoom_prefix = f"{panel}_zoom"
        image_label.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self._actual_pixels_shortcut = QShortcut(QKeySequence("Ctrl+1"), image_label)
        self._actual_pixels_shortcut.setContext(Qt.ShortcutContext.WidgetShortcut)
        self._actual_pixels_shortcut.setAutoRepeat(False)
        self._actual_pixels_shortcut.activated.connect(self._on_zoom_100)
        self._theme = "light"
        self.setObjectName("panelControlBar")

        layout = make_hbox(self, margins=(8, 3, 8, 3), spacing=6)
        layout.addStretch()

        self._zoom_100 = make_button("1:1", self._on_zoom_100, checkable=True, object_name="zoomBarButton", control_id=f"{self._zoom_prefix}_100")
        self._zoom_fit = make_button("", self._on_zoom_fit, checkable=True, object_name="zoomBarButton", control_id=f"{self._zoom_prefix}_fit")
        self._zoom_fit.setIconSize(QSize(14, 14))
        self._zoom_out = make_button("−", lambda: image_label.zoom_view(False), object_name="zoomBarButton", control_id=f"{self._zoom_prefix}_out")
        self._zoom_slider = QSlider(Qt.Orientation.Horizontal)
        self._zoom_slider.setObjectName("resultZoomSlider")
        self._zoom_slider.setRange(0, self._SLIDER_MAX)
        self._zoom_slider.setFixedWidth(136)
        self._zoom_slider.setProperty("controlId", f"{self._zoom_prefix}_slider")
        self._zoom_in = make_button("+", lambda: image_label.zoom_view(True), object_name="zoomBarButton", control_id=f"{self._zoom_prefix}_in")
        self._zoom_level = make_button("", self._on_zoom_readout_clicked, object_name="zoomReadoutButton", control_id=f"{self._zoom_prefix}_readout")
        self._zoom_level.setFlat(True)

        for w in (self._zoom_100, self._zoom_fit, self._zoom_out, self._zoom_slider, self._zoom_in, self._zoom_level):
            layout.addWidget(w)
        layout.addStretch()

        self._zoom_slider.sliderMoved.connect(lambda v: self._apply_slider_value(v, interactive=True))
        self._zoom_slider.sliderReleased.connect(lambda: self._apply_slider_value(self._zoom_slider.value(), interactive=False))
        self._zoom_slider.valueChanged.connect(self._on_slider_value_changed)
        image_label.viewStateChanged.connect(self._update_controls)
        trans.languageChanged.connect(self._translate_controls)
        self.apply_theme(self._theme)
        self._translate_controls()

    def apply_theme(self, theme: str) -> None:
        self._theme = theme or "light"
        self._zoom_fit.setIcon(_make_fit_window_icon(self._theme))

    @classmethod
    def _slider_to_zoom(cls, value: int, minimum: float, maximum: float) -> float:
        if minimum <= 0.0 or maximum <= minimum:
            return minimum
        ratio = max(0.0, min(1.0, value / float(cls._SLIDER_MAX)))
        return minimum * ((maximum / minimum) ** ratio)

    @classmethod
    def _zoom_to_slider(cls, zoom: float, minimum: float, maximum: float) -> int:
        if minimum <= 0.0 or maximum <= minimum or zoom <= minimum:
            return 0
        if zoom >= maximum:
            return cls._SLIDER_MAX
        ratio = math.log(zoom / minimum) / math.log(maximum / minimum)
        return max(0, min(cls._SLIDER_MAX, int(round(ratio * cls._SLIDER_MAX))))

    def _on_zoom_100(self) -> None:
        if hasattr(self._image_label, "zoom_to_actual_pixels"):
            self._image_label.zoom_to_actual_pixels()

    def _on_zoom_fit(self) -> None:
        if hasattr(self._image_label, "zoom_to_fit"):
            self._image_label.zoom_to_fit()
        elif hasattr(self._image_label, "reset_view"):
            self._image_label.reset_view()

    def _actual_pct(self, zoom: float) -> float:
        return self._image_label.actual_zoom_percent() if hasattr(self._image_label, "actual_zoom_percent") else zoom * 100.0

    def _on_zoom_readout_clicked(self) -> None:
        zoom, _, _, available = self._image_label.view_zoom_state()
        if available:
            (self._on_zoom_fit if abs(self._actual_pct(zoom) - 100.0) <= 1.5 else self._on_zoom_100)()

    def _apply_slider_value(self, value: int, *, interactive: bool) -> None:
        _, minimum, maximum, available = self._image_label.view_zoom_state()
        if available and hasattr(self._image_label, "set_view_zoom"):
            self._image_label.set_view_zoom(self._slider_to_zoom(value, minimum, maximum), interactive=interactive, show_indicator=True)

    def _on_slider_value_changed(self, value: int) -> None:
        if not self._zoom_slider.isSliderDown():
            self._apply_slider_value(value, interactive=False)

    def _update_controls(self):
        zoom, minimum, maximum, available = self._image_label.view_zoom_state()
        self.setVisible(available)
        actual_pct = self._actual_pct(zoom)
        self._zoom_100.setEnabled(available)
        self._actual_pixels_shortcut.setEnabled(available)
        self._zoom_fit.setEnabled(available)
        self._zoom_out.setEnabled(available and zoom > minimum)
        self._zoom_in.setEnabled(available and zoom < maximum)
        self._zoom_slider.setEnabled(available and maximum > minimum)
        self._zoom_level.setEnabled(available)

        is_100 = bool(available and abs(actual_pct - 100.0) <= 1.5)
        is_fit = bool(available and abs(zoom - 1.0) <= 0.015 and not is_100)
        for widget, checked in ((self._zoom_100, is_100), (self._zoom_fit, is_fit)):
            with QSignalBlocker(widget):
                widget.setChecked(checked)
        with QSignalBlocker(self._zoom_slider):
            self._zoom_slider.setValue(self._zoom_to_slider(zoom, minimum, maximum) if available else 0)

        if available:
            pct_str = f"{actual_pct:.0f}%"
            description = trans.t(f"{self._zoom_prefix}_level").format(zoom=pct_str)
            self._zoom_level.setText(pct_str)
        else:
            description = trans.t(f"{self._zoom_prefix}_empty")
            self._zoom_level.setText("—")
        self._zoom_level.setToolTip(description)
        self._zoom_level.setAccessibleName(description)

    def _translate_controls(self):
        for button, key in (
            (self._zoom_100, "result_zoom_100"),
            (self._zoom_fit, "result_zoom_fit"),
            (self._zoom_out, f"{self._zoom_prefix}_out"),
            (self._zoom_slider, f"{self._zoom_prefix}_slider"),
            (self._zoom_in, f"{self._zoom_prefix}_in"),
        ):
            text = trans.t(key)
            button.setToolTip(text)
            button.setAccessibleName(text)
        shortcut = self._actual_pixels_shortcut.key().toString(QKeySequence.SequenceFormat.NativeText)
        self._zoom_100.setToolTip(f"{self._zoom_100.toolTip()} · {shortcut}")
        self._update_controls()


class _WipeFollowCheckBox(QCheckBox):
    def __init__(self, text):
        super().__init__()
        self.setText(text)

    def setText(self, text):
        super().setText(text)
        self.setToolTip(text)

    def minimumSizeHint(self):
        option = QStyleOptionButton()
        self.initStyleOption(option)
        option.text = ""
        return self.style().sizeFromContents(
            QStyle.ContentsType.CT_CheckBox, option, QSize(0, self.fontMetrics().height()), self
        )

    def paintEvent(self, event):
        option = QStyleOptionButton()
        self.initStyleOption(option)
        contents = self.style().subElementRect(QStyle.SubElement.SE_CheckBoxContents, option, self)
        option.text = self.fontMetrics().elidedText(
            option.text, Qt.TextElideMode.ElideRight, max(0, contents.width()), Qt.TextFlag.TextShowMnemonic.value
        )
        with QStylePainter(self) as painter:
            painter.drawControl(QStyle.ControlElement.CE_CheckBox, option)


class _WipeBar(QWidget):
    """Two-row A/B wipe controls whose signal lifetime follows the widget."""

    def __init__(self, label_a, label_b, container, toggle, left_choice, right_choice):
        super().__init__()
        self._label_a, self._label_b, self._container, self._toggle = label_a, label_b, container, toggle
        self._left_choice, self._right_choice = left_choice, right_choice
        self.setObjectName("panelControlBar")
        trans.languageChanged.connect(self.retranslate)

    def retranslate(self):
        self._label_a.setText(trans.t("wipe_side_a"))
        self._label_b.setText(trans.t("wipe_side_b"))
        self._toggle.setToolTip(wipe_tooltip())
        self._left_choice.setItemText(0, trans.t("wipe_kind_source"))
        self._right_choice.setItemText(0, trans.t("wipe_follow_selected"))
        self._right_choice.setItemData(0, trans.t("wipe_follow_selected_hint"), Qt.ItemDataRole.ToolTipRole)
        win = self._container.window()
        if getattr(win, "wipe_active", False) and hasattr(win, "_update_wipe_images"):
            from PyQt6 import sip
            QTimer.singleShot(0, lambda: None if sip.isdeleted(win) else win._update_wipe_images())


class _ExposureReferenceBadge(QLabel):
    def __init__(self, canvas):
        super().__init__(canvas)
        self._active = False
        self.setObjectName("exposureReferenceBadge")
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.setTextFormat(Qt.TextFormat.PlainText)
        canvas.viewStateChanged.connect(self._anchor)
        self.hide()

    def set_active(self, active):
        self._active = active
        text = trans.t("source_exposure_reference_badge")
        if text != self.text():
            self.setText(text)
            self.setAccessibleName(text)
        self._anchor()

    def changeEvent(self, event):  # noqa: N802
        super().changeEvent(event)
        if event.type() == QEvent.Type.FontChange and self._active:
            self._anchor()

    def _anchor(self):
        image = self.parentWidget().visible_image_rect() if self._active else QRect()
        if image.isEmpty():
            self.hide()
            return
        self.ensurePolished()
        metrics = self.fontMetrics()
        text_width = metrics.horizontalAdvance(self.text())
        padding = 2 * SPACE["sm"]
        minimum_width = min(text_width, metrics.horizontalAdvance("…")) + padding
        height = metrics.height() + 2 * SPACE["xs"]
        if image.width() < minimum_width or image.height() < height:
            self.hide()
            return
        margin = min(SPACE["sm"], (image.width() - minimum_width) // 2, image.height() - height)
        width = min(text_width + padding, image.width() - 2 * margin)
        self.setGeometry(image.right() + 1 - margin - width, image.top() + margin, width, height)
        self.show()

    def paintEvent(self, event):  # noqa: N802
        background = 255 if self.parentWidget().displayed_image_brightness(self.geometry()) >= 128 else 0
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(background, background, background, 140))
        painter.drawRoundedRect(self.rect(), RADIUS["sm"], RADIUS["sm"])
        painter.setPen(Qt.GlobalColor.black if background else Qt.GlobalColor.white)
        painter.setFont(self.font())
        text_rect = self.rect().adjusted(SPACE["sm"], 0, -SPACE["sm"], 0)
        painter.drawText(text_rect, Qt.AlignmentFlag.AlignCenter, painter.fontMetrics().elidedText(self.text(), Qt.TextElideMode.ElideRight, text_rect.width()))


def _create_panel_shell(title_key: str, hint_key: str, canvas_object_name: str, info_widget: QLabel):
    container = QWidget()
    container.setMinimumWidth(200)
    container.setObjectName("panelRoot")
    layout = make_vbox(container, margins=0, spacing=0)

    title_bar = QWidget()
    title_bar.setObjectName("panelTitleBar")
    title_bar.setMinimumHeight(26)
    title_layout = make_hbox(title_bar, margins=(SPACE["md"], 0, 6, 0), spacing=6)
    title = QLabel(trans.t(title_key))
    title.setObjectName("panelTitleText")
    title.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
    title_layout.addWidget(title)
    title_layout.addStretch()

    image_label = MagnifierLabel(trans.t(hint_key), drag_to_pan=True)
    image_label.setObjectName(canvas_object_name)
    image_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
    image_label.setWordWrap(True)
    image_label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)

    control_bar = QWidget()
    control_bar.setObjectName("panelControlBar")
    control_bar.setFixedHeight(52)
    control_bar.setVisible(False)
    control_layout = make_hbox(control_bar, margins=(12, 0, 12, 0), spacing=8)

    info_widget.setObjectName("mutedLabel")
    info_widget.setMinimumWidth(64)
    info_widget.setAlignment(Qt.AlignmentFlag.AlignCenter)

    slider = QSlider(Qt.Orientation.Horizontal)
    slider.setRange(0, 0)
    slider.setEnabled(False)

    control_layout.addWidget(info_widget)
    control_layout.addWidget(slider)
    return container, layout, title_bar, title_layout, title, image_label, control_bar, control_layout, slider


def create_source_panel() -> SourcePanel:
    from ui.context_help import register_help_target
    from ui.fusion_mask_editor import FusionMaskEditor

    info_label = QLabel("-- / --")
    info_label.setSizePolicy(QSizePolicy.Policy.Minimum, QSizePolicy.Policy.Preferred)
    container, layout, title_bar, title_layout, title, image_label, control_bar, control_layout, slider = (
        _create_panel_shell("panel_source_stack", "drag_hint", "panelCanvasHint", info_label)
    )
    image_label.setAcceptDrops(True)
    image_label.setScaledContents(False)
    image_label.setMinimumSize(100, 100)
    exposure_reference_badge = _ExposureReferenceBadge(image_label)

    align_area_btn = make_button(trans.t("btn_align_area"), checkable=True, enabled=False, tooltip=trans.t("btn_align_area_hint"), object_name="panelToggle", control_id="btn_align_area")
    clear_align_area_btn = make_button("×", tooltip=trans.t("btn_clear_align_area_hint"), object_name="panelToggle", control_id="btn_clear_align_area")
    clear_align_area_btn.setFixedWidth(26)
    clear_align_area_btn.setProperty("compactToggle", True)
    clear_align_area_btn.setVisible(False)
    show_aligned_btn = make_button(trans.t("btn_show_aligned"), checkable=True, enabled=False, tooltip=trans.t("btn_show_aligned_hint"), object_name="panelToggle", control_id="btn_show_aligned")
    fusion_mask_btn = make_button(trans.t("fusion_mask_tool"), checkable=True, enabled=False, tooltip=trans.t("fusion_mask_tool_hint"), object_name="panelToggle", control_id="btn_fusion_mask")
    fusion_mask_btn.setAccessibleName(trans.t("fusion_mask_tool"))

    for btn in (align_area_btn, clear_align_area_btn, show_aligned_btn, fusion_mask_btn):
        title_layout.addWidget(btn)

    roi_btn = make_button(trans.t("btn_roi"), checkable=True, tooltip=trans.t("btn_roi_hint"), object_name="panelToggle")
    control_layout.addWidget(roi_btn)

    sharpness_curve = SharpnessCurveWidget()
    sharpness_curve.setVisible(False)
    fusion_mask_editor = FusionMaskEditor(image_label, container)
    image_label.fusion_mask_editor = fusion_mask_editor
    zoom_bar = _ResultZoomBar(image_label, panel="source")

    for w, stretch in ((title_bar, 0), (fusion_mask_editor, 0), (image_label, 1), (zoom_bar, 0), (sharpness_curve, 0), (control_bar, 0)):
        layout.addWidget(w, stretch)

    register_help_target(fusion_mask_btn, "fusion_mask")
    register_help_target(align_area_btn, "align_area")
    register_help_target(clear_align_area_btn, "align_area")
    register_help_target(show_aligned_btn, "align_preview")
    register_help_target(image_label, "source_canvas")
    register_help_target(zoom_bar, "source_canvas")
    register_help_target(control_bar, "source_canvas")
    register_help_target(sharpness_curve, "sharpness_curve")

    return SourcePanel(
        widget=container, title=title, image_label=image_label,
        exposure_reference_badge=exposure_reference_badge, control_bar=control_bar,
        slider=slider, info_label=info_label, roi_btn=roi_btn, sharpness_curve=sharpness_curve,
        show_aligned_btn=show_aligned_btn, align_area_btn=align_area_btn,
        clear_align_area_btn=clear_align_area_btn, fusion_mask_btn=fusion_mask_btn,
        fusion_mask_editor=fusion_mask_editor,
    )


def create_result_panel() -> ResultPanel:
    from ui.context_help import register_help_target
    from ui.right_panel import ElidingLabel

    info_label = ElidingLabel("")
    container, layout, title_bar, title_layout, title, image_label, control_bar, _ctrl_layout, slider = (
        _create_panel_shell("panel_output", "result_hint", "panelCanvas", info_label)
    )
    image_label.right_drag_pan_enabled = False
    image_label.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)

    wipe_btn = make_button(trans.t("btn_wipe"), checkable=True, tooltip=wipe_tooltip(), object_name="panelToggle")
    title_layout.addWidget(wipe_btn)
    wipe_widget = WipeCompareWidget()

    def _make_wipe_group(label_key: str, follow_key: str):
        side_label = QLabel(trans.t(label_key))
        side_label.setObjectName("mutedLabel")
        follow_chk = _WipeFollowCheckBox(trans.t(follow_key))
        follow_chk.setChecked(True)
        frame_slider = QSlider(Qt.Orientation.Horizontal)
        frame_slider.setRange(0, 0)
        frame_slider.setEnabled(False)
        frame_slider.setMinimumWidth(60)
        index_label = ElidingLabel("-")
        index_label.setObjectName("mutedLabel")
        index_label.setMinimumWidth(36)
        index_label.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        return follow_chk, frame_slider, index_label, side_label

    chk_follow_left, slider_wipe_left, lbl_left_idx, label_a = _make_wipe_group("wipe_side_a", "wipe_follow_source")
    label_b = QLabel(trans.t("wipe_side_b"))
    label_b.setObjectName("mutedLabel")

    def _make_wipe_choice(object_name: str, first_key: str) -> QComboBox:
        # One fixed first entry; the main window lists every output after it by name.
        combo = QComboBox()
        combo.setObjectName(object_name)
        combo.setProperty("controlId", object_name)
        combo.addItem(trans.t(first_key))
        combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        combo.setMinimumContentsLength(9)
        combo.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        combo.view().setTextElideMode(Qt.TextElideMode.ElideMiddle)
        return combo

    combo_left = _make_wipe_choice("wipeLeftChoice", "wipe_kind_source")
    combo_right = _make_wipe_choice("wipeRightChoice", "wipe_follow_selected")
    combo_right.setItemData(0, trans.t("wipe_follow_selected_hint"), Qt.ItemDataRole.ToolTipRole)

    wipe_bar = _WipeBar(label_a, label_b, container, wipe_btn, combo_left, combo_right)
    wipe_bar_layout = make_vbox(wipe_bar, margins=(8, 4, 8, 4), spacing=2)
    for widgets in ((label_a, combo_left, chk_follow_left, slider_wipe_left, lbl_left_idx), (label_b, combo_right)):
        row = make_hbox(margins=0, spacing=6)
        for widget in widgets:
            row.addWidget(widget, 1 if isinstance(widget, QSlider) else 0)
        wipe_bar_layout.addLayout(row)
    wipe_bar.setVisible(False)

    wipe_page = QWidget()
    wipe_page_layout = make_vbox(wipe_page, margins=0, spacing=0)
    wipe_page_layout.addWidget(wipe_widget, 1)
    wipe_page_layout.addWidget(wipe_bar)

    zoom_bar = _ResultZoomBar(image_label)
    result_page = QWidget()
    result_page_layout = make_vbox(result_page, margins=0, spacing=0)
    result_page_layout.addWidget(image_label, 1)
    result_page_layout.addWidget(zoom_bar)
    result_page_layout.addWidget(control_bar)

    view_stack = QStackedWidget()
    live_preview_page = _LiveFusionPreviewPage()
    for page in (result_page, wipe_page, live_preview_page):
        view_stack.addWidget(page)

    layout.addWidget(title_bar)
    layout.addWidget(view_stack, 1)

    register_help_target(wipe_btn, "wipe_compare")
    register_help_target(wipe_widget, "wipe_compare")
    register_help_target(wipe_bar, "wipe_compare")
    register_help_target(image_label, "result_canvas")
    register_help_target(zoom_bar, "result_canvas")

    return ResultPanel(
        widget=container, title=title, image_label=image_label, control_bar=control_bar,
        slider=slider, info_label=info_label, view_stack=view_stack,
        live_preview_page=live_preview_page, wipe_widget=wipe_widget, wipe_bar=wipe_bar,
        btn_wipe=wipe_btn, chk_wipe_follow_left=chk_follow_left,
        slider_wipe_left=slider_wipe_left, lbl_wipe_left_index=lbl_left_idx,
        combo_wipe_left=combo_left, combo_wipe_right=combo_right,
    )
