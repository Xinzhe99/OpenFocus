"""Interactive step-by-step spotlight onboarding tour over the real MainWindow."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional

from PyQt6 import sip
from PyQt6.QtCore import QEasingCurve, QEvent, QObject, QPoint, QRect, QRectF, Qt, QTimer, QVariantAnimation
from PyQt6.QtGui import QColor, QPainter, QPainterPath, QPen, QRegion
from PyQt6.QtWidgets import (
    QAbstractButton,
    QAbstractItemView,
    QAbstractSlider,
    QAbstractSpinBox,
    QApplication,
    QComboBox,
    QFrame,
    QGraphicsDropShadowEffect,
    QLabel,
    QLineEdit,
    QPlainTextEdit,
    QTextEdit,
    QWidget,
)

from locales import trans
from ui._qt_builders import make_button, make_hbox, make_vbox
import ui.styles as styles
from utils.design_tokens import RADIUS, SPACE, WEIGHT, palette


@dataclass(frozen=True)
class TourStep:
    """Metadata and target resolver for one guided-tour step."""

    key: str
    title_key: str
    body_key: str
    hint_key: str
    done_key: Optional[str]
    target_resolver: Callable[[QWidget], Optional[QRect]]
    allow_click_through: bool = True
    action_label_key: Optional[str] = None
    action_callback: Optional[Callable[["OnboardingTour"], None]] = None
    shortcuts_key: Optional[str] = None


def _mapped_rect(window: QWidget, widget: Optional[QWidget], *, clamp_to: Optional[QWidget] = None) -> Optional[QRect]:
    if widget is None or sip.isdeleted(widget) or not widget.isVisible():
        return None
    rect = QRect(widget.mapTo(window, QPoint(0, 0)), widget.size())
    if clamp_to is not None and not sip.isdeleted(clamp_to) and clamp_to.isVisible():
        rect = rect.intersected(QRect(clamp_to.mapTo(window, QPoint(0, 0)), clamp_to.size()))
    rect = rect.intersected(window.rect().adjusted(4, 24, -4, -4))
    return rect if rect.width() >= 16 and rect.height() >= 16 else None


def _resolve_source_target(window: QWidget) -> Optional[QRect]:
    fs = getattr(window, "_studio_filmstrip", None)
    if fs is not None and not sip.isdeleted(fs):
        file_list = getattr(window, "file_list", None)
        if file_list is not None and not sip.isdeleted(file_list) and file_list.count() > 0:
            if fs.strip.count() != file_list.count():
                fs.rebuild_from_source()
            if not fs.isVisible() or fs.maximumHeight() < 60 or fs.height() < 60:
                fs.set_expanded(True, animate=False)
                for w in (window.centralWidget(), fs.parentWidget(), fs):
                    if w is not None and not sip.isdeleted(w) and w.layout() is not None:
                        w.layout().activate()
    filmstrip = _mapped_rect(window, fs)
    ctrl = _mapped_rect(window, getattr(window, "source_control_bar", None))
    if filmstrip and ctrl:
        return filmstrip.united(ctrl)
    return filmstrip or ctrl or _mapped_rect(window, getattr(window, "lbl_source_img", None))


def _resolve_algorithms_target(window: QWidget) -> Optional[QRect]:
    if (rpc := getattr(window, "right_panel_components", None)) is None:
        return None
    if (tabs := getattr(rpc, "inspector_tabs", None)) is not None and not sip.isdeleted(tabs) and tabs.current_index() != 0:
        tabs.set_current_index(0, animate=False, emit=True)
    scroll = getattr(rpc, "config_scroll", None)
    viewport = scroll.viewport() if scroll is not None else None
    reg_rect = _mapped_rect(window, getattr(rpc, "registration_group", None), clamp_to=viewport)
    method_rect = _mapped_rect(window, getattr(rpc, "method_group", None), clamp_to=viewport)
    return reg_rect.united(method_rect) if (reg_rect and method_rect) else (method_rect or reg_rect)


def _resolve_render_target(window: QWidget) -> Optional[QRect]:
    return _mapped_rect(window, getattr(window, "btn_render", None))


def _has_compare_output(window: QWidget) -> bool:
    return (
        getattr(window, "fusion_result", None) is not None
        or bool(getattr(window, "fusion_results", None))
        or bool(getattr(window, "registration_results", None))
    )


def _resolve_compare_target(window: QWidget) -> Optional[QRect]:
    if not _has_compare_output(window) or getattr(window, "roi_mode_active", False):
        return None
    if getattr(window, "wipe_active", False):
        if (canvas := _mapped_rect(window, getattr(window, "wipe_widget", None))) is not None:
            return canvas
    btn_rect = _mapped_rect(window, getattr(window, "btn_wipe", None))
    if btn_rect is not None:
        return btn_rect
    header = getattr(window, "_workspace_header", None)
    return _mapped_rect(window, getattr(header, "mode_switcher", None)) if header is not None else None


def _resolve_output_target(window: QWidget) -> Optional[QRect]:
    rpc = getattr(window, "right_panel_components", None)
    if rpc is not None and (tabs := getattr(rpc, "inspector_tabs", None)) is not None and not sip.isdeleted(tabs):
        if tabs.current_index() != 2:
            tabs.set_current_index(2, animate=False, emit=True)
    out_list = getattr(window, "output_list", None)
    return _mapped_rect(window, out_list.parentWidget() or out_list) if (out_list is not None and not sip.isdeleted(out_list)) else None


def _try_render_action(tour: "OnboardingTour") -> None:
    window = tour.window
    if getattr(window, "_shutting_down", False) or tour._is_rendering():
        return
    if not getattr(window, "raw_images", None):
        if getattr(getattr(window, "source_manager", None), "_load_worker", None) is None and callable(load_demo := getattr(window, "load_demo_stack", None)):
            load_demo()
        return
    btn = getattr(window, "btn_render", None)
    if btn is not None and not sip.isdeleted(btn) and btn.isEnabled():
        btn.click()


def _try_toggle_wipe_action(tour: "OnboardingTour") -> None:
    if tour.is_active and _has_compare_output(tour.window):
        btn = getattr(tour.window, "btn_wipe", None)
        if btn is not None and not sip.isdeleted(btn) and btn.isEnabled():
            btn.click()


class _SpotlightBackdrop(QWidget):
    """Full-window dimmed overlay with click-through spotlight hole and smooth pulse halo."""

    def __init__(self, parent: QWidget):
        super().__init__(parent)
        self._target_rects: tuple[QRect, ...] = ()
        self._card_rect: Optional[QRect] = None
        self._theme = "dark"
        self._pulse = 0.0
        self.setObjectName("onboardingSpotlightBackdrop")
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)

        self._pulse_anim = QVariantAnimation(self)
        self._pulse_anim.setDuration(1500)
        self._pulse_anim.setStartValue(0.0)
        self._pulse_anim.setEndValue(1.0)
        self._pulse_anim.setLoopCount(-1)
        self._pulse_anim.valueChanged.connect(self._on_pulse)

    def _on_pulse(self, val) -> None:
        self._pulse = float(val)
        self.update()

    def hideEvent(self, event) -> None:  # noqa: N802
        self._pulse_anim.stop()
        super().hideEvent(event)

    def set_geometry_state(self, *, theme: str, target_rects: tuple[QRect, ...], interaction_rects: tuple[QRect, ...],
                           card_rect: Optional[QRect], allow_click_through: bool) -> None:
        self._theme = theme
        self._target_rects = target_rects
        self._card_rect = QRect(card_rect) if card_rect is not None else None
        if target_rects and self.isVisible():
            if self._pulse_anim.state() != QVariantAnimation.State.Running:
                self._pulse_anim.start()
        else:
            self._pulse_anim.stop()
        if allow_click_through and interaction_rects:
            mask = QRegion(self.rect())
            for rect in interaction_rects:
                mask = mask.subtracted(QRegion(rect.adjusted(-4, -4, 4, 4)))
            self.setMask(mask)
        else:
            self.clearMask()
        self.update()

    def mousePressEvent(self, event):  # noqa: N802
        event.accept()

    def wheelEvent(self, event):  # noqa: N802
        event.accept()

    def paintEvent(self, _event):  # noqa: N802
        import math
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        scrim = QColor(15, 23, 42, 118) if self._theme == "light" else QColor(0, 0, 0, 154)
        accent = QColor(palette(self._theme)["accent"])

        full_path = QPainterPath()
        full_path.addRect(QRectF(self.rect()))
        holes: list[QRectF] = []
        radius = float(RADIUS["md"])
        for rect in self._target_rects:
            hole = QRectF(rect.adjusted(-6, -6, 6, 6))
            holes.append(hole)
            hp = QPainterPath()
            hp.addRoundedRect(hole, radius, radius)
            full_path = full_path.subtracted(hp)
        painter.fillPath(full_path, scrim)
        wave = 0.5 - 0.5 * math.cos(self._pulse * 2.0 * math.pi)
        ring, halo = QColor(accent), QColor(accent)
        ring.setAlpha(240)
        halo.setAlpha(int(55 + 65 * wave))
        spread = 2.0 + 3.5 * wave
        for hole in holes:
            painter.setPen(QPen(halo, 3.0))
            painter.drawRoundedRect(hole.adjusted(-spread, -spread, spread, spread), radius + spread, radius + spread)
            painter.setPen(QPen(ring, 2.0))
            painter.drawRoundedRect(hole, radius, radius)

        if holes and self._card_rect is not None and not self._card_rect.isEmpty():
            self._paint_connector(painter, QRectF(self._card_rect), holes[0], ring)

    @staticmethod
    def _paint_connector(painter: QPainter, card: QRectF, hole: QRectF, color: QColor) -> None:
        if card.right() < hole.left() - 6:
            p1, p2 = QPoint(int(card.right()) + 2, int(hole.center().y())), QPoint(int(hole.left()) - 6, int(hole.center().y()))
        elif card.left() > hole.right() + 6:
            p1, p2 = QPoint(int(card.left()) - 2, int(hole.center().y())), QPoint(int(hole.right()) + 6, int(hole.center().y()))
        elif card.bottom() < hole.top() - 6:
            p1, p2 = QPoint(int(hole.center().x()), int(card.bottom()) + 2), QPoint(int(hole.center().x()), int(hole.top()) - 6)
        elif card.top() > hole.bottom() + 6:
            p1, p2 = QPoint(int(hole.center().x()), int(card.top()) - 2), QPoint(int(hole.center().x()), int(hole.bottom()) + 6)
        else:
            return
        painter.setPen(QPen(color, 2.0))
        painter.drawLine(p1, p2)
        painter.setBrush(color)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.drawEllipse(p2, 4, 4)


class _CoachCard(QFrame):
    """Floating themed guidance card anchored beside the spotlighted control."""

    def __init__(self, parent: QWidget, tour: "OnboardingTour"):
        super().__init__(parent)
        self._tour, self._theme = tour, "dark"
        self.setObjectName("onboardingCoachCard")
        self.setFixedWidth(364)
        shadow = QGraphicsDropShadowEffect(self)
        shadow.setBlurRadius(32)
        shadow.setOffset(0, 10)
        shadow.setColor(QColor(15, 23, 42, 48))
        self._shadow = shadow
        self.setGraphicsEffect(shadow)

        root = make_vbox(self, margins=(SPACE["lg"], SPACE["md"], SPACE["lg"], SPACE["md"]), spacing=SPACE["sm"] + 2)
        top_row = make_hbox(margins=0, spacing=SPACE["sm"])
        self.lbl_badge = QLabel()
        self.lbl_badge.setObjectName("onboardingStepBadge")
        top_row.addWidget(self.lbl_badge)
        top_row.addStretch()

        self._dots: list[QFrame] = []
        self._dots_layout = make_hbox(margins=0, spacing=4)
        top_row.addLayout(self._dots_layout)

        self.btn_close = make_button("×", self._tour.stop, object_name="onboardingCloseBtn")
        self.btn_close.setFixedSize(22, 22)
        self.btn_close.setCursor(Qt.CursorShape.PointingHandCursor)
        top_row.addWidget(self.btn_close)
        root.addLayout(top_row)

        for attr, obj_name, visible in (
            ("lbl_title", "onboardingTitle", True), ("lbl_body", "onboardingBody", True),
            ("lbl_shortcuts", "onboardingShortcuts", False), ("lbl_status", "onboardingHintPill", True),
        ):
            lbl = QLabel()
            lbl.setObjectName(obj_name)
            lbl.setWordWrap(True)
            if not visible:
                lbl.hide()
            root.addWidget(lbl)
            setattr(self, attr, lbl)

        self.btn_action = make_button("", self._tour.trigger_step_action, object_name="secondaryButton")
        self.btn_action.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_action.hide()
        root.addWidget(self.btn_action, alignment=Qt.AlignmentFlag.AlignLeft)

        footer = make_hbox(margins=0, spacing=SPACE["sm"])
        self.btn_skip = make_button("", self._tour.stop, object_name="onboardingSkipBtn")
        self.btn_prev = make_button("", self._tour.prev_step, object_name="secondaryButton")
        self.btn_next = make_button("", self._tour.next_step, object_name="primaryButton")
        for btn in (self.btn_skip, self.btn_prev, self.btn_next):
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
        footer.addWidget(self.btn_skip)
        footer.addStretch()
        footer.addWidget(self.btn_prev)
        footer.addWidget(self.btn_next)
        root.addLayout(footer)

    def set_step_count(self, total: int) -> None:
        while self._dots:
            dot = self._dots.pop()
            self._dots_layout.removeWidget(dot)
            dot.deleteLater()
        for _ in range(total):
            dot = QFrame()
            dot.setFixedSize(6, 6)
            self._dots_layout.addWidget(dot)
            self._dots.append(dot)

    def apply_step(self, *, index: int, total: int, title: str, body: str, status_text: str,
                   completed: bool, busy: bool, action_label: Optional[str], shortcuts_text: Optional[str], theme: str) -> None:
        self._theme = theme
        self.lbl_badge.setText(trans.t("tour_step_counter").format(current=index + 1, total=total))
        self.lbl_title.setText(title)
        self.lbl_body.setText(body)
        self.lbl_shortcuts.setText(shortcuts_text or "")
        self.lbl_shortcuts.setVisible(bool(shortcuts_text))
        self.lbl_status.setText(status_text)
        if action_label and not completed and not busy:
            self.btn_action.setText(action_label)
            self.btn_action.show()
        else:
            self.btn_action.hide()
        self.btn_skip.setText(trans.t("tour_btn_skip"))
        self.btn_skip.setVisible(index < total - 1)
        self.btn_prev.setText(trans.t("tour_btn_prev"))
        self.btn_prev.setVisible(index > 0)
        self.btn_next.setText(trans.t("tour_btn_finish") if index == total - 1 else trans.t("tour_btn_next"))
        self._apply_styles(index=index, completed=completed)
        self.adjustSize()

    def _apply_styles(self, *, index: int, completed: bool) -> None:
        t = palette(self._theme)
        self._shadow.setColor(QColor(15, 23, 42, 42) if self._theme == "light" else QColor(0, 0, 0, 155))
        status_bg = t["successSoft"] if completed else t["accentSoft"]
        status_fg = t["success"] if completed else t["accentSoftText"]
        self.setStyleSheet(styles._rules([
            ("QFrame#onboardingCoachCard", f"background-color: {t['surface']}; border: 1px solid {t['borderStrong']}; border-radius: {RADIUS['lg']}px;"),
            ("QLabel#onboardingStepBadge", f"background-color: {t['accentSoft']}; color: {t['accentSoftText']}; border-radius: {RADIUS['xs']}px; padding: 2px 8px; font-weight: {WEIGHT['semibold']}; font-size: 8.5pt;"),
            ("QLabel#onboardingTitle", f"color: {t['text']}; font-size: 12pt; font-weight: {WEIGHT['bold']};"),
            ("QLabel#onboardingBody", f"color: {t['textMuted']}; font-size: 9.5pt;"),
            ("QLabel#onboardingShortcuts", f"background-color: {t['surfaceSunken']}; color: {t['text']}; border: 1px solid {t['border']}; border-radius: {RADIUS['sm']}px; padding: 8px 10px; font-size: 8.5pt;"),
            ("QLabel#onboardingHintPill", f"background-color: {status_bg}; color: {status_fg}; border-radius: {RADIUS['sm']}px; padding: 6px 10px; font-size: 8.5pt; font-weight: {WEIGHT['semibold']};"),
            ("QPushButton#onboardingCloseBtn", f"background: transparent; color: {t['textMuted']}; border: none; border-radius: 11px; font-size: 12pt; font-weight: {WEIGHT['semibold']}; padding: 0; min-height: 22px; max-height: 22px;"),
            ("QPushButton#onboardingCloseBtn:hover", f"background-color: {t['surfaceHover']}; color: {t['text']};"),
            ("QPushButton#onboardingSkipBtn", f"background: transparent; color: {t['textMuted']}; border: none; padding: 0px 8px; min-height: 30px;"),
            ("QPushButton#onboardingSkipBtn:hover", f"color: {t['text']};"),
        ]))
        for i, dot in enumerate(self._dots):
            dot.setFixedSize(16 if i == index else 6, 6)
            dot_color = t["accent"] if i == index else (t["success"] if i < index else t["borderStrong"])
            dot.setStyleSheet(f"background-color: {dot_color}; border-radius: 3px; border: none;")


_STEP_SPECS = (
    ("source_browse", "tour_step1_title", "tour_step1_body", "tour_step1_hint", "tour_step1_done", _resolve_source_target, True, None, None, None),
    ("algorithms", "tour_step2_title", "tour_step2_body", "tour_step2_hint", "tour_step2_done", _resolve_algorithms_target, True, None, None, None),
    ("render", "tour_step3_title", "tour_step3_body", "tour_step3_hint", "tour_step3_done", _resolve_render_target, True, "tour_btn_try_render", _try_render_action, None),
    ("compare", "tour_step4_title", "tour_step4_body", "tour_step4_hint", "tour_step4_done", _resolve_compare_target, True, "tour_btn_try_compare", _try_toggle_wipe_action, None),
    ("outputs_tools", "tour_step5_title", "tour_step5_body", "tour_step5_hint", None, _resolve_output_target, True, None, None, None),
    ("complete", "tour_step6_title", "tour_step6_body", "tour_step6_hint", None, lambda _w: None, False, None, None, "tour_step6_shortcuts"),
)


class OnboardingTour(QObject):
    """Drives the multi-step interactive guided tour attached to MainWindow."""

    def __init__(self, window: QWidget):
        super().__init__(window)
        self.window = window
        self.steps = self._build_steps()
        self._index, self._active, self._completed_keys = 0, False, set()
        self._backdrop: Optional[_SpotlightBackdrop] = None
        self._card: Optional[_CoachCard] = None
        self._connections: list[tuple[object, object]] = []
        self._ui_timer = QTimer(self, singleShot=True)
        self._ui_timer.timeout.connect(self._sync_ui)
        self._geometry_timer = QTimer(self, singleShot=True)
        self._geometry_timer.timeout.connect(self._sync_geometry)
        self._auto_advance_timer = QTimer(self, singleShot=True)
        self._auto_advance_timer.timeout.connect(self._advance_after_render)

    @property
    def is_active(self) -> bool:
        return self._active

    @property
    def current_index(self) -> int:
        return self._index

    @property
    def card(self) -> Optional[_CoachCard]:
        return self._card

    @property
    def backdrop(self) -> Optional[_SpotlightBackdrop]:
        return self._backdrop

    @staticmethod
    def _build_steps() -> list[TourStep]:
        return [TourStep(*spec) for spec in _STEP_SPECS]

    def start(self, step_index: int = 0) -> None:
        if getattr(self.window, "_shutting_down", False) or sip.isdeleted(self.window):
            return
        self.stop()
        self._completed_keys.clear()
        self._active = True
        self._index = max(0, min(step_index, len(self.steps) - 1))
        self._backdrop = _SpotlightBackdrop(self.window)
        self._card = _CoachCard(self.window, self)
        self._card.set_step_count(len(self.steps))
        QApplication.instance().installEventFilter(self)
        self._connect_signals()
        for w in (self._backdrop, self._card):
            w.show()
            w.raise_()
        self._sync_ui()

    @staticmethod
    def _dispose_widget(widget: Optional[QWidget]) -> None:
        if widget is not None:
            try:
                widget.hide()
                widget.deleteLater()
            except RuntimeError:
                pass

    def stop(self) -> None:
        self._active = False
        for timer in (self._ui_timer, self._geometry_timer, self._auto_advance_timer):
            timer.stop()
        for signal, slot in self._connections:
            try:
                signal.disconnect(slot)
            except (TypeError, RuntimeError):
                pass
        self._connections.clear()
        if (app := QApplication.instance()) is not None:
            app.removeEventFilter(self)
        self._dispose_widget(self._card)
        self._dispose_widget(self._backdrop)
        self._card, self._backdrop = None, None

    def next_step(self) -> None:
        if self._active:
            self.stop() if self._index + 1 >= len(self.steps) else self.go_to(self._index + 1)

    def prev_step(self) -> None:
        if self._active and self._index > 0:
            self.go_to(self._index - 1)

    def go_to(self, index: int) -> None:
        if not self._active:
            return
        index = max(0, min(index, len(self.steps) - 1))
        if index == self._index:
            return
        self._index = index
        self._auto_advance_timer.stop()
        if self.steps[self._index].key == "render":
            self._completed_keys.discard("render")
        self._sync_ui()

    def trigger_step_action(self) -> None:
        if (
            self._active and not self._card.btn_action.isHidden()
            and QApplication.activeModalWidget() is None and QApplication.activePopupWidget() is None
            and (cb := self.steps[self._index].action_callback) is not None
        ):
            cb(self)

    def reapply_theme(self) -> None:
        self._sync_ui()

    def retranslate(self) -> None:
        self._sync_ui()

    def _current_theme(self) -> str:
        return getattr(self.window, "ui_theme", "dark") or "dark"

    def _connect(self, obj: object, attr: str, slot: Callable) -> None:
        if (signal := getattr(obj, attr, None)) is not None:
            signal.connect(slot)
            self._connections.append((signal, slot))

    def _connect_signals(self) -> None:
        filmstrip = getattr(self.window, "_studio_filmstrip", None)
        for obj, attr, slot in (
            (getattr(self.window, "stack_slider", None), "actionTriggered", self._on_slider_moved),
            (getattr(filmstrip, "strip", None), "currentRowChanged", self._on_slider_moved),
            (getattr(self.window, "combo_fusion", None), "currentIndexChanged", self._on_algorithm_changed),
            (getattr(self.window, "combo_align", None), "currentIndexChanged", self._on_algorithm_changed),
            (getattr(self.window, "btn_render", None), "clicked", self._queue_ui_sync),
            (getattr(self.window, "btn_wipe", None), "toggled", self._queue_ui_sync),
        ):
            self._connect(obj, attr, slot)
        for list_attr in ("file_list", "output_list"):
            view = getattr(self.window, list_attr, None)
            if view is not None and not sip.isdeleted(view):
                for sig_name in ("modelReset", "rowsInserted", "rowsRemoved"):
                    self._connect(view.model(), sig_name, self._queue_ui_sync)
        if (signals := getattr(getattr(self.window, "render_manager", None), "signals", None)) is not None:
            self._connect(signals, "render_started", self._on_render_started)
            self._connect(signals, "render_finished", self._on_render_finished)

    def _on_render_started(self) -> None:
        if not self._active:
            return
        if self.steps[self._index].key == "render":
            self._auto_advance_timer.stop()
            self._completed_keys.discard("render")
        self._queue_ui_sync()

    def _on_render_finished(self, produced_output: bool) -> None:
        if not self._active:
            return
        if self.steps[self._index].key == "render":
            if produced_output:
                self._completed_keys.add("render")
                self._auto_advance_timer.start(350)
            else:
                self._auto_advance_timer.stop()
                self._completed_keys.discard("render")
        self._queue_ui_sync()

    def _on_slider_moved(self, *_args) -> None:
        if self._active and self.steps[self._index].key == "source_browse":
            self._completed_keys.add("source_browse")
            self._sync_ui()

    def _on_algorithm_changed(self, *_args) -> None:
        if self._active and self.steps[self._index].key == "algorithms":
            self._completed_keys.add("algorithms")
            self._sync_ui()

    def _queue_ui_sync(self, *_args) -> None:
        if self._active and not self._ui_timer.isActive():
            self._ui_timer.start(0)

    def _is_rendering(self) -> bool:
        return bool(getattr(getattr(self.window, "render_manager", None), "_render_active", False))

    def _advance_after_render(self) -> None:
        if self._active and self.steps[self._index].key == "render" and not self._is_rendering() and _has_compare_output(self.window):
            self.next_step()

    def eventFilter(self, watched, event):  # noqa: N802
        if not self._active or not isinstance(watched, QWidget):
            return False
        etype = event.type()
        if etype not in (
            QEvent.Type.ShowToParent, QEvent.Type.HideToParent, QEvent.Type.Show, QEvent.Type.Hide,
            QEvent.Type.Resize, QEvent.Type.Move, QEvent.Type.LayoutRequest,
            QEvent.Type.EnabledChange, QEvent.Type.ShortcutOverride, QEvent.Type.KeyPress,
        ) or watched.window() is not self.window:
            return False

        if etype in (QEvent.Type.ShowToParent, QEvent.Type.HideToParent):
            if watched is getattr(getattr(self.window, "source_manager", None), "_load_progress_bar", None):
                self._queue_ui_sync()
        elif etype == QEvent.Type.EnabledChange:
            if watched in (getattr(self.window, "btn_render", None), getattr(self.window, "btn_wipe", None)):
                self._queue_ui_sync()

        if etype in (QEvent.Type.Resize, QEvent.Type.Move, QEvent.Type.LayoutRequest, QEvent.Type.Show, QEvent.Type.Hide):
            if watched not in (self._backdrop, self._card) and not self._card.isAncestorOf(watched) and not self._geometry_timer.isActive():
                self._geometry_timer.start(0)
        elif etype in (QEvent.Type.ShortcutOverride, QEvent.Type.KeyPress):
            if QApplication.activeModalWidget() is not None or QApplication.activePopupWidget() is not None:
                return False
            key = event.key()
            if key == Qt.Key.Key_Escape:
                if etype == QEvent.Type.KeyPress:
                    self.stop()
                event.accept()
                return True
            if key not in (Qt.Key.Key_Right, Qt.Key.Key_Left) or event.modifiers() != Qt.KeyboardModifier.NoModifier:
                return False
            focus = self.window.focusWidget()
            if focus is not None and not self._card.isAncestorOf(focus):
                while focus is not None:
                    if isinstance(focus, (QLineEdit, QTextEdit, QPlainTextEdit, QComboBox, QAbstractSpinBox, QAbstractSlider, QAbstractItemView, QAbstractButton)):
                        return False
                    focus = focus.parentWidget()
            if etype == QEvent.Type.KeyPress:
                self.next_step() if key == Qt.Key.Key_Right else self.prev_step()
            event.accept()
            return True
        return False

    def _sync_ui(self) -> None:
        if not self._active or self._card is None or self._backdrop is None:
            return
        step = self.steps[self._index]
        busy = step.key == "render" and self._is_rendering()
        compare_ready = step.key == "compare" and _has_compare_output(self.window)
        if step.key == "render" and "render" in self._completed_keys and not _has_compare_output(self.window):
            self._completed_keys.discard("render")
            self._auto_advance_timer.stop()
        if step.key == "compare":
            self._completed_keys.add("compare") if (compare_ready and getattr(self.window, "wipe_active", False)) else self._completed_keys.discard("compare")
        completed = step.key in self._completed_keys
        render = getattr(self.window, "btn_render", None)
        has_frames = bool(getattr(self.window, "raw_images", None))
        loading_demo = step.key == "render" and not has_frames and getattr(getattr(self.window, "source_manager", None), "_load_worker", None) is not None
        render_locked = step.key == "render" and has_frames and (render is None or not render.isEnabled())

        if busy:
            status_text = trans.t("tour_rendering_wait")
        elif loading_demo:
            status_text = trans.t("msg_loading_stack")
        elif render_locked and render is not None and render.toolTip():
            status_text = render.toolTip()
        elif step.key == "compare" and not compare_ready:
            status_text = trans.t("wipe_need_result")
        elif completed and step.done_key:
            status_text = trans.t(step.done_key)
        else:
            status_text = trans.t(step.hint_key)

        action_label = None
        if step.key == "render":
            if not has_frames and not loading_demo and callable(getattr(self.window, "load_demo_stack", None)):
                action_label = trans.t("tour_btn_load_demo")
            elif has_frames and not render_locked:
                action_label = trans.t(step.action_label_key)
        elif compare_ready:
            wipe = getattr(self.window, "btn_wipe", None)
            if wipe is not None and wipe.isEnabled() and not getattr(self.window, "roi_mode_active", False):
                action_label = trans.t(step.action_label_key)

        self._card.apply_step(
            index=self._index, total=len(self.steps), title=trans.t(step.title_key), body=trans.t(step.body_key),
            status_text=status_text, completed=completed, busy=busy, action_label=action_label,
            shortcuts_text=trans.t(step.shortcuts_key) if step.shortcuts_key else None, theme=self._current_theme(),
        )
        self._sync_geometry()

    def _sync_geometry(self) -> None:
        if not self._active or self._backdrop is None or self._card is None or sip.isdeleted(self.window) or sip.isdeleted(self._backdrop) or sip.isdeleted(self._card):
            return
        wrect = self.window.rect()
        card_width = min(max(1, wrect.width() - 32), max(364, self._card.minimumSizeHint().width()))
        if self._card.width() != card_width:
            self._card.setFixedWidth(card_width)
            self._card.adjustSize()
        self._backdrop.setGeometry(wrect)
        step = self.steps[self._index]
        target_rect = step.target_resolver(self.window)
        target_center = target_rect.center() if target_rect is not None else None
        target_rects = (target_rect,) if target_rect is not None else ()
        if step.key == "compare" and getattr(self.window, "wipe_active", False):
            for name in ("btn_wipe", "wipe_bar"):
                if (rect := _mapped_rect(self.window, getattr(self.window, name, None))) is not None and rect not in target_rects:
                    target_rects += (rect,)
                    target_rect = target_rect.united(rect) if target_rect is not None else rect
        self._card.move(self._choose_card_pos(wrect, target_rect, self._card.size(), target_center))
        if self._is_rendering():
            self._backdrop.hide()
        else:
            interaction_rects = target_rects
            if step.key == "algorithms" and (scroll_rect := _mapped_rect(self.window, getattr(getattr(self.window, "right_panel_components", None), "config_scroll", None))) is not None:
                interaction_rects = (scroll_rect,)
            if not self._backdrop.isVisible():
                self._backdrop.show()
            self._backdrop.set_geometry_state(
                theme=self._current_theme(), target_rects=target_rects, interaction_rects=interaction_rects,
                card_rect=self._card.geometry(), allow_click_through=step.allow_click_through,
            )
            self._backdrop.raise_()
        self._card.raise_()

    @staticmethod
    def _choose_card_pos(window_rect: QRect, target_rect: Optional[QRect], card_size, target_center: Optional[QPoint] = None) -> QPoint:
        cw, ch = card_size.width(), card_size.height()
        bounds = window_rect.adjusted(16, 38, -16, -16)
        centered = QPoint(bounds.left() + max(0, (bounds.width() - cw) // 2), bounds.top() + max(0, (bounds.height() - ch) // 2))
        if target_rect is None or target_rect.isEmpty():
            return centered

        gap, cy, cx = 18, target_rect.center().y() - ch // 2, target_rect.center().x() - cw // 2
        candidates = (
            QPoint(target_rect.left() - cw - gap, cy), QPoint(target_rect.right() + gap, cy),
            QPoint(cx, target_rect.bottom() + gap), QPoint(cx, target_rect.top() - ch - gap),
        )
        clamp = lambda pt: QPoint(
            max(bounds.left(), min(pt.x(), max(bounds.left(), bounds.right() - cw + 1))),
            max(bounds.top(), min(pt.y(), max(bounds.top(), bounds.bottom() - ch + 1))),
        )
        hole = target_rect.adjusted(-10, -10, 10, 10)
        best_pt, best_score = None, None
        for cand in candidates:
            pt = clamp(cand)
            rect = QRect(pt.x(), pt.y(), cw, ch)
            inter = rect.intersected(hole)
            overlap = inter.width() * inter.height() if not inter.isEmpty() else 0
            if overlap == 0:
                return pt
            score = (target_center is not None and rect.contains(target_center), overlap)
            if best_score is None or score < best_score:
                best_score, best_pt = score, pt
        return best_pt or clamp(centered)
