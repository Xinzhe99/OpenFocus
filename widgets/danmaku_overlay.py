"""Floating danmaku overlay, interactive vote/report popover, and quick composer.

Displays ONLY top-level danmaku comments (``not comment.is_reply`` and no
``parent_id``) floating across the showcase canvas. Author replies never float
as danmaku and are reserved for the expandable comment/reply drawer.
"""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import asdict, dataclass
import math
import time
from typing import Any, Callable, Mapping, Sequence

from PyQt6.QtCore import QEvent, QPoint, QPointF, QRect, QRectF, QSize, Qt, QTimer, pyqtSignal, pyqtSlot
from PyQt6.QtGui import QColor, QFont, QFontMetricsF, QKeyEvent, QMouseEvent, QPainter, QPainterPath, QPaintEvent, QPen, QPixmap
from PyQt6.QtWidgets import QBoxLayout, QFrame, QLabel, QLineEdit, QPushButton, QScrollArea, QSizePolicy, QToolTip, QWidget

from locales import trans
from locales.gallery_i18n import (
    REPORT_REASON_KEYS as REPORT_REASONS,
    current_ui_language,
    normalize_lang_code,
    original_comment_tooltip,
    resolve_comment_translation,
    should_display_comment_for_mode,
    t_gallery,
    translate_report_reason,
)
from ui._qt_builders import configure_layout, make_button, make_hbox, make_vbox
from utils.community_icons import community_icon, community_icon_color, draw_community_icon
from utils.design_tokens import FONT, RADIUS, SPACE, WEIGHT, palette, rgba
from utils.frame_pixels import is_qobject_alive

DANMAKU_POSITIONS: tuple[str, ...] = ("top", "middle", "bottom", "full")
DANMAKU_DENSITIES: tuple[str, ...] = ("low", "medium", "high")
DANMAKU_TRANSLATION_MODES: tuple[str, ...] = ("auto", "original", "same_language")
DANMAKU_MAX_CHARS: int = 50
DANMAKU_COOLDOWN_SEC: int = 10

_DENSITY_PARAMS: dict[str, tuple[int, float, float]] = {
    "low": (2, 1.8, 78.0),
    "medium": (4, 1.0, 96.0),
    "high": (7, 0.55, 112.0),
}
_INLINE_ICON_SPECS: dict[str, tuple[str, float, float]] = {
    "downvote": ("arrow_down", 12.0, 1.45),
    "comment": ("comment", 13.0, 1.4),
    "report": ("flag", 12.0, 1.4),
}


def gallery_tr(key: str, **kwargs: Any) -> str:
    """Resolve a Gallery UI translation key via ``locales.gallery_i18n``."""
    return t_gallery(key, **kwargs)


def report_reason_label(reason_key: str) -> str:
    """Translate a canonical report reason key."""
    translated = translate_report_reason(reason_key)
    return translated if translated != f"gallery_report_reason_{reason_key}" else reason_key.replace("_", " ").title()


def _field(obj: Any, name: str, default: Any = None) -> Any:
    return obj.get(name, default) if isinstance(obj, Mapping) else getattr(obj, name, default)


def _first_field(obj: Any, names: Sequence[str], default: Any = None) -> Any:
    is_map = isinstance(obj, Mapping)
    for name in names:
        val = obj.get(name) if is_map else getattr(obj, name, None)
        if val is not None:
            return val
    return default


def is_floating_danmaku_comment(comment: Any) -> bool:
    """Return True iff *comment* is eligible to float as danmaku."""
    if comment is None:
        return False
    parent_id = _field(comment, "parent_id", None)
    if (
        bool(_field(comment, "is_reply", False))
        or bool(_field(comment, "is_author_reply", False))
        or (parent_id is not None and str(parent_id).strip() != "")
        or _field(comment, "is_danmaku", None) is False
    ):
        return False
    return bool(str(_field(comment, "content", "") or "").strip())


def is_actionable_comment_id(comment_id: str) -> bool:
    """Local optimistic comments have no server resource to act on yet."""
    return bool(comment_id) and not comment_id.startswith("local-")


def _normalize_vote(raw: Any) -> int:
    if raw in (1, "1", "up", "upvote", True):
        return 1
    return -1 if raw in (-1, "-1", "down", "downvote") else 0


def _tag_widget(widget: QWidget, object_name: str, control_id: str | None = None, *, styled_bg: bool = False) -> Any:
    widget.setObjectName(object_name)
    if control_id is not None:
        widget.setProperty("controlId", control_id)
    if styled_bg:
        widget.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
    return widget


def _make_label(
    parent: QWidget,
    object_name: str,
    text: str = "",
    control_id: str | None = None,
    *,
    plain: bool = False,
    wrap: bool | None = None,
    max_width: int | None = None,
    hidden: bool = False,
) -> QLabel:
    lbl = _tag_widget(QLabel(text, parent), object_name, control_id)
    if plain:
        lbl.setTextFormat(Qt.TextFormat.PlainText)
    if wrap is not None:
        lbl.setWordWrap(wrap)
    if max_width is not None:
        lbl.setMaximumWidth(max_width)
    if hidden:
        lbl.hide()
    return lbl


def _make_ctrl_button(
    parent: QWidget,
    object_name: str,
    on_click: Callable[..., Any] | None = None,
    *,
    control_id: str | None = None,
    checkable: bool = False,
) -> QPushButton:
    btn = make_button("", on_click, checkable=checkable, control_id=control_id, object_name=object_name, parent=parent)
    btn.setCursor(Qt.CursorShape.PointingHandCursor)
    return btn


def _make_timer(parent: QWidget, slot: Callable[..., Any], interval_ms: int = 0, *, single: bool = False, coarse: bool = False) -> QTimer:
    timer = QTimer(parent)
    if single:
        timer.setSingleShot(True)
    if coarse:
        timer.setTimerType(Qt.TimerType.CoarseTimer)
    if interval_ms > 0:
        timer.setInterval(interval_ms)
    timer.timeout.connect(slot)
    return timer


def _rounded_path(rect: QRectF, radius: float) -> QPainterPath:
    path = QPainterPath()
    path.addRoundedRect(rect, radius, radius)
    return path


def _paint_pill(
    painter: QPainter,
    rect: QRectF,
    fill: QColor,
    border: QColor | None,
    border_width: float,
    text_rect: QRectF,
    display_text: str,
    text_fg: QColor,
    shadow_alpha: int | None = None,
) -> None:
    path = _rounded_path(rect, min(rect.height() / 2.0, float(RADIUS["pill"])))
    painter.fillPath(path, fill)
    if border is not None:
        painter.setPen(QPen(border, border_width))
        painter.drawPath(path)
    if shadow_alpha is not None:
        painter.setPen(QColor(0, 0, 0, shadow_alpha))
        painter.drawText(text_rect.translated(1.0, 1.0), Qt.AlignmentFlag.AlignCenter, display_text)
    painter.setPen(text_fg)
    painter.drawText(text_rect, Qt.AlignmentFlag.AlignCenter, display_text)


@dataclass
class DanmakuSettings:
    """User-configurable danmaku display settings."""

    enabled: bool = True
    position: str = "top"
    font_size: int = 16
    opacity: float = 0.85
    density: str = "medium"
    translation_mode: str = "auto"

    def normalized(self) -> "DanmakuSettings":
        return DanmakuSettings(
            enabled=bool(self.enabled),
            position=self.position if self.position in DANMAKU_POSITIONS else "top",
            font_size=max(12, min(32, int(self.font_size))),
            opacity=max(0.1, min(1.0, float(self.opacity))),
            density=self.density if self.density in DANMAKU_DENSITIES else "medium",
            translation_mode=self.translation_mode if self.translation_mode in DANMAKU_TRANSLATION_MODES else "auto",
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self.normalized())

    @classmethod
    def from_dict(cls, data: Mapping[str, Any] | None) -> "DanmakuSettings":
        if not data:
            return cls()
        return cls(
            enabled=bool(data.get("enabled", True)),
            position=str(data.get("position", "top")),
            font_size=int(data.get("font_size", 16)),
            opacity=float(data.get("opacity", 0.85)),
            density=str(data.get("density", "medium")),
            translation_mode=str(data.get("translation_mode", "auto")),
        ).normalized()


@dataclass
class DanmakuItem:
    """Runtime representation of one floating top-level danmaku bullet."""

    comment_id: str
    work_id: str
    content: str
    author_id: str = ""
    author_nickname: str = ""
    upvotes: int = 0
    downvotes: int = 0
    viewer_vote: int = 0
    is_reply: bool = False
    parent_id: str | None = None
    is_danmaku: bool = True
    src_lang: str = ""
    translated_content: str = ""
    translated_lang: str = ""
    x: float = 0.0
    y: float = 0.0
    width: float = 0.0
    height: float = 0.0
    speed: float = 96.0
    track: int = 0
    paused: bool = False
    hovered: bool = False
    is_own: bool = False
    feedback_text: str = ""
    feedback_alpha: float = 0.0

    def rect(self) -> QRectF:
        return QRectF(self.x, self.y, self.width, self.height)

    def resolved_text(self, mode: str = "auto", target_lang: str | None = None) -> tuple[str, bool]:
        """Return ``(text, is_translated)`` for the given display mode and UI language."""
        return resolve_comment_translation(self, mode=mode, target_lang=target_lang)

    def bullet_text(self, mode: str = "auto", target_lang: str | None = None) -> tuple[str, bool]:
        """Return the localized floating bullet text without language badges."""
        return self.resolved_text(mode=mode, target_lang=target_lang)

    @classmethod
    def from_comment(cls, comment: Any, default_work_id: str = "") -> "DanmakuItem":
        if isinstance(comment, cls):
            return comment
        parent_id = _field(comment, "parent_id", None)
        is_reply = bool(_field(comment, "is_reply", False)) or bool(parent_id)
        raw_dm = _field(comment, "is_danmaku", None)
        return cls(
            comment_id=str(_first_field(comment, ("id", "comment_id"), "") or ""),
            work_id=str(_first_field(comment, ("work_id",), default_work_id) or default_work_id),
            content=str(_field(comment, "content", "") or "").strip(),
            author_id=str(_first_field(comment, ("author_id", "user_id"), "") or ""),
            author_nickname=str(_first_field(comment, ("author_nickname", "author_name", "nickname"), "") or ""),
            upvotes=int(_first_field(comment, ("upvotes", "upvote_count"), 0) or 0),
            downvotes=int(_first_field(comment, ("downvotes", "downvote_count"), 0) or 0),
            viewer_vote=_normalize_vote(_first_field(comment, ("viewer_vote", "my_vote", "vote"), 0)),
            is_reply=is_reply,
            parent_id=str(parent_id) if parent_id else None,
            is_danmaku=(not is_reply) if raw_dm is None else bool(raw_dm),
            src_lang=normalize_lang_code(_field(comment, "src_lang", "")),
            translated_content=str(_field(comment, "translated_content", "") or "").strip(),
            translated_lang=normalize_lang_code(_field(comment, "translated_lang", "")),
        )


class DanmakuActionPopover(QFrame):
    """Lightweight action popover opened when clicking a floating danmaku."""

    vote_requested = pyqtSignal(str, int)
    report_requested = pyqtSignal(str, str)
    popover_closed = pyqtSignal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._item: DanmakuItem | None = None
        self._anchor, self._bounds, self._theme = QPoint(), QRect(), "dark"
        _tag_widget(self, "danmaku_action_popover", "danmaku_action_popover", styled_bg=True)

        root = make_vbox(self, margins=SPACE["sm"], spacing=SPACE["xs"])
        header = make_hbox(spacing=SPACE["xs"])
        self.lbl_preview = _make_label(self, "danmakuPopoverPreview", plain=True, wrap=False, max_width=220)
        self.btn_close = _make_ctrl_button(self, "danmakuPopoverClose", self.dismiss)
        self.btn_close.setFixedSize(20, 20)
        self.btn_close.setIconSize(QSize(11, 11))
        self.btn_close.setFlat(True)
        header.addWidget(self.lbl_preview, 1)
        header.addWidget(self.btn_close)
        root.addLayout(header)

        self.lbl_original = _make_label(self, "danmakuPopoverOriginal", plain=True, wrap=True, max_width=220, hidden=True)
        root.addWidget(self.lbl_original)

        actions = make_hbox(spacing=SPACE["xs"])
        self.btn_upvote = _make_ctrl_button(
            self, "btn_danmaku_upvote", lambda: self._emit_vote(1), control_id="btn_danmaku_upvote", checkable=True
        )
        self.btn_downvote = _make_ctrl_button(
            self, "btn_danmaku_downvote", lambda: self._emit_vote(-1), control_id="btn_danmaku_downvote", checkable=True
        )
        self.btn_report = _make_ctrl_button(self, "btn_danmaku_report", self._toggle_report_panel, control_id="btn_danmaku_report")
        for btn in (self.btn_upvote, self.btn_downvote, self.btn_report):
            actions.addWidget(btn)
        root.addLayout(actions)

        self.report_panel = _tag_widget(QScrollArea(self), "danmakuReportPanel")
        self.report_panel.setFrameShape(QFrame.Shape.NoFrame)
        self.report_panel.setWidgetResizable(True)
        self.report_panel.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        report_options = _tag_widget(QWidget(self.report_panel), "danmakuReportOptions")
        rep_layout = make_vbox(report_options, margins=(0, SPACE["xs"], 0, 0), spacing=SPACE["xs"])

        self.lbl_report_title = _make_label(report_options, "danmakuReportTitle")
        rep_layout.addWidget(self.lbl_report_title)

        self.reason_buttons: dict[str, QPushButton] = {}
        for reason in REPORT_REASONS:
            btn = _make_ctrl_button(
                report_options, f"btn_danmaku_report_{reason}", lambda _checked=False, r=reason: self._emit_report(r),
                control_id=f"btn_danmaku_report_{reason}",
            )
            btn.setProperty("reasonKey", reason)
            self.reason_buttons[reason] = btn
            rep_layout.addWidget(btn)
        self.report_panel.setWidget(report_options)
        self.report_panel.hide()
        root.addWidget(self.report_panel)

        self.apply_theme(self._theme)
        self.retranslate()
        self.hide()

    @property
    def current_item(self) -> DanmakuItem | None:
        return self._item

    def _sync_popover_icons(self) -> None:
        vote = self._item.viewer_vote if self._item else 0
        self.btn_close.setIcon(community_icon("close", community_icon_color(self._theme, "muted"), size=12, stroke_width=1.5))
        for btn, icon_name, active_val in ((self.btn_upvote, "arrow_up", 1), (self.btn_downvote, "arrow_down", -1)):
            color = community_icon_color(self._theme, "on_accent" if vote == active_val else "primary")
            btn.setIcon(community_icon(icon_name, color, size=12, stroke_width=1.5))
            btn.setIconSize(QSize(12, 12))

    def apply_theme(self, theme: str) -> None:
        self._theme = theme
        p = palette(theme)
        bg = rgba(p["surface"], 0.96 if theme == "light" else 0.94)
        self.setStyleSheet(
            f"QFrame#danmaku_action_popover {{ background-color: {bg}; border: 1px solid {p['borderStrong']}; border-radius: {RADIUS['md']}px; }}"
            f" QLabel#danmakuPopoverPreview {{ color: {p['text']}; font-size: {FONT['caption']}pt; font-weight: {WEIGHT['medium']}; background: transparent; }}"
            f" QLabel#danmakuPopoverOriginal, QLabel#danmakuReportTitle {{ color: {p['textMuted']}; font-size: {FONT['caption']}pt; background: transparent; }}"
            " QScrollArea#danmakuReportPanel, QWidget#danmakuReportOptions { background: transparent; }"
            f" QPushButton {{ background-color: {p['surfaceHover']}; color: {p['text']}; border: 1px solid {p['border']}; border-radius: {RADIUS['sm']}px; padding: 3px 8px; font-size: {FONT['caption']}pt; }}"
            f" QPushButton:hover {{ background-color: {p['surfaceActive']}; }}"
            f" QPushButton#btn_danmaku_upvote:checked {{ background-color: {p['accent']}; color: {p['textOnAccent']}; border-color: {p['accent']}; }}"
            f" QPushButton#btn_danmaku_downvote:checked {{ background-color: {p['danger']}; color: {p['textOnAccent']}; border-color: {p['danger']}; }}"
            f" QPushButton#danmakuPopoverClose {{ background: transparent; border: none; color: {p['textMuted']}; padding: 0; }}"
            f" QPushButton#danmakuPopoverClose:hover {{ color: {p['text']}; }}"
        )
        self._sync_popover_icons()

    def retranslate(self) -> None:
        self.btn_close.setToolTip(gallery_tr("gallery_close"))
        self.btn_upvote.setToolTip(gallery_tr("gallery_danmaku_upvote"))
        self.btn_downvote.setToolTip(gallery_tr("gallery_danmaku_downvote"))
        self.btn_report.setText(gallery_tr("gallery_danmaku_report"))
        self.lbl_report_title.setText(gallery_tr("gallery_report_title"))
        for reason, btn in self.reason_buttons.items():
            btn.setText(report_reason_label(reason))
        self.refresh_counts()

    def open_for(
        self, item: DanmakuItem, anchor: QPoint, bounds: QRect, *, translation_mode: str = "auto", target_lang: str | None = None
    ) -> None:
        self._item, self._anchor, self._bounds = item, anchor, bounds
        self.report_panel.hide()
        resolved, is_translated = item.resolved_text(mode=translation_mode, target_lang=target_lang)
        preview = resolved if len(resolved) <= 28 else f"{resolved[:27]}\u2026"
        self.lbl_preview.setText(f"{item.author_nickname}: {preview}" if item.author_nickname else preview)
        if is_translated:
            self.lbl_original.setText(gallery_tr("gallery_danmaku_original_tooltip", original=item.content))
            self.lbl_original.show()
        else:
            self.lbl_original.clear()
            self.lbl_original.hide()
        self.refresh_counts()
        self._fit_at_anchor()
        self.show()
        self.raise_()

    def refresh_counts(self) -> None:
        item = self._item
        vote = item.viewer_vote if item else 0
        actionable = item is not None and is_actionable_comment_id(item.comment_id)
        for widget in (self.btn_upvote, self.btn_downvote, self.btn_report, self.report_panel):
            widget.setEnabled(actionable)
        self.btn_upvote.setText(f"{item.upvotes if item else 0}")
        self.btn_downvote.setText(f"{item.downvotes if item else 0}")
        self.btn_upvote.setChecked(vote == 1)
        self.btn_downvote.setChecked(vote == -1)
        self._sync_popover_icons()

    def _fit_at_anchor(self) -> None:
        margin = SPACE["sm"]
        bounds = self._bounds.adjusted(margin, margin, -margin, -margin)
        self.resize(self.sizeHint().boundedTo(bounds.size()))
        x = min(self._anchor.x(), bounds.right() - self.width() + 1)
        y = self._anchor.y() + SPACE["xs"]
        if y + self.height() > bounds.bottom() + 1:
            y = min(self._anchor.y() - self.height() - SPACE["xs"], bounds.bottom() - self.height() + 1)
        self.move(max(bounds.left(), x), max(bounds.top(), y))

    def _toggle_report_panel(self) -> None:
        if not self.btn_report.isEnabled():
            return
        show = self.report_panel.isHidden()
        if show:
            available = self._bounds.height() - 2 * SPACE["sm"] - self.sizeHint().height()
            self.report_panel.setFixedHeight(max(1, min(self.report_panel.widget().sizeHint().height(), available - self.layout().spacing())))
        self.report_panel.setVisible(show)
        self._fit_at_anchor()

    def _emit_vote(self, direction: int) -> None:
        if self._item is not None and is_actionable_comment_id(self._item.comment_id):
            self.vote_requested.emit(self._item.comment_id, 0 if self._item.viewer_vote == direction else direction)

    def _emit_report(self, reason_key: str) -> None:
        if self._item is not None and is_actionable_comment_id(self._item.comment_id):
            self.report_requested.emit(self._item.comment_id, reason_key)
            self.dismiss()

    def dismiss(self) -> None:
        was_visible = self.isVisible() or self._item is not None
        self._item = None
        self.report_panel.hide()
        self.hide()
        if was_visible:
            self.popover_closed.emit()


class DanmakuComposerBar(QFrame):
    """Inline quick-danmaku composer with 50-char counter and 10s cooldown."""

    composer_opened = pyqtSignal()
    composer_closed = pyqtSignal()
    danmaku_submitted = pyqtSignal(str)
    validation_failed = pyqtSignal(str)
    comments_drawer_requested = pyqtSignal()

    def __init__(
        self, parent: QWidget | None = None, *, max_chars: int = DANMAKU_MAX_CHARS, cooldown_sec: int = DANMAKU_COOLDOWN_SEC, clock: Callable[[], float] | None = None
    ) -> None:
        super().__init__(parent)
        self._max_chars = max(1, int(max_chars))
        self._cooldown_sec = max(0, int(cooldown_sec))
        self._clock: Callable[[], float] = clock or time.monotonic
        self._last_sent_at: float | None = None
        self._is_open, self._comment_count, self._theme = False, 0, "dark"
        _tag_widget(self, "gallery_danmaku_composer", "gallery_danmaku_composer", styled_bg=True)

        self._layout = configure_layout(
            QBoxLayout(QBoxLayout.Direction.LeftToRight, self),
            margins=(SPACE["sm"], SPACE["xs"], SPACE["sm"], SPACE["xs"]), spacing=SPACE["xs"],
        )
        self._fields, self._actions = make_hbox(spacing=SPACE["xs"]), make_hbox(spacing=SPACE["xs"])
        self._layout.addLayout(self._fields, 1)
        self._layout.addLayout(self._actions)

        self.input_edit = _tag_widget(QLineEdit(self), "gallery_danmaku_input", "gallery_danmaku_input")
        self.input_edit.setMaxLength(self._max_chars)
        self.input_edit.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.lbl_counter = _make_label(self, "danmakuCharCounter", f"0/{self._max_chars}", "danmaku_char_counter")
        self.lbl_cooldown = _make_label(self, "danmakuCooldownLabel", "", "danmaku_cooldown_label", hidden=True)

        self.btn_send = _make_ctrl_button(self, "btn_danmaku_send", self.submit, control_id="btn_danmaku_send")
        self.btn_all_comments = _make_ctrl_button(self, "btn_danmaku_all_comments", self.comments_drawer_requested.emit, control_id="btn_danmaku_all_comments")
        self.btn_cancel = _make_ctrl_button(self, "btn_danmaku_cancel", self.cancel, control_id="btn_danmaku_cancel")

        for w in (self.input_edit, self.lbl_counter, self.lbl_cooldown):
            self._fields.addWidget(w, 1 if w is self.input_edit else 0)
        for btn in (self.btn_send, self.btn_all_comments, self.btn_cancel):
            self._actions.addWidget(btn)

        self._cooldown_timer = _make_timer(self, self._update_cooldown_ui, 250)
        self.input_edit.textChanged.connect(self._on_text_changed)
        self.input_edit.returnPressed.connect(self.submit)

        self.apply_theme(self._theme)
        self.retranslate()
        self._refresh_controls()
        self.hide()

    @property
    def max_chars(self) -> int:
        return self._max_chars

    @property
    def cooldown_sec(self) -> int:
        return self._cooldown_sec

    def set_limits(self, *, max_chars: int | None = None, cooldown_sec: int | None = None) -> None:
        if max_chars is not None:
            self._max_chars = max(1, int(max_chars))
            self.input_edit.setMaxLength(self._max_chars)
        if cooldown_sec is not None:
            self._cooldown_sec = max(0, int(cooldown_sec))
        self._refresh_controls()

    def set_comment_count(self, count: int) -> None:
        self._comment_count = max(0, int(count))
        self.btn_all_comments.setText(gallery_tr("gallery_danmaku_all_comments", count=self._comment_count))

    def cooldown_remaining(self) -> float:
        if self._last_sent_at is None or self._cooldown_sec <= 0:
            return 0.0
        return max(0.0, float(self._cooldown_sec) - (self._clock() - self._last_sent_at))

    def fit_width(self, width: int) -> None:
        margins = self._layout.contentsMargins()
        min_w = self._fields.minimumSize().width() + self._actions.minimumSize().width() + self._layout.spacing() + margins.left() + margins.right()
        self._layout.setDirection(QBoxLayout.Direction.TopToBottom if width < min_w else QBoxLayout.Direction.LeftToRight)

    def is_open(self) -> bool:
        return self._is_open

    def open_composer(self) -> None:
        was_open = self._is_open
        self._is_open = True
        self.show()
        self.raise_()
        if not was_open:
            self._update_cooldown_ui()
            self._refresh_controls()
        self.input_edit.setFocus()
        if not was_open:
            self.composer_opened.emit()

    def close_composer(self) -> None:
        if not self._is_open:
            self.hide()
            return
        self._is_open = False
        self.hide()
        self.composer_closed.emit()

    def cancel(self) -> None:
        self.input_edit.clear()
        self.close_composer()

    def submit_text(self, text: str) -> bool:
        """Validate and submit *text* enforcing 50-char limit and 10s cooldown."""
        if not self._is_open:
            return False
        cleaned = str(text or "").strip()
        if not cleaned:
            self.validation_failed.emit("invalid_request")
            return False
        if len(cleaned) > self._max_chars:
            self.validation_failed.emit("danmaku_too_long")
            return False
        if self.cooldown_remaining() > 0.0:
            self._update_cooldown_ui()
            self.validation_failed.emit("danmaku_cooldown")
            return False
        self._last_sent_at = self._clock()
        self.input_edit.clear()
        self.danmaku_submitted.emit(cleaned)
        self.close_composer()
        return True

    def submit(self) -> bool:
        return self.submit_text(self.input_edit.text())

    def showEvent(self, event: Any) -> None:
        super().showEvent(event)
        self._update_cooldown_ui()

    def hideEvent(self, event: Any) -> None:
        self._cooldown_timer.stop()
        super().hideEvent(event)

    def keyPressEvent(self, event: QKeyEvent | None) -> None:
        if event is not None and event.key() == Qt.Key.Key_Escape:
            self.cancel()
            event.accept()
            return
        super().keyPressEvent(event)

    def apply_theme(self, theme: str) -> None:
        self._theme = theme
        p = palette(theme)
        bg = rgba(p["surface"], 0.96 if theme == "light" else 0.92)
        self.setStyleSheet(
            f"QFrame#gallery_danmaku_composer {{ background-color: {bg}; border: 1px solid {p['borderStrong']}; border-radius: {RADIUS['md']}px; }}"
            f" QLineEdit#gallery_danmaku_input {{ background-color: {p['controlBg']}; color: {p['text']}; border: 1px solid {p['controlBorder']}; border-radius: {RADIUS['sm']}px; padding: 4px 8px; font-size: {FONT['body']}pt; }}"
            f" QLineEdit#gallery_danmaku_input:focus {{ border-color: {p['borderFocus']}; }}"
            f" QLabel#danmakuCharCounter {{ color: {p['textMuted']}; font-size: {FONT['caption']}pt; background: transparent; }}"
            f" QLabel#danmakuCooldownLabel {{ color: {p['warning']}; font-size: {FONT['caption']}pt; font-weight: {WEIGHT['semibold']}; background: transparent; }}"
            f" QPushButton#btn_danmaku_send {{ background-color: {p['accent']}; color: {p['textOnAccent']}; border: none; border-radius: {RADIUS['sm']}px; padding: 4px 10px; font-weight: {WEIGHT['semibold']}; }}"
            f" QPushButton#btn_danmaku_send:disabled {{ background-color: {p['controlDisabled']}; color: {p['textFaint']}; }}"
            f" QPushButton#btn_danmaku_cancel, QPushButton#btn_danmaku_all_comments {{ background-color: {p['surfaceHover']}; color: {p['text']}; border: 1px solid {p['border']}; border-radius: {RADIUS['sm']}px; padding: 4px 8px; }}"
        )

    def retranslate(self) -> None:
        self.input_edit.setPlaceholderText(gallery_tr("gallery_danmaku_placeholder"))
        self.btn_send.setText(gallery_tr("gallery_danmaku_send"))
        self.btn_cancel.setText(gallery_tr("gallery_danmaku_cancel"))
        self.btn_all_comments.setText(gallery_tr("gallery_danmaku_all_comments", count=self._comment_count))
        self._update_cooldown_ui()

    def _on_text_changed(self, _text: str) -> None:
        self._refresh_controls()

    def _update_cooldown_ui(self) -> None:
        remaining = self.cooldown_remaining()
        if remaining > 0.0:
            self.lbl_cooldown.setText(gallery_tr("gallery_danmaku_cooldown", seconds=max(1, int(remaining + 0.999))))
            self.lbl_cooldown.show()
            if self.isVisible() and not self._cooldown_timer.isActive():
                self._cooldown_timer.start()
        else:
            self.lbl_cooldown.clear()
            self.lbl_cooldown.hide()
            if self._cooldown_timer.isActive():
                self._cooldown_timer.stop()
        self._refresh_controls()

    def _refresh_controls(self) -> None:
        self.lbl_counter.setText(f"{len(self.input_edit.text())}/{self._max_chars}")
        self.btn_send.setEnabled(0 < len(self.input_edit.text().strip()) <= self._max_chars and self.cooldown_remaining() <= 0.0)


class DanmakuOverlay(QWidget):
    """Transparent floating danmaku layer painted above the showcase canvas."""

    comment_voted = pyqtSignal(str, int)
    comment_reported = pyqtSignal(str, str)
    comment_submitted = pyqtSignal(str)
    composer_opened = pyqtSignal()
    composer_closed = pyqtSignal()
    popover_opened = pyqtSignal()
    popover_closed = pyqtSignal()
    comments_drawer_requested = pyqtSignal()

    def __init__(
        self,
        parent: QWidget | None = None,
        *,
        settings: DanmakuSettings | None = None,
        clock: Callable[[], float] | None = None,
        controls_parent: QWidget | None = None,
        auto_retranslate: bool = True,
    ) -> None:
        super().__init__(parent)
        self._settings = (settings or DanmakuSettings()).normalized()
        self._clock: Callable[[], float] = clock or time.perf_counter
        self._work_id = ""
        self._active: list[DanmakuItem] = []
        self._queue: list[DanmakuItem] = []
        self._comments: list[DanmakuItem] = []
        self._paused = self._fusion_busy = self._last_cursor_pointing = self._pending_initial_spawn = False
        self._spawn_accum = 0.0
        self._last_tick: float | None = None
        self._hovered_id: str | None = None
        self._hovered_action: str | None = None
        self._popover_item_id: str | None = None
        self._toast_text, self._toast_remaining, self._toast_duration = "", 0.0, 2.2
        self._toast_box_w, self._toast_box_h = 0.0, 30.0
        self._pixmap_cache: OrderedDict[tuple[Any, ...], QPixmap] = OrderedDict()
        self._prev_dirty_rect = QRect()
        self._top_safe_margin = 14.0
        self._watched_window: QWidget | None = None
        self._ui_lang, self._theme = current_ui_language(), "dark"
        dark_p = palette(self._theme)
        self._accent_color, self._danger_color = QColor(dark_p["accent"]), QColor(dark_p["danger"])

        _tag_widget(self, "gallery_danmaku_overlay", "gallery_danmaku_overlay")
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setMouseTracking(True)
        controls_parent = controls_parent if controls_parent is not None else self

        self.popover = DanmakuActionPopover(controls_parent)
        self.popover.vote_requested.connect(self._on_popover_vote)
        self.popover.report_requested.connect(self._on_popover_report)
        self.popover.popover_closed.connect(self._on_popover_closed)

        self.composer = DanmakuComposerBar(controls_parent, clock=self._clock)
        self.composer.composer_opened.connect(self.composer_opened.emit)
        self.composer.composer_closed.connect(self.composer_closed.emit)
        self.composer.danmaku_submitted.connect(self.comment_submitted.emit)
        self.composer.comments_drawer_requested.connect(self.comments_drawer_requested.emit)

        self._anim_timer = _make_timer(self, self._on_tick, 16, coarse=True)
        self._spawn_wake_timer = _make_timer(self, self._on_spawn_wake, single=True, coarse=True)
        if auto_retranslate:
            trans.languageChanged.connect(self.retranslate)

    @property
    def settings(self) -> DanmakuSettings:
        return self._settings

    @property
    def active_bullets(self) -> list[DanmakuItem]:
        return list(self._active)

    @property
    def queued_comments(self) -> list[DanmakuItem]:
        return list(self._queue)

    def _invalidate_pixmap_cache(self) -> None:
        self._pixmap_cache.clear()

    def _clear_hover_state(self) -> None:
        self._hovered_id = self._hovered_action = None
        self._last_cursor_pointing = False
        self.setToolTip("")
        QToolTip.hideText()

    def _reset_bullets_state(self) -> None:
        self.popover.dismiss()
        self._active.clear()
        self._queue.clear()
        self._clear_hover_state()
        self._popover_item_id = None
        self._invalidate_pixmap_cache()

    def _rebuild_bullets(self) -> None:
        self._reset_bullets_state()
        self._spawn_accum = 0.0
        target_lang = current_ui_language()
        self._ui_lang = target_lang
        mode = self._settings.translation_mode
        for item in self._comments:
            item.paused = item.hovered = False
            item.feedback_text, item.feedback_alpha = "", 0.0
            if should_display_comment_for_mode(item, mode, target_lang):
                self._queue.append(item)

        if self._settings.enabled:
            if self._has_valid_spawn_geometry():
                self._pending_initial_spawn = False
                self._spawn_initial_batch()
            else:
                self._pending_initial_spawn = bool(self._queue)
        else:
            self._pending_initial_spawn = False

    def set_settings(self, settings: DanmakuSettings) -> None:
        old = self._settings
        self._settings = settings.normalized()
        if (
            self._settings.font_size != old.font_size
            or self._settings.opacity != old.opacity
            or self._settings.translation_mode != old.translation_mode
        ):
            self._invalidate_pixmap_cache()
        if self._settings.translation_mode != old.translation_mode and self._comments:
            self._rebuild_bullets()
        else:
            for item in self._active:
                self._measure_item(item)
            self._recompute_tracks()
        self._sync_timer()
        self._request_repaint()

    def set_enabled(self, enabled: bool) -> None:
        self.set_settings(
            DanmakuSettings(
                enabled=bool(enabled), position=self._settings.position, font_size=self._settings.font_size,
                opacity=self._settings.opacity, density=self._settings.density, translation_mode=self._settings.translation_mode,
            )
        )

    def set_paused(self, paused: bool) -> None:
        self._paused = bool(paused)
        self._sync_timer()

    def set_fusion_busy(self, busy: bool) -> None:
        flag = bool(busy)
        if flag != self._fusion_busy:
            self._fusion_busy = flag
            self._anim_timer.setInterval(33 if flag else 16)
            self._sync_timer()

    def set_limits(self, *, max_chars: int | None = None, cooldown_sec: int | None = None) -> None:
        self.composer.set_limits(max_chars=max_chars, cooldown_sec=cooldown_sec)

    def _floating_item(self, comment: Any) -> DanmakuItem | None:
        if not is_floating_danmaku_comment(comment):
            return None
        item = DanmakuItem.from_comment(comment, default_work_id=self._work_id)
        return None if (item.is_reply or item.parent_id or not item.is_danmaku) else item

    def set_comments(self, comments: Sequence[Any], work_id: str = "") -> None:
        """Load comments for a work, filtering strictly to top-level danmaku."""
        self._work_id = str(work_id or "")
        self._comments = [item for c in comments if (item := self._floating_item(c)) is not None]
        self.composer.set_comment_count(len(comments))
        self._position_composer()
        self._rebuild_bullets()
        self._sync_timer()
        self._request_repaint()

    def add_comment(self, comment: Any, *, immediate: bool = True, is_own: bool = False) -> DanmakuItem | None:
        """Add one top-level danmaku comment. Replies are strictly ignored."""
        item = self._floating_item(comment)
        if item is None:
            return None
        item.is_own = bool(is_own)
        self._comments.append(item)
        if not should_display_comment_for_mode(item, self._settings.translation_mode, self._ui_lang):
            return None
        if not (
            immediate and self._settings.enabled and self._has_valid_spawn_geometry()
            and self._spawn_item(item, start_inside=bool(is_own), force=bool(is_own))
        ):
            self._queue.append(item)
            if immediate and self._settings.enabled and not self._has_valid_spawn_geometry():
                self._pending_initial_spawn = True
        self._sync_timer()
        self._request_repaint()
        return item

    def show_toast(self, message: str, duration_sec: float = 2.2) -> None:
        """Display a brief non-blocking confirmation toast above the showcase HUD."""
        text = str(message or "").strip()
        if not text:
            return
        self._toast_text = text
        self._toast_duration = max(0.6, float(duration_sec))
        self._toast_remaining = self._toast_duration
        self._toast_box_w = max(88.0, QFontMetricsF(self._sized_font(13, QFont.Weight.Medium)).horizontalAdvance(text) + 46.0)
        self._toast_box_h = 30.0
        self._sync_timer()
        self._request_repaint()

    def clear(self) -> None:
        self._reset_bullets_state()
        self._comments.clear()
        self._pending_initial_spawn = False
        self._toast_text, self._toast_remaining, self._toast_box_w = "", 0.0, 0.0
        self._sync_timer()
        self._request_repaint()

    def open_composer(self) -> None:
        self.composer.open_composer()
        self._position_composer()

    def close_composer(self) -> None:
        self.composer.cancel()

    def is_composing(self) -> bool:
        return self.composer.is_open()

    def apply_theme(self, theme: str) -> None:
        self._theme = theme if theme in ("light", "dark", "gray") else "dark"
        p = palette(self._theme)
        self._accent_color, self._danger_color = QColor(p["accent"]), QColor(p["danger"])
        self._invalidate_pixmap_cache()
        self.popover.apply_theme(theme)
        self.composer.apply_theme(theme)
        self._request_repaint()

    @pyqtSlot()
    def retranslate(self) -> None:
        self._ui_lang = current_ui_language()
        self.popover.retranslate()
        self.composer.retranslate()
        self._position_composer()
        self._invalidate_pixmap_cache()
        if self._settings.translation_mode == "same_language" and self._comments:
            self._rebuild_bullets()
            self._sync_timer()
        else:
            self.popover.dismiss()
            self._clear_hover_state()
            self.setCursor(Qt.CursorShape.ArrowCursor)
            for item in self._active:
                item.hovered = False
                self._measure_item(item)
            self._recompute_tracks()
        self._request_repaint()

    def _sized_font(self, pixel_size: int, weight: QFont.Weight) -> QFont:
        font = QFont(self.font())
        font.setPixelSize(pixel_size)
        font.setWeight(weight)
        return font

    def _font(self) -> QFont:
        return self._sized_font(self._settings.font_size, QFont.Weight.DemiBold)

    def _measure_item(self, item: DanmakuItem) -> None:
        metrics = QFontMetricsF(self._font())
        display_text, _ = item.bullet_text(self._settings.translation_mode, current_ui_language())
        item.width = max(48.0, metrics.horizontalAdvance(display_text) + 18.0)
        item.height = max(24.0, metrics.height() + 8.0)

    def set_top_safe_margin(self, margin: float) -> None:
        """Reserve top vertical inset so danmaku lanes stay clear of floating chrome."""
        val = max(14.0, float(margin))
        if abs(val - self._top_safe_margin) >= 0.5:
            self._top_safe_margin = val
            self._recompute_tracks()
            self._request_repaint(full=True)

    def _zone_bounds(self, row_height: float) -> tuple[float, float]:
        bottom_reserve = 88.0
        top_margin = min(self._top_safe_margin, max(14.0, float(self.height()) - bottom_reserve - row_height))
        usable = max(0.0, self.height() - top_margin - bottom_reserve)
        pos = self._settings.position
        if pos == "top":
            return top_margin, top_margin + min(usable, max(row_height, usable * 0.42))
        if pos == "middle":
            span = min(usable, max(row_height, usable * 0.44))
            center = top_margin + usable / 2
            return center - span / 2, center + span / 2
        if pos == "bottom":
            span = min(usable, max(row_height, usable * 0.44))
            return top_margin + usable - span, top_margin + usable
        return top_margin, top_margin + usable

    def _lane_geometry(self, row_height: float) -> tuple[float, float, int]:
        y0, y1 = self._zone_bounds(row_height)
        max_lanes, _, _ = _DENSITY_PARAMS[self._settings.density]
        gap, span = 6.0, y1 - y0
        lane_count = min(max_lanes, int((span + gap) / (row_height + gap)))
        return y0, (span - row_height) / (lane_count - 1) if lane_count > 1 else 0.0, lane_count

    def _has_valid_spawn_geometry(self) -> bool:
        if self.width() <= 0 or self.height() <= 0:
            return False
        return not (self.parentWidget() is not None and not self.isVisible() and self.width() <= 100)

    def _spawn_item(self, item: DanmakuItem, *, start_inside: bool = False, force: bool = False) -> bool:
        self._measure_item(item)
        y0, step, lane_count = self._lane_geometry(item.height)
        occupied = {active.track for active in self._active}
        track = next((i for i in range(lane_count) if i not in occupied), None)
        if track is None:
            if not force:
                return False
            track = 0 if lane_count <= 0 else min(
                range(lane_count),
                key=lambda idx: max((b.x + b.width for b in self._active if b.track == idx), default=-9999.0),
            )
        _, _, base_speed = _DENSITY_PARAMS[self._settings.density]
        item.track, item.y = track, y0 + track * step
        if item.is_own and start_inside:
            item.x = max(16.0, float(self.width()) - item.width - 28.0)
        elif start_inside:
            item.x = max(16.0, self.width() - item.width * 0.65 - track * 72.0)
        else:
            item.x = self.width() + 16.0
        display_text, _ = item.bullet_text(self._settings.translation_mode, self._ui_lang)
        item.speed = base_speed + min(30.0, len(display_text) * 0.5)
        self._active.append(item)
        return True

    def _spawn_initial_batch(self) -> None:
        while self._queue and self._spawn_item(self._queue[0], start_inside=True):
            self._queue.pop(0)

    def _recompute_tracks(self) -> None:
        if not self._active:
            return
        y0, step, lane_count = self._lane_geometry(self._active[0].height)
        remaining = []
        for item in self._active:
            if item.track >= lane_count:
                if item.comment_id == self._popover_item_id:
                    self.popover.dismiss()
                item.hovered = False
                self._queue.append(item)
            else:
                item.y = y0 + item.track * step
                remaining.append(item)
        self._active = remaining

    def _position_composer(self) -> None:
        w = max(1, min(520, self.width() - SPACE["lg"] * 2))
        self.composer.fit_width(w)
        h = max(36, self.composer.sizeHint().height())
        self.composer.setGeometry(max(SPACE["sm"], (self.width() - w) // 2), max(SPACE["sm"], self.height() - h - 64), w, h)

    def _is_window_minimized(self) -> bool:
        win = self.window()
        return bool(win is not None and (win.isMinimized() or (win.windowState() & Qt.WindowState.WindowMinimized)))

    def _attach_window_filter(self) -> None:
        if not is_qobject_alive(self):
            return
        win = self.window()
        if win is self._watched_window:
            return
        if self._watched_window is not None and is_qobject_alive(self._watched_window):
            try:
                self._watched_window.removeEventFilter(self)
            except RuntimeError:
                pass
        self._watched_window = win
        if win is not None and win is not self and is_qobject_alive(win):
            win.installEventFilter(self)

    def eventFilter(self, obj: Any, event: Any) -> bool:
        if event is None or not is_qobject_alive(self):
            return False
        try:
            if obj is self._watched_window and event.type() == QEvent.Type.WindowStateChange:
                self._sync_timer()
            return super().eventFilter(obj, event)
        except RuntimeError:
            return False

    def changeEvent(self, event: Any) -> None:
        super().changeEvent(event)
        if event is not None and event.type() in (QEvent.Type.WindowStateChange, QEvent.Type.ParentChange):
            self._attach_window_filter()
            self._sync_timer()

    def resizeEvent(self, event: Any) -> None:
        super().resizeEvent(event)
        self.popover.dismiss()
        if self._pending_initial_spawn and self._settings.enabled and self._has_valid_spawn_geometry():
            self._pending_initial_spawn = False
            self._spawn_initial_batch()
        else:
            self._recompute_tracks()
        self._position_composer()
        self._sync_timer()
        self._request_repaint(full=True)

    def showEvent(self, event: Any) -> None:
        super().showEvent(event)
        self._attach_window_filter()
        if self._pending_initial_spawn and self._settings.enabled and self.width() > 0 and self.height() > 0:
            self._pending_initial_spawn = False
            self._spawn_initial_batch()
            self._request_repaint()
        self._sync_timer()

    def hideEvent(self, event: Any) -> None:
        self.popover.dismiss()
        self._sync_timer()
        super().hideEvent(event)

    def _toast_rect(self) -> QRectF:
        if self._toast_remaining <= 0.0 or not self._toast_text:
            return QRectF()
        w = self._toast_box_w if self._toast_box_w > 0.0 else 120.0
        return QRectF(max(8.0, (self.width() - w) / 2.0), max(12.0, self.height() - self._toast_box_h - 72.0), w, self._toast_box_h)

    def _item_dirty_rect(self, item: DanmakuItem) -> QRectF:
        r = self._expanded_item_rect(item) if (item.hovered or item.paused) else item.rect()
        if item.feedback_text and item.feedback_alpha > 0.0:
            r = r.united(QRectF(r.right() + 4.0, r.top() - 4.0, 52.0, r.height()))
        return r.adjusted(-4.0, -4.0, 4.0, 4.0)

    def _current_dirty_rect(self) -> QRect:
        total = QRectF()
        if self._settings.enabled:
            for item in self._active:
                total = total.united(self._item_dirty_rect(item))
        tr = self._toast_rect()
        if not tr.isEmpty():
            total = total.united(tr.adjusted(-4.0, -4.0, 4.0, 4.0))
        return QRect() if total.isEmpty() else total.toAlignedRect().intersected(self.rect())

    def _request_repaint(self, extra_rect: QRect | None = None, *, full: bool = False) -> None:
        if full:
            self._prev_dirty_rect = QRect()
            self.update()
            return
        cur = self._current_dirty_rect()
        dirty = self._prev_dirty_rect.united(cur) if not self._prev_dirty_rect.isEmpty() else cur
        if extra_rect is not None and not extra_rect.isEmpty():
            dirty = dirty.united(extra_rect)
        self._prev_dirty_rect = cur
        dirty = dirty.intersected(self.rect())
        if not dirty.isEmpty():
            self.update(dirty)

    def _sync_timer(self) -> None:
        can_run = self.isVisible() and not self._is_window_minimized()
        has_toast = self._toast_remaining > 0.0
        bullets_on = self._settings.enabled and not self._paused
        has_active, has_queued = bullets_on and bool(self._active), bullets_on and bool(self._queue)
        if can_run and (has_toast or has_active):
            self._spawn_wake_timer.stop()
            if not self._anim_timer.isActive():
                self._last_tick = self._clock()
                self._anim_timer.start()
        elif can_run and not has_toast and not has_active and has_queued:
            self._anim_timer.stop()
            self._last_tick = None
            _, spawn_interval, _ = _DENSITY_PARAMS[self._settings.density]
            wait_ms = max(16, int(round(max(0.0, spawn_interval - self._spawn_accum) * 1000)))
            if not self._spawn_wake_timer.isActive():
                self._spawn_wake_timer.start(wait_ms)
        else:
            self._anim_timer.stop()
            self._spawn_wake_timer.stop()
            self._last_tick = None

    def _on_spawn_wake(self) -> None:
        if not self.isVisible() or self._is_window_minimized():
            return
        if not self._settings.enabled or self._paused or not self._queue:
            self._sync_timer()
            return
        self._spawn_accum = 0.0
        if self._spawn_item(self._queue[0]):
            self._queue.pop(0)
            self._request_repaint()
        self._sync_timer()

    def _on_tick(self) -> None:
        now = self._clock()
        dt = 0.016 if self._last_tick is None else max(0.0, min(0.05, now - self._last_tick))
        self._last_tick = now
        self.step_animation(dt)

    def step_animation(self, dt_sec: float) -> None:
        """Advance active floating bullets and toast lifetime by *dt_sec*."""
        if dt_sec <= 0.0:
            return
        dirty_change = False
        toast_active = self._toast_remaining > 0.0
        if toast_active:
            dirty_change = True
            self._toast_remaining = max(0.0, self._toast_remaining - dt_sec)
            if self._toast_remaining <= 0.0:
                self._toast_text, self._toast_box_w = "", 0.0

        if not self._settings.enabled or self._paused:
            if toast_active:
                self._sync_timer()
                self._request_repaint()
            return

        remaining: list[DanmakuItem] = []
        for item in self._active:
            if not item.paused and not item.hovered:
                item.x -= item.speed * dt_sec
                dirty_change = True
            if item.feedback_alpha > 0.0:
                item.feedback_alpha = max(0.0, item.feedback_alpha - dt_sec * 1.4)
                if item.feedback_alpha <= 0.0:
                    item.feedback_text = ""
                dirty_change = True
            if item.x + item.width < -12.0:
                if item.comment_id == self._popover_item_id:
                    self.popover.dismiss()
                item.paused = item.hovered = False
                self._queue.append(item)
                dirty_change = True
            else:
                remaining.append(item)
        self._active = remaining

        _, spawn_interval, _ = _DENSITY_PARAMS[self._settings.density]
        self._spawn_accum += dt_sec
        if self._queue and self._spawn_accum >= spawn_interval:
            self._spawn_accum = 0.0
            if self._spawn_item(self._queue[0]):
                self._queue.pop(0)
                dirty_change = True

        self._sync_timer()
        if dirty_change:
            self._request_repaint()

    def _expanded_layout(self, item: DanmakuItem) -> tuple[QRectF, float, dict[str, QRectF]]:
        up_w, btn_w, gap, div_gap, right_pad = (38.0 if item.upvotes > 0 else 24.0), 24.0, 2.0, 6.0, 8.0
        total_w = item.width + div_gap + up_w + gap * 3 + btn_w * 3 + right_pad
        view_w = float(self.width())
        left = max(8.0, min(item.x, max(8.0, view_w - total_w - 8.0))) if view_w > 0 else item.x
        div_x = left + item.width
        btn_h = max(18.0, item.height - 6.0)
        by, cx = item.y + (item.height - btn_h) / 2.0, div_x + div_gap
        rects: dict[str, QRectF] = {}
        for key, width in (("upvote", up_w), ("downvote", btn_w), ("comment", btn_w), ("report", btn_w)):
            rects[key] = QRectF(cx, by, width, btn_h)
            cx += width + gap
        return QRectF(left, item.y, total_w, item.height), div_x, rects

    def _expanded_item_rect(self, item: DanmakuItem) -> QRectF:
        return self._expanded_layout(item)[0]

    def _inline_action_rects(self, item: DanmakuItem) -> dict[str, QRectF]:
        return self._expanded_layout(item)[2]

    def _action_at(self, item: DanmakuItem, pos: QPoint | QPointF) -> str | None:
        pt = QPointF(pos)
        return next((key for key, rect in self._inline_action_rects(item).items() if rect.contains(pt)), None)

    def bullet_at(self, pos: QPoint | QPointF) -> DanmakuItem | None:
        pt = QPointF(pos)
        for item in reversed(self._active):
            if (item.hovered or item.paused) and self._expanded_item_rect(item).adjusted(0.0, -2.0, 0.0, 2.0).contains(pt):
                return item
        return next((item for item in reversed(self._active) if item.rect().contains(pt)), None)

    def open_popover_for(self, target: str | DanmakuItem) -> bool:
        item = target if isinstance(target, DanmakuItem) else next((c for c in self._active if c.comment_id == target), None)
        if item is None:
            return False
        was_open = self.popover.isVisible() or self._popover_item_id is not None
        self._release_popover_pin()
        item.paused = True
        self._popover_item_id = item.comment_id
        self.popover.open_for(
            item, QPoint(int(item.x + 8), int(item.y + item.height)), self.rect(),
            translation_mode=self._settings.translation_mode, target_lang=current_ui_language(),
        )
        if not was_open:
            self.popover_opened.emit()
        self._request_repaint()
        return True

    def apply_vote(self, comment_id: str, vote: int) -> DanmakuItem | None:
        """Apply an optimistic upvote (+1), downvote (-1), or clear (0) with feedback."""
        vote = 1 if vote > 0 else (-1 if vote < 0 else 0)
        target = self._find_item(comment_id)
        if target is None:
            return None
        if target.viewer_vote == 1:
            target.upvotes = max(0, target.upvotes - 1)
        elif target.viewer_vote == -1:
            target.downvotes = max(0, target.downvotes - 1)
        if vote == 1:
            target.upvotes += 1
            target.feedback_text, target.feedback_alpha = "+1", 1.0
        elif vote == -1:
            target.downvotes += 1
            target.feedback_text, target.feedback_alpha = "-1", 1.0
        else:
            target.feedback_text, target.feedback_alpha = "", 0.0
        target.viewer_vote = vote
        if self.popover.current_item is target:
            self.popover.refresh_counts()
        self._request_repaint(self._item_dirty_rect(target).toAlignedRect())
        return target

    def confirm_vote(self, comment_id: str, vote: int, upvotes: int, downvotes: int) -> None:
        """Replace the optimistic vote and counts with the server receipt."""
        target = self._find_item(comment_id)
        if target is None:
            return
        target.viewer_vote = 1 if vote > 0 else (-1 if vote < 0 else 0)
        target.upvotes, target.downvotes = upvotes, downvotes
        if self.popover.current_item is target:
            self.popover.refresh_counts()
        self._request_repaint(self._item_dirty_rect(target).toAlignedRect())

    def _find_item(self, comment_id: str) -> DanmakuItem | None:
        return next((item for item in self._comments if item.comment_id == comment_id), None)

    def _release_popover_pin(self) -> None:
        if self._popover_item_id is None:
            return
        pinned = self._find_item(self._popover_item_id)
        if pinned is not None:
            pinned.paused = False
        self._popover_item_id = None

    def _on_popover_vote(self, comment_id: str, new_vote: int) -> None:
        self.apply_vote(comment_id, new_vote)
        self.comment_voted.emit(comment_id, new_vote)

    def _on_popover_report(self, comment_id: str, reason_key: str) -> None:
        item = self._find_item(comment_id)
        if item is not None:
            item.feedback_text, item.feedback_alpha = gallery_tr("gallery_danmaku_reported"), 1.0
        self.comment_reported.emit(comment_id, reason_key)
        self._request_repaint()

    @pyqtSlot()
    def _on_popover_closed(self) -> None:
        self._release_popover_pin()
        self.popover_closed.emit()
        self._request_repaint()

    def _inline_tooltip(self, item: DanmakuItem, action: str | None) -> str:
        key = {
            "upvote": "gallery_danmaku_upvote", "downvote": "gallery_danmaku_downvote",
            "comment": "gallery_btn_comment", "report": "gallery_danmaku_report",
        }.get(action or "")
        if key:
            return gallery_tr(key)
        _, is_translated = item.resolved_text(self._settings.translation_mode, self._ui_lang)
        return original_comment_tooltip(item.content) if is_translated else ""

    def mouseMoveEvent(self, event: QMouseEvent | None) -> None:
        if event is None or not self._settings.enabled:
            super().mouseMoveEvent(event)
            return
        hit = self.bullet_at(event.position())
        hit_id = hit.comment_id if hit is not None else None
        action = self._action_at(hit, event.position()) if hit is not None else None
        if hit_id != self._hovered_id or action != self._hovered_action:
            for item in self._active:
                item.hovered = item.comment_id == hit_id
            self._hovered_id, self._hovered_action = hit_id, action
            want_pointing = hit is not None
            if want_pointing != self._last_cursor_pointing:
                self._last_cursor_pointing = want_pointing
                self.setCursor(Qt.CursorShape.PointingHandCursor if want_pointing else Qt.CursorShape.ArrowCursor)
            tip = self._inline_tooltip(hit, action) if hit is not None else ""
            if tip != self.toolTip():
                self.setToolTip(tip)
            QToolTip.hideText()
            self._request_repaint()
        super().mouseMoveEvent(event)

    def leaveEvent(self, event: Any) -> None:
        changed = self._hovered_id is not None or self._hovered_action is not None
        for item in self._active:
            if item.hovered:
                item.hovered = False
                changed = True
        if changed or self._last_cursor_pointing:
            self._clear_hover_state()
            self.setCursor(Qt.CursorShape.ArrowCursor)
            self._request_repaint()
        super().leaveEvent(event)

    def mousePressEvent(self, event: QMouseEvent | None) -> None:
        if event is None or not self._settings.enabled:
            super().mousePressEvent(event)
            return
        if event.button() == Qt.MouseButton.LeftButton:
            hit = self.bullet_at(event.position())
            if hit is not None:
                action = self._action_at(hit, event.position()) if (hit.hovered or hit.paused) else None
                if action in ("upvote", "downvote"):
                    if is_actionable_comment_id(hit.comment_id):
                        direction = 1 if action == "upvote" else -1
                        self._on_popover_vote(hit.comment_id, 0 if hit.viewer_vote == direction else direction)
                    event.accept()
                    return
                if action == "comment":
                    self.comments_drawer_requested.emit()
                    event.accept()
                    return
                if action == "report":
                    if is_actionable_comment_id(hit.comment_id) and self.open_popover_for(hit):
                        if self.popover.report_panel.isHidden():
                            self.popover._toggle_report_panel()
                    event.accept()
                    return
                self.open_popover_for(hit)
                event.accept()
                return
            if self.popover.isVisible():
                self.popover.dismiss()
                event.accept()
                return
        super().mousePressEvent(event)

    def _pill_colors(self, is_own: bool, *, focused: bool = False) -> tuple[QColor, QColor | None, QColor, int | None]:
        op, is_light = self._settings.opacity, self._theme == "light"
        if focused:
            pill_alpha = min(1.0, max(0.75, op * 0.92)) if is_light else min(1.0, op * 0.84)
            text_alpha = min(1.0, op)
            border = QColor(self._accent_color)
            border.setAlpha(int(text_alpha * 220))
        else:
            if is_light:
                pill_alpha = min(1.0, max(0.55, op * (0.90 if is_own else 0.80)))
                border = QColor(self._accent_color if is_own else palette("light")["borderStrong"])
                border.setAlpha(int(min(1.0, op) * (220 if is_own else 190)))
            else:
                pill_alpha = min(1.0, op * (0.62 if is_own else 0.45))
                border = QColor(self._accent_color) if is_own else None
                if border is not None:
                    border.setAlpha(int(min(1.0, op) * 210))
            text_alpha = min(1.0, op * (0.98 if is_light else 0.96))
        fill = QColor(255, 255, 255, int(pill_alpha * 255)) if is_light else QColor(15, 17, 21, int(pill_alpha * 255))
        text_fg = QColor(17, 24, 39, int(text_alpha * 255)) if is_light else QColor(255, 255, 255, int(text_alpha * 255))
        return fill, border, text_fg, (None if is_light else int(text_alpha * 180))

    def _bullet_pixmap(self, item: DanmakuItem, display_text: str, dpr: float) -> QPixmap:
        """Rasterize an unfocused danmaku pill into a DPR-scaled QPixmap for crisp sub-pixel motion."""
        rounded_dpr = round(max(1.0, dpr), 2)
        cache_key = (item.comment_id, display_text, self._settings.font_size, round(self._settings.opacity, 3), rounded_dpr, item.is_own, self._theme)
        cached = self._pixmap_cache.get(cache_key)
        if cached is not None:
            self._pixmap_cache.move_to_end(cache_key)
            return cached
        while len(self._pixmap_cache) >= 128:
            self._pixmap_cache.popitem(last=False)

        pm = QPixmap(max(1, int(math.ceil(item.width * rounded_dpr))), max(1, int(math.ceil(item.height * rounded_dpr))))
        pm.fill(Qt.GlobalColor.transparent)
        pm.setDevicePixelRatio(rounded_dpr)

        p = QPainter(pm)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        p.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)
        p.setFont(self._font())
        local_rect = QRectF(0.0, 0.0, item.width, item.height)
        fill, border, text_fg, shadow_alpha = self._pill_colors(item.is_own, focused=False)
        _paint_pill(p, local_rect, fill, border, 1.2 if item.is_own else 1.0, local_rect, display_text, text_fg, shadow_alpha)
        p.end()
        self._pixmap_cache[cache_key] = pm
        return pm

    def _paint_inline_actions(
        self, painter: QPainter, item: DanmakuItem, div_x: float, action_rects: dict[str, QRectF],
        base_alpha: float, accent_color: QColor, danger_color: QColor,
    ) -> None:
        actionable, is_light = is_actionable_comment_id(item.comment_id), self._theme == "light"
        painter.setPen(QPen(QColor(17, 24, 39, 55) if is_light else QColor(255, 255, 255, 65), 1.0))
        painter.drawLine(QPointF(div_x, item.y + 5.0), QPointF(div_x, item.y + item.height - 5.0))

        icon_font = self._sized_font(max(11, int(self._settings.font_size * 0.72)), QFont.Weight.DemiBold)
        painter.setFont(icon_font)
        muted = QColor(55, 65, 81, 225 if actionable else 115) if is_light else QColor(225, 230, 238, 220 if actionable else 110)
        hover_fg = QColor(17, 24, 39, 250) if is_light else QColor(255, 255, 255, 245)
        hover_bg = QColor(17, 24, 39) if is_light else QColor(255, 255, 255)

        for key, r in action_rects.items():
            is_hovered = item.hovered and self._hovered_action == key
            is_active = (key == "upvote" and item.viewer_vote == 1) or (key == "downvote" and item.viewer_vote == -1)
            if is_hovered or is_active:
                pill_bg = QColor(accent_color if (key == "upvote" and is_active) else danger_color if (key == "downvote" and is_active) else hover_bg)
                pill_bg.setAlpha(185 if is_active else (28 if is_light else 38))
                painter.fillPath(_rounded_path(r, r.height() / 2.0), pill_bg)

            fg = (
                QColor(255, 255, 255) if is_active
                else QColor(accent_color) if (key == "upvote" and is_hovered)
                else QColor(danger_color) if (key in ("downvote", "report") and is_hovered)
                else hover_fg if is_hovered else muted
            )
            fg.setAlpha(int(min(1.0, base_alpha + 0.15) * fg.alpha()))
            painter.setPen(fg)

            if key == "upvote" and item.upvotes > 0:
                count_str = str(item.upvotes)
                count_w = QFontMetricsF(icon_font).horizontalAdvance(count_str)
                start_x = r.center().x() - (14.0 + count_w) / 2.0
                draw_community_icon(painter, "arrow_up", QRectF(start_x, r.center().y() - 5.5, 11.0, 11.0), fg, stroke_width=1.45)
                painter.drawText(QRectF(start_x + 14.0, r.top(), count_w + 2.0, r.height()), Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, count_str)
            else:
                icon_name, sz, sw = ("arrow_up", 12.0, 1.45) if key == "upvote" else _INLINE_ICON_SPECS[key]
                draw_community_icon(painter, icon_name, QRectF(r.center().x() - sz / 2.0, r.center().y() - sz / 2.0, sz, sz), fg, stroke_width=sw)

    def _paint_feedback(self, painter: QPainter, item: DanmakuItem, anchor_rect: QRectF, font: QFont) -> None:
        if not item.feedback_text or item.feedback_alpha <= 0.0:
            return
        painter.setFont(font)
        fb_color = QColor(self._accent_color)
        fb_color.setAlpha(int(item.feedback_alpha * 255))
        painter.setPen(fb_color)
        painter.drawText(QRectF(anchor_rect.right() + 4.0, anchor_rect.top() - 4.0, 48.0, anchor_rect.height()), Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, item.feedback_text)

    def _paint_toast(self, painter: QPainter, accent_color: QColor) -> None:
        if self._toast_remaining <= 0.0 or not self._toast_text:
            return
        is_light = self._theme == "light"
        alpha = min(1.0, self._toast_remaining / 0.45) if self._toast_remaining < 0.45 else 1.0
        painter.setFont(self._sized_font(13, QFont.Weight.Medium))
        toast_rect = self._toast_rect()
        toast_path = _rounded_path(toast_rect, toast_rect.height() / 2.0)
        painter.fillPath(toast_path, QColor(255, 255, 255, int(alpha * 242)) if is_light else QColor(15, 17, 21, int(alpha * 225)))
        border = QColor(accent_color)
        border.setAlpha(int(alpha * 210))
        painter.setPen(QPen(border, 1.0))
        painter.drawPath(toast_path)

        check_rect = QRectF(toast_rect.left() + 12.0, toast_rect.center().y() - 6.5, 13.0, 13.0)
        draw_community_icon(painter, "check", check_rect, QColor(accent_color.red(), accent_color.green(), accent_color.blue(), int(alpha * 250)), stroke_width=1.7)
        painter.setPen(QColor(17, 24, 39, int(alpha * 250)) if is_light else QColor(255, 255, 255, int(alpha * 250)))
        painter.drawText(QRectF(check_rect.right() + 6.0, toast_rect.top(), max(20.0, toast_rect.width() - 36.0), toast_rect.height()), Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, self._toast_text)

    def paintEvent(self, _event: QPaintEvent | None) -> None:
        has_bullets = self._settings.enabled and bool(self._active)
        has_toast = self._toast_remaining > 0.0 and bool(self._toast_text)
        if not has_bullets and not has_toast:
            return
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)

        base_font = self._font()
        mode, target_lang, dpr = self._settings.translation_mode, self._ui_lang, float(self.devicePixelRatioF() or 1.0)
        focused_items: list[DanmakuItem] = []

        if has_bullets:
            for item in self._active:
                rect = item.rect()
                if item.hovered or item.paused:
                    focused_items.append(item)
                elif rect.right() >= 0 and rect.left() <= self.width():
                    display_text, _ = item.bullet_text(mode, target_lang)
                    painter.drawPixmap(QPointF(item.x, item.y), self._bullet_pixmap(item, display_text, dpr))
                    self._paint_feedback(painter, item, rect, base_font)

            for item in focused_items:
                display_text, _ = item.bullet_text(mode, target_lang)
                exp_rect, div_x, action_rects = self._expanded_layout(item)
                fill, border, text_fg, shadow_alpha = self._pill_colors(item.is_own, focused=True)
                painter.setFont(base_font)
                _paint_pill(painter, exp_rect, fill, border, 1.0, QRectF(exp_rect.left(), exp_rect.top(), item.width, exp_rect.height()), display_text, text_fg, shadow_alpha)
                self._paint_inline_actions(painter, item, div_x, action_rects, self._settings.opacity, self._accent_color, self._danger_color)
                self._paint_feedback(painter, item, exp_rect, base_font)

        self._paint_toast(painter, self._accent_color)
        painter.end()
