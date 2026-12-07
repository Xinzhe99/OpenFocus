"""In-canvas OpenFocus Gallery Showcase widget.

Features zero-black-bar blurred-backdrop aspect adaptation, fusion-busy compute
avoidance, ref-counted slideshow pauses, Spec 3.3 HUD layout, and a nested
comment/reply drawer.
"""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, field, replace
import os
from typing import Any, Callable, Mapping, Sequence
from uuid import uuid4

import numpy as np
from PyQt6.QtCore import QEvent, QPoint, QRect, QRectF, QSize, Qt, pyqtSignal, pyqtSlot
from PyQt6.QtGui import QColor, QImage, QKeyEvent, QMouseEvent, QPainter, QPaintEvent, QPixmap, QResizeEvent
from PyQt6.QtWidgets import QFrame, QLabel, QMenu, QProgressBar, QPushButton, QScrollArea, QSizePolicy, QWidget

from core.gallery_media import format_exif_summary
from core.gallery_state import GalleryComment
from locales import trans
from locales.gallery_i18n import current_ui_language, resolve_comment_translation, should_display_comment_for_mode
from ui._qt_builders import make_button, make_hbox, make_vbox
from utils.community_icons import community_icon, community_icon_color
from utils.design_tokens import FONT, RADIUS, SPACE, WEIGHT, palette, rgba
from utils.frame_pixels import is_qobject_alive
from widgets.danmaku_overlay import (
    DANMAKU_COOLDOWN_SEC,
    DANMAKU_MAX_CHARS,
    REPORT_REASONS,
    DanmakuOverlay,
    DanmakuSettings,
    _field,
    _first_field,
    _make_label,
    _make_timer,
    _normalize_vote,
    _tag_widget,
    gallery_tr as _tr,
    is_actionable_comment_id,
    report_reason_label,
)

_EDGE_CURSORS: dict[Qt.Edge, Qt.CursorShape] = {
    Qt.Edge.LeftEdge | Qt.Edge.TopEdge: Qt.CursorShape.SizeFDiagCursor,
    Qt.Edge.RightEdge | Qt.Edge.BottomEdge: Qt.CursorShape.SizeFDiagCursor,
    Qt.Edge.RightEdge | Qt.Edge.TopEdge: Qt.CursorShape.SizeBDiagCursor,
    Qt.Edge.LeftEdge | Qt.Edge.BottomEdge: Qt.CursorShape.SizeBDiagCursor,
    Qt.Edge.LeftEdge: Qt.CursorShape.SizeHorCursor,
    Qt.Edge.RightEdge: Qt.CursorShape.SizeHorCursor,
    Qt.Edge.TopEdge: Qt.CursorShape.SizeVerCursor,
    Qt.Edge.BottomEdge: Qt.CursorShape.SizeVerCursor,
}


def _make_hud_btn(
    parent: QWidget, object_name: str, on_click: Callable[..., Any] | None = None, *,
    control_id: str | None = None, icon_size: int | None = None, checkable: bool = False, no_focus: bool = False,
) -> QPushButton:
    btn = make_button("", on_click, checkable=checkable, control_id=control_id, object_name=object_name, parent=parent)
    btn.setCursor(Qt.CursorShape.PointingHandCursor)
    if icon_size is not None:
        btn.setIconSize(QSize(icon_size, icon_size))
    if no_focus:
        btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
    return btn


def _exec_report_menu(
    parent: QWidget, global_pos: QPoint, on_select: Callable[[str], Any], *, object_name: str | None = None
) -> None:
    menu = QMenu(parent)
    if object_name:
        menu.setObjectName(object_name)
    for reason in REPORT_REASONS:
        menu.addAction(report_reason_label(reason)).triggered.connect(lambda _checked=False, r=reason: on_select(r))
    try:
        menu.exec(global_pos)
    finally:
        menu.deleteLater()


@dataclass
class ShowcaseWork:
    """Normalized showcase slide item compatible with GalleryWork and API dicts."""

    id: str
    title: str = ""
    author_id: str = ""
    author_nickname: str = ""
    source_badge: str | None = None
    openfocus_badge: bool = False
    allow_download: bool = True
    like_count: int = 0
    viewer_liked: bool = False
    viewer_following: bool = False
    comment_count: int = 0
    download_count: int = 0
    exif: dict[str, Any] = field(default_factory=dict)
    ai_tags: tuple[str, ...] = ()
    image_url: str = ""
    thumb_url: str = ""
    local_path: str = ""
    pixmap: QPixmap | None = None
    comments: list[Any] = field(default_factory=list)

    def has_local_image(self) -> bool:
        return bool((self.pixmap is not None and not self.pixmap.isNull()) or (self.local_path and os.path.isfile(self.local_path)))

    def load_local_pixmap(self) -> QPixmap | None:
        if self.pixmap is not None and not self.pixmap.isNull():
            return self.pixmap
        if self.local_path and os.path.isfile(self.local_path):
            pm = QPixmap(self.local_path)
            if not pm.isNull():
                self.pixmap = pm
                return pm
        return None

    @classmethod
    def from_any(cls, obj: Any) -> "ShowcaseWork":
        if isinstance(obj, cls):
            return obj
        raw_badge = _field(obj, "source_badge", None)
        badge = str(raw_badge).strip().lower() if raw_badge else None
        allow_dl = _field(obj, "allow_download", True)
        raw_exif, raw_tags = _field(obj, "exif", None), _first_field(obj, ("ai_tags", "tags"), ()) or ()
        pixmap = _field(obj, "pixmap", None)
        pixmap = QPixmap.fromImage(pixmap) if isinstance(pixmap, QImage) else (pixmap if isinstance(pixmap, QPixmap) else None)
        comments = list(_field(obj, "comments", None) or ())
        comment_count = int(_first_field(obj, ("comment_count", "comments_count"), 0) or 0)
        return cls(
            id=str(_first_field(obj, ("id", "work_id"), "") or ""),
            title=str(_field(obj, "title", "") or ""),
            author_id=str(_first_field(obj, ("author_id", "user_id"), "") or ""),
            author_nickname=str(_first_field(obj, ("author_nickname", "author_name", "nickname"), "") or ""),
            source_badge=badge if badge in ("ad", "following") else None,
            openfocus_badge=bool(_field(obj, "openfocus_badge", False)),
            allow_download=True if allow_dl is None else bool(allow_dl),
            like_count=int(_first_field(obj, ("like_count", "likes_count"), 0) or 0),
            viewer_liked=bool(_first_field(obj, ("viewer_liked", "liked_by_me"), False)),
            viewer_following=bool(_first_field(obj, ("viewer_following", "author_followed_by_me"), False)),
            comment_count=len(comments) if comments and comment_count == 0 else comment_count,
            download_count=int(_first_field(obj, ("download_count", "downloads_count"), 0) or 0),
            exif=dict(raw_exif) if isinstance(raw_exif, Mapping) else {},
            ai_tags=tuple(str(t) for t in raw_tags if t),
            image_url=str(_first_field(obj, ("image_url", "full_url", "url"), "") or ""),
            thumb_url=str(_first_field(obj, ("thumb_url", "thumbnail_url"), "") or ""),
            local_path=str(_first_field(obj, ("local_path", "cache_path", "file_path"), "") or ""),
            pixmap=pixmap,
            comments=comments,
        )


def _build_blurred_background(source: QPixmap, target_size: QSize | None = None) -> QPixmap:
    """Compute a static 160 px Gaussian-blurred proxy QPixmap once per slide."""
    if source.isNull():
        w = max(1, target_size.width()) if target_size is not None else 160
        h = max(1, target_size.height()) if target_size is not None else 90
        fallback = QPixmap(min(160, w), min(160, h))
        fallback.fill(QColor(palette("dark")["canvas"]))
        return fallback

    src_w, src_h = max(1, source.width()), max(1, source.height())
    work_w, work_h = (160, max(32, round(160 * src_h / src_w))) if src_w >= src_h else (max(32, round(160 * src_w / src_h)), 160)
    img = source.scaled(work_w, work_h, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation).toImage().convertToFormat(QImage.Format.Format_RGBA8888)
    ptr = img.bits()
    ptr.setsize(img.sizeInBytes())
    iw, ih = img.width(), img.height()

    try:
        import cv2

        arr = cv2.GaussianBlur(np.frombuffer(ptr, dtype=np.uint8).reshape((ih, iw, 4)).copy(), (31, 31), 0)
        blurred_qimg = QImage(arr.data, iw, ih, iw * 4, QImage.Format.Format_RGBA8888).copy()
    except Exception:
        try:
            from PIL import Image, ImageFilter

            raw = Image.frombytes("RGBA", (iw, ih), bytes(ptr)).filter(ImageFilter.GaussianBlur(radius=12)).tobytes("raw", "RGBA")
            blurred_qimg = QImage(raw, iw, ih, iw * 4, QImage.Format.Format_RGBA8888).copy()
        except Exception:
            blurred_qimg = img

    proxy = QPixmap.fromImage(blurred_qimg)
    painter = QPainter(proxy)
    painter.fillRect(0, 0, proxy.width(), proxy.height(), QColor(0, 0, 0, 72))
    painter.end()
    return proxy


class StaticBlurBackgroundCache:
    """Bounded LRU cache of 160 px static blurred background proxies per ``work_id``."""

    def __init__(self, max_entries: int = 24) -> None:
        self._max_entries = max(1, int(max_entries))
        self._entries: OrderedDict[str, tuple[int | None, QPixmap]] = OrderedDict()
        self.compute_count, self.cache_hits = 0, 0

    def get(self, work_id: str, size: QSize | None = None) -> QPixmap | None:
        del size
        cached = self._entries.get(str(work_id))
        if cached is not None:
            self._entries.move_to_end(str(work_id))
            self.cache_hits += 1
            return cached[1]
        return None

    def put(self, work_id: str, size: QSize | None, pixmap: QPixmap, *, source_key: int | None = None) -> None:
        del size
        key = str(work_id)
        self._entries[key] = (source_key, pixmap)
        self._entries.move_to_end(key)
        while len(self._entries) > self._max_entries:
            self._entries.popitem(last=False)

    def get_or_build(self, work_id: str, source: QPixmap, size: QSize | None = None) -> QPixmap:
        key, source_key = str(work_id), source.cacheKey()
        cached = self._entries.get(key)
        if cached is not None and cached[0] in (None, source_key):
            self._entries.move_to_end(key)
            self.cache_hits += 1
            return cached[1]
        built = _build_blurred_background(source, size)
        self.compute_count += 1
        self.put(key, size, built, source_key=source_key)
        return built

    def invalidate_work(self, work_id: str) -> None:
        self._entries.pop(str(work_id), None)

    def clear(self) -> None:
        self._entries.clear()

    def __len__(self) -> int:
        return len(self._entries)


def _is_reply_comment(comment: Any) -> bool:
    return bool(_field(comment, "is_reply", False) or _field(comment, "is_author_reply", False) or _field(comment, "parent_id", None))


class CommentReplyDrawer(QFrame):
    """Expandable comment & reply drawer showing top-level comments and author replies."""

    drawer_opened = pyqtSignal()
    drawer_closed = pyqtSignal()
    comment_voted = pyqtSignal(str, int)
    comment_reported = pyqtSignal(str, str)
    comment_deleted = pyqtSignal(str)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._theme, self._translation_mode, self._is_open = "dark", "auto", False
        self._comments: list[Any] = []
        _tag_widget(self, "gallery_comment_drawer", "gallery_comment_drawer", styled_bg=True)

        root = make_vbox(self, margins=SPACE["md"], spacing=SPACE["sm"])
        header = make_hbox()
        self.lbl_title = _make_label(self, "commentDrawerTitle")
        self.btn_close = _make_hud_btn(self, "btn_comment_drawer_close", self.close_drawer, icon_size=12)
        self.btn_close.setFixedSize(24, 24)
        self.btn_close.setFlat(True)
        header.addWidget(self.lbl_title, 1)
        header.addWidget(self.btn_close)
        root.addLayout(header)

        self.scroll = _tag_widget(QScrollArea(self), "commentDrawerScroll")
        self.scroll.setWidgetResizable(True)
        self.scroll.setFrameShape(QFrame.Shape.NoFrame)
        self.list_container = QWidget(self.scroll)
        self.list_layout = make_vbox(self.list_container, margins=0, spacing=SPACE["sm"])
        self.list_layout.addStretch(1)
        self.scroll.setWidget(self.list_container)
        root.addWidget(self.scroll, 1)

        self.apply_theme(self._theme)
        self.retranslate()
        self.hide()

    def set_translation_mode(self, mode: str) -> None:
        self._translation_mode = mode if mode in ("auto", "original", "same_language") else "auto"
        self._rebuild_rows()

    def is_open(self) -> bool:
        return self._is_open

    def open_drawer(self) -> None:
        was_open = self._is_open
        self._is_open = True
        self.show()
        self.raise_()
        if not was_open:
            self.drawer_opened.emit()

    def close_drawer(self) -> None:
        if not self._is_open:
            self.hide()
            return
        self._is_open = False
        self.hide()
        self.drawer_closed.emit()

    def set_comments(self, comments: Sequence[Any]) -> None:
        self._comments = list(comments)
        self._rebuild_rows()

    def retranslate(self) -> None:
        self.lbl_title.setText(_tr("gallery_comments_title"))
        self.btn_close.setToolTip(_tr("gallery_close"))
        self._rebuild_rows()

    def _sync_drawer_icons(self) -> None:
        self.btn_close.setIcon(community_icon("close", community_icon_color(self._theme, "muted"), size=12, stroke_width=1.5))
        for btn_up in self.list_container.findChildren(QPushButton, "btn_comment_upvote"):
            role = "accent" if btn_up.isChecked() else "muted"
            btn_up.setIcon(community_icon("arrow_up", community_icon_color(self._theme, role), size=11, stroke_width=1.5))
            btn_up.setIconSize(QSize(11, 11))

    def apply_theme(self, theme: str) -> None:
        self._theme = theme
        p = palette(theme)
        bg = rgba(p["surface"], 0.96 if theme == "light" else 0.94)
        card_bg = rgba(p["surfaceHover"], 0.90 if theme == "light" else 0.85)
        self.setStyleSheet(
            f"QFrame#gallery_comment_drawer {{ background-color: {bg}; border-left: 1px solid {p['borderStrong']}; border-radius: {RADIUS['md']}px; }}"
            " QScrollArea#commentDrawerScroll, QScrollArea#commentDrawerScroll > QWidget > QWidget { background: transparent; }"
            f" QLabel#commentDrawerTitle {{ color: {p['text']}; font-size: {FONT['subtitle']}pt; font-weight: {WEIGHT['semibold']}; background: transparent; }}"
            f" QLabel#commentAuthor {{ color: {p['text']}; font-size: {FONT['caption']}pt; font-weight: {WEIGHT['semibold']}; background: transparent; }}"
            f" QLabel#commentAuthorTag {{ background-color: {p['accentSoft']}; color: {p['accentSoftText']}; border-radius: {RADIUS['xs']}px; padding: 1px 5px; font-size: {FONT['caption']}pt; }}"
            f" QLabel#commentBody {{ color: {p['text']}; font-size: {FONT['body']}pt; background: transparent; }}"
            f" QLabel#commentEmpty {{ color: {p['textMuted']}; font-size: {FONT['body']}pt; background: transparent; }}"
            f" QFrame#commentCard, QFrame#replyCard {{ background-color: {card_bg}; border: 1px solid {p['border']}; border-radius: {RADIUS['sm']}px; }}"
            f" QPushButton {{ background: transparent; color: {p['textMuted']}; border: none; font-size: {FONT['caption']}pt; padding: 2px 4px; }}"
            f" QPushButton:hover {{ color: {p['text']}; }}"
            f" QPushButton:checked {{ color: {p['accent']}; font-weight: {WEIGHT['semibold']}; }}"
        )
        self._sync_drawer_icons()

    def _clear_rows(self) -> None:
        while self.list_layout.count():
            w = self.list_layout.takeAt(0).widget()
            if w is not None:
                w.hide()
                w.setParent(None)
                w.deleteLater()

    def _rebuild_rows(self) -> None:
        self._clear_rows()
        lang, mode = current_ui_language(), self._translation_mode
        top_level, flat_replies, orphan_replies = [], [], []
        replies_by_parent: dict[str, list[Any]] = {}
        seen_reply_ids: dict[str, set[str]] = {}
        top_ids: set[str] = set()

        def _append_reply(pid: str, reply: Any) -> None:
            rid = str(_first_field(reply, ("id", "comment_id"), "") or "")
            seen = seen_reply_ids.setdefault(pid, set())
            if rid:
                if rid in seen:
                    return
                seen.add(rid)
            replies_by_parent.setdefault(pid, []).append(reply)

        for c in self._comments:
            if _is_reply_comment(c):
                flat_replies.append(c)
                continue
            cid = str(_first_field(c, ("id", "comment_id"), "") or "")
            top_level.append(c)
            if cid:
                top_ids.add(cid)
            for rep in _field(c, "replies", ()) or ():
                _append_reply(cid, rep) if cid else orphan_replies.append(rep)

        for c in flat_replies:
            pid = str(_field(c, "parent_id", None) or "")
            _append_reply(pid, c) if (pid and pid in top_ids) else orphan_replies.append(c)

        def _add_card(comment: Any, *, is_reply: bool) -> None:
            if should_display_comment_for_mode(comment, mode, lang):
                self.list_layout.addWidget(self._make_comment_card(comment, is_reply=is_reply))

        for comment in top_level:
            cid = str(_first_field(comment, ("id", "comment_id"), "") or "")
            _add_card(comment, is_reply=False)
            for reply in replies_by_parent.get(cid, ()):
                _add_card(reply, is_reply=True)
        for reply in orphan_replies:
            _add_card(reply, is_reply=True)
        if self.list_layout.count() == 0:
            self.list_layout.addWidget(_make_label(self.list_container, "commentEmpty", _tr("gallery_comments_empty")))
        self.list_layout.addStretch(1)

    def _make_comment_card(self, comment: Any, *, is_reply: bool) -> QWidget:
        wrapper = QWidget(self.list_container)
        make_hbox(wrapper, margins=(SPACE["lg"] if is_reply else 0, 0, 0, 0), spacing=0)
        card = _tag_widget(QFrame(wrapper), "replyCard" if is_reply else "commentCard")
        layout = make_vbox(card, margins=(SPACE["sm"], SPACE["xs"], SPACE["sm"], SPACE["xs"]), spacing=SPACE["xs"])

        cid = str(_first_field(comment, ("id", "comment_id"), "") or "")
        author = str(_first_field(comment, ("author_nickname", "author_name", "nickname"), "") or "")
        content = str(_field(comment, "content", "") or "")
        upvotes = int(_first_field(comment, ("upvotes", "upvote_count"), 0) or 0)
        viewer_vote = _normalize_vote(_first_field(comment, ("viewer_vote", "my_vote"), 0))
        is_author = bool(_first_field(comment, ("is_author", "is_work_author", "is_author_reply"), False))
        can_delete = bool(_first_field(comment, ("can_delete", "is_mine"), False))
        actionable = is_actionable_comment_id(cid)

        meta = make_hbox(spacing=SPACE["xs"])
        meta.addWidget(_make_label(card, "commentAuthor", author))
        if is_author:
            meta.addWidget(_make_label(card, "commentAuthorTag", _tr("gallery_comments_author_badge")))
        meta.addStretch(1)
        layout.addLayout(meta)

        display_text, is_translated = resolve_comment_translation(comment, mode=self._translation_mode, target_lang=current_ui_language())
        lbl_body = _make_label(card, "commentBody", display_text, plain=True, wrap=True)
        layout.addWidget(lbl_body)

        actions = make_hbox(spacing=SPACE["xs"])
        next_vote = 0 if viewer_vote == 1 else 1
        btn_up = _make_hud_btn(
            card, "btn_comment_upvote",
            (lambda _c=False, i=cid, nv=next_vote: self.comment_voted.emit(i, nv)) if actionable else None,
            icon_size=11, checkable=True,
        )
        btn_up.setText(f"{upvotes}")
        btn_up.setIcon(community_icon("arrow_up", community_icon_color(self._theme, "accent" if viewer_vote == 1 else "muted"), size=11, stroke_width=1.5))
        btn_up.setEnabled(actionable)
        btn_up.setChecked(viewer_vote == 1)
        actions.addWidget(btn_up)

        btn_rep = _make_hud_btn(card, "btn_comment_report")
        btn_rep.setText(_tr("gallery_btn_report"))
        btn_rep.setEnabled(actionable)
        if actionable:
            btn_rep.clicked.connect(lambda _c=False, i=cid, b=btn_rep: self._open_report_menu(i, b))
        actions.addWidget(btn_rep)

        if is_translated:
            btn_toggle = _make_hud_btn(card, "btn_toggle_comment_translation")
            btn_toggle.setText(_tr("gallery_danmaku_toggle_original"))
            showing_translated = [True]

            def _toggle(_checked: bool = False) -> None:
                showing_translated[0] = not showing_translated[0]
                lbl_body.setText(display_text if showing_translated[0] else content)
                btn_toggle.setText(_tr("gallery_danmaku_toggle_original") if showing_translated[0] else _tr("gallery_danmaku_toggle_translated"))

            btn_toggle.clicked.connect(_toggle)
            actions.addWidget(btn_toggle)

        if actionable and can_delete:
            btn_del = _make_hud_btn(card, f"btn_delete_comment_{cid}", lambda _c=False, i=cid: self.comment_deleted.emit(i))
            btn_del.setText(_tr("gallery_comments_delete"))
            actions.addWidget(btn_del)

        actions.addStretch(1)
        layout.addLayout(actions)
        wrapper.layout().addWidget(card)
        return wrapper

    def _open_report_menu(self, comment_id: str, anchor_btn: QPushButton) -> None:
        _exec_report_menu(self, anchor_btn.mapToGlobal(QPoint(0, anchor_btn.height())), lambda r: self.comment_reported.emit(comment_id, r))


class GalleryShowcaseWidget(QWidget):
    """In-canvas showcase widget with static blurred backdrop, danmaku, and HUD."""

    like_toggled = pyqtSignal(str, bool)
    comment_submitted = pyqtSignal(str, str, str)
    comment_voted = pyqtSignal(str, int)
    comment_reported = pyqtSignal(str, str)
    comment_deleted = pyqtSignal(str)
    download_requested = pyqtSignal(str)
    fullscreen_requested = pyqtSignal()
    report_work_requested = pyqtSignal(str, str)
    author_clicked = pyqtSignal(str)
    slide_changed = pyqtSignal(str)
    prefetch_requested = pyqtSignal(str)
    danmaku_settings_changed = pyqtSignal(object)

    def __init__(
        self,
        parent: QWidget | None = None,
        *,
        slide_interval_sec: float = 5.0,
        blur_cache: StaticBlurBackgroundCache | None = None,
        danmaku_settings: DanmakuSettings | None = None,
        prefetch_callback: Callable[[str], None] | None = None,
        clock: Callable[[], float] | None = None,
        auto_retranslate: bool = False,
    ) -> None:
        super().__init__(parent)
        _tag_widget(self, "gallery_showcase", "gallery_showcase")
        self.setMinimumSize(320, 200)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

        self._theme, self._current_index, self._draft_work_id = "dark", -1, None
        self._works: list[ShowcaseWork] = []
        self._slide_interval_sec = max(1.0, float(slide_interval_sec))
        self._fusion_busy, self._allow_background_prefetch, self._top_right_inset = False, True, 0
        self._pause_reasons: dict[str, int] = {}
        self._blur_cache = blur_cache if blur_cache is not None else StaticBlurBackgroundCache()
        self._cached_bg_pixmap = self._cached_bg_key = self._cached_fg_pixmap = self._cached_fg_key = None
        self._prefetch_callback = prefetch_callback
        self._prefetched_ids: set[str] = set()

        self.danmaku_overlay = DanmakuOverlay(self, settings=danmaku_settings, clock=clock, controls_parent=self, auto_retranslate=False)
        self.danmaku_overlay.composer_opened.connect(self._on_composer_opened)
        self.danmaku_overlay.composer_closed.connect(self._on_composer_closed)
        self.danmaku_overlay.popover_opened.connect(self._pause_for_popover)
        self.danmaku_overlay.popover_closed.connect(self._resume_from_popover)
        self.danmaku_overlay.comment_submitted.connect(self._on_danmaku_submitted)
        self.danmaku_overlay.comment_voted.connect(self.comment_voted.emit)
        self.danmaku_overlay.comment_reported.connect(self.comment_reported.emit)
        self.danmaku_overlay.comments_drawer_requested.connect(self.toggle_comment_drawer)

        self.comment_drawer = CommentReplyDrawer(self)
        self.comment_drawer.drawer_opened.connect(self._pause_for_drawer)
        self.comment_drawer.drawer_closed.connect(self._resume_from_drawer)
        self.comment_drawer.comment_voted.connect(self.comment_voted.emit)
        self.comment_drawer.comment_reported.connect(self.comment_reported.emit)
        self.comment_drawer.comment_deleted.connect(self.comment_deleted.emit)

        self.lbl_source_badge = _make_label(self, "gallery_source_badge", "", "gallery_source_badge", hidden=True)
        self.lbl_source_badge.setAlignment(Qt.AlignmentFlag.AlignCenter)

        self.meta_panel = _tag_widget(QFrame(self), "gallery_meta_panel", styled_bg=True)
        meta_layout = make_vbox(self.meta_panel, margins=(SPACE["sm"], SPACE["xs"], SPACE["md"], SPACE["xs"]), spacing=2)
        author_row = make_hbox(margins=0, spacing=SPACE["xs"])
        self.btn_author = _make_hud_btn(self.meta_panel, "btn_gallery_author", self._on_author_clicked, control_id="btn_gallery_author")
        self.btn_author.setFlat(True)
        self.lbl_openfocus_badge = _make_label(self.meta_panel, "gallery_openfocus_badge", "", "gallery_openfocus_badge", hidden=True)
        self.lbl_openfocus_badge.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        author_row.addWidget(self.btn_author)
        author_row.addWidget(self.lbl_openfocus_badge, 0, Qt.AlignmentFlag.AlignVCenter)
        author_row.addStretch(1)
        meta_layout.addLayout(author_row)
        self.lbl_exif = _make_label(self.meta_panel, "gallery_exif_summary", "", "gallery_exif_summary")
        meta_layout.addWidget(self.lbl_exif)
        self.meta_panel.hide()

        self.action_bar = _tag_widget(QFrame(self), "gallery_action_bar", "gallery_action_bar", styled_bg=True)
        action_layout = make_hbox(self.action_bar, margins=SPACE["xs"], spacing=SPACE["xs"])
        action_btns = []
        for attr, cid, slot, chk in (
            ("btn_like", "btn_gallery_like", self._on_like_clicked, True),
            ("btn_comment", "btn_gallery_comment", self._on_comment_clicked, False),
            ("btn_download", "btn_gallery_download", self._on_download_clicked, False),
            ("btn_fullscreen", "btn_gallery_fullscreen", self.fullscreen_requested.emit, False),
            ("btn_report", "btn_gallery_report", self._on_report_clicked, False),
        ):
            btn = _make_hud_btn(self.action_bar, cid, slot, control_id=cid, icon_size=16, checkable=chk)
            setattr(self, attr, btn)
            action_layout.addWidget(btn)
            action_btns.append(btn)
        self._action_buttons: tuple[QPushButton, ...] = tuple(action_btns)
        self.action_bar.hide()

        self.btn_prev_slide = _make_hud_btn(self, "btn_gallery_prev_slide", self._on_prev_clicked, control_id="btn_gallery_prev_slide", icon_size=18, no_focus=True)
        self.btn_next_slide = _make_hud_btn(self, "btn_gallery_next_slide", self._on_next_clicked, control_id="btn_gallery_next_slide", icon_size=18, no_focus=True)
        self.btn_prev_slide.hide()
        self.btn_next_slide.hide()

        self._slide_timer = _make_timer(self, self.next_slide, int(round(self._slide_interval_sec * 1000)))
        self.apply_theme(self._theme)
        self.retranslate()
        self._raise_hud_layers()
        if auto_retranslate:
            trans.languageChanged.connect(self.retranslate)

    @property
    def blur_cache(self) -> StaticBlurBackgroundCache:
        return self._blur_cache

    @property
    def works(self) -> list[ShowcaseWork]:
        return list(self._works)

    @property
    def current_index(self) -> int:
        return self._current_index

    @property
    def current_work(self) -> ShowcaseWork | None:
        return self._works[self._current_index] if 0 <= self._current_index < len(self._works) else None

    @property
    def fusion_busy(self) -> bool:
        return self._fusion_busy

    @property
    def prefetch_paused(self) -> bool:
        return self._fusion_busy or not self._allow_background_prefetch

    @property
    def slide_interval_sec(self) -> float:
        return self._slide_interval_sec

    @property
    def slide_timer(self) -> Any:
        return self._slide_timer

    @property
    def action_buttons(self) -> tuple[QPushButton, ...]:
        return self._action_buttons

    def is_slideshow_paused(self) -> bool:
        return any(count > 0 for count in self._pause_reasons.values())

    def active_pause_reasons(self) -> frozenset[str]:
        return frozenset(reason for reason, count in self._pause_reasons.items() if count > 0)

    def _find_work(self, work_id: str) -> tuple[int, ShowcaseWork | None]:
        return next(((idx, w) for idx, w in enumerate(self._works) if w.id == work_id), (-1, None))

    def set_works(self, works: Sequence[Any], *, start_index: int = 0) -> None:
        self._works = [ShowcaseWork.from_any(w) for w in works]
        self._prefetched_ids.clear()
        draft_index = None
        if self._draft_work_id is not None:
            draft_index, _ = self._find_work(self._draft_work_id)
            if draft_index < 0:
                draft_index = None
                self.close_danmaku_composer()
        if not self._works:
            self._current_index = -1
            self._cached_bg_pixmap = self._cached_bg_key = self._cached_fg_pixmap = self._cached_fg_key = None
            self.danmaku_overlay.clear()
            self.comment_drawer.set_comments([])
            self._update_hud_for_current()
            self._sync_slideshow_timer()
            self.update()
            return

        idx = draft_index if draft_index is not None else max(0, min(len(self._works) - 1, int(start_index)))
        if self._fusion_busy:
            cached = self._find_cached_slide(idx)
            if cached is not None:
                idx = cached
        self.show_slide(idx)

    def set_work_pixmap(self, work_id: str, pixmap: QPixmap | QImage) -> bool:
        pm = QPixmap.fromImage(pixmap) if isinstance(pixmap, QImage) else pixmap
        idx, work = self._find_work(work_id)
        if work is None:
            return False
        if work.pixmap is None or work.pixmap.cacheKey() != pm.cacheKey():
            self._blur_cache.invalidate_work(work_id)
        work.pixmap = pm
        if idx == self._current_index:
            self._cached_fg_pixmap = self._cached_fg_key = None
            self._ensure_static_blur()
            self.update()
        self._evict_distant_slide_pixmaps()
        if self._fusion_busy:
            self._select_cached_slide_if_needed()
        return True

    def _show_work_comments(self, work: ShowcaseWork) -> None:
        self.danmaku_overlay.set_comments(work.comments, work_id=work.id)
        self.comment_drawer.set_comments(work.comments)

    def set_work_comments(self, work_id: str, comments: Sequence[Any]) -> bool:
        idx, work = self._find_work(work_id)
        if work is None:
            return False
        incoming_ids = {_field(item, "id", "") for item in comments}
        pending = [item for item in work.comments if str(_field(item, "id", "")).startswith("local-") and _field(item, "id", "") not in incoming_ids]
        work.comments = [*comments, *pending]
        work.comment_count = max(work.comment_count, len(work.comments))
        if idx == self._current_index:
            self._show_work_comments(work)
            self._update_hud_for_current()
        return True

    def pending_danmaku_id(self, work_id: str) -> str:
        _, work = self._find_work(work_id)
        if work is None or not work.comments:
            return ""
        cid = str(_field(work.comments[-1], "id", ""))
        return cid if cid.startswith("local-") else ""

    def reconcile_danmaku(self, work_id: str, pending_id: str, confirmed: GalleryComment | None) -> None:
        _, work = self._find_work(work_id)
        if work is None:
            return
        count_before = len(work.comments)
        if pending_id:
            work.comments = [item for item in work.comments if _field(item, "id", "") != pending_id]
        if confirmed is not None and all(_field(item, "id", "") != confirmed.id for item in work.comments):
            work.comments.insert(0, confirmed)
        if confirmed is None:
            work.comment_count -= count_before - len(work.comments)
        work.comment_count = max(work.comment_count, len(work.comments))
        if work is self.current_work:
            self._show_work_comments(work)
            self._update_hud_for_current()

    def confirm_comment_vote(self, comment_id: str, *, viewer_vote: str, upvotes: int, downvotes: int) -> set[str]:
        changed = set()
        for work in self._works:
            for index, comment in enumerate(work.comments):
                if not isinstance(comment, GalleryComment) or comment.id != comment_id:
                    continue
                work.comments[index] = replace(comment, viewer_vote=viewer_vote, upvotes=upvotes, downvotes=downvotes)
                changed.add(work.id)
                if work is self.current_work:
                    self.danmaku_overlay.confirm_vote(comment_id, {"up": 1, "down": -1}.get(viewer_vote, 0), upvotes, downvotes)
                    self.comment_drawer.set_comments(work.comments)
                break
        return changed

    def show_slide(self, index: int) -> bool:
        if not self._works:
            return False
        idx = int(index) % len(self._works)
        self._current_index = idx
        self._cached_fg_pixmap = self._cached_fg_key = None
        work = self._works[idx]
        self._evict_distant_slide_pixmaps()
        self._ensure_static_blur()
        self._show_work_comments(work)
        self._update_hud_for_current()
        self._layout_overlays()
        self._sync_slideshow_timer()
        self._maybe_prefetch_next()
        self.slide_changed.emit(work.id)
        self.update()
        return True

    def _step_slide(self, direction: int) -> bool:
        if len(self._works) <= 1:
            return False
        if self._fusion_busy:
            idx = self._find_cached_slide(self._current_index + direction, direction=direction)
            return idx is not None and idx != self._current_index and self.show_slide(idx)
        return self.show_slide((self._current_index + direction) % len(self._works))

    def next_slide(self) -> bool:
        return self._step_slide(1)

    def previous_slide(self) -> bool:
        return self._step_slide(-1)

    def set_fusion_busy(self, busy: bool) -> None:
        """Pause background prefetch during fusion and rotate only cached slides."""
        new_busy = bool(busy)
        if self._fusion_busy == new_busy:
            return
        self._fusion_busy = new_busy
        self.danmaku_overlay.set_fusion_busy(new_busy)
        self._select_cached_slide_if_needed() if self._fusion_busy else self._maybe_prefetch_next()

    def set_slide_interval(self, sec: float) -> None:
        self._slide_interval_sec = max(1.0, float(sec))
        self._slide_timer.setInterval(int(round(self._slide_interval_sec * 1000)))

    def pause_slideshow(self, reason: str = "manual") -> None:
        key = str(reason or "manual")
        self._pause_reasons[key] = self._pause_reasons.get(key, 0) + 1
        self._sync_slideshow_timer()

    def resume_slideshow(self, reason: str = "manual") -> None:
        key = str(reason or "manual")
        cur = self._pause_reasons.get(key, 0)
        self._pause_reasons.pop(key, None) if cur <= 1 else self._pause_reasons.__setitem__(key, cur - 1)
        self._sync_slideshow_timer()

    @pyqtSlot()
    def _pause_for_popover(self) -> None:
        self.pause_slideshow("hover_popover")

    @pyqtSlot()
    def _resume_from_popover(self) -> None:
        self.resume_slideshow("hover_popover")

    @pyqtSlot()
    def _pause_for_drawer(self) -> None:
        self.pause_slideshow("comment_drawer")

    @pyqtSlot()
    def _resume_from_drawer(self) -> None:
        self.resume_slideshow("comment_drawer")

    def set_danmaku_settings(self, settings: DanmakuSettings) -> None:
        norm = settings.normalized()
        self.danmaku_overlay.set_settings(norm)
        self.comment_drawer.set_translation_mode(norm.translation_mode)
        self.danmaku_settings_changed.emit(norm)

    def set_danmaku_limits(self, *, max_chars: int = DANMAKU_MAX_CHARS, cooldown_sec: int = DANMAKU_COOLDOWN_SEC) -> None:
        self.danmaku_overlay.set_limits(max_chars=max_chars, cooldown_sec=cooldown_sec)

    def open_danmaku_composer(self) -> None:
        if self.current_work is not None:
            self.danmaku_overlay.open_composer()

    def close_danmaku_composer(self) -> None:
        self.danmaku_overlay.close_composer()

    def open_comment_drawer(self) -> None:
        self._layout_overlays()
        self.comment_drawer.open_drawer()
        self._raise_hud_layers()

    def close_comment_drawer(self) -> None:
        self.comment_drawer.close_drawer()

    def toggle_comment_drawer(self) -> None:
        self.close_comment_drawer() if self.comment_drawer.is_open() else self.open_comment_drawer()

    def report_current_work(self, reason_key: str) -> bool:
        work = self.current_work
        if work is None or reason_key not in REPORT_REASONS:
            return False
        self.report_work_requested.emit(work.id, reason_key)
        return True

    def _select_cached_slide_if_needed(self) -> None:
        work = self.current_work
        if work is not None and work.load_local_pixmap() is None:
            self.next_slide()

    def _find_cached_slide(self, start: int, direction: int = 1) -> int | None:
        for offset in range(len(self._works)):
            idx = (start + offset * direction) % len(self._works)
            if self._works[idx].load_local_pixmap() is not None:
                return idx
        return None

    def _sync_slideshow_timer(self) -> None:
        should_run = self.isVisible() and len(self._works) > 1 and not self.is_slideshow_paused()
        if should_run and not self._slide_timer.isActive():
            self._slide_timer.start()
        elif not should_run and self._slide_timer.isActive():
            self._slide_timer.stop()

    def _maybe_prefetch_next(self) -> None:
        if self.prefetch_paused or len(self._works) <= 1 or self._current_index < 0:
            return
        next_work = self._works[(self._current_index + 1) % len(self._works)]
        if next_work.has_local_image() or not next_work.image_url or next_work.id in self._prefetched_ids:
            return
        self._prefetched_ids.add(next_work.id)
        if self._prefetch_callback is not None:
            self._prefetch_callback(next_work.id)
        self.prefetch_requested.emit(next_work.id)

    def _evict_distant_slide_pixmaps(self, keep_radius: int = 2) -> None:
        n = len(self._works)
        if n <= keep_radius * 2 + 1 or self._current_index < 0:
            return
        cur = self._current_index
        for idx, work in enumerate(self._works):
            if min(abs(idx - cur), n - abs(idx - cur)) <= keep_radius or work.pixmap is None:
                continue
            if work.local_path and os.path.isfile(work.local_path):
                work.pixmap = None
            elif work.image_url:
                work.pixmap = None
                self._prefetched_ids.discard(work.id)

    def _ensure_static_blur(self) -> None:
        work = self.current_work
        source = work.load_local_pixmap() if work is not None else None
        if work is None or source is None or source.isNull():
            self._cached_bg_pixmap = self._cached_bg_key = None
            return
        key = (work.id, source.cacheKey())
        if self._cached_bg_key != key or self._cached_bg_pixmap is None:
            self._cached_bg_pixmap = self._blur_cache.get_or_build(work.id, source, self.size())
            self._cached_bg_key = key

    def _scaled_foreground_pixmap(self, work: ShowcaseWork, source: QPixmap, target_size: QSize, dpr: float) -> QPixmap:
        rounded_dpr = round(max(1.0, dpr), 2)
        key = (work.id, max(1, target_size.width()), max(1, target_size.height()), rounded_dpr, source.cacheKey())
        if self._cached_fg_key == key and self._cached_fg_pixmap is not None:
            return self._cached_fg_pixmap
        scaled = source.scaled(
            QSize(max(1, int(round(key[1] * rounded_dpr))), max(1, int(round(key[2] * rounded_dpr)))),
            Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation,
        )
        scaled.setDevicePixelRatio(rounded_dpr)
        self._cached_fg_pixmap, self._cached_fg_key = scaled, key
        return scaled

    def set_top_right_inset(self, px: int) -> None:
        """Reserve horizontal space at top-right (e.g., frameless window controls)."""
        self._top_right_inset = max(0, int(px))
        self.danmaku_overlay.set_top_safe_margin(48.0 if self._top_right_inset > 0 else 14.0)
        self._layout_overlays()

    def _on_prev_clicked(self) -> None:
        if self.previous_slide() and self._slide_timer.isActive():
            self._slide_timer.start()

    def _on_next_clicked(self) -> None:
        if self.next_slide() and self._slide_timer.isActive():
            self._slide_timer.start()

    def keyPressEvent(self, event: QKeyEvent | None) -> None:
        if event is not None and not self.danmaku_overlay.is_composing():
            step = -1 if event.key() == Qt.Key.Key_Left else (1 if event.key() == Qt.Key.Key_Right else 0)
            if step and self._step_slide(step):
                if self._slide_timer.isActive():
                    self._slide_timer.start()
                event.accept()
                return
        super().keyPressEvent(event)

    def _raise_hud_layers(self) -> None:
        for w in (
            self.danmaku_overlay, self.btn_prev_slide, self.btn_next_slide, self.lbl_source_badge,
            self.meta_panel, self.action_bar, self.comment_drawer,
            self.danmaku_overlay.composer, self.danmaku_overlay.popover,
        ):
            w.raise_()

    def _layout_overlays(self) -> None:
        w, h, margin = max(1, self.width()), max(1, self.height()), SPACE["md"]
        self.danmaku_overlay.setGeometry(0, 0, w, h)

        nav_w, nav_h = 36, 56
        nav_y = max(margin, (h - nav_h) // 2)
        self.btn_prev_slide.setGeometry(margin, nav_y, nav_w, nav_h)
        self.btn_next_slide.setGeometry(max(margin, w - margin - nav_w), nav_y, nav_w, nav_h)

        self.lbl_source_badge.adjustSize()
        badge_w = max(self.lbl_source_badge.sizeHint().width() + margin, 48)
        badge_h = max(self.lbl_source_badge.sizeHint().height() + 4, 24)
        self.lbl_source_badge.setGeometry(max(margin, w - badge_w - margin - self._top_right_inset), margin, badge_w, badge_h)

        self.action_bar.adjustSize()
        bar_sz = self.action_bar.sizeHint()
        bar_x, bar_y = max(margin, w - bar_sz.width() - margin), max(margin, h - bar_sz.height() - margin)
        self.action_bar.setGeometry(bar_x, bar_y, bar_sz.width(), bar_sz.height())

        self.meta_panel.adjustSize()
        meta_sz = self.meta_panel.sizeHint()
        self.meta_panel.setGeometry(margin, max(margin, h - meta_sz.height() - margin), min(meta_sz.width(), max(120, bar_x - margin * 2)), meta_sz.height())

        drawer_w = max(240, min(340, int(w * 0.36)))
        drawer_top = margin + 36 if self._top_right_inset > 0 else margin
        self.comment_drawer.setGeometry(w - drawer_w - margin, drawer_top, drawer_w, max(1, bar_y - drawer_top - margin))

    def _update_hud_for_current(self) -> None:
        work = self.current_work
        has_multi = len(self._works) > 1
        self.btn_prev_slide.setVisible(has_multi)
        self.btn_next_slide.setVisible(has_multi)
        if work is None:
            for w in (self.lbl_source_badge, self.meta_panel, self.action_bar):
                w.hide()
            return

        if work.source_badge in ("ad", "following"):
            self.lbl_source_badge.setText(_tr(f"gallery_badge_{work.source_badge}"))
            self.lbl_source_badge.setProperty("sourceBadge", work.source_badge)
            self.lbl_source_badge.show()
        else:
            self.lbl_source_badge.clear()
            self.lbl_source_badge.setProperty("sourceBadge", "")
            self.lbl_source_badge.hide()

        author_text = (work.author_nickname or work.author_id or "").strip()
        badge_text = _tr("gallery_badge_openfocus").strip()
        self.btn_author.setText(author_text)
        self.btn_author.setVisible(bool(author_text))
        self.lbl_openfocus_badge.setText("◆" if author_text.casefold() == badge_text.casefold() else badge_text)
        self.lbl_openfocus_badge.setAccessibleName(badge_text)
        self.lbl_openfocus_badge.setToolTip(_tr("gallery_publish_openfocus_badge"))
        self.lbl_openfocus_badge.setVisible(work.openfocus_badge)
        exif_line = format_exif_summary(work.exif)
        self.lbl_exif.setText(exif_line)
        self.lbl_exif.setVisible(bool(exif_line))
        self.meta_panel.show()

        self.btn_like.setChecked(work.viewer_liked)
        self.btn_like.setText(str(work.like_count))
        self.btn_comment.setText(str(work.comment_count))
        self.danmaku_overlay.composer.set_comment_count(work.comment_count)
        self.btn_download.setVisible(bool(work.allow_download))
        self.btn_download.setEnabled(bool(work.allow_download))
        for btn in (self.btn_download, self.btn_fullscreen, self.btn_report):
            btn.setText("")
        self._sync_hud_icons()
        self.action_bar.show()

    def _on_like_clicked(self) -> None:
        work = self.current_work
        if work is None:
            return
        work.viewer_liked = not work.viewer_liked
        work.like_count = (work.like_count + 1) if work.viewer_liked else max(0, work.like_count - 1)
        self._update_hud_for_current()
        self._layout_overlays()
        self.like_toggled.emit(work.id, work.viewer_liked)

    @pyqtSlot()
    def _on_composer_opened(self) -> None:
        work = self.current_work
        self._draft_work_id = work.id if work is not None else None
        self.pause_slideshow("danmaku_compose")

    @pyqtSlot()
    def _on_composer_closed(self) -> None:
        self._draft_work_id = None
        self.resume_slideshow("danmaku_compose")

    def _on_comment_clicked(self) -> None:
        self.close_danmaku_composer() if self.danmaku_overlay.is_composing() else self.open_danmaku_composer()

    def _on_danmaku_submitted(self, content: str) -> None:
        _, work = self._find_work(self._draft_work_id or "")
        if work is None:
            return
        local_item = {"id": f"local-{uuid4().hex}", "work_id": work.id, "content": content, "is_reply": False, "is_danmaku": True, "parent_id": None}
        work.comments.append(local_item)
        work.comment_count += 1
        if work is self.current_work:
            self.danmaku_overlay.add_comment(local_item, immediate=True, is_own=True)
            self.danmaku_overlay.show_toast(_tr("gallery_danmaku_sent_toast"))
            self.comment_drawer.set_comments(work.comments)
            self._update_hud_for_current()
            self._layout_overlays()
        self.comment_submitted.emit(work.id, content, "")

    def _on_download_clicked(self) -> None:
        work = self.current_work
        if work is not None and work.allow_download:
            self.download_requested.emit(work.id)

    def _on_report_clicked(self) -> None:
        work = self.current_work
        if work is not None:
            _exec_report_menu(
                self, self.btn_report.mapToGlobal(QPoint(0, -len(REPORT_REASONS) * 28)),
                lambda r: self.report_work_requested.emit(work.id, r), object_name="gallery_work_report_menu",
            )

    def _on_author_clicked(self) -> None:
        work = self.current_work
        if work is not None and work.author_id:
            self.author_clicked.emit(work.author_id)

    def _sync_hud_icons(self) -> None:
        primary, danger = community_icon_color(self._theme, "primary"), community_icon_color(self._theme, "danger")
        liked = bool(self.btn_like.isChecked())
        heart_fill = QColor(danger) if liked else None
        if heart_fill is not None:
            heart_fill.setAlpha(68)
        self.btn_like.setIcon(community_icon("heart", danger if liked else primary, fill_color=heart_fill, size=16, stroke_width=1.55))
        for btn, name, sz, sw in (
            (self.btn_comment, "comment", 16, 1.55), (self.btn_download, "download", 16, 1.55),
            (self.btn_fullscreen, "fullscreen", 16, 1.55), (self.btn_report, "flag", 16, 1.55),
            (self.btn_prev_slide, "chevron_left", 18, 1.65), (self.btn_next_slide, "chevron_right", 18, 1.65),
        ):
            btn.setIcon(community_icon(name, primary, size=sz, stroke_width=sw))

    def apply_theme(self, theme: str) -> None:
        self._theme = theme
        p, is_light = palette(theme), theme == "light"
        glass = rgba(p["surface"], 0.86) if is_light else rgba(p["bg"], 0.68)
        glass_hover = rgba(p["surfaceHover"], 0.94) if is_light else rgba(p["surfaceActive"], 0.85)
        slide_bg = rgba(p["surface"], 0.78) if is_light else rgba(p["bg"], 0.48)
        slide_hover = rgba(p["surfaceHover"], 0.95) if is_light else rgba(p["surfaceActive"], 0.85)
        accent, danger = p["accent"], p["danger"]
        self.setStyleSheet(
            f"QLabel#gallery_source_badge {{ background-color: {glass}; color: {p['text']}; border: 1px solid {rgba(p['borderStrong'], 0.75 if is_light else 0.65)}; border-radius: {RADIUS['sm']}px; padding: 2px 8px; font-size: {FONT['caption']}pt; font-weight: {WEIGHT['semibold']}; }}"
            f" QFrame#gallery_meta_panel, QFrame#gallery_action_bar {{ background-color: {glass}; border: 1px solid {rgba(p['borderStrong'], 0.75 if is_light else 0.55)}; border-radius: {RADIUS['md']}px; }}"
            f" QPushButton#btn_gallery_author {{ background: transparent; color: {p['text']}; border: none; padding: 0; font-size: {FONT['subtitle']}pt; font-weight: {WEIGHT['semibold']}; }}"
            f" QPushButton#btn_gallery_author:hover {{ color: {accent}; }}"
            f" QLabel#gallery_openfocus_badge {{ background-color: {rgba(accent, 0.14 if is_light else 0.16)}; color: {p['accentSoftText']}; border: 1px solid {rgba(accent, 0.40)}; border-radius: {RADIUS['xs']}px; padding: 1px 5px; font-size: 8pt; font-weight: {WEIGHT['medium']}; }}"
            f" QLabel#gallery_exif_summary {{ color: {p['textMuted']}; font-size: {FONT['caption']}pt; background: transparent; }}"
            f" QFrame#gallery_action_bar QPushButton {{ background: transparent; color: {p['text']}; border: 1px solid transparent; border-radius: {RADIUS['sm']}px; padding: 4px 8px; font-size: {FONT['body']}pt; }}"
            f" QFrame#gallery_action_bar QPushButton:hover {{ background-color: {glass_hover}; }}"
            f" QPushButton#btn_gallery_prev_slide, QPushButton#btn_gallery_next_slide {{ background-color: {slide_bg}; color: {p['text']}; border: 1px solid {rgba(p['borderStrong'], 0.68 if is_light else 0.42)}; border-radius: 18px; padding: 0; }}"
            f" QPushButton#btn_gallery_prev_slide:hover, QPushButton#btn_gallery_next_slide:hover {{ background-color: {slide_hover}; border-color: {accent}; }}"
            f" QPushButton#btn_gallery_like:checked {{ color: {danger}; font-weight: {WEIGHT['semibold']}; }}"
        )
        self._sync_hud_icons()
        self.danmaku_overlay.apply_theme(theme)
        self.comment_drawer.apply_theme(theme)
        self.update()

    @pyqtSlot()
    def retranslate(self) -> None:
        for btn, key in (
            (self.btn_like, "gallery_btn_like"), (self.btn_comment, "gallery_btn_comment"),
            (self.btn_download, "gallery_btn_download"), (self.btn_fullscreen, "gallery_btn_fullscreen"),
            (self.btn_report, "gallery_btn_report"),
        ):
            btn.setToolTip(_tr(key))
        self.btn_download.setText("")
        self.danmaku_overlay.retranslate()
        self.comment_drawer.retranslate()
        self._update_hud_for_current()
        self._layout_overlays()

    def resizeEvent(self, event: QResizeEvent | None) -> None:
        super().resizeEvent(event)
        self._ensure_static_blur()
        self._layout_overlays()

    def showEvent(self, event: Any) -> None:
        super().showEvent(event)
        self.resume_slideshow("hidden") if "hidden" in self._pause_reasons else self._sync_slideshow_timer()
        self._ensure_static_blur()
        self._layout_overlays()

    def hideEvent(self, event: Any) -> None:
        super().hideEvent(event)
        if "hidden" not in self._pause_reasons:
            self.pause_slideshow("hidden")

    def paintEvent(self, _event: QPaintEvent | None) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
        rect, work = self.rect(), self.current_work
        fg = work.load_local_pixmap() if work is not None else None
        if work is None or fg is None or fg.isNull():
            painter.fillRect(rect, QColor(palette(self._theme)["canvas"]))
            painter.setPen(QColor(palette(self._theme)["canvasText"]))
            painter.drawText(rect, Qt.AlignmentFlag.AlignCenter, _tr("gallery_empty_state"))
            painter.end()
            return

        bg = self._cached_bg_pixmap
        if bg is not None and not bg.isNull() and bg.width() > 0 and bg.height() > 0 and rect.width() > 0 and rect.height() > 0:
            bg_w, bg_h = float(bg.width()), float(bg.height())
            scale = max(rect.width() / bg_w, rect.height() / bg_h)
            crop_w, crop_h = min(bg_w, rect.width() / scale), min(bg_h, rect.height() / scale)
            painter.drawPixmap(QRectF(rect), bg, QRectF((bg_w - crop_w) / 2.0, (bg_h - crop_h) / 2.0, crop_w, crop_h))
            if self._theme == "light":
                painter.fillRect(rect, QColor(245, 246, 248, 56))
        else:
            painter.fillRect(rect, QColor(palette(self._theme)["canvas"]))

        scaled_size = fg.size()
        scaled_size.scale(rect.size(), Qt.AspectRatioMode.KeepAspectRatio)
        target = QRect((rect.width() - scaled_size.width()) // 2, (rect.height() - scaled_size.height()) // 2, scaled_size.width(), scaled_size.height())
        painter.drawPixmap(target.topLeft(), self._scaled_foreground_pixmap(work, fg, target.size(), float(self.devicePixelRatioF() or 1.0)))
        painter.end()


class GalleryShowcaseWindow(QWidget):
    """Standalone non-modal window hosting the OpenFocus Gallery Showcase."""

    return_to_workspace_requested = pyqtSignal()
    window_closed = pyqtSignal()

    def __init__(
        self,
        parent: QWidget | None = None,
        *,
        slide_interval_sec: float = 5.0,
        blur_cache: StaticBlurBackgroundCache | None = None,
        danmaku_settings: DanmakuSettings | None = None,
        auto_show_during_fusion: bool = True,
        clock: Callable[[], float] | None = None,
    ) -> None:
        del auto_show_during_fusion
        super().__init__(parent, Qt.WindowType.Window | Qt.WindowType.FramelessWindowHint)
        _tag_widget(self, "gallery_showcase_window", "gallery_showcase_window")
        self.setMinimumSize(640, 420)
        self.resize(960, 620)
        self.setMouseTracking(True)
        self._theme, self._fusion_done, self._edge_cursor_active = "dark", False, False
        self._drag_offset: QPoint | None = None
        self._resize_margin, self._resize_edges = 6, Qt.Edge(0)
        self._resize_start_global: QPoint | None = None
        self._resize_start_geom: QRect | None = None

        root = make_vbox(self, margins=0, spacing=0)
        self.showcase = GalleryShowcaseWidget(
            self, slide_interval_sec=slide_interval_sec, blur_cache=blur_cache,
            danmaku_settings=danmaku_settings, clock=clock, auto_retranslate=False,
        )
        self.showcase.set_top_right_inset(108)
        root.addWidget(self.showcase, 1)

        self.window_controls = _tag_widget(QFrame(self), "gallery_window_controls", "gallery_window_controls", styled_bg=True)
        wc_lay = make_hbox(self.window_controls, margins=(4, 3, 4, 3), spacing=2)
        for attr, obj_name, slot in (
            ("btn_win_min", "btn_gallery_win_min", self.showMinimized),
            ("btn_win_max", "btn_gallery_win_max", self._toggle_maximized),
            ("btn_win_close", "btn_gallery_win_close", self._on_return_clicked),
        ):
            btn = _make_hud_btn(self.window_controls, obj_name, slot, icon_size=12, no_focus=True)
            btn.setFixedSize(26, 24)
            setattr(self, attr, btn)
            wc_lay.addWidget(btn)

        self.fusion_bar = _tag_widget(QFrame(self), "galleryFusionStatusBar", "gallery_fusion_status_bar", styled_bg=True)
        bar_lay = make_hbox(self.fusion_bar, margins=(4, 3, 4, 3), spacing=SPACE["xs"])
        self.lbl_fusion_status = _make_label(self.fusion_bar, "galleryFusionStatusLabel", "", "gallery_fusion_status_label", hidden=True)
        self.fusion_progress = _tag_widget(QProgressBar(self.fusion_bar), "galleryFusionProgress")
        self.fusion_progress.setTextVisible(False)
        self.fusion_progress.setFixedHeight(6)
        from ui.progress import show_waiting

        show_waiting(self.fusion_progress)
        self.fusion_progress.hide()
        self.btn_return = _make_hud_btn(self.fusion_bar, "btn_gallery_return_workspace", self._on_return_clicked, control_id="btn_gallery_return_workspace")
        bar_lay.addWidget(self.btn_return)
        self.fusion_bar.hide()

        for watched in (self.showcase, self.showcase.danmaku_overlay, self.fusion_bar):
            watched.setMouseTracking(True)
            watched.installEventFilter(self)

        self._layout_window_controls()
        self.apply_theme(self._theme)
        self.retranslate()

    def _resize_edges_at(self, pos: QPoint) -> Qt.Edge:
        if self.isMaximized() or self.isFullScreen():
            return Qt.Edge(0)
        m, edges = self._resize_margin, Qt.Edge(0)
        if pos.x() <= m:
            edges |= Qt.Edge.LeftEdge
        elif pos.x() >= self.width() - m:
            edges |= Qt.Edge.RightEdge
        if pos.y() <= m:
            edges |= Qt.Edge.TopEdge
        elif pos.y() >= self.height() - m:
            edges |= Qt.Edge.BottomEdge
        return edges

    @staticmethod
    def _cursor_for_edges(edges: Qt.Edge) -> Qt.CursorShape | None:
        return _EDGE_CURSORS.get(edges)

    def _update_edge_cursor(self, pos: QPoint) -> None:
        shape = self._cursor_for_edges(self._resize_edges_at(pos))
        if shape is not None:
            self._edge_cursor_active = True
            self.setCursor(shape)
        elif self._edge_cursor_active:
            self._edge_cursor_active = False
            self.unsetCursor()

    def _begin_edge_resize(self, edges: Qt.Edge, global_pos: QPoint) -> bool:
        wh = self.windowHandle()
        if wh is not None and wh.startSystemResize(edges):
            return True
        self._resize_edges, self._resize_start_global, self._resize_start_geom = edges, global_pos, self.geometry()
        return True

    def _finish_edge_resize(self) -> None:
        self._resize_edges = Qt.Edge(0)
        self._resize_start_global = self._resize_start_geom = None

    def _apply_fallback_resize(self, global_pos: QPoint) -> None:
        if self._resize_start_global is None or self._resize_start_geom is None:
            return
        delta, geom = global_pos - self._resize_start_global, QRect(self._resize_start_geom)
        min_w, min_h = max(1, self.minimumWidth()), max(1, self.minimumHeight())
        if self._resize_edges & Qt.Edge.LeftEdge:
            geom.setLeft(min(geom.right() - min_w + 1, geom.left() + delta.x()))
        elif self._resize_edges & Qt.Edge.RightEdge:
            geom.setWidth(max(min_w, self._resize_start_geom.width() + delta.x()))
        if self._resize_edges & Qt.Edge.TopEdge:
            geom.setTop(min(geom.bottom() - min_h + 1, geom.top() + delta.y()))
        elif self._resize_edges & Qt.Edge.BottomEdge:
            geom.setHeight(max(min_h, self._resize_start_geom.height() + delta.y()))
        self.setGeometry(geom)

    def _handle_edge_mouse_event(
        self, etype: QEvent.Type, win_pt: QPoint, global_pt: QPoint, buttons: Qt.MouseButton, button: Qt.MouseButton
    ) -> bool:
        if etype == QEvent.Type.MouseMove:
            if self._resize_edges and (buttons & Qt.MouseButton.LeftButton):
                self._apply_fallback_resize(global_pt)
                return True
            if not (buttons & Qt.MouseButton.LeftButton):
                self._update_edge_cursor(win_pt)
        elif etype == QEvent.Type.MouseButtonPress and button == Qt.MouseButton.LeftButton:
            edges = self._resize_edges_at(win_pt)
            if edges != Qt.Edge(0):
                self._begin_edge_resize(edges, global_pt)
                return True
        elif etype == QEvent.Type.MouseButtonRelease and self._resize_edges:
            self._finish_edge_resize()
            return True
        return False

    def eventFilter(self, obj: Any, event: Any) -> bool:
        if event is None or not is_qobject_alive(self):
            return False
        etype = event.type()
        if etype in (QEvent.Type.MouseMove, QEvent.Type.MouseButtonPress, QEvent.Type.MouseButtonRelease):
            try:
                showcase = self.showcase if is_qobject_alive(self.showcase) else None
                overlay = showcase.danmaku_overlay if (showcase is not None and is_qobject_alive(showcase.danmaku_overlay)) else None
                fusion_bar = self.fusion_bar if is_qobject_alive(self.fusion_bar) else None
                if obj in (showcase, overlay, fusion_bar):
                    gpt = event.globalPosition().toPoint()
                    if self._handle_edge_mouse_event(etype, self.mapFromGlobal(gpt), gpt, event.buttons(), event.button()):
                        return True
            except RuntimeError:
                return False
        try:
            return super().eventFilter(obj, event)
        except RuntimeError:
            return False

    def _toggle_maximized(self) -> None:
        self.showNormal() if self.isMaximized() else self.showMaximized()
        self._sync_window_control_icons()

    def _layout_fusion_bar(self) -> None:
        self.fusion_bar.adjustSize()
        sz = self.fusion_bar.sizeHint()
        max_right = max(SPACE["md"] + sz.width(), self.window_controls.x() - SPACE["md"] - 84)
        self.fusion_bar.setGeometry(max(SPACE["md"], min((self.width() - sz.width()) // 2, max_right - sz.width())), SPACE["sm"], sz.width(), sz.height())
        if self.fusion_bar.isVisible():
            self.fusion_bar.raise_()

    def _layout_window_controls(self) -> None:
        self.window_controls.adjustSize()
        sz = self.window_controls.sizeHint()
        self.window_controls.setGeometry(max(SPACE["xs"], self.width() - sz.width() - SPACE["md"]), SPACE["sm"], sz.width(), sz.height())
        self.window_controls.raise_()
        self._layout_fusion_bar()
        if is_qobject_alive(self.showcase):
            self.showcase.danmaku_overlay.set_top_safe_margin(max(48.0, float(self.window_controls.geometry().bottom() + SPACE["sm"])))

    def resizeEvent(self, event: QResizeEvent | None) -> None:
        super().resizeEvent(event)
        self._layout_window_controls()

    def mousePressEvent(self, event: QMouseEvent | None) -> None:
        if event is not None:
            pt = event.position().toPoint()
            if self._handle_edge_mouse_event(QEvent.Type.MouseButtonPress, pt, event.globalPosition().toPoint(), event.buttons(), event.button()):
                event.accept()
                return
            if event.button() == Qt.MouseButton.LeftButton and (
                self.childAt(pt) in (None, self.fusion_bar, self.lbl_fusion_status, self.fusion_progress) or pt.y() <= 32
            ):
                self._drag_offset = event.globalPosition().toPoint() - self.frameGeometry().topLeft()
                event.accept()
                return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QMouseEvent | None) -> None:
        if event is not None:
            if self._resize_edges and (event.buttons() & Qt.MouseButton.LeftButton):
                self._apply_fallback_resize(event.globalPosition().toPoint())
                event.accept()
                return
            if self._drag_offset is not None and (event.buttons() & Qt.MouseButton.LeftButton):
                if not self.isMaximized():
                    self.move(event.globalPosition().toPoint() - self._drag_offset)
                event.accept()
                return
            self._update_edge_cursor(event.position().toPoint())
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event: QMouseEvent | None) -> None:
        if self._resize_edges:
            self._finish_edge_resize()
            if event is not None:
                event.accept()
            return
        if self._drag_offset is not None:
            self._drag_offset = None
            if event is not None:
                event.accept()
            return
        super().mouseReleaseEvent(event)

    def mouseDoubleClickEvent(self, event: QMouseEvent | None) -> None:
        if event is not None and event.button() == Qt.MouseButton.LeftButton:
            pt = event.position().toPoint()
            if self.childAt(pt) in (None, self.fusion_bar, self.lbl_fusion_status) or pt.y() <= 32:
                self._toggle_maximized()
                event.accept()
                return
        super().mouseDoubleClickEvent(event)

    def _set_fusion_bar_state(self, status_text: str, btn_text: str, *, primary: bool) -> None:
        self.lbl_fusion_status.setText(status_text)
        self.lbl_fusion_status.hide()
        self.fusion_progress.hide()
        if self.btn_return.property("primary") is not primary:
            self.btn_return.setProperty("primary", primary)
            self.btn_return.style().unpolish(self.btn_return)
            self.btn_return.style().polish(self.btn_return)
        self.btn_return.setText(btn_text)
        self.fusion_bar.show()
        self._layout_fusion_bar()

    def set_fusion_in_progress(self, text: str = "", *, done: int = 0, total: int = 0) -> None:
        self._fusion_done = False
        if total > 0:
            self.fusion_progress.setRange(0, int(total))
            self.fusion_progress.setValue(min(max(0, int(done)), int(total)))
        else:
            from ui.progress import show_waiting

            show_waiting(self.fusion_progress)
        self._set_fusion_bar_state(text or _tr("gallery_fusion_waiting_status"), _tr("gallery_fusion_return_btn"), primary=False)

    def set_fusion_completed(self) -> None:
        self._fusion_done = True
        self.fusion_progress.setRange(0, 1)
        self.fusion_progress.setValue(1)
        self._set_fusion_bar_state(_tr("gallery_fusion_done_status"), _tr("gallery_fusion_view_result_btn"), primary=True)

    def hide_fusion_bar(self) -> None:
        self._fusion_done = False
        self.fusion_bar.hide()

    def set_works(self, works: Sequence[Any], *, start_index: int = 0) -> None:
        if is_qobject_alive(self.showcase):
            self.showcase.set_works(works, start_index=start_index)

    def set_danmaku_settings(self, settings: DanmakuSettings) -> None:
        if is_qobject_alive(self.showcase):
            self.showcase.set_danmaku_settings(settings)

    def set_fusion_busy(self, busy: bool) -> None:
        if is_qobject_alive(self.showcase):
            self.showcase.set_fusion_busy(busy)

    def _sync_window_control_icons(self) -> None:
        muted, primary = community_icon_color(self._theme, "muted"), community_icon_color(self._theme, "primary")
        self.btn_win_min.setIcon(community_icon("win_min", muted, size=12, stroke_width=1.4))
        self.btn_win_max.setIcon(community_icon("win_restore" if self.isMaximized() else "win_max", muted, size=12, stroke_width=1.4))
        self.btn_win_close.setIcon(community_icon("win_close", primary, size=12, stroke_width=1.5))

    def apply_theme(self, theme: str) -> None:
        self._theme = theme
        p, is_light = palette(theme), theme == "light"
        glass = rgba(p["surface"], 0.86) if is_light else rgba(p["bg"], 0.72)
        border_rule = f"1px solid {rgba(p['borderStrong'], 0.55)}" if is_light else "none"
        hover_bg = rgba(p["surfaceHover"] if is_light else p["surfaceActive"], 0.92)
        frame_border = rgba(p["borderStrong"], 0.70 if is_light else 0.50)
        self.setStyleSheet(
            f"QWidget#gallery_showcase_window {{ background-color: {p['canvas']}; border: {border_rule}; }}"
            f" QFrame#gallery_window_controls, QFrame#galleryFusionStatusBar {{ background-color: {glass}; border: 1px solid {frame_border}; border-radius: {RADIUS['md']}px; }}"
            f" QFrame#gallery_window_controls QPushButton {{ background: transparent; color: {p['textMuted']}; border: none; border-radius: {RADIUS['sm']}px; font-size: {FONT['body']}pt; padding: 0; }}"
            f" QFrame#gallery_window_controls QPushButton:hover {{ color: {p['text']}; background-color: {hover_bg}; }}"
            f" QPushButton#btn_gallery_win_close:hover {{ color: {p['danger']}; background-color: {rgba(p['danger'], 0.20)}; }}"
            f" QLabel#galleryFusionStatusLabel {{ color: {p['text']}; font-size: {FONT['caption']}pt; font-weight: {WEIGHT['medium']}; background: transparent; }}"
            f" QProgressBar#galleryFusionProgress {{ background: {p['bg']}; border: none; border-radius: 3px; }}"
            f" QProgressBar#galleryFusionProgress::chunk {{ background: {p['accent']}; border-radius: 3px; }}"
            f" QPushButton#btn_gallery_return_workspace {{ background: transparent; color: {p['text']}; border: none; border-radius: {RADIUS['sm']}px; padding: 3px 10px; font-size: {FONT['caption']}pt; font-weight: {WEIGHT['medium']}; }}"
            f" QPushButton#btn_gallery_return_workspace:hover {{ color: {p['text']}; background-color: {hover_bg}; }}"
            f" QPushButton#btn_gallery_return_workspace[primary=\"true\"] {{ background-color: {p['accent']}; color: {p['textOnAccent']}; border: none; padding: 3px 12px; font-weight: {WEIGHT['semibold']}; }}"
            f" QPushButton#btn_gallery_return_workspace[primary=\"true\"]:hover {{ background-color: {p['accentHover']}; }}"
        )
        self._sync_window_control_icons()
        if is_qobject_alive(self.showcase):
            self.showcase.apply_theme(theme)

    @pyqtSlot()
    def retranslate(self) -> None:
        self.setWindowTitle(_tr("gallery_showcase_window_title"))
        self.btn_win_close.setToolTip(_tr("gallery_close"))
        if self._fusion_done:
            self.lbl_fusion_status.setText(_tr("gallery_fusion_done_status"))
            self.btn_return.setText(_tr("gallery_fusion_view_result_btn"))
        else:
            if not self.lbl_fusion_status.text():
                self.lbl_fusion_status.setText(_tr("gallery_fusion_waiting_status"))
            self.btn_return.setText(_tr("gallery_fusion_return_btn"))
        if is_qobject_alive(self.showcase):
            self.showcase.retranslate()
        self._layout_fusion_bar()

    def _on_return_clicked(self) -> None:
        self.return_to_workspace_requested.emit()
        self.hide()

    def closeEvent(self, event: Any) -> None:
        self.window_closed.emit()
        super().closeEvent(event)
