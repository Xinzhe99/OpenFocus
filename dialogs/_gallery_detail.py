"""Gallery discovery card widgets and single-work detail dialog."""
from __future__ import annotations

from typing import Any, Callable, Mapping, Sequence

from PyQt6.QtCore import QEvent, QRectF, QSize, Qt, pyqtSignal
from PyQt6.QtGui import QColor, QFont, QFontMetrics, QPainter, QPainterPath, QPixmap
from PyQt6.QtWidgets import (
    QDialog, QLabel, QListWidget, QListWidgetItem, QPushButton, QSizePolicy, QWidget,
)

from dialogs._gallery_common import (
    DEFAULT_COMMENT_MAX_CHARS, _GalleryBaseDialog, _btn, _comment_author, _error_code_from_exc,
    _get, _lbl, _line_edit, _make_font, _normalize_boost_packages, _paint_pill, _parse_items,
    _set_cid, _work_author, _work_id, _work_liked, _work_tags, _work_title, format_exif_line,
)
from dialogs._gallery_companions import BoostWorkDialog, ReportContentDialog, _open_boost_dialog_for
from dialogs._gallery_workers import _BoundedMediaLoader, _DialogTaskRunner, _submit_action_toggle
from locales import trans
from locales.gallery_i18n import (
    current_ui_language, normalize_lang_code, original_comment_tooltip,
    resolve_comment_translation, should_display_comment_for_mode, t_gallery, translate_error,
    translate_tag,
)
from ui._qt_builders import button_bar, make_hbox, make_vbox
from ui.frame_pixels import is_qobject_alive, safe_disconnect
from utils.design_tokens import RADIUS, SPACE, palette
from utils.gallery_client import call_get_comments, call_post_comment
from utils.logging_setup import get_logger

_logger = get_logger(__name__)


class _RoundedCoverButton(QPushButton):
    """Photo-first rounded cover button with smooth aspect-fill clipping for discovery cards."""

    def __init__(
        self, title: str, *, theme: str = "dark", aspect_ratio: float | None = None,
        source_badge: str | None = None, openfocus_badge: bool = False, parent: QWidget | None = None,
    ):
        super().__init__("", parent)
        self._title, self._theme, self._pixmap = title, theme, QPixmap()
        self._source_badge = source_badge if source_badge in ("ad", "following") else None
        self._openfocus_badge, self._hovered = bool(openfocus_badge), False
        self._radius = float(RADIUS["md"] + 2)
        self.setFlat(True)
        self.setAutoDefault(False)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.setFixedHeight(self._height_for_aspect(aspect_ratio))

    @staticmethod
    def _height_for_aspect(_ratio: float | None) -> int:
        return 210

    def set_theme(self, theme: str) -> None:
        self._theme = theme
        self.update()

    def set_cover_pixmap(self, pix: QPixmap) -> None:
        if pix.isNull():
            return
        self._pixmap = pix
        if pix.height() > 0:
            self.setFixedHeight(self._height_for_aspect(pix.width() / float(pix.height())))
        self.update()

    def enterEvent(self, event: QEvent) -> None:
        self._hovered = True
        self.update()
        super().enterEvent(event)

    def leaveEvent(self, event: QEvent) -> None:
        self._hovered = False
        self.update()
        super().leaveEvent(event)

    def paintEvent(self, _event: Any) -> None:
        c = palette(self._theme)
        rect = QRectF(0.0, 0.0, float(self.width()), float(self.height()))
        if rect.width() <= 1 or rect.height() <= 1:
            return
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
        clip = QPainterPath()
        clip.addRoundedRect(rect, self._radius, self._radius)
        painter.setClipPath(clip)

        if not self._pixmap.isNull():
            sw, sh = self._pixmap.width(), self._pixmap.height()
            if sw > 0 and sh > 0:
                scale = max(rect.width() / sw, rect.height() / sh)
                dw, dh = sw * scale, sh * scale
                painter.drawPixmap(
                    QRectF((rect.width() - dw) * 0.5, (rect.height() - dh) * 0.5, dw, dh),
                    self._pixmap, QRectF(0.0, 0.0, float(sw), float(sh)),
                )
            if self._hovered:
                painter.fillRect(rect, QColor(255, 255, 255, 18))
        else:
            painter.fillRect(rect, QColor(c["surfaceSunken"]))
            painter.setPen(QColor(c["textFaint"]))
            painter.setFont(_make_font(pt=9, weight=QFont.Weight.Normal))
            painter.drawText(rect.adjusted(12, 12, -12, -12), Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap, self._title)

        if self._source_badge:
            badge_txt = t_gallery(f"gallery_source_{self._source_badge}")
            bfont = _make_font(pt=8, weight=QFont.Weight.DemiBold)
            painter.setFont(bfont)
            fm = QFontMetrics(bfont)
            bw, bh = fm.horizontalAdvance(badge_txt) + 14, fm.height() + 6
            _paint_pill(painter, QRectF(8.0, 8.0, float(bw), float(bh)), QColor(17, 24, 39, 172), QColor(255, 255, 255, 238), badge_txt, bh * 0.5)
        if self._openfocus_badge:
            painter.setFont(_make_font(pt=8, weight=QFont.Weight.Bold))
            _paint_pill(painter, QRectF(rect.width() - 28.0, 8.0, 20.0, 20.0), QColor(17, 24, 39, 156), QColor(255, 255, 255, 240), "◆", 10.0)

        painter.setClipping(False)
        border_col = QColor(c["borderStrong"] if self._hovered else c["border"])
        border_col.setAlpha(155 if self._hovered else 90)
        painter.setPen(border_col)
        painter.drawRoundedRect(rect.adjusted(0.5, 0.5, -0.5, -0.5), self._radius, self._radius)
        painter.end()


class _AuthorAvatarDot(QLabel):
    """Compact circular initial avatar for Xiaohongshu-style card footer rows."""

    def __init__(self, author_name: str, *, theme: str = "dark", parent: QWidget | None = None):
        super().__init__(parent)
        self._initial, self._theme = (author_name.strip()[:1] or "O").upper(), theme
        self.setFixedSize(20, 20)

    def set_theme(self, theme: str) -> None:
        self._theme = theme
        self.update()

    def paintEvent(self, _event: Any) -> None:
        c = palette(self._theme)
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        rect = QRectF(0.5, 0.5, self.width() - 1.0, self.height() - 1.0)
        painter.setBrush(QColor(c["accentSoft"]))
        painter.setPen(QColor(c["border"]))
        painter.drawEllipse(rect)
        painter.setPen(QColor(c["accentSoftText"]))
        painter.setFont(_make_font(pt=8, weight=QFont.Weight.DemiBold))
        painter.drawText(rect, Qt.AlignmentFlag.AlignCenter, self._initial)
        painter.end()


class WorkDetailDialog(_GalleryBaseDialog):
    """Detailed view of a single gallery work with async likes, follow, comments/replies, download, boost & report."""

    author_clicked = pyqtSignal(str, str)
    download_requested = pyqtSignal(object)
    like_changed = pyqtSignal(str, bool, int)
    work_boosted = pyqtSignal(str, int, object)
    account_center_requested = pyqtSignal()

    def __init__(
        self, work: Any, *, client: Any = None, state_store: Any = None,
        media_fetcher: Callable[[str], bytes] | None = None, current_user_id: str = "",
        points_balance: int | None = None, boost_packages: Sequence[Any] | None = None,
        boost_enabled: bool | None = None, parent: QWidget | None = None,
        theme: str = "dark", translation_mode: str | None = None,
    ):
        super().__init__(parent)
        self.work, self.work_id = work, _work_id(work)
        self._client, self._state_store = client, state_store
        self._current_user_id, self._points_balance = str(current_user_id or "").strip(), points_balance
        self._boost_packages = _normalize_boost_packages(boost_packages)
        if boost_enabled is not None:
            self._boost_enabled = bool(boost_enabled)
        else:
            cfg = getattr(state_store, "config", None) if state_store is not None else None
            raw_be = _get(cfg, "boost_enabled", True) if cfg is not None else True
            self._boost_enabled = bool(raw_be) if isinstance(raw_be, bool) else True
        self._liked = _work_liked(work)
        self._likes_count = int(_get(work, "likes_count", 0) or _get(work, "like_count", 0) or 0)
        self._following = bool(_get(work, "viewer_following", False) or _get(work, "author_followed_by_me", False))
        self._reply_parent_id: str | None = None
        self._comments = list(_get(work, "comments", None) or ())
        self._translation_mode = translation_mode if translation_mode is not None else self._load_translation_mode()
        self._ui_language = current_ui_language()
        self._comments_language: str | None = self._ui_language
        self._runner, self._media_loader = _DialogTaskRunner(self, client), _BoundedMediaLoader(self, fetcher=media_fetcher)

        self._init_shell("gallery_work_detail_dialog", "galleryWorkDetailDialog", t_gallery("gallery_work_detail_title"), theme, size=(760, 640), delete_on_close=True)
        root = make_vbox(self, margins=SPACE["md"], spacing=SPACE["sm"])
        self.preview_label = _lbl(_work_title(work), align=Qt.AlignmentFlag.AlignCenter)
        self.preview_label.setMinimumHeight(210)
        root.addWidget(self.preview_label)
        self._media_loader.load_for_work(work, prefer_full=True, size=QSize(700, 300), on_ready=self.preview_label.setPixmap)

        info_row = make_hbox(margins=0, spacing=SPACE["sm"])
        info_row.addWidget(_lbl(_work_title(work), text_role="heading"))
        author_id, author_name, _ = _work_author(work)
        self._author_id = author_id
        self.author_btn = _btn(author_name, lambda: self.author_clicked.emit(author_id, author_name), cid="work_detail_author_btn", flat=True, pointer=True)
        self._is_owner = bool(self._current_user_id and author_id and self._current_user_id == author_id)
        self.follow_btn = _btn("", self._toggle_follow, cid="work_detail_follow_btn", pointer=True, visible=bool(author_id) and not self._is_owner)
        self._refresh_follow_btn()
        info_row.addWidget(self.author_btn)
        info_row.addWidget(self.follow_btn)

        badge_text = t_gallery("gallery_badge_openfocus")
        if bool(_get(work, "openfocus_badge", False)):
            badge = _lbl("◆" if author_name.strip().casefold() == badge_text.casefold() else badge_text, object_name="badgeOpenFocus")
            badge.setAccessibleName(badge_text)
            badge.setToolTip(t_gallery("gallery_publish_openfocus_badge"))
            badge.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
            info_row.addWidget(badge)
        info_row.addStretch()
        root.addLayout(info_row)

        tags, exif_line = _work_tags(work), format_exif_line(_get(work, "exif", None))
        meta_parts = ([" · ".join(f"#{translate_tag(t)}" for t in tags)] if tags else []) + ([f"{t_gallery('gallery_exif_label')}: {exif_line}"] if exif_line else [])
        if meta_parts:
            root.addWidget(_lbl("  |  ".join(meta_parts), object_name="mutedLabel", word_wrap=True))

        actions = make_hbox(margins=0, spacing=SPACE["sm"])
        self.like_btn = _btn("", self._toggle_like, cid="work_detail_like_btn")
        self._refresh_like_btn()
        allow_dl = bool(_get(work, "allow_download", True))
        self.download_btn = _btn(t_gallery("gallery_btn_download"), self._on_download, cid="work_detail_download_btn", enabled=allow_dl, visible=allow_dl, tooltip=None if allow_dl else t_gallery("gallery_download_disabled_tip"))
        self.boost_btn = _btn(t_gallery("gallery_boost_btn"), self._open_boost_dialog, cid="work_detail_boost_btn", primary=True, visible=self._is_owner and self._boost_enabled)
        self.report_btn = _btn(t_gallery("gallery_btn_report"), self._on_report, cid="work_detail_report_btn")
        self.status_label = _lbl("", object_name="mutedLabel")
        for w in (self.like_btn, self.download_btn, self.boost_btn, self.report_btn):
            actions.addWidget(w)
        actions.addStretch()
        actions.addWidget(self.status_label)
        root.addLayout(actions)

        root.addWidget(QLabel(t_gallery("gallery_comments_title")))
        self.comments_list = QListWidget()
        _set_cid(self.comments_list, "work_detail_comments_list")
        self.comments_list.itemDoubleClicked.connect(self._start_reply_from_item)
        root.addWidget(self.comments_list, 1)

        composer = make_hbox(margins=0, spacing=SPACE["sm"])
        self.comment_input = _line_edit("work_detail_comment_input", placeholder=t_gallery("gallery_comment_placeholder"), max_len=DEFAULT_COMMENT_MAX_CHARS, on_return=self._submit_comment)
        self.send_comment_btn = _btn(t_gallery("gallery_send_comment"), self._submit_comment, cid="work_detail_send_comment_btn", primary=True)
        composer.addWidget(self.comment_input, 1)
        composer.addWidget(self.send_comment_btn)
        root.addLayout(composer)

        close_row, _ = button_bar([(t_gallery("gallery_btn_close"), self.accept, {"control_id": "btn_work_detail_close", "object_name": "btn_work_detail_close", "auto_default": False})])
        root.addLayout(close_row)
        trans.languageChanged.connect(self._on_language_changed)
        self._render_comments()
        self.load_comments()

    def _on_shutdown(self) -> None:
        safe_disconnect(trans.languageChanged, self._on_language_changed)

    def _on_theme_applied(self, theme: str) -> None:
        for dlg in self.findChildren(BoostWorkDialog):
            if is_qobject_alive(dlg):
                dlg.apply_theme(theme)

    def _refresh_follow_btn(self) -> None:
        self.follow_btn.setText(t_gallery("gallery_author_following" if self._following else "gallery_author_follow"))

    def _toggle_follow(self) -> None:
        if not self._author_id:
            return
        prev, target = self._following, not self._following
        self._following = target
        self._refresh_follow_btn()
        if self._client is None:
            return

        def _rollback(exc: Exception) -> None:
            self._following = prev
            self._refresh_follow_btn()
            self.status_label.setText(translate_error(_error_code_from_exc(exc)))

        _submit_action_toggle(self._runner, self._client, self._author_id, target, true_method="follow_user", false_method="unfollow_user", key="work_detail_follow", on_rollback=_rollback)

    def set_boost_enabled(self, enabled: bool) -> None:
        self._boost_enabled = bool(enabled)
        if is_qobject_alive(self.boost_btn):
            self.boost_btn.setVisible(self._is_owner and self._boost_enabled)

    def _open_boost_dialog(self) -> BoostWorkDialog | None:
        if not self._boost_enabled:
            return None
        return _open_boost_dialog_for(
            self, self.work, client=self._client, state_store=self._state_store, packages=self._boost_packages,
            points_balance=self._points_balance, theme=self._theme,
            on_account=self.account_center_requested.emit, on_boosted=self._on_work_boosted,
        )

    def _on_work_boosted(self, work_id: str, new_remaining: int, new_balance: Any) -> None:
        if new_balance is not None:
            self._points_balance = int(new_balance)
        if isinstance(self.work, dict):
            self.work["showcase_impressions_remaining"] = new_remaining
        self.status_label.setText(t_gallery("gallery_boost_remaining", count=new_remaining))
        self.work_boosted.emit(work_id, new_remaining, new_balance)

    def _refresh_like_btn(self) -> None:
        self.like_btn.setText(f"{t_gallery('gallery_btn_unlike' if self._liked else 'gallery_btn_like')} ({self._likes_count})")

    def _toggle_like(self) -> None:
        prev_liked, prev_count = self._liked, self._likes_count
        next_state = not prev_liked
        self._liked, self._likes_count = next_state, max(0, prev_count + (1 if next_state else -1))
        self._refresh_like_btn()
        if self._client is None:
            self.like_changed.emit(self.work_id, self._liked, self._likes_count)
            return

        def _rollback(exc: Exception) -> None:
            self._liked, self._likes_count = prev_liked, prev_count
            self._refresh_like_btn()
            self.status_label.setText(translate_error(_error_code_from_exc(exc)))

        _submit_action_toggle(
            self._runner, self._client, self.work_id, next_state, true_method="like_work", false_method="unlike_work",
            key="work_like", on_success=lambda _res: self.like_changed.emit(self.work_id, self._liked, self._likes_count), on_rollback=_rollback,
        )

    def _on_download(self) -> None:
        if not bool(_get(self.work, "allow_download", True)):
            self.status_label.setText(t_gallery("gallery_download_disabled_tip"))
            return
        self.download_requested.emit(self.work)

    def _on_report(self) -> None:
        report_reasons: Sequence[Any] | None = None
        cfg = getattr(self._state_store, "config", None) if self._state_store is not None else None
        if cfg is not None:
            for attr in ("report_reason_catalog", "report_reasons"):
                val = _get(cfg, attr, None)
                if isinstance(val, Sequence) and not isinstance(val, (str, bytes)) and len(val) > 0:
                    report_reasons = val
                    break
        if report_reasons and self._client is not None:
            sync_reasons = getattr(self._client, "set_allowed_report_reasons", None)
            if callable(sync_reasons):
                try:
                    sync_reasons(report_reasons)
                except (TypeError, ValueError):
                    pass
        dlg = ReportContentDialog(self, theme=self._theme, report_reasons=report_reasons)
        if dlg.exec() != QDialog.DialogCode.Accepted:
            return
        reason, detail = dlg.selected_reason, dlg.detail_text
        if self._client is None or not hasattr(self._client, "report_work"):
            self.status_label.setText(t_gallery("gallery_report_success"))
            return
        self._runner.submit(
            lambda: self._client.report_work(self.work_id, reason, detail=detail), key="work_report",
            on_success=lambda _res: self.status_label.setText(t_gallery("gallery_report_success")),
            on_error=lambda exc: self.status_label.setText(translate_error(_error_code_from_exc(exc))),
        )

    @staticmethod
    def _load_translation_mode() -> str:
        try:
            from controllers.gallery_controller import load_danmaku_settings

            return load_danmaku_settings().translation_mode
        except Exception:
            _logger.debug("danmaku translation mode load failed", exc_info=True)
            return "auto"

    def set_danmaku_translation_mode(self, mode: str) -> None:
        if self._translation_mode == mode:
            return
        was_auto, self._translation_mode = (self._translation_mode == "auto"), mode
        self._render_comments()
        if was_auto != (mode == "auto"):
            self.load_comments()

    def _on_language_changed(self) -> None:
        language = current_ui_language()
        if language == self._ui_language:
            return
        self._ui_language = language
        self._render_comments()
        if self._translation_mode == "auto":
            self.load_comments()

    def load_comments(self) -> None:
        if self._client is None or not hasattr(self._client, "get_comments"):
            return
        req_lang = self._ui_language if self._translation_mode == "auto" else None

        def _apply(items: list[Any]) -> None:
            self._comments, self._comments_language = items, req_lang
            self._render_comments()

        self._runner.submit(lambda: _parse_items(call_get_comments(self._client, self.work_id, lang=req_lang)), key="work_comments", on_success=_apply)

    def _render_comments(self) -> None:
        self.comments_list.clear()
        seen_ids: set[str] = set()
        mode, target_lang = self._translation_mode, self._ui_language
        cached_current = self._comments_language in (None, target_lang)

        def _append(comment: Any, *, force_reply: bool = False) -> None:
            cid = str(_get(comment, "comment_id", "") or _get(comment, "id", ""))
            if cid and cid in seen_ids:
                return
            if cid:
                seen_ids.add(cid)
            if should_display_comment_for_mode(comment, mode, target_lang):
                author, content = _comment_author(comment), str(_get(comment, "content", ""))
                t_mode = mode if (cached_current or normalize_lang_code(_get(comment, "translated_lang", ""))) else "original"
                display_content, is_translated = resolve_comment_translation(comment, mode=t_mode, target_lang=target_lang)
                is_reply = bool(force_reply or _get(comment, "parent_id", None) or _get(comment, "is_reply", False) or _get(comment, "is_author_reply", False))
                prefix = "    ↳ " if is_reply else ""
                author_tag = f"[{t_gallery('gallery_comments_author_badge')}] " if bool(_get(comment, "is_author_reply", False)) else ""
                item = QListWidgetItem(f"{prefix}{author_tag}{author}: {display_content or content}")
                if is_translated:
                    item.setToolTip(original_comment_tooltip(content))
                item.setData(Qt.ItemDataRole.UserRole, (cid, author))
                self.comments_list.addItem(item)
            for reply in (_get(comment, "replies", None) or ()):
                _append(reply, force_reply=True)

        for comment in self._comments:
            _append(comment)

    def _start_reply_from_item(self, item: QListWidgetItem) -> None:
        data = item.data(Qt.ItemDataRole.UserRole)
        if not data:
            return
        cid, author = data
        self._reply_parent_id = str(cid)
        self.comment_input.setPlaceholderText(t_gallery("gallery_reply_placeholder", author=author))
        self.comment_input.setFocus()

    def _submit_comment(self) -> None:
        text = self.comment_input.text().strip() if self.send_comment_btn.isEnabled() else ""
        if not text:
            return
        parent_id = self._reply_parent_id
        fallback_comment: dict[str, Any] = {
            "id": f"local-{len(self._comments) + 1}", "author_nickname": t_gallery("gallery_author_label"),
            "content": text, "parent_id": parent_id, "is_danmaku": False,
        }

        def _finish(created: Any) -> None:
            obj = _get(created, "comment", created) if isinstance(created, Mapping) else created
            if obj is None or (isinstance(obj, Mapping) and not str(_get(obj, "content", "") or "").strip()):
                obj = fallback_comment
            self._comments.append(obj)
            self._reply_parent_id = None
            self.comment_input.clear()
            self.comment_input.setPlaceholderText(t_gallery("gallery_comment_placeholder"))
            self._render_comments()

        if self._client is None or not hasattr(self._client, "post_comment"):
            _finish(fallback_comment)
            return
        self.send_comment_btn.setEnabled(False)
        self._runner.submit(
            lambda: call_post_comment(self._client, self.work_id, text, parent_id=parent_id, is_danmaku=False, client_lang=current_ui_language()),
            key="work_post_comment", on_success=_finish,
            on_error=lambda exc: self.status_label.setText(translate_error(_error_code_from_exc(exc))),
            on_finally=lambda: self.send_comment_btn.setEnabled(True) if is_qobject_alive(self.send_comment_btn) else None,
        )
