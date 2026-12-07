"""OpenFocus Account Center & Message Box dialog.

All network calls execute off the Qt GUI thread via ``_DialogTaskRunner`` and
queued ``state_store`` completion signals (never issuing redundant synchronous
``get_me`` calls on the UI thread).
"""
from __future__ import annotations

import logging
import re
import webbrowser
from typing import Any, Callable, Mapping, Sequence

from PyQt6.QtCore import QEvent, QSize, Qt, QUrl, pyqtSignal
from PyQt6.QtGui import QDesktopServices
from PyQt6.QtWidgets import (
    QCheckBox, QDialog, QFrame, QGridLayout, QHBoxLayout, QLabel, QLayout,
    QLineEdit, QListWidget, QListWidgetItem, QPushButton, QScrollArea,
    QStackedWidget, QTabWidget, QVBoxLayout, QWidget,
)

from core.gallery_state import CatalogEntry, _as_timestamp_str
from dialogs.gallery_hub import (
    AuthorShowcaseDialog, _BoundedMediaLoader, _DialogTaskRunner,
    _clear_layout, _error_code_from_exc, _get, _set_cid,
)
from locales.gallery_i18n import (
    INTEREST_KEYS, current_ui_language, format_notification, t_gallery,
    translate_badge, translate_error, translate_tag,
)
from ui._qt_builders import make_button, make_card, make_hbox, make_vbox
from utils.design_tokens import RADIUS, SPACE, palette
from utils.frame_pixels import block_signals, is_qobject_alive, safe_disconnect
from utils.gallery_client import _accepted_kwargs
from utils.logging_setup import get_logger

_logger = get_logger(__name__)
DEFAULT_NICKNAME_MAX_CHARS = 32
RECHARGE_TIERS: tuple[dict[str, Any], ...] = (
    {"tier": "pack_500", "points": 500, "price": "$9.99", "label_key": "account_center_tier_500", "recommended": True},
    {"tier": "pack_1200", "points": 1200, "price": "$19.99", "label_key": "account_center_tier_1200", "recommended": False},
    {"tier": "pack_5000", "points": 5000, "price": "$69.99", "label_key": "account_center_tier_5000", "recommended": False},
)
_PRIVACY_FIELDS: tuple[tuple[str, str, str], ...] = (
    ("show_gallery", "show_gallery_check", "account_center_privacy_show_gallery"),
    ("show_following", "show_following_check", "account_center_privacy_show_following"),
    ("show_followers", "show_followers_check", "account_center_privacy_show_followers"),
)
_ACTIVITY_SUBTABS: tuple[tuple[str, str], ...] = (
    ("likes", "account_center_subtab_likes"),
    ("comments", "account_center_subtab_comments"),
    ("following", "account_center_subtab_following"),
    ("followers", "account_center_subtab_followers"),
)
_STORE_SIGNALS: tuple[tuple[str, str], ...] = (
    ("profile_changed", "_on_store_profile_changed"),
    ("config_changed", "_on_store_config_changed"),
    ("notifications_changed", "_on_store_notifications_changed"),
    ("sync_error", "_on_store_sync_error"),
)
_NOTIF_COPY_FIELDS: tuple[tuple[str, Any], ...] = (
    ("work_id", ""), ("work_title", None), ("actors", None), ("period", None),
    ("rank", None), ("points", None), ("reason", None), ("detail", None),
    ("work_thumb_url", ""), ("local_path", ""), ("created_at", ""),
)


def _non_bool_int(value: Any) -> int | None:
    return max(0, value) if isinstance(value, int) and not isinstance(value, bool) else None


def _non_str_seq(value: Any) -> bool:
    return isinstance(value, Sequence) and not isinstance(value, (str, bytes))


def _fallback_tag_label(key: str) -> str:
    translated = translate_tag(key)
    return key.replace("_", " ").title() if translated == f"gallery_tag_{key}" else translated


def _extract_badge_key(entry: Any) -> str:
    if isinstance(entry, Mapping):
        return str(entry.get("badge_key") or entry.get("key") or "").strip()
    if attr := getattr(entry, "badge_key", None):
        return str(attr).strip()
    text = str(entry or "").strip()
    if text.startswith("{") and "badge_key" in text:
        if match := re.search(r"""['"]badge_key['"]\s*:\s*['"]([^'"]+)['"]""", text):
            return match.group(1).strip()
    return text


def _parse_interest_spec(raw: Any, lang: str) -> tuple[str, str] | None:
    if isinstance(raw, CatalogEntry):
        key = raw.key.strip()
        return (key, raw.labels.get(lang) or raw.labels.get("en") or _fallback_tag_label(key)) if key else None
    if isinstance(raw, Mapping):
        if raw.get("enabled") is False or not (key := str(raw.get("key") or raw.get("id") or "").strip()):
            return None
        labels = raw.get("labels") if isinstance(raw.get("labels"), Mapping) else {}
        label = str(labels.get(lang) or labels.get("en") or raw.get(lang) or raw.get("en") or raw.get("label") or "").strip()
        return key, (label or _fallback_tag_label(key))
    key = str(raw or "").strip()
    return (key, _fallback_tag_label(key)) if key else None


def _normalize_notification(notif: Any) -> dict[str, Any]:
    if isinstance(notif, Mapping):
        entry = dict(notif)
        entry.setdefault("is_read", bool(entry.get("read_at")))
        if not entry.get("id") and entry.get("notification_id"):
            entry["id"] = entry["notification_id"]
        if not entry.get("actor_name") and entry.get("actor_nickname"):
            entry["actor_name"] = entry["actor_nickname"]
        if not entry.get("payload") and isinstance(entry.get("params"), Mapping):
            entry["payload"] = dict(entry["params"])
        return entry
    params = _get(notif, "params", None)
    payload = _get(notif, "payload", None) or _get(notif, "data", None) or (dict(params) if isinstance(params, Mapping) else {})
    actor_name = _get(notif, "actor_nickname", "") or _get(notif, "actor_name", "") or _get(notif, "actor", "")
    return {
        "id": _get(notif, "notification_id", "") or _get(notif, "id", ""),
        "type": _get(notif, "type", "") or _get(notif, "notification_type", ""),
        "is_read": bool(_get(notif, "is_read", False)),
        "actor_name": actor_name,
        "actor_nickname": actor_name,
        "actor_count": _get(notif, "actor_count", None) or _get(notif, "count", None),
        "payload": payload,
        "params": dict(params) if isinstance(params, Mapping) else {},
        "thumb_pixmap": _get(notif, "thumb_pixmap", None),
        "thumb_bytes": _get(notif, "thumb_bytes", None),
        **{key: _get(notif, key, default) for key, default in _NOTIF_COPY_FIELDS},
    }


class _VerticalTabsAdapter:
    """QTabWidget-compatible facade over a QListWidget sidebar + QStackedWidget."""

    def __init__(self, nav: QListWidget, stack: QStackedWidget) -> None:
        self._nav, self._stack = nav, stack
        self._nav.currentRowChanged.connect(self._stack.setCurrentIndex)

    def addTab(self, widget: QWidget, label: str) -> int:
        idx = self._stack.addWidget(widget)
        item = QListWidgetItem(str(label))
        item.setSizeHint(QSize(0, 38))
        self._nav.addItem(item)
        if self._nav.count() == 1:
            self._nav.setCurrentRow(0)
        return idx

    def count(self) -> int:
        return self._stack.count()

    def currentIndex(self) -> int:
        return self._stack.currentIndex()

    def setCurrentIndex(self, index: int) -> None:
        if 0 <= index < self._nav.count():
            self._nav.setCurrentRow(index)
            self._stack.setCurrentIndex(index)

    def tabText(self, index: int) -> str:
        return item.text() if (item := self._nav.item(index)) is not None else ""


def _account_stylesheet(theme: str = "dark") -> str:
    c, r = palette(theme), RADIUS
    return f"""
        QDialog {{ background: {c['bg']}; color: {c['text']}; }}
        QScrollArea, QWidget#accountScrollHost {{ background: transparent; border: none; }}
        QLabel, QCheckBox {{ color: {c['text']}; background: transparent; }}
        QListWidget#accountNavRail {{ background: {c['surface']}; border: 1px solid {c['border']}; border-radius: {r['md']}px; padding: 6px 4px; outline: none; }}
        QListWidget#accountNavRail::item {{ color: {c['textMuted']}; border-radius: {r['sm']}px; padding: 8px 12px; margin: 2px 4px; border-left: 3px solid transparent; }}
        QListWidget#accountNavRail::item:hover {{ background: {c['surfaceHover']}; color: {c['text']}; }}
        QListWidget#accountNavRail::item:selected {{ background: {c['accentSoft']}; color: {c['accentSoftText']}; border-left: 3px solid {c['accent']}; font-weight: 600; }}
        QFrame#accountSectionCard, QFrame#tierCard, QFrame#notifRow {{ background: {c['surface']}; border: 1px solid {c['border']}; border-radius: {r['md']}px; }}
        QFrame#accountSectionCard[emphasized="true"] {{ border: 2px solid {c['accent']}; }}
        QFrame#tierCard[recommended="true"] {{ border: 2px solid {c['accent']}; background: {c['accentSoft']}; }}
        QLabel#sectionTitle {{ font-size: 11pt; font-weight: 700; color: {c['text']}; }}
        QLabel#mutedLabel {{ color: {c['textMuted']}; }}
        QLabel[textRole="semibold"] {{ font-weight: 600; }}
        QLabel[textRole="bold"] {{ font-weight: 700; }}
        QLabel[textRole="title12"] {{ font-size: 12pt; font-weight: 700; }}
        QLabel#recommendedPill {{ background: {c['accent']}; color: {c['textOnAccent']}; border-radius: {r['xs']}px; padding: 2px 6px; font-weight: 700; }}
        QLabel#notificationUnreadDot {{ background: {c['accent']}; border-radius: 5px; min-width: 10px; max-width: 10px; min-height: 10px; max-height: 10px; }}
        QPushButton[chip="true"] {{ background: {c['surface']}; color: {c['text']}; border: 1px solid {c['border']}; border-radius: 12px; padding: 5px 10px; }}
        QPushButton[chip="true"]:hover {{ background: {c['surfaceHover']}; }}
        QPushButton[chip="true"]:checked {{ background: {c['accent']}; color: {c['textOnAccent']}; border-color: {c['accent']}; }}
        QPushButton[primary="true"] {{ background: {c['accent']}; color: {c['textOnAccent']}; border: none; border-radius: {r['sm']}px; padding: 6px 14px; font-weight: 600; }}
        QPushButton[primary="true"]:hover {{ background: {c['accentHover']}; }}
    """


class AccountCenterDialog(QDialog):
    """Account Center & Message Box dialog with non-blocking silent refresh on open."""

    work_jump_requested = pyqtSignal(str)
    author_open_requested = pyqtSignal(str, str)

    def __init__(
        self, *, client: Any = None, state_store: Any = None, media_fetcher: Callable[[str], bytes] | None = None,
        disk_cache: Any = None, parent: QWidget | None = None, theme: str = "dark", initial_tab: int = 0,
        on_open_work: Callable[[str], Any] | None = None, on_open_author: Callable[[str, str], Any] | None = None,
        on_open_url: Callable[[str], Any] | None = None,
    ):
        super().__init__(parent)
        _set_cid(self, "account_center_dialog", object_name="accountCenterDialog")
        self._client, self._state_store, self._media_fetcher = client, state_store, media_fetcher
        self._theme = theme
        self._on_open_work, self._on_open_author, self._on_open_url = on_open_work, on_open_author, on_open_url
        self._did_initial_refresh = self._manual_refresh_pending = self._interests_dirty = False
        self._runner = _DialogTaskRunner(self, client)
        self._media_loader = _BoundedMediaLoader(self, fetcher=media_fetcher, disk_cache=disk_cache)
        self._profile: dict[str, Any] = {}
        self._payment_region, self._nickname_max_chars = "global", DEFAULT_NICKNAME_MAX_CHARS
        self._selected_interest_keys: set[str] = set()
        self._interest_specs: tuple[Any, ...] = tuple(INTEREST_KEYS)
        self._badge_catalog: dict[str, CatalogEntry] = {}
        self._badge_keys: list[str] = []
        self._activity_loaded_tabs: set[int] = set()
        self._last_saved_privacy: dict[str, bool] = {k: True for k, _, _ in _PRIVACY_FIELDS}
        self._likes, self._comments, self._following, self._followers = [], [], [], []
        self._notifications: list[dict[str, Any]] = []
        self._unread_count_override: int | None = None

        self.setWindowTitle(t_gallery("account_center_title"))
        self.resize(900, 620)
        self.setStyleSheet(_account_stylesheet(theme))
        root = make_vbox(self, margins=SPACE["md"], spacing=SPACE["sm"])
        body_row = make_hbox(spacing=SPACE["md"])
        self.nav_list = QListWidget()
        _set_cid(self.nav_list, "account_center_tabs", object_name="accountNavRail")
        self.nav_list.setFixedWidth(176)
        self.nav_list.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self._pages_stack = QStackedWidget()
        self._add_all(body_row, self.nav_list, (self._pages_stack, 1))
        root.addLayout(body_row, 1)

        self.tabs = _VerticalTabsAdapter(self.nav_list, self._pages_stack)
        act_title = f"{t_gallery('account_center_subtab_likes')} / {t_gallery('account_center_subtab_following')}"
        for attr, builder, label in (
            ("_account_tab", self._build_account_tab, t_gallery("account_center_tab_account")),
            ("_messages_tab", self._build_messages_tab, t_gallery("account_center_tab_messages")),
            ("_recharge_tab", self._build_recharge_tab, t_gallery("account_center_recharge_title")),
            ("_interests_tab", self._build_interests_tab, t_gallery("account_center_interests_title")),
            ("_activity_tab", self._build_activity_tab, act_title),
        ):
            page = builder()
            setattr(self, attr, page)
            self.tabs.addTab(page, label)

        close_row = make_hbox()
        close_row.addStretch()
        close_row.addWidget(make_button(t_gallery("gallery_btn_close"), self.accept, control_id="btn_account_center_close"))
        root.addLayout(close_row)
        self._connect_state_store()
        self._sync_from_state_store()
        self.nav_list.currentRowChanged.connect(self._on_main_tab_changed)
        if 0 <= initial_tab < self.tabs.count():
            self.tabs.setCurrentIndex(initial_tab)
            self._on_main_tab_changed(initial_tab)

    # ------------------------------------------------------------------
    # Lifecycle & state-store bindings
    # ------------------------------------------------------------------
    def _shutdown_dialog(self) -> None:
        self._disconnect_state_store()
        self._runner.shutdown()
        self._media_loader.shutdown()

    def apply_theme(self, theme: str) -> None:
        self._theme = theme
        self.setStyleSheet(_account_stylesheet(theme))
        for child in self.findChildren(AuthorShowcaseDialog):
            if is_qobject_alive(child):
                child.apply_theme(theme)

    def done(self, result: int) -> None:
        self._shutdown_dialog()
        super().done(result)

    def closeEvent(self, event: QEvent) -> None:
        self._shutdown_dialog()
        super().closeEvent(event)

    def wait_for_idle(self, timeout: float = 5.0) -> bool:
        return self._runner.wait_for_idle(timeout) and self._media_loader.wait_for_idle(timeout)

    def _connect_state_store(self) -> None:
        if self._state_store is None:
            return
        for sig_name, slot_name in _STORE_SIGNALS:
            if (sig := getattr(self._state_store, sig_name, None)) is not None and hasattr(sig, "connect"):
                sig.connect(getattr(self, slot_name))

    def _disconnect_state_store(self) -> None:
        if self._state_store is not None:
            for sig_name, slot_name in _STORE_SIGNALS:
                safe_disconnect(getattr(self._state_store, sig_name, None), getattr(self, slot_name))

    def _on_store_profile_changed(self, profile: Any) -> None:
        self.apply_profile(profile)
        if profile is None:
            self._manual_refresh_pending, self._unread_count_override = False, 0
            self._refresh_unread_header()
        elif self._manual_refresh_pending:
            self._manual_refresh_pending = False
            self.points_status.setText(t_gallery("account_center_refreshed"))

    def _on_store_config_changed(self, cfg: Any) -> None:
        if cfg is None:
            return
        self.set_payment_region(str(_get(cfg, "payment_region", "global") or "global").lower())
        self._nickname_max_chars = int(_get(cfg, "nickname_max_chars", DEFAULT_NICKNAME_MAX_CHARS) or DEFAULT_NICKNAME_MAX_CHARS)
        self.nickname_input.setMaxLength(self._nickname_max_chars)
        for key in ("interest_catalog", "interest_keys"):
            if _non_str_seq(vals := _get(cfg, key, None)) and len(vals) > 0:
                self._rebuild_interest_chips(vals)
                break
        if _non_str_seq(badge_catalog := _get(cfg, "badge_catalog", None)):
            self._badge_catalog = {e.key: e for raw in badge_catalog if (e := CatalogEntry.from_dict(raw)).key}
            self._render_badges()

    def _on_store_notifications_changed(self, notifications: Sequence[Any], unread: int | None = None) -> None:
        self.set_notifications(notifications, unread_count=_non_bool_int(unread))

    def _set_refresh_failed(self, reason_code: str) -> None:
        self._manual_refresh_pending = False
        self.points_status.setText(t_gallery("account_center_refresh_failed", reason=translate_error(reason_code)))

    def _on_store_sync_error(self, operation: str, error_code: str) -> None:
        if operation in ("profile", "account", "me") and self._manual_refresh_pending:
            self._set_refresh_failed(error_code)

    def showEvent(self, event: QEvent) -> None:
        super().showEvent(event)
        if not self._did_initial_refresh:
            self._did_initial_refresh = True
            self.refresh_silently()

    def refresh_silently(self, *, manual: bool = False) -> None:
        """Silently refresh profile, points, activity, and notifications off-thread."""
        self._manual_refresh_pending = manual
        store = self._state_store
        store_handles_profile = bool(store is not None and hasattr(store, "refresh_account_silently") and hasattr(store, "profile_changed"))
        store_handles_notifs = bool(store is not None and hasattr(store, "refresh_notifications") and hasattr(store, "notifications_changed"))
        if store is not None and hasattr(store, "refresh_account_silently"):
            try:
                store.refresh_account_silently()
            except Exception as exc:
                if manual:
                    self._set_refresh_failed(_error_code_from_exc(exc))
            self._sync_from_state_store()
        if store_handles_notifs:
            try:
                store.refresh_notifications(bypass_backoff=manual)
            except TypeError:
                try:
                    store.refresh_notifications()
                except Exception as exc:
                    _logger.debug("refresh_notifications fallback failed: %s", exc)
            except Exception as exc:
                _logger.debug("refresh_notifications failed: %s", exc)
        if self._client is not None:
            if not store_handles_profile and hasattr(self._client, "get_me"):

                def _on_me_ok(me: Any) -> None:
                    if me is not None:
                        self.apply_profile(me)
                    if manual:
                        self._manual_refresh_pending = False
                        self.points_status.setText(t_gallery("account_center_refreshed"))

                self._runner.submit(self._client.get_me, key="account_get_me", on_success=_on_me_ok, on_error=lambda exc: self._set_refresh_failed(_error_code_from_exc(exc)) if manual else None)
            if not store_handles_notifs and hasattr(self._client, "get_notifications"):

                def _fetch_notifs() -> tuple[list[Any], int | None]:
                    resp = self._client.get_notifications()
                    items = _get(resp, "items", resp) if isinstance(resp, Mapping) else resp
                    return list(items or ()), _non_bool_int(_get(resp, "unread_count", None) if isinstance(resp, Mapping) else None)

                self._runner.submit(_fetch_notifs, key="account_notifications", on_success=lambda res: self.set_notifications(res[0], unread_count=res[1]))
            if self._pages_stack.currentWidget() is self._activity_tab:
                self._load_activity_subtab(self.activity_tabs.currentIndex(), force=manual)
        elif manual and not store_handles_profile:
            self._manual_refresh_pending = False
            self.points_status.setText(t_gallery("account_center_refreshed"))

    def _sync_from_state_store(self) -> None:
        if self._state_store is None:
            return
        if (cfg := getattr(self._state_store, "config", None)) is not None:
            self._on_store_config_changed(cfg)
        if (profile := getattr(self._state_store, "profile", None) or getattr(self._state_store, "account_profile", None)) is not None:
            self.apply_profile(profile)
        unread_opt = _non_bool_int(getattr(self._state_store, "unread_notifications_count", None))
        if notifs := getattr(self._state_store, "notifications", None):
            self.set_notifications(notifs, unread_count=unread_opt)
        elif unread_opt is not None:
            self._unread_count_override = unread_opt
            self._render_notifications()

    def _on_main_tab_changed(self, index: int) -> None:
        if (act := getattr(self, "_activity_tab", None)) is not None and self._pages_stack.widget(index) is act:
            self._load_activity_subtab(self.activity_tabs.currentIndex())

    def _on_activity_subtab_changed(self, sub_index: int) -> None:
        if (act := getattr(self, "_activity_tab", None)) is not None and self._pages_stack.currentWidget() is act:
            self._load_activity_subtab(sub_index)

    def _load_activity_subtab(self, sub_index: int, *, force: bool = False) -> None:
        subtabs = (("get_my_likes", self.set_my_likes), ("get_my_comments", self.set_my_comments), ("get_following", self.set_following), ("get_followers", self.set_followers))
        if self._client is None or not (0 <= sub_index < len(subtabs)) or (not force and sub_index in self._activity_loaded_tabs):
            return
        method_name, setter = subtabs[sub_index]
        self._activity_loaded_tabs.add(sub_index)
        if callable(fn := getattr(self._client, method_name, None)):

            def _fetch(call=fn):
                res = call()
                return list((_get(res, "items", res) if isinstance(res, Mapping) else res) or ())

            self._runner.submit(_fetch, key=f"account_{method_name}", on_success=setter)

    def _load_activity_lists(self) -> None:
        if self._client is not None:
            for idx in range(4):
                self._load_activity_subtab(idx, force=True)

    # ------------------------------------------------------------------
    # Declarative UI builders
    # ------------------------------------------------------------------
    @staticmethod
    def _wrap_scroll(host: QWidget, cid: str, obj_name: str) -> QScrollArea:
        if not host.objectName():
            host.setObjectName("accountScrollHost")
        scroll = QScrollArea()
        _set_cid(scroll, cid, object_name=obj_name)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        scroll.setWidget(host)
        return scroll

    @staticmethod
    def _section_card(cid: str | None = None, title_key: str | None = None, *, spacing: int = SPACE["sm"]) -> tuple[QFrame, QVBoxLayout]:
        card, lay = make_card("accountSectionCard", margins=SPACE["md"], spacing=spacing)
        if cid:
            _set_cid(card, cid, object_name="accountSectionCard")
        if title_key:
            title = QLabel(t_gallery(title_key))
            title.setObjectName("sectionTitle")
            lay.addWidget(title)
        return card, lay

    def _lbl(self, attr: str, cid: str, text: str = "", *, obj: str | None = "mutedLabel", role: str | None = None, wrap: bool = False) -> QLabel:
        lbl = QLabel(text)
        _set_cid(lbl, cid, object_name=obj or cid)
        if role:
            lbl.setProperty("textRole", role)
        if wrap:
            lbl.setWordWrap(True)
        setattr(self, attr, lbl)
        return lbl

    @staticmethod
    def _primary_button(text_key: str, cid: str, slot: Callable[..., Any]) -> QPushButton:
        btn = make_button(t_gallery(text_key), slot, control_id=cid)
        btn.setProperty("primary", True)
        return btn

    @staticmethod
    def _add_all(layout: QLayout, *items: Any) -> None:
        for item in items:
            if isinstance(item, tuple):
                w, stretch = item
                layout.addLayout(w, stretch) if isinstance(w, QLayout) else layout.addWidget(w, stretch)
            elif isinstance(item, QLayout):
                layout.addLayout(item)
            else:
                layout.addWidget(item)

    def _build_account_tab(self) -> QWidget:
        host = QWidget()
        layout = make_vbox(host, margins=(0, 0, SPACE["xs"], 0), spacing=SPACE["md"])
        profile_card, p_lay = self._section_card()
        top_row = make_hbox()
        self._lbl("email_label", "account_email_label", t_gallery("account_center_not_signed_in"), obj=None, role="semibold")
        self._lbl("points_label", "account_points_balance", t_gallery("account_center_points_value", points=0), obj=None, role="title12")
        self.refresh_points_btn = make_button(t_gallery("account_center_refresh_btn"), lambda: self.refresh_silently(manual=True), control_id="account_points_refresh_btn")
        self._add_all(top_row, (self.email_label, 1), self.points_label, self.refresh_points_btn)
        nick_row = make_hbox()
        self.nickname_input = QLineEdit()
        _set_cid(self.nickname_input, "account_nickname_input")
        self.nickname_input.setMaxLength(self._nickname_max_chars)
        self.nickname_input.setPlaceholderText(t_gallery("account_center_nickname_placeholder"))
        self.nickname_save_btn = self._primary_button("account_center_nickname_save", "account_nickname_save_btn", self.save_nickname)
        self._add_all(nick_row, QLabel(t_gallery("account_center_nickname_label")), (self.nickname_input, 1), self.nickname_save_btn)
        self._add_all(p_lay, top_row, self._lbl("points_status", "account_points_status"), self._lbl("badges_label", "account_badges_container", wrap=True), nick_row, self._lbl("nickname_status", "account_nickname_status"))

        privacy_group, priv_lay = self._section_card("account_privacy_group", "account_center_privacy_title", spacing=SPACE["xs"])
        for key, attr, label_key in _PRIVACY_FIELDS:
            cb = QCheckBox(t_gallery(label_key))
            _set_cid(cb, f"account_privacy_{key}")
            cb.setChecked(True)
            cb.toggled.connect(lambda _chk: self.save_privacy())
            priv_lay.addWidget(cb)
            setattr(self, attr, cb)
        priv_lay.addWidget(self._lbl("privacy_status", "account_privacy_status"))
        self._add_all(layout, profile_card, privacy_group)
        layout.addStretch()
        return self._wrap_scroll(host, "account_tab_my_account", "accountTabMyAccount")

    def _build_recharge_tab(self) -> QWidget:
        host = QWidget()
        layout = make_vbox(host, margins=(0, 0, SPACE["xs"], 0), spacing=SPACE["md"])
        self._billing_layout = make_vbox(spacing=SPACE["md"])
        layout.addLayout(self._billing_layout)
        self.recharge_group, rec_lay = self._section_card("account_recharge_group", "account_center_recharge_title")
        rec_lay.addWidget(self._lbl("recharge_hint_label", "account_recharge_hint", t_gallery("account_center_recharge_global_hint"), wrap=True))
        tiers_row = make_hbox(spacing=SPACE["sm"])
        self.tier_cards, self.tier_buttons = {}, {}
        for info in RECHARGE_TIERS:
            tier_id = info["tier"]
            card, c_lay = make_card("tierCard", margins=SPACE["sm"], spacing=SPACE["xs"])
            _set_cid(card, f"account_tier_{tier_id}", object_name="tierCard")
            card.setProperty("recommended", bool(info["recommended"]))
            if info["recommended"]:
                pill = QLabel(t_gallery("account_center_tier_recommended"))
                pill.setObjectName("recommendedPill")
                pill.setAlignment(Qt.AlignmentFlag.AlignCenter)
                c_lay.addWidget(pill)
            lbl = QLabel(t_gallery(info["label_key"]))
            lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
            lbl.setProperty("textRole", "bold")
            buy_btn = make_button(t_gallery("account_center_buy_btn"), lambda _=False, t=tier_id: self.start_checkout(t), control_id=f"account_buy_{tier_id}")
            if info["recommended"]:
                buy_btn.setProperty("primary", True)
            self._add_all(c_lay, lbl, buy_btn)
            tiers_row.addWidget(card, 1)
            self.tier_cards[tier_id], self.tier_buttons[tier_id] = card, buy_btn
        self._add_all(rec_lay, tiers_row, self._lbl("checkout_status", "account_checkout_status"))

        self.redeem_group, red_lay = self._section_card("account_redeem_group", "account_center_redeem_title")
        red_row = make_hbox()
        self.redeem_input = QLineEdit()
        _set_cid(self.redeem_input, "account_redeem_input")
        self.redeem_input.setPlaceholderText(t_gallery("account_center_redeem_placeholder"))
        self.redeem_btn = self._primary_button("account_center_redeem_btn", "account_redeem_btn", self.redeem_code)
        self._add_all(red_row, (self.redeem_input, 1), self.redeem_btn)
        self._add_all(red_lay, red_row, self._lbl("redeem_status", "account_redeem_status"))
        self._apply_payment_region_layout()
        layout.addStretch()
        return self._wrap_scroll(host, "account_tab_recharge", "accountTabRecharge")

    def _build_interests_tab(self) -> QWidget:
        host = QWidget()
        layout = make_vbox(host, margins=(0, 0, SPACE["xs"], 0), spacing=SPACE["md"])
        interests_group, int_lay = self._section_card("account_interests_group", "account_center_interests_title")
        int_hint = QLabel(t_gallery("account_center_interests_hint"))
        int_hint.setObjectName("mutedLabel")
        self._interest_chip_grid = QGridLayout()
        self._interest_chip_grid.setSpacing(SPACE["xs"])
        self.interest_chips: dict[str, QPushButton] = {}
        self._rebuild_interest_chips(self._interest_specs)
        int_action = make_hbox()
        self.interests_save_btn = self._primary_button("account_center_interests_save", "account_interests_save_btn", self.save_interests)
        self._add_all(int_action, self.interests_save_btn, (self._lbl("interests_status", "account_interests_status"), 1))
        self._add_all(int_lay, int_hint, self._interest_chip_grid, int_action)
        layout.addWidget(interests_group)
        layout.addStretch()
        return self._wrap_scroll(host, "account_tab_interests", "accountTabInterests")

    def _rebuild_interest_chips(self, specs: Sequence[Any]) -> None:
        if self.interest_chips:
            self._selected_interest_keys = (self._selected_interest_keys - set(self.interest_chips)) | set(self.selected_interests())
        _clear_layout(self._interest_chip_grid)
        self.interest_chips.clear()
        self._interest_specs = tuple(specs)
        lang, seen, idx = current_ui_language(), set(), 0
        for raw in specs:
            if (parsed := _parse_interest_spec(raw, lang)) is None or parsed[0] in seen:
                continue
            key, label = parsed
            seen.add(key)
            btn = make_button(label, checkable=True, checked=(key in self._selected_interest_keys), control_id=f"account_interest_chip_{key}")
            btn.setProperty("chip", True)
            btn.toggled.connect(lambda checked, k=key: self._on_interest_chip_toggled(k, checked))
            self._interest_chip_grid.addWidget(btn, idx // 4, idx % 4)
            self.interest_chips[key] = btn
            idx += 1

    def _build_activity_tab(self) -> QWidget:
        host = QWidget()
        layout = make_vbox(host, margins=(0, 0, SPACE["xs"], 0), spacing=SPACE["sm"])
        self.activity_tabs = QTabWidget()
        _set_cid(self.activity_tabs, "account_activity_tabs")
        self.activity_tabs.currentChanged.connect(self._on_activity_subtab_changed)
        for name, label_key in _ACTIVITY_SUBTABS:
            sub_host = QWidget()
            _set_cid(sub_host, f"account_subtab_{name}")
            setattr(self, f"_{name}_host", sub_host)
            setattr(self, f"_{name}_layout", QVBoxLayout(sub_host))
            self.activity_tabs.addTab(sub_host, t_gallery(label_key))
        layout.addWidget(self.activity_tabs, 1)
        for setter in (self.set_my_likes, self.set_my_comments, self.set_following, self.set_followers):
            setter([])
        return self._wrap_scroll(host, "account_tab_activity", "accountTabActivity")

    # ------------------------------------------------------------------
    # Account, recharge, privacy & profile actions
    # ------------------------------------------------------------------
    def set_payment_region(self, region: str) -> None:
        normalized = "cn" if str(region or "").lower() == "cn" else "global"
        if normalized != self._payment_region or self._billing_layout.count() == 0:
            self._payment_region = normalized
            self._apply_payment_region_layout()

    @property
    def payment_region(self) -> str:
        return self._payment_region

    def _apply_payment_region_layout(self) -> None:
        while self._billing_layout.count():
            self._billing_layout.takeAt(0)
        cn = self._payment_region == "cn"
        self.recharge_hint_label.setText(t_gallery("account_center_recharge_cn_hint" if cn else "account_center_recharge_global_hint"))
        first, second = (self.redeem_group, self.recharge_group) if cn else (self.recharge_group, self.redeem_group)
        first.setProperty("emphasized", True)
        second.setProperty("emphasized", False)
        self._add_all(self._billing_layout, first, second)
        for grp in (self.recharge_group, self.redeem_group):
            grp.style().unpolish(grp)
            grp.style().polish(grp)

    def _set_privacy_checkboxes(self, settings: Mapping[str, bool]) -> None:
        for key, attr, _ in _PRIVACY_FIELDS:
            cb = getattr(self, attr)
            val = settings.get(key, True)
            with block_signals(cb):
                cb.setChecked(bool(True if val is None else val))

    def apply_profile(self, profile: Any) -> None:
        """Populate My Account widgets from profile data (never exposing can_hide_gallery)."""
        email, nickname = str(_get(profile, "email", "") or ""), str(_get(profile, "nickname", "") or "")
        points = int(_get(profile, "points_balance", 0) or _get(profile, "points", 0) or 0)
        interests = {str(x) for x in (_get(profile, "interests", ()) or ())}
        privacy = _get(profile, "privacy", None) or {}
        user_id = str(_get(profile, "user_id", "") or _get(profile, "id", ""))
        self._profile = {"user_id": user_id, "email": email, "nickname": nickname, "points_balance": points}
        identity = email or (nickname or user_id if user_id else "")
        self.email_label.setText(t_gallery("account_center_signed_in_as", email=identity) if identity else t_gallery("account_center_not_signed_in"))
        self.points_label.setText(t_gallery("account_center_points_value", points=points))
        if not self.nickname_input.hasFocus() and not self.nickname_input.isModified():
            self.nickname_input.setText(nickname)
        badge_keys: list[str] = []
        for entry in _get(profile, "badges", ()) or ():
            if (key := _extract_badge_key(entry)) and key not in badge_keys:
                badge_keys.append(key)
        self._badge_keys = badge_keys
        self._render_badges()
        if not self._interests_dirty:
            self._selected_interest_keys = set(interests)
            for key, btn in self.interest_chips.items():
                with block_signals(btn):
                    btn.setChecked(key in interests)
        saved_privacy = {key: bool(True if (val := _get(privacy, key, True)) is None else val) for key, _, _ in _PRIVACY_FIELDS}
        self._last_saved_privacy = dict(saved_privacy)
        self._set_privacy_checkboxes(saved_privacy)
        if (unread := _non_bool_int(_get(profile, "unread_notifications_count", None))) is not None:
            self._unread_count_override = unread
            self._refresh_unread_header()

    def _resolve_badge_label(self, key: str, lang: str) -> str:
        if (entry := self._badge_catalog.get(key)) is not None and (label := entry.labels.get(lang) or entry.labels.get("en") or ""):
            return label
        translated = translate_badge(key)
        return translated if translated != f"gallery_badge_{key}" else key.replace("_", " ").title()

    def _render_badges(self) -> None:
        if not hasattr(self, "badges_label") or not is_qobject_alive(self.badges_label):
            return
        if not self._badge_keys:
            self.badges_label.setText("")
            self.badges_label.setToolTip("")
            self.badges_label.setVisible(False)
            return
        lang = current_ui_language()
        labels = [self._resolve_badge_label(k, lang) for k in self._badge_keys]
        self.badges_label.setText(f"{t_gallery('account_center_badges_label')}: {' · '.join(labels)}")
        tips = [f"{lbl}: {desc}" for k, lbl in zip(self._badge_keys, labels) if (e := self._badge_catalog.get(k)) is not None and (desc := e.localized_description(lang))]
        self.badges_label.setToolTip("\n".join(tips))
        self.badges_label.setVisible(True)

    def _on_interest_chip_toggled(self, key: str, checked: bool) -> None:
        self._interests_dirty = True
        self._selected_interest_keys.add(key) if checked else self._selected_interest_keys.discard(key)

    def _submit_with_button(self, btn: QPushButton, status_lbl: QLabel, key: str, fn: Callable[[], Any], on_success: Callable[[Any], None]) -> bool:
        btn.setEnabled(False)
        self._runner.submit(
            fn, key=key, on_success=on_success,
            on_error=lambda exc: status_lbl.setText(translate_error(_error_code_from_exc(exc))),
            on_finally=lambda: btn.setEnabled(True) if is_qobject_alive(btn) else None,
        )
        return True

    def save_nickname(self) -> bool:
        if not self.nickname_save_btn.isEnabled():
            return False
        if not (nickname := self.nickname_input.text().strip()):
            self.nickname_status.setText(t_gallery("account_center_nickname_empty"))
            return False
        if len(nickname) > self._nickname_max_chars:
            self.nickname_status.setText(t_gallery("account_center_nickname_too_long", max_chars=self._nickname_max_chars))
            return False

        def _finish(updated: Any = None) -> None:
            if updated is not None:
                self.apply_profile(updated)
            self._profile["nickname"] = nickname
            self.nickname_input.setText(nickname)
            self.nickname_input.setModified(False)
            self.nickname_status.setText(t_gallery("account_center_nickname_saved"))

        if self._client is None or not hasattr(self._client, "update_profile"):
            _finish()
            return True
        return self._submit_with_button(self.nickname_save_btn, self.nickname_status, "account_save_nickname", lambda: self._client.update_profile(nickname=nickname), _finish)

    def start_checkout(self, tier: str) -> None:
        if self._client is None or not hasattr(self._client, "create_checkout") or any(not b.isEnabled() for b in self.tier_buttons.values()):
            return

        def _set_tiers(enabled: bool) -> None:
            for btn in self.tier_buttons.values():
                if is_qobject_alive(btn):
                    btn.setEnabled(enabled)

        def _on_ok(resp: Any) -> None:
            if url := str(_get(resp, "checkout_url", "") or _get(resp, "url", "") or (resp if isinstance(resp, str) else "")):
                if self._on_open_url is not None:
                    self._on_open_url(url)
                elif not QDesktopServices.openUrl(QUrl(url)):
                    webbrowser.open(url)
                self.checkout_status.setText(t_gallery("account_center_checkout_opened"))

        _set_tiers(False)
        self._runner.submit(
            lambda: self._client.create_checkout(tier), key="account_checkout", on_success=_on_ok,
            on_error=lambda exc: self.checkout_status.setText(translate_error(_error_code_from_exc(exc))),
            on_finally=lambda: _set_tiers(True),
        )

    def redeem_code(self) -> bool:
        if not self.redeem_btn.isEnabled():
            return False
        if not (code := self.redeem_input.text().strip()):
            self.redeem_status.setText(t_gallery("account_center_redeem_empty"))
            return False
        if self._client is None or not hasattr(self._client, "redeem_code"):
            return False

        def _on_ok(resp: Any) -> None:
            added = int(_get(resp, "points_added", 0) or _get(resp, "points", 0) or 0)
            new_bal = _get(resp, "points_balance", None)
            bal = int(new_bal) if new_bal is not None else (int(self._profile.get("points_balance", 0)) + added if added > 0 else None)
            if bal is not None:
                self._profile["points_balance"] = bal
                self.points_label.setText(t_gallery("account_center_points_value", points=bal))
            self.redeem_input.clear()
            self.redeem_status.setText(t_gallery("account_center_redeem_success", points=added))
            if callable(refresh := getattr(self._state_store, "refresh_account_after_points_change", None)):
                refresh()

        return self._submit_with_button(self.redeem_btn, self.redeem_status, "account_redeem", lambda: self._client.redeem_code(code), _on_ok)

    def selected_interests(self) -> list[str]:
        return [key for key, btn in self.interest_chips.items() if btn.isChecked()]

    def save_interests(self) -> bool:
        if not self.interests_save_btn.isEnabled():
            return False
        chosen = self.selected_interests()

        def _finish(_res: Any = None) -> None:
            self._interests_dirty = False
            self.interests_status.setText(t_gallery("account_center_interests_saved"))

        if self._client is None or not hasattr(self._client, "update_profile"):
            _finish()
            return True
        return self._submit_with_button(self.interests_save_btn, self.interests_status, "account_save_interests", lambda: self._client.update_profile(interests=chosen), _finish)

    def privacy_settings(self) -> dict[str, bool]:
        return {key: getattr(self, attr).isChecked() for key, attr, _ in _PRIVACY_FIELDS}

    def save_privacy(self) -> bool:
        prev_settings, settings = dict(self._last_saved_privacy), self.privacy_settings()

        def _on_ok(_res: Any = None) -> None:
            self._last_saved_privacy = dict(settings)
            self.privacy_status.setText(t_gallery("account_center_privacy_saved"))

        if self._client is None or not hasattr(self._client, "update_profile"):
            _on_ok()
            return True

        def _on_err(exc: Exception) -> None:
            self._set_privacy_checkboxes(prev_settings)
            self.privacy_status.setText(translate_error(_error_code_from_exc(exc)))

        self._runner.submit(lambda: self._client.update_profile(privacy=settings), key="account_save_privacy", on_success=_on_ok, on_error=_on_err)
        return True

    # ------------------------------------------------------------------
    # Activity lists
    # ------------------------------------------------------------------
    def _render_activity_list(self, layout: QVBoxLayout, items: Sequence[Any], empty_key: str, build_row: Callable[[Any], tuple[QWidget, QPushButton]]) -> None:
        _clear_layout(layout)
        if not items:
            lbl = QLabel(t_gallery(empty_key))
            lbl.setObjectName("mutedLabel")
            layout.addWidget(lbl)
            return
        for item in items:
            row_w = QWidget()
            row = make_hbox(row_w, margins=(0, 2, 0, 2))
            left_w, right_btn = build_row(item)
            self._add_all(row, (left_w, 1), right_btn)
            layout.addWidget(row_w)

    def _remove_activity_item(self, client_method: str, key_prefix: str, item_id: str, remove_local: Callable[[], None]) -> None:
        fn = getattr(self._client, client_method, None) if self._client is not None else None
        if not callable(fn):
            remove_local()
            return
        self._runner.submit(lambda: fn(item_id), key=f"{key_prefix}_{item_id}", on_success=lambda _res: remove_local())

    def set_my_likes(self, works: Sequence[Any]) -> None:
        self._likes = list(works)

        def _row(work: Any) -> tuple[QWidget, QPushButton]:
            wid = str(_get(work, "work_id", "") or _get(work, "id", ""))
            title_btn = make_button(str(_get(work, "title", "") or t_gallery("gallery_untitled_work")), lambda _=False, w=wid: self._jump_to_work(w), control_id=f"account_like_open_{wid}")
            title_btn.setFlat(True)
            return title_btn, make_button(t_gallery("account_center_unlike_btn"), lambda _=False, w=wid: self._unlike_work(w), control_id=f"account_unlike_{wid}")

        self._render_activity_list(self._likes_layout, self._likes, "account_center_likes_empty", _row)

    def _unlike_work(self, work_id: str) -> None:
        self._remove_activity_item("unlike_work", "account_unlike", work_id, lambda: self.set_my_likes([w for w in self._likes if str(_get(w, "work_id", "") or _get(w, "id", "")) != work_id]))

    def set_my_comments(self, comments: Sequence[Any]) -> None:
        self._comments = list(comments)
        self._render_activity_list(
            self._comments_layout, self._comments, "account_center_comments_empty",
            lambda c: (QLabel(str(_get(c, "content", ""))), make_button(t_gallery("account_center_delete_comment_btn"), lambda _=False, cid=str(_get(c, "comment_id", "") or _get(c, "id", "")): self._delete_comment(cid), control_id=f"account_delete_comment_{_get(c, 'comment_id', '') or _get(c, 'id', '')}")),
        )

    def _delete_comment(self, comment_id: str) -> None:
        self._remove_activity_item("delete_comment", "account_del_comment", comment_id, lambda: self.set_my_comments([c for c in self._comments if str(_get(c, "comment_id", "") or _get(c, "id", "")) != comment_id]))

    def set_following(self, users: Sequence[Any]) -> None:
        self._following = list(users)
        self._render_user_list(self._following_layout, self._following, empty_key="account_center_following_empty", prefix="following")

    def set_followers(self, users: Sequence[Any]) -> None:
        self._followers = list(users)
        self._render_user_list(self._followers_layout, self._followers, empty_key="account_center_followers_empty", prefix="followers")

    def _render_user_list(self, layout: QVBoxLayout, users: Sequence[Any], *, empty_key: str, prefix: str) -> None:
        def _row(user: Any) -> tuple[QWidget, QPushButton]:
            uid = str(_get(user, "user_id", "") or _get(user, "id", ""))
            nick = str(_get(user, "nickname", "") or t_gallery("gallery_author_label"))
            return QLabel(nick), make_button(t_gallery("account_center_view_author_btn"), lambda _=False, a=uid, n=nick: self._open_author(a, n), control_id=f"account_{prefix}_open_{uid}")

        self._render_activity_list(layout, users, empty_key, _row)

    def _open_author(self, author_id: str, author_name: str) -> AuthorShowcaseDialog | None:
        self.author_open_requested.emit(author_id, author_name)
        if self._on_open_author is not None:
            self._on_open_author(author_id, author_name)
            return None
        dlg = AuthorShowcaseDialog(
            author_id, author_name=author_name, client=self._client, media_fetcher=self._media_fetcher,
            current_user_id=str(self._profile.get("user_id", "")), parent=self, theme=self._theme,
        )
        dlg.show()
        return dlg

    # ------------------------------------------------------------------
    # Message Box / notifications
    # ------------------------------------------------------------------
    def _build_messages_tab(self) -> QWidget:
        tab = QWidget()
        _set_cid(tab, "account_tab_messages", object_name="accountTabMessages")
        layout = make_vbox(tab, margins=SPACE["sm"], spacing=SPACE["sm"])
        header = make_hbox()
        title = QLabel(t_gallery("account_center_messages_title"))
        title.setProperty("textRole", "title12")
        self._lbl("unread_badge_label", "account_messages_unread_label", t_gallery("account_center_unread_badge", count=0))
        self.mark_all_read_btn = make_button(t_gallery("account_center_mark_all_read"), self.mark_all_notifications_read, control_id="account_messages_mark_all_btn")
        self._add_all(header, title, self.unread_badge_label)
        header.addStretch()
        header.addWidget(self.mark_all_read_btn)
        layout.addLayout(header)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        self._messages_host = QWidget()
        _set_cid(self._messages_host, "account_messages_list")
        self._messages_layout = make_vbox(self._messages_host, spacing=SPACE["xs"])
        scroll.setWidget(self._messages_host)
        layout.addWidget(scroll, 1)
        self.set_notifications([])
        return tab

    def set_notifications(self, notifications: Sequence[Any], *, unread_count: int | None = None) -> None:
        if (unread := _non_bool_int(unread_count)) is not None:
            self._unread_count_override = unread
        elif self._state_store is None:
            self._unread_count_override = None
        self._notifications = [_normalize_notification(n) for n in notifications]
        self._render_notifications()

    def _effective_unread_count(self) -> int:
        if self._unread_count_override is not None:
            return max(0, int(self._unread_count_override))
        if self._state_store is not None and (store_unread := _non_bool_int(getattr(self._state_store, "unread_notifications_count", None))) is not None:
            return store_unread
        return sum(1 for n in self._notifications if not n.get("is_read", False))

    def _refresh_unread_header(self) -> None:
        unread = self._effective_unread_count()
        if hasattr(self, "unread_badge_label") and is_qobject_alive(self.unread_badge_label):
            self.unread_badge_label.setText(t_gallery("account_center_unread_badge", count=unread))
        if hasattr(self, "mark_all_read_btn") and is_qobject_alive(self.mark_all_read_btn):
            self.mark_all_read_btn.setEnabled(unread > 0)

    def _render_notifications(self) -> None:
        _clear_layout(self._messages_layout)
        self._refresh_unread_header()
        if not self._notifications:
            empty = QLabel(t_gallery("account_center_messages_empty"))
            empty.setAlignment(Qt.AlignmentFlag.AlignCenter)
            empty.setObjectName("mutedLabel")
            self._messages_layout.addWidget(empty)
            self._messages_layout.addStretch()
            return
        for idx, notif in enumerate(self._notifications):
            nid, is_read, work_id = str(notif.get("id") or idx), bool(notif.get("is_read", False)), str(notif.get("work_id") or "")
            row_frame, row = make_card("notifRow", QHBoxLayout, margins=SPACE["sm"], spacing=SPACE["sm"])
            _set_cid(row_frame, f"account_notif_{nid}", object_name="notifRow")
            dot = QLabel()
            _set_cid(dot, f"account_notif_dot_{nid}", object_name="notificationUnreadDot")
            dot.setVisible(not is_read)
            thumb_lbl = QLabel()
            thumb_lbl.setProperty("controlId", f"account_notif_thumb_{nid}")
            thumb_lbl.setVisible(False)
            self._media_loader.load_for_work(notif, size=QSize(44, 44), on_ready=lambda pix, lbl=thumb_lbl: (lbl.setPixmap(pix), lbl.setVisible(True)) if is_qobject_alive(lbl) else None)
            text_col = make_vbox()
            msg_lbl = QLabel(format_notification(notif))
            msg_lbl.setProperty("controlId", f"account_notif_text_{nid}")
            msg_lbl.setWordWrap(True)
            text_col.addWidget(msg_lbl)
            if ts := _as_timestamp_str(notif.get("created_at")):
                ts_lbl = QLabel(ts)
                ts_lbl.setObjectName("mutedLabel")
                text_col.addWidget(ts_lbl)
            self._add_all(row, dot, thumb_lbl, (text_col, 1))
            if work_id:
                row.addWidget(make_button(t_gallery("account_center_jump_to_work"), lambda _=False, n_id=nid, w_id=work_id: self._on_notification_clicked(n_id, w_id), control_id=f"account_notif_jump_{nid}"))
            elif not is_read:
                mark_btn = make_button("\u2713", lambda _=False, n_id=nid: self._on_notification_clicked(n_id, ""), tooltip=t_gallery("account_center_mark_all_read"), control_id=f"account_notif_mark_read_{nid}")
                mark_btn.setCursor(Qt.CursorShape.PointingHandCursor)
                row.addWidget(mark_btn)
            self._messages_layout.addWidget(row_frame)
        self._messages_layout.addStretch()

    def _sync_notification_read_to_store(self, *, ids: Sequence[str] | None = None, all: bool = False, unread_count: int | None = None, marked_count: int | None = None) -> None:
        if self._state_store is None:
            return
        if callable(mark_local := getattr(self._state_store, "mark_notifications_read_local", None)):
            extra = _accepted_kwargs(mark_local, {"unread_count": unread_count, "marked_count": marked_count})
            try:
                if (updated_unread := _non_bool_int(mark_local(ids=ids, all=all, **extra))) is not None:
                    self._unread_count_override = updated_unread
                    self._render_notifications()
            except Exception as exc:
                _logger.debug("mark_notifications_read_local failed: %s", exc)
        elif callable(refresh := getattr(self._state_store, "refresh_account_silently", None)):
            try:
                refresh()
            except Exception as exc:
                _logger.debug("refresh_account_silently failed: %s", exc)

    def _on_notification_clicked(self, notif_id: str, work_id: str) -> None:
        prev_states, prev_override, newly_marked = {}, self._unread_count_override, 0
        for n in self._notifications:
            if (nid := str(n.get("id") or "")) == notif_id:
                was_read = bool(n.get("is_read", False))
                prev_states[nid] = was_read
                newly_marked += int(not was_read)
                n["is_read"] = True
        if self._unread_count_override is not None and newly_marked > 0:
            self._unread_count_override = max(0, self._unread_count_override - newly_marked)
        self._render_notifications()
        if self._client is not None and hasattr(self._client, "mark_notifications_read"):

            def _on_success(res: Any) -> None:
                resp_unread = _non_bool_int(res.get("unread_count")) if isinstance(res, Mapping) else None
                resp_marked = _non_bool_int(res.get("marked_count", res.get("marked"))) if isinstance(res, Mapping) else None
                if resp_unread is not None:
                    self._unread_count_override = resp_unread
                elif prev_override is not None and resp_marked is not None:
                    self._unread_count_override = max(0, prev_override - resp_marked)
                self._sync_notification_read_to_store(ids=[notif_id], unread_count=resp_unread, marked_count=resp_marked)
                self._render_notifications()

            def _rollback(_exc: Exception) -> None:
                for n in self._notifications:
                    if (nid := str(n.get("id") or "")) in prev_states:
                        n["is_read"] = prev_states[nid]
                self._unread_count_override = prev_override
                self._render_notifications()

            self._runner.submit(lambda: self._client.mark_notifications_read(ids=[notif_id]), key=f"account_mark_read_{notif_id}", on_success=_on_success, on_error=_rollback)
        else:
            self._sync_notification_read_to_store(ids=[notif_id], marked_count=newly_marked)
        self._jump_to_work(work_id)

    def _jump_to_work(self, work_id: str) -> None:
        if work_id:
            self.work_jump_requested.emit(work_id)
            if self._on_open_work is not None:
                self._on_open_work(work_id)

    def mark_all_notifications_read(self) -> None:
        def _apply_all_read() -> None:
            for n in self._notifications:
                n["is_read"] = True
            self._unread_count_override = 0
            self._render_notifications()
            self._sync_notification_read_to_store(all=True, unread_count=0)

        if self._client is None or not hasattr(self._client, "mark_notifications_read"):
            _apply_all_read()
            return
        self.mark_all_read_btn.setEnabled(False)
        self._runner.submit(
            lambda: self._client.mark_notifications_read(all=True), key="account_mark_all_read",
            on_success=lambda _res: _apply_all_read(),
            on_finally=lambda: self.mark_all_read_btn.setEnabled(self._effective_unread_count() > 0) if is_qobject_alive(self.mark_all_read_btn) else None,
        )
