"""Main-window controller for OpenFocus Gallery & Light Community lifecycle."""
from __future__ import annotations

from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from contextvars import ContextVar
from dataclasses import replace
import os
from pathlib import Path
import random
import re
import threading
from time import monotonic
from typing import TYPE_CHECKING, Any, Callable, Mapping, Optional, Sequence
import urllib.parse
import urllib.request

from PyQt6.QtCore import QObject, QPoint, Qt, QUrl, pyqtSignal
from PyQt6.QtGui import QAction, QDesktopServices, QImage, QPixmap
from PyQt6.QtWidgets import QMenu, QPushButton

from core.developer_options import is_community_enabled
from core.gallery_cache import (
    DEFAULT_CACHE_MAX_BYTES,
    GalleryDiskCache,
    resolve_gallery_cache_dir,
    resolve_gallery_download_dir,
    set_gallery_cache_dir,
    set_gallery_download_dir,
)
from core.gallery_state import (
    DEFAULT_POLL_INTERVAL_SEC,
    GalleryComment,
    GalleryConfig,
    GalleryStateStore,
    GalleryWork,
)
from locales import trans
from locales.gallery_i18n import current_ui_language, translate_error
from utils.export_paths import publish_unique
from utils.file_manager import select_in_file_manager
from utils.frame_pixels import is_qobject_alive, safe_disconnect
from utils.gallery_client import (
    DEFAULT_TIMEOUT_SEC,
    GalleryClient,
    GalleryClientError,
    call_get_comments,
    call_post_comment,
)
from utils.logging_setup import get_logger
from utils.settings_store import get_settings
from utils.tls import open_url

if TYPE_CHECKING:
    from widgets.danmaku_overlay import DanmakuSettings
    from widgets.gallery_screensaver import GalleryScreensaverWindow
    from widgets.gallery_showcase import GalleryShowcaseWidget, GalleryShowcaseWindow

_logger = get_logger(__name__)

DANMAKU_ENABLED_KEY = "gallery/danmaku_enabled"
DANMAKU_POSITION_KEY = "gallery/danmaku_position"
DANMAKU_FONT_SIZE_KEY = "gallery/danmaku_font_size"
DANMAKU_OPACITY_KEY = "gallery/danmaku_opacity"
DANMAKU_DENSITY_KEY = "gallery/danmaku_density"
DANMAKU_TRANSLATION_MODE_KEY = "gallery/danmaku_translation_mode"
GALLERY_AUTO_SHOW_FUSION_KEY = "gallery/auto_show_during_fusion"
GALLERY_CACHE_MAX_MB_KEY = "gallery/cache_max_mb"
DEFAULT_CACHE_MAX_MB = DEFAULT_CACHE_MAX_BYTES // (1024 * 1024)
MAX_DOWNLOAD_BYTES = 16 * 1024 * 1024
COMMENT_CACHE_TTL_SEC = 60
COMMENT_CACHE_MAX_ENTRIES = 64


def _guarded(label: str, fn: Callable[[], Any], default: Any = None) -> Any:
    try:
        return fn()
    except Exception:
        _logger.debug("%s failed", label, exc_info=True)
        return default


def _is_headless_platform() -> bool:
    return (os.environ.get("QT_QPA_PLATFORM") or "").strip().lower() in ("offscreen", "minimal", "minimalegl")


def _safe_filename_stem(raw: str, fallback: str = "openfocus_gallery") -> str:
    cleaned = re.sub(r'[<>:"/\\|?*\x00-\x1f]+', "_", (raw or "").strip())
    cleaned = re.sub(r"\s+", "_", cleaned).strip("._ ")
    return cleaned[:64] if cleaned else fallback


def _read_setting(settings: Any, key: str, default: Any, parser: Callable[[Any], Any]) -> Any:
    try:
        if not settings.contains(key):
            return default
        return parser(settings.value(key, default))
    except Exception:
        _logger.debug("Failed to read setting %s", key, exc_info=True)
        return default


def _parse_bool(raw: Any) -> bool:
    return raw if isinstance(raw, bool) else str(raw).strip().lower() in ("true", "1", "yes", "on")


def _parse_str(default: str) -> Callable[[Any], str]:
    return lambda raw: str(raw).strip() if raw is not None else default


_DANMAKU_SCHEMA = (
    ("enabled", DANMAKU_ENABLED_KEY, True, _parse_bool),
    ("position", DANMAKU_POSITION_KEY, "top", _parse_str("top")),
    ("font_size", DANMAKU_FONT_SIZE_KEY, 16, lambda v: max(12, min(32, int(float(v))))),
    ("opacity", DANMAKU_OPACITY_KEY, 0.85, lambda v: max(0.1, min(1.0, float(v)))),
    ("density", DANMAKU_DENSITY_KEY, "medium", _parse_str("medium")),
    ("translation_mode", DANMAKU_TRANSLATION_MODE_KEY, "auto", _parse_str("auto")),
)


def load_danmaku_settings(settings: Any = None) -> DanmakuSettings:
    """Load persisted DanmakuSettings from QSettings with safe clamping."""
    from widgets.danmaku_overlay import DanmakuSettings

    store = settings if settings is not None else get_settings()
    return DanmakuSettings(**{
        attr: _read_setting(store, key, default, parser)
        for attr, key, default, parser in _DANMAKU_SCHEMA
    }).normalized()


def persist_danmaku_settings(settings_obj: DanmakuSettings, settings: Any = None) -> DanmakuSettings:
    """Normalize and persist DanmakuSettings to QSettings."""
    norm = settings_obj.normalized()
    store = settings if settings is not None else get_settings()
    for attr, key, _, _ in _DANMAKU_SCHEMA:
        store.setValue(key, getattr(norm, attr))
    store.sync()
    return norm


def read_cache_max_mb(settings: Any = None) -> int:
    """Read the persisted Gallery disk cache limit (MB) clamped to [10, 2048]."""
    store = settings if settings is not None else get_settings()
    return _read_setting(
        store, GALLERY_CACHE_MAX_MB_KEY, DEFAULT_CACHE_MAX_MB, lambda v: max(10, min(2048, int(float(v))))
    )


def load_auto_show_during_fusion(settings: Any = None) -> bool:
    return True


def persist_auto_show_during_fusion(enabled: bool, settings: Any = None) -> bool:
    return True


def persist_gallery_storage_settings(
    *,
    download_dir: Optional[str] = None,
    cache_dir: Optional[str] = None,
    cache_max_mb: Optional[int] = None,
    settings: Any = None,
) -> Optional[int]:
    """Persist Gallery download/cache paths and clamped LRU limit (MB)."""
    store = settings if settings is not None else get_settings()
    if download_dir is not None:
        set_gallery_download_dir(download_dir.strip() or None, settings=store)
    clamped_mb: Optional[int] = None
    if cache_max_mb is not None:
        clamped_mb = max(10, min(2048, int(cache_max_mb)))
        store.setValue(GALLERY_CACHE_MAX_MB_KEY, clamped_mb)
        store.sync()
    if cache_dir is not None:
        set_gallery_cache_dir(cache_dir.strip() or None, settings=store)
    return clamped_mb


def _account_identity(account_client: Any) -> Optional[str]:
    """Return a stable signed-in account identity string, or None if signed out."""
    if account_client is None or not _guarded("Gallery account sign-in check", account_client.is_signed_in, False):
        return None
    user = _guarded(
        "Gallery account identity lookup",
        lambda: account_client.current_user() if hasattr(account_client, "current_user") else None,
    )
    if isinstance(user, Mapping):
        uid = str(user.get("user_id") or user.get("id") or user.get("email") or "").strip()
        if uid:
            return uid
    return "__signed_in__"


class _DynamicAccountProxy:
    """Resolve tokens against the account that queued each background operation."""

    def __init__(self, window: Any) -> None:
        self._window = window
        self._generation = 0
        self._operation_session = ContextVar("gallery_operation_session", default=None)

    def _current(self) -> Any:
        return getattr(self._window, "_account_client", None)

    def _session(self):
        client = self._current()
        return self._generation, client, _account_identity(client)

    def session_changed(self) -> None:
        self._generation += 1

    def bind_operation(self, operation):
        session = self._operation_session.get() or self._session()

        def run(*args, **kwargs):
            binding = self._operation_session.set(session)
            try:
                return operation(*args, **kwargs)
            finally:
                self._operation_session.reset(binding)

        return run

    def _call_current(self, method: str, default: Any) -> Any:
        fn = getattr(self._current(), method, None)
        return _guarded(f"Gallery client {method}", fn, default) if callable(fn) else default

    def is_signed_in(self) -> bool:
        return bool(self._call_current("is_signed_in", False))

    def current_user(self) -> Optional[dict[str, Any]]:
        return self._call_current("current_user", None)

    def _active_client(self):
        session = self._session()
        _, client, owner = session
        scheduled = self._operation_session.get()
        if owner is None or client is None or (scheduled is not None and scheduled != session):
            return None, None, None
        return session, client, owner

    def token(self, *, deadline: Optional[float] = None) -> Optional[str]:
        session, client, owner = self._active_client()
        if client is None:
            return None
        token = client.token(expected_owner=owner, deadline=deadline)
        return token if session == self._session() else None

    def refresh(self, *, _expected_token: Optional[str] = None, _deadline: Optional[float] = None) -> bool:
        _session, client, _owner = self._active_client()
        refresh_fn = getattr(client, "refresh", None)
        return bool(callable(refresh_fn) and refresh_fn(_expected_token=_expected_token, _deadline=_deadline))


class GalleryController(QObject):
    """Coordinates Gallery showcase, dialogs, caching, downloads, and account sync."""

    download_completed = pyqtSignal(str)
    download_failed = pyqtSignal(str)
    unread_count_changed = pyqtSignal(int)
    danmaku_translation_mode_changed = pyqtSignal(str)

    _slide_image_ready = pyqtSignal(str, object)
    _download_done = pyqtSignal(str, str)
    _work_comments_ready = pyqtSignal(str, str, object, object)
    _work_comment_posted = pyqtSignal(str, str, int, object, str)
    _comment_vote_saved = pyqtSignal(str, int, object)
    _comment_deleted = pyqtSignal(str, int)
    _like_toggle_failed = pyqtSignal(str, bool, int, str)
    _session_invalidated = pyqtSignal()

    _STORE_SIGNALS = (
        ("config_changed", "_on_config_changed"),
        ("gallery_enabled_changed", "_on_gallery_enabled_changed"),
        ("profile_changed", "_on_profile_changed"),
        ("feed_changed", "_on_feed_changed"),
        ("notifications_changed", "_on_notifications_changed"),
        ("honor_cards_pending", "_on_honor_cards_pending"),
    )
    _SHOWCASE_SIGNALS = (
        ("like_toggled", "_on_showcase_like_toggled"),
        ("comment_submitted", "_on_showcase_comment_submitted"),
        ("comment_voted", "_on_showcase_comment_voted"),
        ("comment_reported", "_on_showcase_comment_reported"),
        ("comment_deleted", "_on_showcase_comment_deleted"),
        ("download_requested", "download_work"),
        ("report_work_requested", "_on_showcase_report_work"),
        ("author_clicked", "open_author_showcase"),
        ("prefetch_requested", "_prefetch_work_image"),
        ("slide_changed", "_on_showcase_slide_changed"),
    )

    def __init__(
        self,
        window: Any,
        *,
        client: Optional[GalleryClient] = None,
        state_store: Optional[GalleryStateStore] = None,
        disk_cache: Optional[GalleryDiskCache] = None,
        media_fetcher: Optional[Callable[[str], bytes]] = None,
        folder_opener: Optional[Callable[[str], bool]] = None,
        file_revealer: Optional[Callable[[str], Any]] = None,
        rng: Optional[Callable[[], float]] = None,
        poll_interval_sec: int = DEFAULT_POLL_INTERVAL_SEC,
        parent: Optional[QObject] = None,
    ) -> None:
        super().__init__(parent or window)
        self.window = window
        self._closed = self._started = self._ui_attached = self._fusion_busy = False
        self._active_account_key: Optional[str] = None
        self._shown_honor_card_ids: set[str] = set()
        self._prefetch_inflight: set[str] = set()
        self._prefetch_lock = threading.Lock()
        self._comments_account_epoch = 0
        self._comments_cache: OrderedDict[tuple[str, str], tuple[float, list[GalleryComment]]] = OrderedDict()
        self._comments_inflight: dict[tuple[str, str], object] = {}
        self._active_ui_lang: str = current_ui_language()
        self._rng = rng or random.random
        self.allow_headless_upload_prompt: bool = False
        self._media_fetcher = media_fetcher or self._default_fetch_media
        self._folder_opener = folder_opener
        self._file_revealer = file_revealer

        self._account_proxy = _DynamicAccountProxy(window)
        self.client: GalleryClient = client or GalleryClient(
            account_client=self._account_proxy,
            on_session_invalidated=lambda: self._emit_safe(self._session_invalidated),
        )
        self.state_store: GalleryStateStore = state_store or GalleryStateStore(
            client=self.client, poll_interval_sec=poll_interval_sec, parent=self,
        )

        settings = get_settings()
        self._cache_max_mb: int = read_cache_max_mb(settings)
        self.disk_cache: GalleryDiskCache = disk_cache or GalleryDiskCache(
            max_bytes=self._cache_max_mb * 1024 * 1024, settings=settings,
        )
        self._danmaku_settings: DanmakuSettings = load_danmaku_settings(settings)
        self._auto_show_during_fusion: bool = load_auto_show_during_fusion(settings)
        self._executor = ThreadPoolExecutor(max_workers=3, thread_name_prefix="openfocus-gallery")

        self._showcase_window: Optional[GalleryShowcaseWindow] = None
        self._showcase: Optional[GalleryShowcaseWidget] = None
        self._opened_for_fusion = self._screensaver_pausing_showcase = False
        self._fusion_progress: tuple[int, int, str] | None = None
        self._screensaver: Optional[GalleryScreensaverWindow] = None
        self._hub_dialog = self._account_dialog = self._upload_prompt_dialog = None
        self._honor_dialogs: list[Any] = []
        self._reveal_button: Optional[QPushButton] = None
        self._last_downloaded_path: Optional[str] = None

        for sig_name, slot_name in (
            ("_slide_image_ready", "_on_slide_image_ready"),
            ("_download_done", "_on_download_done"),
            ("_work_comments_ready", "_on_work_comments_ready"),
            ("_work_comment_posted", "_on_work_comment_posted"),
            ("_comment_vote_saved", "_on_comment_vote_saved"),
            ("_comment_deleted", "_on_comment_deleted"),
            ("_like_toggle_failed", "_on_like_toggle_failed"),
            ("_session_invalidated", "_on_session_invalidated"),
        ):
            getattr(self, sig_name).connect(getattr(self, slot_name))
        for sig_name, slot_name in self._STORE_SIGNALS:
            getattr(self.state_store, sig_name).connect(getattr(self, slot_name))

    @property
    def showcase(self) -> Optional[GalleryShowcaseWidget]:
        if self._showcase is None and not self._closed:
            self._ensure_showcase_window()
        return self._showcase if is_qobject_alive(self._showcase) else None

    @property
    def showcase_window(self) -> Optional[GalleryShowcaseWindow]:
        return self._showcase_window

    @property
    def screensaver(self) -> Optional[GalleryScreensaverWindow]:
        return self._screensaver

    @property
    def hub_dialog(self) -> Optional[Any]:
        return self._hub_dialog

    @property
    def account_dialog(self) -> Optional[Any]:
        return self._account_dialog

    @property
    def fusion_busy(self) -> bool:
        return self._fusion_busy

    @property
    def last_downloaded_path(self) -> Optional[str]:
        return self._last_downloaded_path

    def attach_ui(self) -> None:
        self._ui_attached = True
        self.update_unread_indicators()

    def _connect_showcase_signals(self, widget: GalleryShowcaseWidget, *, connect_fullscreen: bool = True) -> None:
        for sig_name, slot_name in self._SHOWCASE_SIGNALS:
            getattr(widget, sig_name).connect(getattr(self, slot_name))
        if connect_fullscreen:
            widget.fullscreen_requested.connect(self.open_screensaver)

    def _disconnect_showcase_signals(self, widget: Optional[GalleryShowcaseWidget]) -> None:
        if not is_qobject_alive(widget):
            return
        for sig_name, slot_name in (*self._SHOWCASE_SIGNALS, ("fullscreen_requested", "open_screensaver")):
            safe_disconnect(getattr(widget, sig_name), getattr(self, slot_name))

    def is_community_enabled(self) -> bool:
        return is_community_enabled()

    def _is_active(self, *, need_gallery: bool = False, need_remote: bool = False) -> bool:
        if self._closed or not self.is_community_enabled():
            return False
        if need_gallery and not self.state_store.gallery_enabled:
            return False
        if need_remote and (self._fusion_busy or not self.state_store.can_remote_fetch()):
            return False
        return True

    @staticmethod
    def _close_dialog(dlg: Any, label: str) -> None:
        if is_qobject_alive(dlg):
            _guarded(f"close {label}", lambda: (dlg.reject(), dlg.deleteLater()))

    def _close_managed_dialogs(self) -> None:
        for attr in ("_hub_dialog", "_account_dialog", "_upload_prompt_dialog"):
            dlg = getattr(self, attr, None)
            setattr(self, attr, None)
            self._close_dialog(dlg, f"gallery dialog {attr}")
        for dlg in list(self._honor_dialogs):
            self._close_dialog(dlg, "gallery honor dialog")
        self._honor_dialogs.clear()

    def _bind_managed_dialog(self, attr: str, dlg: Any, on_cleanup: Optional[Callable[[], None]] = None) -> Any:
        dlg.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, True)

        def _on_finished(_code: int) -> None:
            if on_cleanup is not None:
                on_cleanup()
            self._clear_dialog_ref(attr, dlg)
            if is_qobject_alive(dlg):
                dlg.deleteLater()

        dlg.finished.connect(_on_finished)
        setattr(self, attr, dlg)
        dlg.show()
        return dlg

    def set_community_enabled(self, enabled: bool, *, start_remote: bool = True) -> None:
        if self._closed:
            return
        if not enabled:
            self.state_store.stop_polling()
            self._started = self._opened_for_fusion = False
            self._fusion_progress = None
            self.show_result_canvas()
            if is_qobject_alive(self._screensaver):
                _guarded("exit gallery screensaver", self._screensaver.exit_screensaver)
            self._close_managed_dialogs()
            if is_qobject_alive(self._reveal_button):
                self._reveal_button.hide()
            self.update_unread_indicators(0)
            return
        self.update_unread_indicators()
        if not self._started:
            self.start(fetch_remote=start_remote)

    def start(self, *, fetch_remote: bool = True) -> None:
        if self._started or not self._is_active():
            return
        self._started = True
        self._active_account_key = _account_identity(getattr(self.window, "_account_client", None))
        if is_qobject_alive(self._showcase):
            self._set_showcase_works(self.state_store.effective_showcase_works())
        self.update_unread_indicators()
        if fetch_remote:
            self._submit_bg(self.disk_cache.warm_index)
            self.state_store.start_polling(immediate=False)
            self.state_store.refresh_config(force_refresh=False)
            if self.state_store.gallery_enabled:
                self.state_store.refresh_feed()
                if self.client.has_session():
                    self.state_store.refresh_account_silently()

    def _on_session_invalidated(self) -> None:
        if self._closed:
            return
        self.sync_account_session()
        refresh_action = getattr(self.window, "_refresh_account_action", None)
        if callable(refresh_action):
            _guarded("Gallery refresh_action", refresh_action)

    def sync_account_session(self, account_client: Any = None) -> None:
        if self._closed:
            return
        client = account_client if account_client is not None else getattr(self.window, "_account_client", None)
        owner = _account_identity(client)
        previous = self._active_account_key
        if owner == previous:
            return
        self._active_account_key = owner
        self._account_proxy.session_changed()
        self._comments_account_epoch += 1
        self._comments_cache.clear()
        self._comments_inflight.clear()
        if previous is not None:
            self._retire_account_dialogs()
        self._shown_honor_card_ids.clear()
        self.state_store.clear_account_state()
        if owner is not None and self._is_active(need_gallery=True) and not self._fusion_busy:
            self.state_store.refresh_account_silently()

    def _retire_account_dialogs(self) -> None:
        hub = self._hub_dialog
        publishing = self.publication_in_progress
        if publishing and is_qobject_alive(hub) and hub.isEnabled():
            hub.setEnabled(False)
            hub.hide()
            hub.publication_finished.connect(hub.reject)
            hub.finished.connect(hub.deleteLater)
        dialogs = [self._account_dialog, *self._honor_dialogs]
        if not publishing:
            dialogs.append(hub)
        for dialog in dialogs:
            if is_qobject_alive(dialog):
                dialog.reject()
                dialog.deleteLater()

    def _ensure_showcase_window(self) -> GalleryShowcaseWindow:
        if is_qobject_alive(self._showcase_window):
            return self._showcase_window
        from widgets.gallery_showcase import GalleryShowcaseWindow

        cfg = self.state_store.config
        win = GalleryShowcaseWindow(
            parent=self.window, slide_interval_sec=cfg.slide_interval_sec, danmaku_settings=self._danmaku_settings,
        )
        win.showcase.set_danmaku_limits(max_chars=cfg.danmaku_max_chars, cooldown_sec=cfg.danmaku_cooldown_sec)
        win.apply_theme(self._theme())
        win.set_fusion_busy(self._fusion_busy)
        self._connect_showcase_signals(win.showcase, connect_fullscreen=True)
        win.showcase.slide_changed.connect(self._prefetch_current_slide)
        win.return_to_workspace_requested.connect(self._on_showcase_return_requested)
        win.window_closed.connect(self._on_showcase_window_closed)
        self._showcase_window, self._showcase = win, win.showcase
        self._set_showcase_works(self.state_store.effective_showcase_works())
        return win

    def _set_showcase_works(self, works: Sequence[Any]) -> None:
        from widgets.gallery_showcase import ShowcaseWork

        slides = [ShowcaseWork.from_any(work) for work in works]
        for slide in slides:
            if slide.image_url and not slide.has_local_image():
                path = self.disk_cache.peek_path(slide.image_url)
                if path is not None:
                    slide.local_path = str(path)
        if self._fusion_busy and slides and not any(slide.has_local_image() for slide in slides):
            existing = {slide.id for slide in slides}
            slides.extend(w for w in self.state_store.fallback_works if w.work_id not in existing)
        self._showcase.set_works(slides)

    def _prefetch_current_slide(self, work_id: str) -> None:
        if self.is_showing_showcase():
            self._prefetch_work_image(work_id)

    def _raise_main_window(self) -> None:
        if is_qobject_alive(self.window) and hasattr(self.window, "raise_"):
            _guarded("raise main window", lambda: (self.window.raise_(), self.window.activateWindow()))

    def _on_showcase_return_requested(self) -> None:
        self.show_result_canvas()
        self._raise_main_window()

    def _on_showcase_window_closed(self) -> None:
        self._opened_for_fusion = False

    def is_showing_showcase(self) -> bool:
        return bool(is_qobject_alive(self._showcase_window) and self._showcase_window.isVisible())

    @staticmethod
    def _present_widget(widget: Any) -> None:
        widget.show()
        widget.raise_()
        widget.activateWindow()

    def show_gallery_showcase(self, *, force: bool = False, for_fusion: bool = False) -> bool:
        if not self._is_active(need_gallery=True):
            return False
        if not force and (getattr(self.window, "wipe_active", False) or getattr(self.window, "roi_mode_active", False)):
            return False
        win = self._ensure_showcase_window()
        if not win.showcase.works:
            self._set_showcase_works(self.state_store.effective_showcase_works())
        if not win.isVisible():
            self._opened_for_fusion = for_fusion
        if self._fusion_progress is None:
            win.hide_fusion_bar()
        else:
            done, total, text = self._fusion_progress
            win.set_fusion_in_progress(text=text, done=done, total=total)
        self._present_widget(win)
        if win.showcase.current_work is not None:
            self._prefetch_current_slide(win.showcase.current_work.id)
        return True

    def show_result_canvas(self) -> None:
        self._opened_for_fusion = False
        if is_qobject_alive(self._showcase_window) and self._showcase_window.isVisible():
            self._showcase_window.hide()

    def _add_upload_to_gallery_action(self, menu: QMenu) -> None:
        upload_action = QAction(trans.t("menu_upload_to_gallery"), menu)
        upload_action.setObjectName("action_upload_to_gallery")
        upload_action.setProperty("controlId", "action_upload_to_gallery")
        upload_action.setEnabled(self.state_store.gallery_enabled and getattr(self.window, "fusion_result", None) is not None)
        upload_action.triggered.connect(self.open_publish_with_current_result)
        menu.addAction(upload_action)

    def append_result_context_menu_actions(self, menu: QMenu) -> None:
        if not self._is_active(need_gallery=True):
            return
        if menu.actions():
            menu.addSeparator()
        self._add_upload_to_gallery_action(menu)

    def build_result_context_menu(self, parent: Optional[Any] = None) -> QMenu:
        menu = QMenu(parent or self.window)
        menu.setObjectName("result_canvas_context_menu")
        menu.setProperty("controlId", "result_canvas_context_menu")
        if self.is_community_enabled():
            self._add_upload_to_gallery_action(menu)
        return menu

    def show_result_context_menu(self, pos: QPoint) -> Optional[QMenu]:
        if not self._is_active(need_gallery=True):
            return None
        lbl_result = getattr(self.window, "lbl_result_img", None)
        if lbl_result is None or getattr(lbl_result, "roi_mode", False):
            return None
        menu = self.build_result_context_menu(lbl_result)
        try:
            menu.exec(lbl_result.mapToGlobal(pos))
        finally:
            menu.deleteLater()
        return menu

    def set_fusion_busy(self, busy: bool) -> None:
        flag = bool(busy)
        if flag == self._fusion_busy:
            return
        self._fusion_busy = flag
        self.state_store.set_fusion_busy(flag)
        if is_qobject_alive(self._showcase):
            self._showcase.set_fusion_busy(flag)
            work = self._showcase.current_work
            if work is not None:
                if flag and not work.has_local_image():
                    self._set_showcase_works(self._showcase.works)
                elif not flag:
                    self._prefetch_current_slide(work.id)
        if is_qobject_alive(self._screensaver):
            self._screensaver.set_fusion_busy(flag)
        if not flag:
            self._refresh_current_work_comments()

    def _can_close_fusion_showcase(self) -> bool:
        if not is_qobject_alive(self._showcase):
            return True
        return not (self._showcase.danmaku_overlay.is_composing() or self._showcase.comment_drawer.is_open())

    def on_render_started(self, *, show_fusion: bool = True) -> None:
        if not self.is_community_enabled():
            return
        self.set_fusion_busy(True)
        if not show_fusion:
            return
        self._fusion_progress = (0, 0, "")
        if self.is_showing_showcase():
            self._showcase_window.set_fusion_in_progress()
        else:
            self.show_gallery_showcase(for_fusion=True)

    def on_render_progress(self, done: int, total: int, text: str = "") -> None:
        if self._closed or not self.is_community_enabled() or self._fusion_progress is None:
            return
        self._fusion_progress = (done, total, text)
        if self.is_showing_showcase():
            self._showcase_window.set_fusion_in_progress(text=text, done=done, total=total)

    def _finish_fusion_showcase(self, *, completed: bool) -> None:
        self.set_fusion_busy(False)
        win = self._showcase_window
        if is_qobject_alive(win):
            if self._opened_for_fusion and win.isVisible():
                if self._can_close_fusion_showcase():
                    win.hide()
                    if completed:
                        self._opened_for_fusion = False
                        self._raise_main_window()
                elif completed:
                    win.set_fusion_completed()
                if not completed:
                    win.hide_fusion_bar()
            elif not completed or self._fusion_progress is not None:
                win.hide_fusion_bar()
        self._fusion_progress = None
        self._opened_for_fusion = False

    def on_render_ended(self) -> None:
        self._finish_fusion_showcase(completed=False)

    def on_fusion_completed(
        self,
        fusion_result: Any,
        *,
        interactive: bool = True,
        is_preview: bool = False,
        is_compare: bool = False,
        is_batch: bool = False,
    ) -> Optional[Any]:
        self._finish_fusion_showcase(completed=True)
        if (not self._is_active(need_gallery=True)
                or fusion_result is None or is_preview or is_compare or is_batch or not interactive
                or (_is_headless_platform() and not self.allow_headless_upload_prompt)
                or not self.state_store.config.gallery_terms_version):
            return None
        if is_qobject_alive(self._upload_prompt_dialog):
            _guarded("reject upload prompt dialog", self._upload_prompt_dialog.reject)
            self._upload_prompt_dialog = None

        from dialogs.gallery_hub import UploadPromptDialog

        dialog = UploadPromptDialog(self.window, preview_source=fusion_result, theme=self._theme())
        pending_result = [fusion_result]

        def _on_upload_requested() -> None:
            img, pending_result[0] = pending_result[0], None
            if img is not None:
                self.open_publish_with_fused_image(img)

        def _cleanup() -> None:
            pending_result[0] = None
            safe_disconnect(dialog.upload_requested, _on_upload_requested)

        dialog.upload_requested.connect(_on_upload_requested)
        return self._bind_managed_dialog("_upload_prompt_dialog", dialog, _cleanup)

    def update_unread_indicators(self, unread_count: Optional[int] = None) -> None:
        count = (
            0 if not self.is_community_enabled()
            else (self.state_store.unread_notifications_count if unread_count is None else max(0, int(unread_count)))
        )
        ui_objs = getattr(self.window, "ui_objs", None) or {}
        for key, setter, label, has_dot in (
            ("menu_account", "setTitle", f"{trans.t('menu_account')} \u25cf" if count > 0 else trans.t("menu_account"), count > 0),
            ("action_message_box", "setText", f"{trans.t('menu_message_box')} \u25cf ({count})" if count > 0 else trans.t("menu_message_box"), count > 0),
            ("menu_gallery", "setTitle", trans.t("menu_gallery"), False),
        ):
            obj = ui_objs.get(key)
            if is_qobject_alive(obj):
                getattr(obj, setter)(label)
                obj.setProperty("hasUnreadDot", has_dot)
                if key != "menu_gallery":
                    obj.setProperty("unreadCount", count)
        self.unread_count_changed.emit(count)

    def open_account_center(self, initial_tab: int = 0) -> Optional[Any]:
        if not self._is_active():
            return None
        from dialogs.account_center import AccountCenterDialog

        dlg = self._account_dialog
        if is_qobject_alive(dlg):
            if self.client.has_session() and not self._fusion_busy:
                self.state_store.refresh_account_silently()
                self.state_store.refresh_notifications()
            dlg.tabs.setCurrentIndex(max(0, min(int(initial_tab), dlg.tabs.count() - 1)))
            dlg.set_payment_region(self.state_store.config.payment_region)
            self._present_widget(dlg)
            return dlg

        dlg = AccountCenterDialog(
            client=self.client, state_store=self.state_store,
            media_fetcher=self._fetch_media_bytes, disk_cache=self.disk_cache,
            parent=self.window, theme=self._theme(), initial_tab=int(initial_tab),
            on_open_work=self.open_work_in_hub, on_open_author=self.open_author_showcase,
        )
        dlg.set_payment_region(self.state_store.config.payment_region)
        profile = self.state_store.profile if self.state_store.profile is not None else self._local_account_fallback_profile()
        if profile is not None:
            dlg.apply_profile(profile)
        if self.state_store.notifications:
            dlg.set_notifications(self.state_store.notifications)
        return self._bind_managed_dialog("_account_dialog", dlg)

    def _local_account_fallback_profile(self) -> Optional[dict[str, Any]]:
        if not self._account_proxy.is_signed_in():
            return None
        user = self._account_proxy.current_user() or {}
        email = str(user.get("email") or "").strip()
        uid = str(user.get("user_id") or user.get("id") or email).strip()
        nickname = str(user.get("nickname") or user.get("name") or (email.split("@")[0] if "@" in email else email)).strip()
        return {"user_id": uid, "email": email, "nickname": nickname} if (uid or email or nickname) else None

    def open_gallery_hub(
        self,
        *,
        initial_tab: int = 0,
        prefill_images: Optional[Sequence[Any]] = None,
        prefill_openfocus_badge: bool = False,
    ) -> Optional[Any]:
        if not self._is_active():
            return None
        from dialogs.gallery_hub import GalleryHubDialog

        dlg = self._hub_dialog
        if is_qobject_alive(dlg):
            if not dlg.isEnabled():
                return None
            if self.state_store.gallery_enabled and not self._fusion_busy:
                self.state_store.refresh_config(force_refresh=False)
                if self.client.has_session():
                    self.state_store.refresh_account_silently()
            if prefill_images:
                exif = self._current_result_exif()
                for img in prefill_images:
                    dlg.prefill_fused_image(
                        img, exif=exif, openfocus_badge=prefill_openfocus_badge, switch_to_tab=True,
                    )
            else:
                dlg.tabs.setCurrentIndex(max(0, min(int(initial_tab), dlg.tabs.count() - 1)))
            self._present_widget(dlg)
            return dlg

        if self.state_store.gallery_enabled and not self._fusion_busy:
            self.state_store.refresh_config(force_refresh=False)

        dlg = GalleryHubDialog(
            client=self.client, state_store=self.state_store,
            media_fetcher=self._fetch_media_bytes, disk_cache=self.disk_cache,
            parent=self.window, theme=self._theme(), initial_tab=int(initial_tab),
            prefill_images=prefill_images, prefill_openfocus_badge=prefill_openfocus_badge,
        )
        dlg.set_danmaku_translation_mode(self._danmaku_settings.translation_mode)
        hub_links = (
            (self.danmaku_translation_mode_changed, dlg.set_danmaku_translation_mode),
            (dlg.download_work_requested, self._download_selected_work),
            (dlg.account_center_requested, self.open_account_center),
            (dlg.downloads_folder_requested, self.open_downloads_folder),
        )
        for sig, slot in hub_links:
            sig.connect(slot)

        def _cleanup() -> None:
            for sig, slot in hub_links:
                safe_disconnect(sig, slot)
            if not getattr(dlg, "is_publishing", False):
                queue = getattr(dlg, "_publish_queue", None)
                if isinstance(queue, list):
                    queue.clear()

        return self._bind_managed_dialog("_hub_dialog", dlg, _cleanup)

    def open_publish_with_fused_image(
        self, image: Any, *, title: str = "", exif: Optional[Mapping[str, str]] = None
    ) -> Optional[Any]:
        if not self._is_active() or image is None:
            return None
        resolved_exif = dict(exif) if exif is not None else self._current_result_exif()
        dlg = self.open_gallery_hub(initial_tab=2)
        if dlg is not None:
            dlg.prefill_fused_image(
                image, title=title, exif=resolved_exif, openfocus_badge=True, switch_to_tab=True,
            )
        return dlg

    def open_publish_with_current_result(self) -> Optional[Any]:
        image = getattr(self.window, "fusion_result", None)
        return self.open_publish_with_fused_image(image) if image is not None else None

    def open_work_in_hub(self, work_id: str) -> Optional[Any]:
        dlg = self.open_gallery_hub(initial_tab=0)
        return dlg.open_work_by_id(work_id) if dlg is not None and work_id else None

    def open_author_showcase(self, author_id: str, author_name: str = "") -> Optional[Any]:
        if not author_id:
            return None
        dlg = self.open_gallery_hub(initial_tab=0)
        return dlg.open_author_showcase(author_id, author_name=author_name) if dlg is not None else None

    def open_screensaver(self) -> Optional[GalleryScreensaverWindow]:
        if not self._is_active(need_gallery=True):
            return None
        from widgets.gallery_screensaver import GalleryScreensaverWindow

        if not is_qobject_alive(self._screensaver):
            blur_cache = self._showcase.blur_cache if is_qobject_alive(self._showcase) else None
            scr = GalleryScreensaverWindow(
                parent=None, slide_interval_sec=self.state_store.config.slide_interval_sec,
                blur_cache=blur_cache, danmaku_settings=self._danmaku_settings,
            )
            self._connect_showcase_signals(scr.showcase, connect_fullscreen=False)
            scr.closed.connect(self._on_screensaver_closed)
            self._screensaver = scr
        if is_qobject_alive(self._showcase):
            if not self._showcase.works:
                self._showcase.set_works(self.state_store.effective_showcase_works())
            self._screensaver.sync_from_showcase(self._showcase)
            if not self._screensaver_pausing_showcase:
                self._screensaver_pausing_showcase = True
                self._showcase.pause_slideshow("screensaver")
                self._showcase.danmaku_overlay.set_paused(True)
        else:
            self._screensaver.set_works(self.state_store.effective_showcase_works())
        self._screensaver.set_fusion_busy(self._fusion_busy)
        self._screensaver.apply_theme(self._theme())
        self._screensaver.launch()
        return self._screensaver

    def _on_screensaver_closed(self) -> None:
        if self._screensaver_pausing_showcase:
            self._screensaver_pausing_showcase = False
            if is_qobject_alive(self._showcase):
                self._showcase.resume_slideshow("screensaver")
                self._showcase.danmaku_overlay.set_paused(False)

    def open_downloads_folder(self) -> Optional[Path]:
        if not self._is_active():
            return None
        folder = resolve_gallery_download_dir(settings=get_settings(), create=True)
        if self._folder_opener is not None:
            self._folder_opener(str(folder))
        else:
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(folder)))
        return folder

    def reveal_downloaded_file(self, path: str) -> None:
        if not path:
            return
        if self._file_revealer is not None:
            self._file_revealer(path)
        else:
            select_in_file_manager(path, parent=self.window, on_finished=lambda _ok: None)

    def download_work(self, work_id: str) -> bool:
        if not self._is_active() or not work_id:
            return False
        work = self._find_work(work_id)
        return work is not None and self._download_selected_work(work)

    def _download_selected_work(self, work) -> bool:
        if not self._is_active():
            return False
        if isinstance(work, Mapping):
            work = GalleryWork.from_dict(work)
        work_id = getattr(work, "work_id", "") or getattr(work, "id", "")
        if not work_id:
            return False
        if not getattr(work, "allow_download", True):
            self._show_status(trans.t("gallery_download_disabled_tip"), 5000)
            return False

        title = getattr(work, "title", "") or work_id
        local_path = getattr(work, "local_path", "") or ""
        is_builtin = bool(getattr(work, "is_builtin_fallback", False))
        download_dir = resolve_gallery_download_dir(settings=get_settings(), create=False)

        def _task() -> None:
            try:
                if is_builtin:
                    source_data = local_path
                else:
                    url = self.client.record_download(work_id).get("download_url")
                    if not isinstance(url, str) or not url:
                        raise ValueError("Missing Gallery download URL")
                    source_data = self._fetch_media_bytes(url)
                if not source_data:
                    raise ValueError("Image data unavailable")
                download_dir.mkdir(parents=True, exist_ok=True)
                from core.gallery_media import convert_webp_to_jpeg
                stem = _safe_filename_stem(title, fallback=f"gallery_{_safe_filename_stem(work_id, 'work')}")
                saved = publish_unique(download_dir / f"{stem}.jpg", lambda p: convert_webp_to_jpeg(source_data, p))
                self._emit_safe(self._download_done, str(saved), "")
            except Exception as exc:
                self._emit_safe(self._download_done, "", str(exc))

        self._submit_bg(_task)
        return True

    def _on_download_done(self, saved_path: str, error_msg: str) -> None:
        if self._closed:
            return
        if error_msg:
            self._show_status(trans.t("gallery_download_failed").format(reason=error_msg), 6000)
            self.download_failed.emit(error_msg)
            return
        self._last_downloaded_path = saved_path
        self._show_status(trans.t("gallery_download_success").format(path=saved_path), 10000)
        self._show_reveal_action(saved_path)
        self.download_completed.emit(saved_path)

    def _show_reveal_action(self, saved_path: str) -> None:
        sb = self.window.statusBar() if hasattr(self.window, "statusBar") else None
        if sb is None:
            return
        if not is_qobject_alive(self._reveal_button):
            btn = QPushButton(trans.t("gallery_download_reveal"), sb)
            btn.setObjectName("btn_gallery_reveal_download")
            btn.setProperty("controlId", "btn_gallery_reveal_download")
            btn.setFlat(True)
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.clicked.connect(lambda: self.reveal_downloaded_file(self._last_downloaded_path or ""))
            (sb.add_activity if hasattr(sb, "add_activity") else sb.addPermanentWidget)(btn)
            self._reveal_button = btn
        self._reveal_button.setText(trans.t("gallery_download_reveal"))
        self._reveal_button.setToolTip(saved_path)
        self._reveal_button.show()

    def _on_config_changed(self, cfg: GalleryConfig) -> None:
        if self._closed:
            return
        for view in self._showcase_views():
            view.set_slide_interval(cfg.slide_interval_sec)
            view.set_danmaku_limits(max_chars=cfg.danmaku_max_chars, cooldown_sec=cfg.danmaku_cooldown_sec)
        if is_qobject_alive(self._account_dialog):
            self._account_dialog.set_payment_region(cfg.payment_region)

    def _on_gallery_enabled_changed(self, enabled: bool) -> None:
        if not self._closed and not enabled:
            self.show_result_canvas()
            if is_qobject_alive(self._screensaver):
                self._screensaver.exit_screensaver()

    def _on_profile_changed(self, _profile: Any) -> None:
        if not self._closed:
            self.update_unread_indicators()

    def _on_notifications_changed(self, _items: list, unread_count: int) -> None:
        if not self._closed:
            self.update_unread_indicators(unread_count)

    def _on_feed_changed(self, works: list) -> None:
        if self._closed:
            return
        if is_qobject_alive(self._showcase):
            self._set_showcase_works(works)
        if is_qobject_alive(self._screensaver) and self._screensaver.isVisible():
            self._screensaver.set_works(works, start_index=max(0, self._screensaver.showcase.current_index))

    def _on_honor_cards_pending(self, cards: list) -> None:
        if not self._is_active() or not cards:
            return
        from dialogs.gallery_hub import HonorCardDialog

        for card in cards:
            cid = getattr(card, "card_id", "") or (card.get("card_id", "") if isinstance(card, Mapping) else "")
            if not cid or cid in self._shown_honor_card_ids:
                continue
            self._shown_honor_card_ids.add(cid)
            dlg = HonorCardDialog(
                card, on_acknowledge=self._ack_honor_card, client=self.client,
                media_fetcher=self._fetch_media_bytes, parent=self.window, theme=self._theme(),
            )
            dlg.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, True)
            self._honor_dialogs.append(dlg)
            dlg.finished.connect(lambda _code, d=dlg: self._discard_honor_dialog(d))
            dlg.show()

    def _submit_authed_task(self, target_id: str, label: str, fn: Callable[[], None]) -> bool:
        if self._closed or not target_id or not self.client.has_session():
            return False
        self._submit_bg(lambda: _guarded(f"{label} for {target_id}", fn))
        return True

    def _ack_honor_card(self, card_id: str) -> None:
        self._submit_authed_task(card_id, "Honor card ack", lambda: self.client.ack_honor_card(card_id))

    def _discard_honor_dialog(self, dlg: Any) -> None:
        if dlg in self._honor_dialogs:
            self._honor_dialogs.remove(dlg)
        if is_qobject_alive(dlg):
            dlg.deleteLater()

    def _show_showcase_toast(self, message: str, *, preferred_view: Any = None) -> None:
        if not message:
            return
        views = list(self._showcase_views())
        candidates = []
        if is_qobject_alive(preferred_view) and hasattr(preferred_view, "danmaku_overlay"):
            candidates.append(preferred_view)
        candidates.extend(v for v in views if v not in candidates and v.isVisible())
        candidates.extend(v for v in views if v not in candidates)
        if candidates:
            _guarded("show danmaku overlay toast", lambda: candidates[0].danmaku_overlay.show_toast(message))

    def _set_like_in_views(self, work_id: str, target_liked: bool, *, exclude: Any = None) -> None:
        for view in self._showcase_views():
            if view is exclude:
                continue
            for work in (getattr(view, "_works", None) or view.works):
                if getattr(work, "id", "") != work_id:
                    continue
                if bool(getattr(work, "viewer_liked", False)) != target_liked:
                    work.viewer_liked = target_liked
                    work.like_count = max(0, int(getattr(work, "like_count", 0)) + (1 if target_liked else -1))
                    if getattr(view, "current_work", None) is work:
                        for hook in ("_update_hud_for_current", "_layout_overlays"):
                            if hasattr(view, hook):
                                getattr(view, hook)()
                break

    def _reconcile_danmaku_in_views(
        self, work_id: str, pending_id: str, confirmed: Optional[GalleryComment]
    ) -> None:
        for view in self._showcase_views():
            view.reconcile_danmaku(work_id, pending_id, confirmed)

    @staticmethod
    def _is_builtin(work: Any) -> bool:
        return work is not None and bool(getattr(work, "is_builtin_fallback", False))

    def _on_showcase_like_toggled(self, work_id: str, liked: bool) -> None:
        if self._closed or not work_id:
            return
        sender = self.sender()
        if not self.client.has_session():
            self._set_like_in_views(work_id, not liked)
            self._show_showcase_toast(translate_error("unauthorized"), preferred_view=sender)
            return
        if self._is_builtin(self._find_work(work_id)):
            return
        self._set_like_in_views(work_id, liked, exclude=sender)
        epoch = self._comments_account_epoch

        def _task() -> None:
            try:
                (self.client.like_work if liked else self.client.unlike_work)(work_id)
            except GalleryClientError as exc:
                _logger.debug("Like toggle failed for %s: %s", work_id, exc.code)
                self._emit_safe(self._like_toggle_failed, work_id, liked, epoch, exc.code)
            except Exception:
                _logger.debug("Like toggle failed for %s", work_id, exc_info=True)
                self._emit_safe(self._like_toggle_failed, work_id, liked, epoch, "internal_error")

        self._submit_bg(_task)

    def _on_like_toggle_failed(self, work_id: str, attempted_liked: bool, epoch: int, error_code: str) -> None:
        if self._closed or epoch != self._comments_account_epoch:
            return
        self._set_like_in_views(work_id, not attempted_liked)
        self._show_showcase_toast(translate_error(error_code or "internal_error"))

    def _on_showcase_comment_submitted(self, work_id: str, content: str, parent_id: str) -> None:
        if self._closed or not work_id or not content.strip():
            return
        sender = self.sender()
        pending_id = sender.pending_danmaku_id(work_id) if hasattr(sender, "pending_danmaku_id") else ""
        if not self.client.has_session():
            self._reconcile_danmaku_in_views(work_id, pending_id, None)
            self._show_showcase_toast(translate_error("unauthorized"), preferred_view=sender)
            return
        validation = self.state_store.validate_danmaku(content, parent_id=parent_id or None)
        if not validation.ok:
            self._reconcile_danmaku_in_views(work_id, pending_id, None)
            self._show_showcase_toast(
                translate_error(validation.error_code or "invalid_request"), preferred_view=sender)
            return
        if self._is_builtin(self._find_work(work_id)):
            return
        self.state_store.record_danmaku_sent()
        epoch, post_lang = self._comments_account_epoch, current_ui_language()

        def _task() -> None:
            confirmed, error_code = None, ""
            try:
                response = call_post_comment(
                    self.client, work_id, validation.sanitized_text,
                    parent_id=parent_id or None, is_danmaku=not bool(parent_id), client_lang=post_lang,
                )
                payload = response.get("comment") if isinstance(response, Mapping) else None
                if isinstance(payload, Mapping):
                    parsed = GalleryComment.from_dict(payload)
                    if parsed.comment_id:
                        confirmed = parsed
                if confirmed is None:
                    error_code = "invalid_response"
            except GalleryClientError as exc:
                error_code = exc.code
                _logger.debug("Post comment failed for %s: %s", work_id, exc.code)
            except Exception:
                error_code = "internal_error"
                _logger.debug("Post comment failed for %s", work_id, exc_info=True)
            self._emit_safe(self._work_comment_posted, work_id, pending_id, epoch, confirmed, error_code)

        self._submit_bg(_task)

    def _on_work_comment_posted(
        self, work_id: str, pending_id: str, epoch: int,
        confirmed: GalleryComment | None, error_code: str = "",
    ) -> None:
        if self._closed or epoch != self._comments_account_epoch:
            return
        retired = False
        if confirmed is not None:
            retired = self._retire_comment_reads({work_id})
            for (cached_id, _lang), (_fetched_at, items) in self._comments_cache.items():
                if cached_id == work_id and all(item.id != confirmed.id for item in items):
                    items.insert(0, confirmed)
        self._reconcile_danmaku_in_views(work_id, pending_id, confirmed)
        if confirmed is None and error_code:
            self._show_showcase_toast(translate_error(error_code))
        if retired:
            self._refresh_current_work_comments()

    def _on_showcase_comment_voted(self, comment_id: str, vote: int) -> None:
        vote_str = "up" if vote > 0 else ("down" if vote < 0 else "none")
        epoch = self._comments_account_epoch
        self._submit_authed_task(
            comment_id, "Vote comment",
            lambda: self._emit_safe(self._comment_vote_saved, comment_id, epoch, self.client.vote_comment(comment_id, vote_str)),
        )

    def _on_comment_vote_saved(self, comment_id: str, epoch: int, response: object) -> None:
        if self._closed or epoch != self._comments_account_epoch or not isinstance(response, Mapping):
            return
        vote, upvotes, downvotes = response.get("vote"), response.get("up_count"), response.get("down_count")
        if vote not in ("up", "down", "none") or not isinstance(upvotes, int) or not isinstance(downvotes, int):
            return
        fields = {"viewer_vote": vote, "upvotes": upvotes, "downvotes": downvotes}
        work_ids = set()
        for (work_id, _lang), (_fetched_at, items) in self._comments_cache.items():
            for index, item in enumerate(items):
                if item.id == comment_id:
                    items[index] = replace(item, **fields)
                    work_ids.add(work_id)
                    break
        for view in self._showcase_views():
            work_ids.update(view.confirm_comment_vote(comment_id, **fields))
        if self._retire_comment_reads(work_ids):
            self._refresh_current_work_comments()

    def _retire_comment_reads(self, work_ids: set[str]) -> bool:
        retired = [key for key in self._comments_inflight if key[0] in work_ids]
        for key in retired:
            del self._comments_inflight[key]
        return bool(retired)

    def _on_showcase_comment_reported(self, comment_id: str, reason: str) -> None:
        self._submit_authed_task(comment_id, "Report comment", lambda: self.client.report_comment(comment_id, reason))

    @staticmethod
    def _purge_comment_from_sequence(items: Sequence[Any], comment_id: str) -> tuple[list[Any], int]:
        kept: list[Any] = []
        removed = 0
        for item in items:
            item_id = (item.get("comment_id") or item.get("id")) if isinstance(item, Mapping) else getattr(item, "id", None)
            if item_id == comment_id:
                removed += 1
                continue
            replies = item.get("replies") if isinstance(item, Mapping) else getattr(item, "replies", None)
            if replies:
                new_replies, child_removed = GalleryController._purge_comment_from_sequence(replies, comment_id)
                if child_removed:
                    removed += child_removed
                    if isinstance(item, GalleryComment):
                        item = replace(item, replies=tuple(new_replies))
                    elif isinstance(item, Mapping):
                        item = {**item, "replies": new_replies}
            kept.append(item)
        return kept, removed

    def _on_showcase_comment_deleted(self, comment_id: str) -> None:
        epoch = self._comments_account_epoch

        def _run() -> None:
            self.client.delete_comment(comment_id)
            self._emit_safe(self._comment_deleted, comment_id, epoch)

        self._submit_authed_task(comment_id, "Delete comment", _run)

    def _on_comment_deleted(self, comment_id: str, epoch: int) -> None:
        if self._closed or epoch != self._comments_account_epoch or not comment_id:
            return
        affected_works: set[str] = set()
        for key, (fetched_at, items) in list(self._comments_cache.items()):
            kept, removed = self._purge_comment_from_sequence(items, comment_id)
            if removed:
                self._comments_cache[key] = (fetched_at, kept)
                affected_works.add(key[0])
        self._retire_comment_reads(affected_works)
        for view in self._showcase_views():
            for work in (getattr(view, "_works", None) or view.works):
                kept, removed = self._purge_comment_from_sequence(work.comments, comment_id)
                if removed:
                    work.comment_count = max(0, int(work.comment_count) - removed)
                    view.set_work_comments(work.id, kept)

    def _on_showcase_report_work(self, work_id: str, reason: str) -> None:
        self._submit_authed_task(work_id, "Report work", lambda: self.client.report_work(work_id, reason))

    def _should_fetch_remote_comments(self, work_id: str) -> bool:
        work = self._find_work(work_id)
        if self._is_builtin(work):
            return False
        if any((getattr(w, "work_id", "") or getattr(w, "id", "")) == work_id for w in self.state_store.feed_works):
            return True
        return work is not None and bool(getattr(work, "full_url", "") or getattr(work, "image_url", ""))

    def _on_showcase_slide_changed(self, work_id: str) -> None:
        if not self._closed and work_id and self._should_fetch_remote_comments(work_id):
            self._fetch_work_comments(work_id)

    def _showcase_views(self):
        if is_qobject_alive(self._showcase):
            yield self._showcase
        if is_qobject_alive(self._screensaver):
            yield self._screensaver.showcase

    def _apply_comments_to_views(self, work_id: str, items: list[GalleryComment]) -> None:
        for view in self._showcase_views():
            view.set_work_comments(work_id, items)

    def _refresh_current_work_comments(self) -> None:
        for work_id in {v.current_work.id for v in self._showcase_views() if v.current_work is not None}:
            self._on_showcase_slide_changed(work_id)

    @staticmethod
    def _parse_work_comments(response: object, requested_lang: str) -> list[GalleryComment]:
        items = response.get("items", []) if isinstance(response, Mapping) else response
        comments = []
        for item in items or ():
            if isinstance(item, Mapping):
                item = GalleryComment.from_dict(item)
            if isinstance(item, GalleryComment) and item.comment_id:
                if item.translated_content and not item.translated_lang and requested_lang:
                    item = replace(item, translated_lang=requested_lang)
                comments.append(item)
        return comments

    def _fetch_work_comments(self, work_id: str) -> bool:
        if not work_id or not self._is_active(need_remote=True) or self._is_builtin(self._find_work(work_id)):
            return False
        req_lang = current_ui_language() if self._danmaku_settings.translation_mode == "auto" else ""
        cache_key = (work_id, req_lang)
        cached = self._comments_cache.pop(cache_key, None)
        if cached is not None and monotonic() - cached[0] < COMMENT_CACHE_TTL_SEC:
            self._comments_cache[cache_key] = cached
            self._apply_comments_to_views(work_id, cached[1])
            return True
        if cache_key in self._comments_inflight:
            return False
        request = object()
        self._comments_inflight[cache_key] = request

        def _task() -> None:
            comments = None
            try:
                if self._closed or self._fusion_busy or not self.state_store.can_prefetch_media():
                    return
                resp = call_get_comments(self.client, work_id, lang=req_lang or None)
                comments = self._parse_work_comments(resp, req_lang)
                if isinstance(resp, Mapping) and resp.get("next_cursor") and not any(c.is_danmaku for c in comments):
                    floating = call_get_comments(self.client, work_id, lang=req_lang or None, danmaku=True)
                    known_ids = {c.id for c in comments}
                    comments.extend(c for c in self._parse_work_comments(floating, req_lang)
                                    if c.is_danmaku and c.id not in known_ids)
            except Exception:
                _logger.debug("Fetch comments failed for %s (%s)", work_id, req_lang or "raw", exc_info=True)
            finally:
                self._emit_safe(self._work_comments_ready, work_id, req_lang, request, comments)

        self._submit_bg(_task)
        return True

    def _on_work_comments_ready(
        self, work_id: str, lang_key: str, request: object, items: list[GalleryComment] | None
    ) -> None:
        cache_key = (work_id, lang_key)
        if self._closed or self._comments_inflight.get(cache_key) is not request:
            return
        del self._comments_inflight[cache_key]
        if items is None:
            return
        self._comments_cache[cache_key] = (monotonic(), items)
        if len(self._comments_cache) > COMMENT_CACHE_MAX_ENTRIES:
            self._comments_cache.popitem(last=False)
        expected_lang = current_ui_language() if self._danmaku_settings.translation_mode == "auto" else ""
        if lang_key == expected_lang:
            self._apply_comments_to_views(work_id, items)

    def _prefetch_work_image(self, work_id: str) -> bool:
        if not self._is_active(need_remote=True):
            return False
        work = self._find_work(work_id)
        url = (getattr(work, "image_url", "") or getattr(work, "full_url", "")) if work is not None else ""
        local_path = getattr(work, "local_path", "") if work is not None else ""
        if not url or getattr(work, "pixmap", None) is not None or (local_path and os.path.isfile(local_path)):
            return False
        with self._prefetch_lock:
            if work_id in self._prefetch_inflight:
                return False
            self._prefetch_inflight.add(work_id)

        def _task() -> None:
            try:
                if self._closed or self._fusion_busy:
                    return
                data = self.disk_cache.get(url)
                if data is None:
                    if not self.state_store.can_prefetch_media():
                        return
                    data = self._media_fetcher(url)
                    if data:
                        self.disk_cache.put(url, data)
                if data and not self._closed:
                    img = QImage.fromData(data)
                    if not img.isNull():
                        self._emit_safe(self._slide_image_ready, work_id, img)
            except Exception:
                _logger.debug("Prefetch failed for %s", work_id, exc_info=True)
            finally:
                with self._prefetch_lock:
                    self._prefetch_inflight.discard(work_id)

        self._submit_bg(_task)
        return True

    def _on_slide_image_ready(self, work_id: str, payload: object) -> None:
        if self._closed or not payload:
            return
        if isinstance(payload, QImage):
            pm = QPixmap.fromImage(payload) if not payload.isNull() else QPixmap()
        elif isinstance(payload, QPixmap):
            pm = payload
        elif isinstance(payload, (bytes, bytearray, memoryview)):
            pm = QPixmap()
            if not pm.loadFromData(bytes(payload)):
                return
        else:
            return
        if pm.isNull():
            return
        for view in self._showcase_views():
            view.set_work_pixmap(work_id, pm)

    def _fetch_media_bytes(self, url: str) -> bytes:
        cached = self.disk_cache.get(url)
        if cached is not None:
            return cached
        data = self._media_fetcher(url)
        if data:
            self.disk_cache.put(url, data)
        return data

    @staticmethod
    def _default_fetch_media(url: str) -> bytes:
        parsed = urllib.parse.urlparse(url)
        if parsed.scheme not in ("http", "https"):
            raise ValueError(f"Unsupported media URL scheme: {parsed.scheme!r}")
        req = urllib.request.Request(url, headers={"User-Agent": "OpenFocus-Gallery"})
        with open_url(urllib.request.urlopen, req, timeout=DEFAULT_TIMEOUT_SEC) as resp:
            data = resp.read(MAX_DOWNLOAD_BYTES + 1)
            if len(data) > MAX_DOWNLOAD_BYTES:
                raise ValueError("Media payload exceeds size limit")
            return data

    @staticmethod
    def _load_danmaku_settings(settings: Any) -> DanmakuSettings:
        return load_danmaku_settings(settings)

    def danmaku_settings(self) -> DanmakuSettings:
        return self._danmaku_settings.normalized()

    def auto_show_during_fusion(self) -> bool:
        return True

    def set_auto_show_during_fusion(self, enabled: bool, *, persist: bool = True) -> bool:
        self._auto_show_during_fusion = True
        return True

    def _live_showcase_hosts(self):
        primary = self._showcase_window if is_qobject_alive(self._showcase_window) else self._showcase
        for obj in (primary, self._screensaver):
            if is_qobject_alive(obj):
                yield obj

    def apply_danmaku_settings(self, settings_obj: DanmakuSettings, *, persist: bool = True) -> None:
        prev_mode = self._danmaku_settings.translation_mode
        norm = settings_obj.normalized()
        self._danmaku_settings = norm
        for host in self._live_showcase_hosts():
            host.set_danmaku_settings(norm)
        if persist:
            persist_danmaku_settings(norm)
        if norm.translation_mode != prev_mode:
            self.danmaku_translation_mode_changed.emit(norm.translation_mode)
            self._refresh_current_work_comments()

    def cache_max_mb(self) -> int:
        return self._cache_max_mb

    def cache_usage_bytes(self) -> int:
        return self.disk_cache.usage_bytes()

    def clear_disk_cache(self) -> tuple[int, int]:
        return self.disk_cache.clear()

    def apply_storage_settings(
        self, *, download_dir: Optional[str] = None, cache_dir: Optional[str] = None, cache_max_mb: Optional[int] = None,
    ) -> None:
        store = get_settings()
        clamped_mb = persist_gallery_storage_settings(
            download_dir=download_dir, cache_dir=cache_dir, cache_max_mb=cache_max_mb, settings=store,
        )
        if clamped_mb is not None:
            self._cache_max_mb = clamped_mb
        if cache_dir is not None:
            resolved = resolve_gallery_cache_dir(settings=store, create=True)
            self.disk_cache = GalleryDiskCache(cache_dir=resolved, max_bytes=self._cache_max_mb * 1024 * 1024)
        elif cache_max_mb is not None:
            self.disk_cache.max_bytes = self._cache_max_mb * 1024 * 1024
            self.disk_cache.evict()

    def apply_theme(self, theme: str) -> None:
        for host in self._live_showcase_hosts():
            host.apply_theme(theme)
        for dlg in (self._hub_dialog, self._account_dialog, self._upload_prompt_dialog, *self._honor_dialogs):
            if is_qobject_alive(dlg) and hasattr(dlg, "apply_theme"):
                _guarded("apply theme to gallery dialog", lambda d=dlg: d.apply_theme(theme))

    def retranslate(self) -> None:
        new_lang = current_ui_language()
        lang_changed = new_lang != self._active_ui_lang
        self._active_ui_lang = new_lang
        self.update_unread_indicators()
        for host in self._live_showcase_hosts():
            host.retranslate()
        if is_qobject_alive(self._reveal_button):
            self._reveal_button.setText(trans.t("gallery_download_reveal"))
        if lang_changed and self._danmaku_settings.translation_mode == "auto":
            self._refresh_current_work_comments()

    @property
    def publication_in_progress(self) -> bool:
        hub = self._hub_dialog
        return is_qobject_alive(hub) and hub.is_publishing

    def shutdown(self) -> None:
        if self._closed:
            return
        self._closed = True
        for sig_name, slot_name in self._STORE_SIGNALS:
            safe_disconnect(getattr(self.state_store, sig_name), getattr(self, slot_name))
        self._ui_attached = False
        self._disconnect_showcase_signals(self._showcase)
        self._comments_cache.clear()
        self._comments_inflight.clear()
        _guarded("Gallery state_store shutdown", self.state_store.shutdown)
        _guarded("Gallery executor shutdown", lambda: self._executor.shutdown(wait=False, cancel_futures=True))
        if is_qobject_alive(self._screensaver):
            scr = self._screensaver
            _guarded("tear down gallery screensaver", lambda: (
                safe_disconnect(scr.closed, self._on_screensaver_closed),
                self._disconnect_showcase_signals(scr.showcase),
                scr.exit_screensaver(),
                scr.deleteLater(),
            ))
            self._screensaver = None
        self._screensaver_pausing_showcase = False
        self._close_managed_dialogs()
        if is_qobject_alive(self._showcase_window):
            win = self._showcase_window
            for sig_name, slot in (
                ("return_to_workspace_requested", self._on_showcase_return_requested),
                ("window_closed", self._on_showcase_window_closed),
            ):
                if (sig := getattr(win, sig_name, None)) is not None:
                    _guarded("disconnect showcase signal", lambda s=sig, sl=slot: safe_disconnect(s, sl))
            _guarded("close showcase window", win.close)
            _guarded("delete showcase window", win.deleteLater)
            self._showcase_window = self._showcase = None
        elif is_qobject_alive(self._showcase):
            _guarded("pause showcase slideshow during shutdown", lambda: self._showcase.pause_slideshow("shutdown"))

    def _theme(self) -> str:
        return str(getattr(self.window, "ui_theme", "dark") or "dark")

    def _show_status(self, text: str, timeout_ms: int = 5000) -> None:
        sb = self.window.statusBar() if hasattr(self.window, "statusBar") else None
        if sb is not None:
            _guarded("display gallery status message", lambda: sb.showMessage(text, timeout_ms))

    def _clear_dialog_ref(self, attr: str, dlg: Any) -> None:
        if getattr(self, attr, None) is dlg:
            setattr(self, attr, None)

    def _submit_bg(self, fn: Callable[[], None]) -> None:
        if not self._closed:
            try:
                self._executor.submit(self._account_proxy.bind_operation(fn))
            except RuntimeError:
                pass

    def _emit_safe(self, sig: Any, *args: Any) -> None:
        if not self._closed:
            try:
                sig.emit(*args)
            except RuntimeError:
                pass

    def _find_work(self, work_id: str) -> Optional[Any]:
        if self._showcase is not None:
            for w in self._showcase.works:
                if w.id == work_id:
                    return w
        for seq in (self.state_store.feed_works, self.state_store.fallback_works):
            for w in seq:
                if w.work_id == work_id:
                    return w
        return None

    def _current_result_exif(self) -> dict[str, str]:
        try:
            from core.gallery_media import extract_exif_summary, filter_public_exif

            ctx = getattr(self.window, "last_render_context", None)
            raw_exif = getattr(ctx, "source_exif", b"") if ctx is not None else b""
            sources = [raw_exif] if raw_exif else []
            paths = getattr(self.window, "image_source_paths", None) or ()
            if paths and os.path.isfile(paths[0]):
                sources.append(paths[0])
            for src in sources:
                summary = filter_public_exif(extract_exif_summary(src))
                if summary:
                    return {str(k): str(v) for k, v in summary.items() if v}
        except Exception:
            _logger.debug("EXIF summary extraction skipped", exc_info=True)
        return {}
