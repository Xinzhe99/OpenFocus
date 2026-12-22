"""Qt QObject state store for the OpenFocus Community Gallery."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import threading
from typing import Any, Callable, Mapping, Optional, Sequence

from PyQt6.QtCore import QObject, QTimer, pyqtSignal

from core.gallery_state import (
    DEFAULT_POLL_INTERVAL_SEC,
    MAX_POLL_INTERVAL_SEC,
    MIN_POLL_INTERVAL_SEC,
    DanmakuValidationResult,
    DanmakuValidator,
    _parse_models,
    build_builtin_fallback_works,
    AccountProfile,
    GalleryConfig,
    GalleryNotification,
    GalleryWork,
)
from ui.frame_pixels import is_qobject_alive
from utils.gallery_client import GalleryClient, GalleryClientError
from utils.logging_setup import get_logger

_logger = get_logger(__name__)


class GalleryStateStore(QObject):
    """Central state & low-frequency sync store for OpenFocus Gallery."""

    config_changed = pyqtSignal(object)
    gallery_enabled_changed = pyqtSignal(bool)
    profile_changed = pyqtSignal(object)
    feed_changed = pyqtSignal(list)
    notifications_changed = pyqtSignal(list, int)
    honor_cards_pending = pyqtSignal(list)
    fusion_busy_changed = pyqtSignal(bool)
    sync_error = pyqtSignal(str, str)

    _config_loaded = pyqtSignal(object)
    _profile_loaded = pyqtSignal(int, object, int)
    _feed_loaded = pyqtSignal(int, object)
    _notifications_loaded = pyqtSignal(int, object)
    _operation_failed = pyqtSignal(object, str, str)

    def __init__(
        self, client: Optional[GalleryClient] = None, *,
        poll_interval_sec: int = DEFAULT_POLL_INTERVAL_SEC, poll_interval_ms: Optional[int] = None,
        fallback_works: Optional[Sequence[GalleryWork]] = None,
        danmaku_validator: Optional[DanmakuValidator] = None,
        background_runner: Optional[Callable[[Callable[[], None]], None]] = None,
        network_checker: Optional[Callable[[], bool]] = None, parent: Optional[QObject] = None,
    ) -> None:
        super().__init__(parent)
        self._client = client or GalleryClient()
        self._config = GalleryConfig()
        self._profile: Optional[AccountProfile] = None
        self._feed_works: list[GalleryWork] = []
        self._notifications: list[GalleryNotification] = []
        self._notifications_has_more: bool = False
        self._unread_notifications_count: int = 0
        self._fallback_works: list[GalleryWork] = (
            list(fallback_works) if fallback_works is not None else build_builtin_fallback_works()
        )
        self._danmaku_validator = danmaku_validator or DanmakuValidator(
            max_chars=self._config.danmaku_max_chars, cooldown_sec=self._config.danmaku_cooldown_sec,
        )
        self._network_checker = network_checker or self._client.is_unmetered_network
        self._executor: Optional[ThreadPoolExecutor] = (
            ThreadPoolExecutor(max_workers=2, thread_name_prefix="openfocus-gallery-sync")
            if background_runner is None else None
        )
        self._background_runner = background_runner or self._submit_pool_task
        self._fusion_busy = self._deferred_poll = self._closed = False
        self._account_generation = self._profile_refresh_revision = 0
        self._inflight_lock = threading.Lock()
        self._inflight_ops: set[tuple[str, Optional[int]]] = set()

        self._config_loaded.connect(self._apply_config)
        self._profile_loaded.connect(self._apply_profile)
        self._feed_loaded.connect(self._apply_feed)
        self._notifications_loaded.connect(self._apply_notifications)
        self._operation_failed.connect(self._handle_operation_failed)
        self.destroyed.connect(self.shutdown)

        self._poll_timer = QTimer(self)
        self._poll_timer.setSingleShot(False)
        interval_ms = (
            max(1, int(poll_interval_ms))
            if poll_interval_ms is not None
            else max(MIN_POLL_INTERVAL_SEC, min(int(poll_interval_sec), MAX_POLL_INTERVAL_SEC)) * 1000
        )
        self._poll_timer.setInterval(interval_ms)
        self._poll_timer.timeout.connect(self._on_poll_tick)

    @property
    def client(self) -> GalleryClient:
        return self._client

    @property
    def config(self) -> GalleryConfig:
        return self._config

    @property
    def gallery_enabled(self) -> bool:
        """Global circuit breaker controlled by remote /api/v1/config."""
        return self._config.gallery_enabled

    @property
    def profile(self) -> Optional[AccountProfile]:
        return self._profile

    @property
    def can_hide_gallery(self) -> bool:
        """Internal backend capability flag; NEVER expose in any UI control."""
        return bool(self._profile.can_hide_gallery) if self._profile is not None else False

    @property
    def feed_works(self) -> list[GalleryWork]:
        return list(self._feed_works)

    @property
    def fallback_works(self) -> list[GalleryWork]:
        return list(self._fallback_works)

    @property
    def notifications(self) -> list[GalleryNotification]:
        return list(self._notifications)

    @property
    def unread_notifications_count(self) -> int:
        if self._profile is not None:
            return self._profile.unread_notifications_count
        page_unread = sum(1 for item in self._notifications if not item.is_read)
        return max(self._unread_notifications_count, page_unread) if self._notifications_has_more else page_unread

    @property
    def fusion_busy(self) -> bool:
        return self._fusion_busy

    @property
    def danmaku_validator(self) -> DanmakuValidator:
        return self._danmaku_validator

    def ui_profile_dict(self) -> Optional[dict[str, Any]]:
        """Return UI-safe profile dict (strictly omits ``can_hide_gallery``)."""
        return None if self._profile is None else self._profile.to_ui_dict()

    def effective_showcase_works(self) -> list[GalleryWork]:
        """Return active showcase works, offline fallbacks, or ``[]`` when disabled."""
        if not self._config.gallery_enabled:
            return []
        return list(self._feed_works or self._fallback_works)

    def can_remote_fetch(self) -> bool:
        """True when remote gallery fetches are permitted right now."""
        return (not self._closed) and (not self._fusion_busy) and self._config.gallery_enabled

    def can_prefetch_media(self) -> bool:
        """True when background showcase media prefetch is permitted."""
        if not self.can_remote_fetch():
            return False
        try:
            return bool(self._network_checker())
        except Exception:
            _logger.debug('Network prefetch permission check failed', exc_info=True)
            return True

    def _resolve_uid(self, user_id: Optional[str]) -> Optional[str]:
        return user_id if user_id is not None else (self._profile.user_id if self._profile else None)

    def validate_danmaku(
        self, text: str, *, user_id: Optional[str] = None, parent_id: Optional[str] = None, now: Optional[float] = None,
    ) -> DanmakuValidationResult:
        return self._danmaku_validator.validate(text, user_id=self._resolve_uid(user_id), parent_id=parent_id, now=now)

    def record_danmaku_sent(self, *, user_id: Optional[str] = None, now: Optional[float] = None) -> None:
        self._danmaku_validator.record_sent(user_id=self._resolve_uid(user_id), now=now)

    def danmaku_cooldown_remaining(self, *, user_id: Optional[str] = None, now: Optional[float] = None) -> float:
        return self._danmaku_validator.cooldown_remaining(user_id=self._resolve_uid(user_id), now=now)

    def set_fusion_busy(self, busy: bool) -> None:
        """Pause all new remote fetches/downloads during active fusion."""
        flag = bool(busy)
        if flag == self._fusion_busy:
            return
        self._fusion_busy = flag
        self.fusion_busy_changed.emit(flag)
        if not flag and self._deferred_poll and not self._closed:
            self._deferred_poll = False
            self._on_poll_tick()

    def set_poll_interval_sec(self, seconds: int) -> None:
        clamped = max(MIN_POLL_INTERVAL_SEC, min(int(seconds), MAX_POLL_INTERVAL_SEC))
        self._poll_timer.setInterval(clamped * 1000)

    def poll_interval_ms(self) -> int:
        return int(self._poll_timer.interval())

    def start_polling(self, *, immediate: bool = False) -> None:
        if self._closed:
            return
        if not self._poll_timer.isActive():
            self._poll_timer.start()
        if immediate:
            self._on_poll_tick()

    def stop_polling(self) -> None:
        self._deferred_poll = False
        if is_qobject_alive(self._poll_timer) and self._poll_timer.isActive():
            self._poll_timer.stop()

    def shutdown(self) -> None:
        self._closed = True
        self.stop_polling()
        if self._executor is not None:
            try:
                self._executor.shutdown(wait=False, cancel_futures=True)
            except Exception:
                _logger.debug('Executor shutdown failed', exc_info=True)

    def _safe_emit(self, signal_name: str, *args: Any) -> None:
        if not self._closed:
            try:
                getattr(self, signal_name).emit(*args)
            except RuntimeError:
                pass

    def clear_account_state(self) -> None:
        """Clear signed-in account state on sign-out without touching config."""
        self._account_generation += 1
        self._profile = None
        self._notifications = []
        self._notifications_has_more = False
        self._unread_notifications_count = 0
        had_feed = bool(self._feed_works)
        self._feed_works = []
        self.profile_changed.emit(None)
        self.notifications_changed.emit([], 0)
        if had_feed:
            self.feed_changed.emit(self.effective_showcase_works())

    def _submit_pool_task(self, task: Callable[[], None]) -> None:
        if not self._closed and self._executor is not None:
            try:
                self._executor.submit(task)
            except RuntimeError:
                pass

    @staticmethod
    def _spawn_daemon_thread(task: Callable[[], None]) -> None:
        threading.Thread(target=task, name="openfocus-gallery-sync", daemon=True).start()

    def _submit(self, op_name: str, worker_fn: Callable[[], None], *, generation: Optional[int] = None) -> bool:
        if self._closed:
            return False
        key = (op_name, generation)
        with self._inflight_lock:
            if key in self._inflight_ops:
                return False
            self._inflight_ops.add(key)

        def _wrapped() -> None:
            try:
                if not self._closed and (generation is None or generation == self._account_generation):
                    worker_fn()
            finally:
                with self._inflight_lock:
                    self._inflight_ops.discard(key)

        bind = getattr(self._client, "bind_account_operation", None)
        self._background_runner(bind(_wrapped) if bind is not None else _wrapped)
        return True

    def _run_sync(
        self, op_name: str, op_key: str, work_fn: Callable[[], None],
        *, generation: Optional[int] = None, check_enabled: bool = False, require_session: bool = False,
    ) -> bool:
        if self._closed or self._fusion_busy:
            return False
        if check_enabled and not self._config.gallery_enabled:
            return False
        if require_session and not self._client.has_session():
            return False

        def _work() -> None:
            try:
                work_fn()
            except GalleryClientError as exc:
                self._safe_emit("_operation_failed", generation, op_name, exc.code)
            except Exception:
                _logger.debug("Unexpected gallery %s refresh error", op_name, exc_info=True)
                self._safe_emit("_operation_failed", generation, op_name, "internal_error")

        return self._submit(op_key, _work, generation=generation)

    def _on_poll_tick(self) -> None:
        if self._closed:
            return
        if self._fusion_busy:
            self._deferred_poll = True
            return
        self.refresh_config(force_refresh=False)
        if self._config.gallery_enabled and self._client.has_session():
            self.refresh_account_silently(bypass_backoff=False)

    def refresh_config(self, *, force_refresh: bool = False) -> bool:
        """Fetch /api/v1/config off the UI thread (paused while fusion_busy)."""
        return self._run_sync(
            "config", "config",
            lambda: self._safe_emit("_config_loaded", GalleryConfig.from_dict(self._client.get_config(force_refresh=force_refresh))),
        )

    def refresh_account_silently(self, *, bypass_backoff: bool = True) -> bool:
        """Silently refresh /api/v1/account/me without raising or showing dialogs."""
        generation = self._account_generation
        revision = self._profile_refresh_revision
        return self._run_sync(
            "account", f"account:{revision}",
            lambda: self._safe_emit(
                "_profile_loaded", generation,
                AccountProfile.from_dict(self._client.get_me(bypass_backoff=bypass_backoff)), revision,
            ),
            generation=generation, check_enabled=True, require_session=True,
        )

    def refresh_account_after_points_change(self) -> None:
        """Refresh the shared profile after a publish, boost, or voucher changes points."""
        self._profile_refresh_revision += 1
        if self._fusion_busy:
            self._deferred_poll = True
        else:
            self.refresh_account_silently()

    def apply_work_boost_local(
        self, work_id: str, *, showcase_impressions_remaining: Optional[int] = None,
        impressions_added: int = 0, points_balance: Optional[int] = None,
    ) -> None:
        """Update cached points balance and work showcase impressions locally after a boost."""
        if self._closed:
            return
        if points_balance is not None and self._profile is not None:
            new_balance = max(0, int(points_balance))
            if new_balance != self._profile.points_balance:
                self._profile = replace(self._profile, points_balance=new_balance)
                self.profile_changed.emit(self._profile)
        if work_id and any(w.work_id == work_id for w in self._feed_works):
            added = max(0, int(impressions_added))

            def _boost(work: GalleryWork) -> GalleryWork:
                if work.work_id != work_id:
                    return work
                next_rem = (
                    max(0, int(showcase_impressions_remaining))
                    if showcase_impressions_remaining is not None
                    else max(0, work.showcase_impressions_remaining + added)
                )
                next_total = max(work.showcase_impressions_total, work.showcase_impressions_total + added, next_rem)
                return replace(work, showcase_impressions_remaining=next_rem, showcase_impressions_total=next_total)

            self._feed_works = [_boost(w) for w in self._feed_works]
            self.feed_changed.emit(self.effective_showcase_works())

    def refresh_feed(
        self, *, tag: Optional[str] = None, sort: Optional[str] = None, source: Optional[str] = None,
        limit: Optional[int] = None, bypass_backoff: bool = False,
    ) -> bool:
        """Fetch /api/v1/gallery/feed off the UI thread."""
        generation = self._account_generation

        def _fetch() -> None:
            raw = self._client.get_feed(tag=tag, sort=sort, source=source, limit=limit, bypass_backoff=bypass_backoff)
            items = raw.get("items") if isinstance(raw, Mapping) else None
            works = _parse_models(items, GalleryWork.from_dict, lambda w: bool(w.work_id))
            self._safe_emit("_feed_loaded", generation, works)

        return self._run_sync("feed", "feed", _fetch, generation=generation, check_enabled=True)

    def refresh_notifications(self, *, limit: Optional[int] = None, bypass_backoff: bool = False) -> bool:
        """Fetch /api/v1/account/notifications off the UI thread."""
        generation = self._account_generation

        def _fetch() -> None:
            raw = self._client.get_notifications(limit=limit, bypass_backoff=bypass_backoff)
            items = raw.get("items") if isinstance(raw, Mapping) else None
            parsed = _parse_models(items, GalleryNotification.from_dict, lambda n: bool(n.notification_id))
            raw_unread = raw.get("unread_count") if isinstance(raw, Mapping) else None
            server_unread = (
                max(0, int(raw_unread))
                if isinstance(raw_unread, int) and not isinstance(raw_unread, bool)
                else None
            )
            has_more = bool(raw.get("next_cursor")) if isinstance(raw, Mapping) else False
            self._safe_emit("_notifications_loaded", generation, (parsed, server_unread, has_more))

        return self._run_sync(
            "notifications", "notifications", _fetch,
            generation=generation, check_enabled=True, require_session=True,
        )

    def _apply_config(self, cfg: GalleryConfig) -> None:
        if self._closed:
            return
        prev_enabled = self._config.gallery_enabled
        self._config = cfg
        sync_reasons = getattr(self._client, "set_allowed_report_reasons", None)
        if callable(sync_reasons):
            try:
                sync_reasons(list(cfg.report_reasons) + [entry.key for entry in cfg.report_reason_catalog])
            except (TypeError, ValueError):
                _logger.debug("Failed to sync dynamic report reasons onto client", exc_info=True)
        self._danmaku_validator.update_limits(max_chars=cfg.danmaku_max_chars, cooldown_sec=cfg.danmaku_cooldown_sec)
        self.config_changed.emit(cfg)
        if cfg.gallery_enabled != prev_enabled:
            self.gallery_enabled_changed.emit(cfg.gallery_enabled)
            if not cfg.gallery_enabled:
                self.feed_changed.emit([])

    def _apply_profile(self, generation: int, profile: AccountProfile, revision: int | None = None) -> None:
        if self._closed or generation != self._account_generation:
            return
        if revision is not None and revision != self._profile_refresh_revision:
            return
        self._profile = profile
        self._unread_notifications_count = profile.unread_notifications_count
        self.profile_changed.emit(profile)
        unacked = [card for card in profile.pending_honor_cards if not card.acknowledged]
        if unacked and generation == self._account_generation:
            self.honor_cards_pending.emit(unacked)

    def _apply_feed(self, generation: int, works: list[GalleryWork]) -> None:
        if not self._closed and generation == self._account_generation and self._config.gallery_enabled:
            self._feed_works = list(works)
            self.feed_changed.emit(self.effective_showcase_works())

    def _commit_notifications(self, unread: int) -> None:
        self._unread_notifications_count = unread
        if self._profile is not None:
            self._profile = replace(self._profile, unread_notifications_count=unread)
        self.notifications_changed.emit(list(self._notifications), unread)

    def _apply_notifications(
        self, generation: int,
        notifications: (
            list[GalleryNotification]
            | tuple[list[GalleryNotification], Optional[int]]
            | tuple[list[GalleryNotification], Optional[int], bool]
        ),
    ) -> None:
        if self._closed or generation != self._account_generation:
            return
        server_unread: Optional[int] = None
        has_more = False
        if isinstance(notifications, tuple):
            self._notifications = list(notifications[0])
            server_unread = notifications[1]
            if len(notifications) == 3:
                has_more = bool(notifications[2])
        else:
            self._notifications = list(notifications)
        page_unread = sum(1 for item in self._notifications if not item.is_read)
        prev_unread = self.unread_notifications_count
        unread = (
            max(0, server_unread) if server_unread is not None
            else (max(prev_unread, page_unread) if has_more else page_unread)
        )
        self._notifications_has_more = has_more
        self._commit_notifications(unread)

    def mark_notifications_read_local(
        self, ids: Optional[Sequence[str]] = None, all: bool = False,
        *, unread_count: Optional[int] = None, marked_count: Optional[int] = None,
    ) -> int:
        """Synchronize local notification read state and unread count without hitting the network."""
        if self._closed:
            return self.unread_notifications_count
        mark_all = bool(all)
        id_set = {str(nid) for nid in ids if nid} if ids is not None else set()
        if not mark_all and not id_set:
            return self.unread_notifications_count

        prev_unread = self.unread_notifications_count
        to_mark = [not item.is_read and (mark_all or item.notification_id in id_set) for item in self._notifications]
        newly_read = sum(to_mark)
        self._notifications = [replace(item, is_read=True) if flag else item for item, flag in zip(self._notifications, to_mark)]

        page_unread = sum(1 for item in self._notifications if not item.is_read)
        if unread_count is not None and not isinstance(unread_count, bool):
            unread = max(page_unread, int(unread_count))
        elif mark_all:
            unread = 0
        else:
            delta = max(0, int(marked_count)) if marked_count is not None and not isinstance(marked_count, bool) else newly_read
            if self._notifications_has_more or prev_unread > page_unread + newly_read:
                unread = max(page_unread, prev_unread - delta)
            elif self._notifications:
                unread = page_unread
            else:
                unread = max(0, prev_unread - (delta if marked_count is not None else len(id_set))) if self._profile is not None else 0
        self._commit_notifications(unread)
        return unread

    def _handle_operation_failed(self, generation: Optional[int], operation: str, error_code: str) -> None:
        if self._closed or (generation is not None and generation != self._account_generation):
            return
        self.sync_error.emit(operation, error_code)
