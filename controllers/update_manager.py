"""Background update orchestration: check -> idle download -> stage -> restart."""
from contextlib import suppress
import json
import os
import sys
import tempfile

from PyQt6.QtCore import QObject, QThread, QTimer, Qt, pyqtSignal, pyqtSlot
from PyQt6.QtWidgets import QApplication

from utils import self_update
from utils.logging_setup import get_logger
from utils.updater import (
    SHA256_DIGEST_RE, DownloadCancelled, DownloadIntegrityError, InstallerOffer, UpdateOffer, is_beta,
)

_logger = get_logger(__name__)

_ORPHAN_THREADS: list = []

STATE_IDLE = "idle"
STATE_CHECKING = "checking"
STATE_DOWNLOADING = "downloading"
STATE_STAGING = "staging"
STATE_READY = "ready"
STATE_FAILED = "failed"
STATE_CANCELLING = "cancelling"
STATE_CANCELLED = "cancelled"

AUTO_DOWNLOAD_KEY = "updates/auto_download"
INCLUDE_BETA_KEY = "updates/include_beta"
LATEST_TAG_KEY = "updates/latest_tag"
LEGACY_URL_KEY = "updates/latest_zip_url"
NOTES_CACHE_KEY = "updates/release_notes"
CHECK_INTERVAL_S = 2 * 3600
ERROR_RETRY_S = 10 * 60
IDLE_DELAY_MS = 6000
IDLE_RETRY_MS = 30000


class _UpdateWorker(QThread):
    progress = pyqtSignal(int, int)
    done = pyqtSignal(bool, str)

    def __init__(self):
        super().__init__()
        self._cancelled = False

    def cancel(self) -> None:
        self._cancelled = True

    def _run_guarded(self, body) -> None:
        try:
            body()
        except DownloadCancelled:
            self.done.emit(False, "cancelled")
        except DownloadIntegrityError:
            from locales import trans
            self.done.emit(False, trans.t("msg_update_digest_mismatch"))
        except Exception as exc:
            self.done.emit(False, str(exc))


class _DownloadThread(_UpdateWorker):
    def __init__(self, url: str, dest: str, *, size: int, digest: str):
        super().__init__()
        self._url, self._dest = url, dest
        self._size, self._digest = size, digest

    def run(self) -> None:
        from utils.updater import download_to_file

        def body():
            download_to_file(
                self._url, self._dest,
                on_progress=self.progress.emit,
                should_cancel=lambda: self._cancelled,
                expected_size=self._size, expected_digest=self._digest,
            )
            self.done.emit(True, self._dest)

        self._run_guarded(body)


class _StageThread(_UpdateWorker):
    def __init__(self, zip_path: str, staging_root: str, digest: str = "", *,
                 size: int = 0, delta=None, installed_root: str = "", target_tag: str = ""):
        super().__init__()
        self._zip, self._root = zip_path, staging_root
        self._digest, self._size = digest, size
        self._delta = delta
        self._installed_root = installed_root
        self._target_tag = target_tag

    def run(self) -> None:
        from utils.updater import verify_file_digest

        def body():
            cancelled = lambda: self._cancelled
            if cancelled():
                raise DownloadCancelled()
            size_ok = not self._size or os.path.getsize(self._zip) == self._size
            digest_ok = size_ok and (not self._digest or verify_file_digest(
                self._zip, self._digest, should_cancel=cancelled) is True)
            if not size_ok or not digest_ok:
                with suppress(OSError):
                    os.remove(self._zip)
                raise DownloadIntegrityError("digest mismatch")
            os.mkdir(self._root)
            if self._delta:
                from utils.release_delta import is_macos_platform, stage_delta
                platform = self._delta.platform
                candidate = os.path.join(self._root, "OpenFocus.app" if is_macos_platform(platform) else "OpenFocus")
                stage_delta(
                    self._zip, self._installed_root, candidate,
                    base_tag=self._delta.base_tag, target_tag=self._target_tag,
                    platform=platform, should_cancel=cancelled, on_progress=self.progress.emit,
                )
                valid = self_update.verify_update_candidate(candidate, platform, patch=True)
            else:
                extract = self_update.extract_linux_tar if self._zip.endswith(".tar.gz") else self_update.extract_zip
                extract(self._zip, self._root, on_progress=self.progress.emit, should_cancel=cancelled)
                valid = self_update.verify_staged_app(self._root)
            if cancelled():
                raise DownloadCancelled()
            if not valid:
                raise ValueError("Staged build is incomplete or incompatible")
            self.done.emit(True, self._root)

        self._run_guarded(body)


class UpdateManager(QObject):
    """Owns update state; the window renders it."""

    state_changed = pyqtSignal(str, str, int)
    check_finished = pyqtSignal(str, str, str, str, str)
    notes_changed = pyqtSignal(str)
    error = pyqtSignal(str, str)
    manual_download_needed = pyqtSignal()
    restart_requested = pyqtSignal()
    _check_result = pyqtSignal(str, str, str, str, str, str, object, int, object, object)

    def __init__(self, window):
        super().__init__(window if isinstance(window, QObject) else None)
        self._window = window
        self.state = STATE_IDLE
        self.tag = self.page_url = self.zip_url = self.zip_digest = ""
        self.percent = 0
        self._offer = self._installer = None
        self._note_entries, self._notes_tag = [], ""
        self._download = self._stage = None
        self._manual = self._manual_download = False
        self._auto, self._include_beta = True, False
        self._check_generation = 0
        self._checking = self._channel_check_pending = self._idle_active = False
        self._task_offer = None
        self._task_root = self._staged_zip = ""
        self._task_generation = self._task_id = 0
        self._check_result.connect(self._on_check_result, Qt.ConnectionType.QueuedConnection)
        self._idle_timer = QTimer(self, singleShot=True)
        self._idle_timer.timeout.connect(self._maybe_idle_download)
        self._check_timer = QTimer(self)
        self._check_timer.setTimerType(Qt.TimerType.PreciseTimer)
        self._check_timer.setInterval(CHECK_INTERVAL_S * 1000)
        self._check_timer.timeout.connect(lambda: self.check(quiet=True))
        self._load_settings()
        self._load_note_cache()
        from locales import trans
        trans.languageChanged.connect(self._emit_notes_changed)

    def _shutting_down_now(self) -> bool:
        return bool(getattr(self, "_shutting_down", False) or getattr(self._window, "_shutting_down", False))

    def _fail(self, message_key: str, detail: str = "") -> None:
        from locales import trans
        message = trans.t(message_key) + (f"\n{detail}" if detail else "")
        self.error.emit(trans.t("msg_error"), message)

    def _set_state(self, state: str, tag: str = "", percent: int = 0) -> None:
        self.state = state
        self.tag = tag or self.tag
        self.percent = max(-1, min(100, int(percent)))
        self.state_changed.emit(self.state, self.tag, self.percent)

    def _clear_offer_state(self) -> None:
        self._idle_timer.stop()
        self.tag = self.page_url = self.zip_url = self.zip_digest = ""
        self._offer = self._installer = None
        self._note_entries, self._notes_tag = [], ""
        self._emit_notes_changed()

    @staticmethod
    def _is_newer_than_current(tag: str) -> bool:
        from constants import app_display_version
        from utils.updater import is_newer
        try:
            return is_newer(tag, app_display_version())
        except Exception:
            _logger.debug("version comparison failed for %s", tag, exc_info=True)
            return False

    def _is_staged_ready(self, tag: str) -> bool:
        return bool(
            tag and self._tag_allowed(tag) and self._is_newer_than_current(tag)
            and self_update.staged_ready(self_update.sanitize_tag(tag))
        )

    def staged_tag(self) -> str:
        if self.can_self_update() and self.state == STATE_READY and self._is_staged_ready(self.tag):
            return self.tag
        return ""

    @property
    def manual_check(self) -> bool:
        return self._manual

    @property
    def notes(self) -> str:
        from constants import app_display_version
        from locales import trans
        from utils.updater import format_release_notes
        return format_release_notes(app_display_version(), self._notes_tag, self._note_entries, trans.current_lang)

    def _emit_notes_changed(self) -> None:
        self.notes_changed.emit(self.notes)

    @property
    def setup_url(self) -> str:
        return self._installer.url if self._installer else ""

    def installer_for(self, tag: str, url: str) -> InstallerOffer | None:
        offer = self._installer
        return offer if offer and offer.tag == self.tag == tag and offer.url == url else None

    def _load_note_cache(self) -> None:
        try:
            from constants import app_display_version
            from utils.settings_store import get_settings
            from utils.updater import (
                RELEASE_DOWNLOAD_URL, RELEASES_PAGE_URL, SHA256_DIGEST_RE,
                platform_asset_kinds, release_note_entries, select_delta_asset,
            )
            raw = get_settings().value(NOTES_CACHE_KEY, "")
            if not isinstance(raw, str) or len(raw) > 2_000_000:
                return
            cached = json.loads(raw)
            if not isinstance(cached, dict) or not isinstance(cached.get("tag"), str):
                return
            tag = cached["tag"]
            if not self._tag_allowed(tag) or not self._is_newer_than_current(tag):
                return
            self._note_entries = release_note_entries(app_display_version(), tag, cached.get("releases", []))
            self._notes_tag = self.tag = tag
            self.page_url = RELEASES_PAGE_URL
            package_kind, setup_kind = platform_asset_kinds()
            if not package_kind:
                return
            prefix = f"{RELEASE_DOWNLOAD_URL}/{tag}/"
            zip_url, digest = cached.get("zip_url"), cached.get("zip_digest")
            if zip_url == prefix + package_kind and isinstance(digest, str) and SHA256_DIGEST_RE.fullmatch(digest):
                self.zip_url, self.zip_digest = zip_url, digest
                size = cached.get("package_size", 0)
                size = size if type(size) is int and size > 0 else 0
                delta = select_delta_asset(
                    cached.get("deltas"), target_tag=tag, current_version=app_display_version(),
                    full_size=size, full_digest=digest,
                )
                self._offer = UpdateOffer(tag, zip_url, digest, size, delta)
            setup_url, setup_digest, setup_size = (
                cached.get(k) for k in ("setup_url", "setup_digest", "setup_size")
            )
            if (setup_kind and setup_url == prefix + setup_kind
                    and isinstance(setup_digest, str) and SHA256_DIGEST_RE.fullmatch(setup_digest)
                    and type(setup_size) is int and setup_size > 0):
                self._installer = InstallerOffer(tag, setup_url, setup_digest, setup_size)
        except Exception:
            _logger.debug("cached update metadata parse failed", exc_info=True)

    def is_busy(self) -> bool:
        if self.state in (STATE_DOWNLOADING, STATE_STAGING, STATE_CANCELLING):
            return True
        return any(t is not None and t.isRunning() for t in (self._download, self._stage))

    def can_self_update(self) -> bool:
        if self_update.gpu_variant():
            return False
        return bool(
            self_update.is_frozen() and (
                sys.platform == "win32"
                or (sys.platform == "darwin" and self_update.mac_app_bundle())
                or (sys.platform == "linux" and self_update.linux_app_bundle())
            )
        )

    def install_is_writable(self, fail_loud: bool = True) -> bool:
        try:
            root = self_update.installed_update_root()
            if not root or not os.path.isdir(root):
                raise OSError("Installation directory is missing")
            with tempfile.TemporaryDirectory(prefix=".openfocus-update-", dir=os.path.dirname(root)):
                pass
            return True
        except OSError:
            if fail_loud:
                self._fail("msg_update_needs_elevation")
                self.manual_download_needed.emit()
            return False

    def _load_settings(self) -> None:
        try:
            from utils.settings_store import get_settings
            s = get_settings()
            self._auto = str(s.value(AUTO_DOWNLOAD_KEY, True)).lower() not in ("false", "0", "")
            self._include_beta = str(s.value(INCLUDE_BETA_KEY, False)).lower() in ("true", "1")
        except Exception:
            self._auto, self._include_beta = True, False

    @property
    def auto_download(self) -> bool:
        return self._auto

    @property
    def include_beta(self) -> bool:
        return self._include_beta

    def _tag_allowed(self, tag: str) -> bool:
        return self._include_beta or not is_beta(tag)

    @staticmethod
    def _save_bool_setting(settings, key: str, value: bool, rollback: bool) -> None:
        from utils.settings_store import settings_write_ok
        settings.setValue(key, bool(value))
        settings.sync()
        if not settings_write_ok(settings):
            settings.setValue(key, rollback)
            from locales import trans
            raise OSError(trans.t("msg_save_failed_text"))

    def set_include_beta(self, enabled: bool) -> None:
        from utils.settings_store import LAST_UPDATE_CHECK_KEY, get_settings
        enabled = bool(enabled)
        settings = get_settings()
        self._save_bool_setting(settings, INCLUDE_BETA_KEY, enabled, self._include_beta)
        if enabled == self._include_beta:
            return
        self._include_beta = enabled
        self._check_generation += 1
        settings.remove(LAST_UPDATE_CHECK_KEY)
        self._channel_check_pending = self._check_timer.isActive()
        if not enabled:
            if not self._tag_allowed(self.tag):
                was_running = self.state in (STATE_DOWNLOADING, STATE_STAGING)
                self.cancel_download()
                self._staged_zip = ""
                self._clear_offer_state()
                if self.state != STATE_CANCELLING:
                    self._set_state(STATE_IDLE, "", 0)
                elif not was_running:
                    self.state_changed.emit(self.state, "", 0)
            if not self._tag_allowed(self._notes_tag):
                self._note_entries, self._notes_tag = [], ""
                self._emit_notes_changed()
            if not self._tag_allowed(str(settings.value(LATEST_TAG_KEY, "") or "")):
                settings.remove(LATEST_TAG_KEY)
                settings.remove(LEGACY_URL_KEY)
            with suppress(TypeError, ValueError, AttributeError):
                cached = json.loads(settings.value(NOTES_CACHE_KEY, "") or "{}")
                if not self._tag_allowed(cached.get("tag", "")):
                    settings.remove(NOTES_CACHE_KEY)
        settings.sync()
        self._check_changed_channel()

    def _check_changed_channel(self) -> None:
        if (self._channel_check_pending and not self._checking
                and self.state not in (STATE_DOWNLOADING, STATE_STAGING, STATE_CANCELLING)):
            self._channel_check_pending = False
            self.check(quiet=True)

    def set_auto_download(self, enabled: bool) -> None:
        from utils.settings_store import get_settings
        settings = get_settings()
        self._save_bool_setting(settings, AUTO_DOWNLOAD_KEY, bool(enabled), self._auto)
        self._auto = str(settings.value(AUTO_DOWNLOAD_KEY)).lower() not in ("false", "0", "")
        if not self._auto:
            self._idle_timer.stop()
        elif self.tag and self.zip_url:
            self._idle_timer.start(IDLE_DELAY_MS)

    def _schedule_next_check(self, delay_s: float) -> None:
        if self._idle_active and not self._shutting_down_now():
            interval_ms = max(60_000, min(2**31 - 1, int(round(delay_s * 1000))))
            self._check_timer.start(interval_ms)

    @staticmethod
    def _record_last_check_epoch() -> None:
        import time
        with suppress(Exception):
            from utils.settings_store import LAST_UPDATE_CHECK_KEY, get_settings
            settings = get_settings()
            settings.setValue(LAST_UPDATE_CHECK_KEY, time.time())
            settings.sync()

    def start_idle(self) -> None:
        if self_update.gpu_variant():
            return
        self._idle_active = True
        if not self._restore_staged_state() and self.tag:
            self._manual = False
            self.check_finished.emit("update", self.tag, self.page_url, self.zip_url, self.setup_url)
            if self._auto and self.zip_url and self.can_self_update():
                self._idle_timer.start(IDLE_DELAY_MS)
        self._check_timer.start(CHECK_INTERVAL_S * 1000)
        self.check(quiet=True)

    def _restore_staged_state(self) -> bool:
        if self.state == STATE_READY:
            return True
        if not self.can_self_update():
            return False
        try:
            from utils.settings_store import get_settings
            tag = str(get_settings().value(LATEST_TAG_KEY, "") or "")
        except Exception:
            _logger.debug("staged update state restore failed", exc_info=True)
            return False
        if self._is_staged_ready(tag):
            self._set_state(STATE_READY, tag, 100)
            return True
        return False

    def check(self, quiet: bool = False) -> None:
        import time
        from constants import app_display_version
        from utils import updater

        if self._shutting_down_now():
            return
        if self_update.gpu_variant():
            self._manual = self._manual or not quiet
            if not quiet:
                self._fail("msg_update_gpu_preview_manual")
            return
        if self._checking:
            self._manual = self._manual or not quiet
            return
        self._manual = not quiet
        if quiet:
            try:
                from utils.settings_store import LAST_UPDATE_CHECK_KEY, get_settings
                last = float(get_settings().value(LAST_UPDATE_CHECK_KEY, 0) or 0)
            except (TypeError, ValueError, OSError, RuntimeError):
                last = 0.0
            elapsed = time.time() - last
            if elapsed < CHECK_INTERVAL_S:
                if elapsed >= 0:
                    self._schedule_next_check(CHECK_INTERVAL_S - elapsed + 1.0)
                return
        elif self.state not in (STATE_READY, STATE_DOWNLOADING, STATE_STAGING, STATE_CANCELLING):
            self._set_state(STATE_CHECKING, self.tag, 0)

        generation = self._check_generation
        self._checking = True
        updater.check_async(
            app_display_version(),
            lambda s, t, u, zu="", su="", zd="", n=None, o=None, inst=None:
                self._check_result.emit(s, t, u, zu, su, zd, n, generation, o, inst),
            quiet=False, include_beta=self._include_beta, with_offer=True,
        )

    @pyqtSlot(str, str, str, str, str, str, object, int, object, object)
    def _on_check_result(self, state, tag, page_url, zip_url="", setup_url="",
                         zip_digest="", notes=None, generation=None, offer=None, installer=None):
        self._checking = False
        if self._shutting_down_now():
            return
        if generation is not None and generation != self._check_generation:
            if self.state == STATE_CHECKING:
                self._set_state(STATE_IDLE, "", 0)
            self._check_changed_channel()
            return
        if tag and not self._tag_allowed(tag):
            if self.state == STATE_CHECKING:
                self._set_state(STATE_IDLE, "", 0)
            self.check_finished.emit("error", "", page_url, "", "")
            return
        if self.state in (STATE_DOWNLOADING, STATE_STAGING, STATE_CANCELLING):
            return
        if state != "update":
            if state == "latest":
                self._record_last_check_epoch()
                self._schedule_next_check(CHECK_INTERVAL_S)
                if self.tag:
                    self._clear_offer_state()
                    from utils.settings_store import get_settings
                    s = get_settings()
                    s.remove(LATEST_TAG_KEY)
                    s.remove(NOTES_CACHE_KEY)
                    self._set_state(STATE_IDLE)
                elif self.state in (STATE_CHECKING, STATE_FAILED, STATE_CANCELLED):
                    self._set_state(STATE_IDLE, "", 0)
            else:
                self._schedule_next_check(ERROR_RETRY_S)
                if self.state == STATE_CHECKING:
                    self._set_state(STATE_IDLE, self.tag, 0)
            self.check_finished.emit(state, tag, page_url, zip_url, setup_url)
            return

        self._record_last_check_epoch()
        self._schedule_next_check(CHECK_INTERVAL_S)

        self.page_url = page_url or self.page_url
        self.zip_url = zip_url
        self._installer = installer if installer and installer.tag == tag and installer.url == setup_url else None
        if self.tag != tag:
            self._staged_zip = ""
        self.tag = tag
        from constants import app_display_version
        from utils.updater import release_note_entries
        self._note_entries = release_note_entries(app_display_version(), tag, notes)
        self._notes_tag = tag
        self._emit_notes_changed()
        self.zip_digest = zip_digest
        self._offer = offer
        delta = offer.delta if offer else None
        with suppress(Exception):
            from utils.settings_store import get_settings
            s = get_settings()
            s.setValue(LATEST_TAG_KEY, tag)
            s.setValue(NOTES_CACHE_KEY, json.dumps({
                "tag": tag, "releases": self._note_entries,
                "zip_url": zip_url, "zip_digest": zip_digest,
                "setup_url": self.setup_url,
                "setup_digest": self._installer.digest if self._installer else "",
                "setup_size": self._installer.size if self._installer else 0,
                "package_size": offer.size if offer else 0,
                "deltas": [{"name": delta.name, "size": delta.size, "digest": delta.digest,
                            "from": delta.base_tag, "platform": delta.platform}] if delta else [],
            }, ensure_ascii=False))
            s.remove(LEGACY_URL_KEY)
            s.sync()

        if self.can_self_update() and self._is_staged_ready(self.tag):
            self._set_state(STATE_READY, self.tag, 100)
        else:
            self._set_state(STATE_IDLE, self.tag, 0)
            if self._auto and self.can_self_update() and self.zip_url:
                self._idle_timer.start(IDLE_DELAY_MS)
        self.check_finished.emit(state, tag, page_url, zip_url, self.setup_url)

    def _maybe_idle_download(self) -> None:
        if (self.state in (STATE_DOWNLOADING, STATE_STAGING, STATE_CANCELLING)
                or self._shutting_down_now() or not self._auto or not self.tag or not self.zip_url
                or not self.can_self_update() or not self._tag_allowed(self.tag)
                or not self._is_newer_than_current(self.tag)):
            return
        if self._checking:
            self._idle_timer.start(IDLE_RETRY_MS)
            return
        if self_update.staged_ready(self_update.sanitize_tag(self.tag)):
            self._set_state(STATE_READY, self.tag, 100)
            return
        try:
            busy = bool(self._window._has_work_in_flight())
        except Exception:
            busy = False
        if busy or QApplication.activeModalWidget() is not None:
            self._idle_timer.start(IDLE_RETRY_MS)
            return
        self.download(self.tag, self.zip_url, manual=False)

    def download(self, tag: str, zip_url: str, manual: bool = True) -> bool:
        if not self.can_self_update() or not self._tag_allowed(tag) or not self._is_newer_than_current(tag):
            return False
        if self.is_busy():
            if manual:
                self._fail("msg_update_in_progress")
            return False
        if not zip_url:
            return False
        if sys.platform != "win32" and not self.install_is_writable(fail_loud=manual):
            self._set_state(STATE_FAILED, tag, 0)
            return False
        safe_tag = self_update.sanitize_tag(tag)
        if self_update.staged_ready(safe_tag):
            if self.tag != tag:
                self._staged_zip = ""
            self.tag = tag
            self._set_state(STATE_READY, tag, 100)
            return True

        offer = self._offer
        if offer is None or (offer.tag, offer.url) != (tag, zip_url):
            digest = self.zip_digest if (tag, zip_url) == (self.tag, self.zip_url) else ""
            offer = UpdateOffer(tag, zip_url, digest)
        if not isinstance(offer.digest, str) or not SHA256_DIGEST_RE.fullmatch(offer.digest):
            self._set_state(STATE_FAILED)
            if manual:
                self._fail("msg_update_stage_failed")
            return False
        try:
            os.makedirs(self_update.staging_root_for(safe_tag), exist_ok=True)
        except OSError:
            if manual:
                self._fail("msg_update_stage_failed")
            self._set_state(STATE_FAILED, tag, 0)
            return False
        self.tag = tag
        self._manual_download = manual
        self.zip_url, self.zip_digest = offer.url, offer.digest
        self._offer = self._task_offer = offer
        self._task_root = self_update.installed_update_root() if offer.delta else ""
        self._task_generation = self._check_generation
        self._task_id += 1
        try:
            self._start_package(safe_tag, use_delta=bool(self._task_root))
        except (OSError, ValueError) as exc:
            self._set_state(STATE_FAILED, tag, 0)
            if manual:
                self._fail("msg_update_stage_failed", str(exc))
            return False
        return True

    def _launch_worker(self, attr: str, thread: QThread, state: str, tag: str) -> None:
        prev = getattr(self, attr)
        if prev is not None and prev.isRunning():
            prev.wait()
        setattr(self, attr, thread)
        self._set_state(state, tag, 0)
        thread.start()

    def _start_package(self, safe_tag: str, *, use_delta: bool, reuse: bool = True) -> None:
        offer = self._task_offer
        task_id = self._task_id
        delta = offer.delta if use_delta else None
        if delta is not None and (
            not isinstance(delta.digest, str) or not SHA256_DIGEST_RE.fullmatch(delta.digest)
        ):
            delta = None
        use_delta = delta is not None
        asset = delta if use_delta else offer
        dest = (self_update.full_package_path(safe_tag) if asset is offer
                else self_update.delta_package_path(asset.name))
        if reuse and os.path.isfile(dest):
            self._stage_zip(dest, self_update.staging_root_for(safe_tag), safe_tag, use_delta)
            return
        thread = _DownloadThread(asset.url, dest, size=asset.size, digest=asset.digest)
        thread.progress.connect(lambda d, t, tid=task_id: self._on_download_progress(d, t, tid))
        thread.done.connect(
            lambda ok, detail, gen=self._task_generation, tid=task_id:
                self._on_download_done(ok, detail, safe_tag, gen, use_delta, tid))
        self._launch_worker("_download", thread, STATE_DOWNLOADING, offer.tag)

    def download_and_apply(self, tag: str, zip_url: str) -> bool:
        if self.is_busy():
            self._fail("msg_update_in_progress")
            return False
        if self._is_staged_ready(tag):
            self.tag = tag
            self.zip_url = zip_url or self.zip_url
            self._set_state(STATE_READY, tag, 100)
            return self.apply_and_restart()
        return self.download(tag, zip_url, manual=True)

    def cancel_download(self) -> None:
        if self.state in (STATE_DOWNLOADING, STATE_STAGING):
            thread = self._download if self.state == STATE_DOWNLOADING else self._stage
            if thread is None:
                self._set_state(STATE_CANCELLED, self.tag, 0)
                return
            thread.cancel()
            self._set_state(STATE_CANCELLING, self.tag, self.percent)

    def _report_progress(self, state: str, done: int, total: int, task_id=None) -> None:
        if (task_id is None or task_id == self._task_id) and self.state != STATE_CANCELLING:
            self._set_state(state, self.tag, int(done * 100 / total) if total else -1)

    def _on_download_progress(self, done: int, total: int, task_id=None) -> None:
        self._report_progress(STATE_DOWNLOADING, done, total, task_id)

    def _on_stage_progress(self, done: int, total: int, task_id=None) -> None:
        self._report_progress(STATE_STAGING, done, total, task_id)

    def _task_cancelled(self, safe_tag, generation):
        return (self.state == STATE_CANCELLING or not self._tag_allowed(safe_tag)
                or (is_beta(safe_tag) and generation is not None and generation != self._check_generation))

    def _finish_task_failure(self, state: str, msg_key: str = "", detail: str = "") -> None:
        self._set_state(state, self.tag, 0)
        self._check_changed_channel()
        if self._manual_download and msg_key:
            self._fail(msg_key, detail)

    def _fallback_to_full(self, safe_tag: str) -> bool:
        offer = self._task_offer
        if not offer or not offer.url:
            return False
        try:
            self._start_package(safe_tag, use_delta=False, reuse=False)
        except (OSError, ValueError) as exc:
            self._finish_task_failure(STATE_FAILED, "msg_update_stage_failed", str(exc))
        return True

    def _on_download_done(self, ok: bool, detail: str, safe_tag: str, generation=None,
                          use_delta=False, task_id=None) -> None:
        if self._shutting_down_now() or (task_id is not None and task_id != self._task_id):
            return
        if detail == "cancelled" or self._task_cancelled(safe_tag, generation):
            state = STATE_IDLE if (not self.tag or not self._tag_allowed(safe_tag)) else STATE_CANCELLED
            self._finish_task_failure(state)
            return
        if not ok:
            if use_delta and self._fallback_to_full(safe_tag):
                return
            self._finish_task_failure(STATE_FAILED, "update_status_failed", detail)
            return
        if not use_delta:
            self._staged_zip = detail
        self._stage_zip(detail, self_update.staging_root_for(safe_tag), safe_tag, use_delta)

    def _stage_zip(self, zip_path: str, staging_root: str, safe_tag: str, use_delta=False):
        if self._shutting_down_now():
            return
        self_update.discard_staging(safe_tag)
        offer, task_id = self._task_offer, self._task_id
        delta = offer.delta if use_delta else None
        asset = delta or offer
        thread = _StageThread(
            zip_path, staging_root, asset.digest, size=asset.size,
            delta=delta, installed_root=self._task_root, target_tag=offer.tag,
        )
        thread.progress.connect(lambda d, t, tid=task_id: self._on_stage_progress(d, t, tid))
        thread.done.connect(
            lambda ok, detail, gen=self._task_generation, tid=task_id:
                self._on_staged(ok, detail, zip_path, staging_root, safe_tag, gen, use_delta, tid))
        self._launch_worker("_stage", thread, STATE_STAGING, self.tag)

    def _on_staged(self, ok: bool, detail: str, zip_path: str, staging_root: str,
                   safe_tag=None, generation=None, use_delta=False, task_id=None):
        safe_tag = safe_tag or self_update.sanitize_tag(self.tag)
        if self._shutting_down_now():
            self_update.discard_staging(safe_tag)
            return
        if task_id is not None and task_id != self._task_id:
            return
        if self._task_cancelled(safe_tag, generation):
            ok, detail = False, "cancelled"
        if use_delta and detail != "cancelled":
            with suppress(OSError):
                os.remove(zip_path)
        if not ok:
            self_update.discard_staging(safe_tag)
            if use_delta and detail != "cancelled":
                if self._offer is not None and self._offer is self._task_offer and self._offer.delta is not None:
                    self._offer = UpdateOffer(self._offer.tag, self._offer.url, self._offer.digest, self._offer.size)
                if self._fallback_to_full(safe_tag):
                    return
            cancelled = detail == "cancelled"
            if cancelled and (not self.tag or not self._tag_allowed(safe_tag)):
                self._finish_task_failure(STATE_IDLE)
            else:
                self._finish_task_failure(
                    STATE_CANCELLED if cancelled else STATE_FAILED,
                    "" if cancelled else "msg_update_stage_failed", detail,
                )
            return
        if not self_update.mark_staging_complete(safe_tag):
            self_update.discard_staging(safe_tag)
            self._finish_task_failure(STATE_FAILED, "msg_update_stage_failed")
            return
        self._staged_zip = "" if use_delta else zip_path
        self._set_state(STATE_READY, self.tag, 100)
        self._check_changed_channel()

    def prepare_restart(self) -> bool:
        prepare = getattr(self._window, "prepare_for_update_restart", None)
        return bool(prepare and prepare())

    def apply_and_restart(self) -> bool:
        if not self.can_self_update():
            return False
        safe_tag = self_update.sanitize_tag(self.tag)
        if not self.tag or not self._tag_allowed(self.tag) or not self._is_newer_than_current(self.tag):
            self._fail("msg_update_not_newer")
            return False
        if not self_update.staged_ready(safe_tag):
            if self.zip_url:
                return self.download(self.tag, self.zip_url, manual=True)
            self._fail("msg_update_stage_failed")
            return False
        return self.stage_and_handoff(self_update.full_package_path(safe_tag),
                                      self_update.staging_root_for(safe_tag), self.tag)

    def stage_and_handoff(self, zip_path: str, staging_root: str, tag: str) -> bool:
        safe_tag = self_update.sanitize_tag(tag)
        if not self.can_self_update():
            self._fail("msg_update_needs_elevation")
            return False
        if sys.platform != "win32" and not self.install_is_writable():
            return False
        if (not self._tag_allowed(tag) or not self._is_newer_than_current(tag)
                or os.path.abspath(staging_root) != os.path.abspath(self_update.staging_root_for(safe_tag))
                or not self_update.staged_ready(safe_tag)):
            self._fail("msg_update_stage_failed")
            return False
        if not self.prepare_restart():
            return False
        from utils import recovery
        if not recovery.mark_pending_restore(self._window):
            self._fail("msg_update_snapshot_failed")
            return False
        try:
            find_candidate = (self_update.find_staged_bundle if sys.platform == "darwin"
                              else self_update.find_staged_app_dir)
            candidate = find_candidate(staging_root)
            if not candidate:
                recovery.clear_pending_restore()
                self._fail("msg_update_stage_failed")
                return False
            self_update.handoff_update(
                self_update.installed_update_root(), candidate, safe_tag,
                staging_root=staging_root, package_path=zip_path, wait_pid=os.getpid(),
            )
        except Exception as exc:
            recovery.clear_pending_restore()
            self._fail("update_check_failed_title", str(exc))
            return False
        with suppress(AttributeError):
            self._window._restart_for_update = True
        self._set_state(STATE_READY, tag, 100)
        self.restart_requested.emit()
        return True

    def shutdown(self, wait_ms: int = 1500) -> None:
        self._shutting_down = True
        self._idle_active = False
        self._idle_timer.stop()
        self._check_timer.stop()
        for thread in (self._download, self._stage):
            if thread is not None:
                thread.cancel()
                if thread.isRunning():
                    thread.quit()
                    if not thread.wait(wait_ms):
                        _ORPHAN_THREADS.append(thread)
