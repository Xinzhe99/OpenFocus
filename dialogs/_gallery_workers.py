"""Off-thread async queues, media loader, and upload workers for Gallery Hub."""
from __future__ import annotations

from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
import os
import sys
import threading
from typing import Any, Callable
import urllib.parse
import urllib.request
import uuid

from PyQt6 import sip
from PyQt6.QtCore import QEventLoop, QObject, QSize, Qt, QTimer, pyqtSignal
from PyQt6.QtGui import QImage, QPixmap
from PyQt6.QtWidgets import QApplication, QLabel

from core.gallery_media import DEFAULT_WATERMARK_POSITION, filter_public_exif
from core.gallery_state import BoostPackage
from dialogs._gallery_common import (
    MAX_MEDIA_BYTES, MAX_MEDIA_CACHE_ENTRIES, MEDIA_TIMEOUT_SEC, PublishQueueItem,
    _error_code_from_exc, _error_details_from_exc, _extract_upload_urls, _get,
    _is_ambiguous_confirm_error, _lbl, _work_id,
)
from dialogs._gallery_media import _encode_webp_pair, _image_from_any, _pixmap_from_any
from locales.gallery_i18n import t_gallery, translate_error, translate_rejection_reason
from ui.frame_pixels import is_qobject_alive
from utils.logging_setup import get_logger

_logger = get_logger(__name__)


def _wait_for_idle_signal(sender: QObject, is_idle: Callable[[], bool], idle_signal: Any, timeout: float = 5.0) -> bool:
    """Wait via a single QEventLoop until an async helper reports idle."""
    if sip.isdeleted(sender) or is_idle():
        return is_idle()
    app, remaining_ms = QApplication.instance(), int(timeout * 1000)
    if app is None or remaining_ms <= 0:
        return is_idle()
    hub_mod = sys.modules.get("dialogs.gallery_hub")
    loop_cls = getattr(hub_mod, "QEventLoop", QEventLoop) if hub_mod is not None else QEventLoop
    loop = loop_cls()
    timer = QTimer(loop)
    timer.setSingleShot(True)
    timer.timeout.connect(loop.quit)
    conns = [
        idle_signal.connect(lambda: loop.quit() if (sip.isdeleted(sender) or is_idle()) else None),
        sender.destroyed.connect(loop.quit),
        app.aboutToQuit.connect(loop.quit),
    ]
    try:
        if not sip.isdeleted(sender) and not is_idle():
            timer.start(max(1, remaining_ms))
            loop.exec()
    finally:
        timer.stop()
        for conn in conns:
            if conn:
                QObject.disconnect(conn)
    return is_idle()


class _AsyncQtQueue(QObject):
    """Shared lifecycle-safe ThreadPoolExecutor + idle tracking base for Qt helpers."""

    _idle = pyqtSignal()

    def __init__(self, owner: QObject, *, max_workers: int, thread_name_prefix: str):
        super().__init__(owner)
        self._lock, self._seq, self._inflight, self._shutdown = threading.Lock(), 0, 0, False
        self._pending: dict[int, Any] = {}
        self._pool: ThreadPoolExecutor | None = ThreadPoolExecutor(
            max_workers=max_workers, thread_name_prefix=thread_name_prefix
        )
        owner.destroyed.connect(self.shutdown)

    def _is_idle(self) -> bool:
        with self._lock:
            return self._inflight == 0 and not self._pending

    def _notify_if_idle(self) -> None:
        if not sip.isdeleted(self) and self._is_idle():
            try:
                self._idle.emit()
            except RuntimeError:
                pass

    def _drop_pending(self, req_id: int) -> None:
        with self._lock:
            self._inflight = max(0, self._inflight - 1)
            self._pending.pop(req_id, None)
        self._notify_if_idle()

    def _enqueue(
        self, entry: Any, make_worker: Callable[[int], Callable[[], None]], *,
        on_locked: Callable[[int], None] | None = None,
    ) -> int:
        with self._lock:
            if self._shutdown or self._pool is None:
                return -1
            self._seq += 1
            req_id = self._seq
            self._inflight += 1
            self._pending[req_id] = entry
            if on_locked is not None:
                on_locked(req_id)
            pool = self._pool
        try:
            pool.submit(make_worker(req_id))
        except RuntimeError:
            self._drop_pending(req_id)
            return -1
        return req_id

    def shutdown(self) -> None:
        with self._lock:
            self._shutdown, self._inflight = True, 0
            self._pending.clear()
            pool, self._pool = self._pool, None
        if pool is not None:
            pool.shutdown(wait=False, cancel_futures=True)
        self._notify_if_idle()

    def wait_for_idle(self, timeout: float = 5.0) -> bool:
        return _wait_for_idle_signal(self, self._is_idle, self._idle, timeout)


class _DialogTaskRunner(_AsyncQtQueue):
    """Qt-lifecycle-safe background task runner delivering results via QueuedConnection."""

    _task_done = pyqtSignal(int, object, object)
    _progress_event = pyqtSignal(int, object)

    def __init__(self, owner: QObject, client: Any):
        super().__init__(owner, max_workers=4, thread_name_prefix="gallery-dlg")
        self._bind_operation = getattr(client, "bind_account_operation", None)
        self._latest_by_key: dict[str, int] = {}
        self._callbacks = self._pending
        self._task_done.connect(self._handle_done, Qt.ConnectionType.QueuedConnection)
        self._progress_event.connect(self._handle_progress, Qt.ConnectionType.QueuedConnection)

    def shutdown(self) -> None:
        with self._lock:
            self._latest_by_key.clear()
        super().shutdown()

    @property
    def is_busy(self) -> bool:
        with self._lock:
            return self._inflight > 0

    def submit(
        self, fn: Callable[..., Any], *, key: str | None = None,
        on_success: Callable[[Any], None] | None = None, on_error: Callable[[Exception], None] | None = None,
        on_finally: Callable[[], None] | None = None, on_progress: Callable[[Any], None] | None = None,
    ) -> int:
        if self._bind_operation is not None:
            fn = self._bind_operation(fn)

        def _make_worker(req_id: int) -> Callable[[], None]:
            def _emit_progress(payload: Any) -> None:
                with self._lock:
                    if self._shutdown:
                        return
                try:
                    self._progress_event.emit(req_id, payload)
                except RuntimeError:
                    pass

            def _worker() -> None:
                result, err = None, None
                try:
                    result = fn(_emit_progress) if on_progress is not None else fn()
                except Exception as exc:
                    err = exc
                try:
                    self._task_done.emit(req_id, result, err)
                except RuntimeError:
                    self._drop_pending(req_id)

            return _worker

        return self._enqueue(
            (key, on_success, on_error, on_finally, on_progress), _make_worker,
            on_locked=(lambda rid: self._latest_by_key.__setitem__(key, rid)) if key is not None else None,
        )

    def _handle_progress(self, req_id: int, payload: Any) -> None:
        with self._lock:
            entry = None if self._shutdown else self._pending.get(req_id)
            if entry is None or (entry[0] is not None and self._latest_by_key.get(entry[0]) != req_id):
                return
            on_progress = entry[4]
        if on_progress is not None:
            on_progress(payload)

    def _handle_done(self, req_id: int, result: Any, err: Any) -> None:
        try:
            with self._lock:
                self._inflight = max(0, self._inflight - 1)
                entry = self._pending.pop(req_id, None)
                shutdown = self._shutdown
                is_stale = bool(entry and entry[0] is not None and self._latest_by_key.get(entry[0]) != req_id)
            if shutdown or entry is None:
                return
            _key, on_success, on_error, on_finally, _on_prog = entry
            try:
                if not is_stale:
                    if err is not None:
                        if on_error is not None:
                            on_error(err)
                    elif on_success is not None:
                        on_success(result)
            finally:
                if on_finally is not None:
                    on_finally()
        finally:
            self._notify_if_idle()


class _BoundedMediaLoader(_AsyncQtQueue):
    """Bounded off-thread image loader for local paths and remote thumb/full URLs."""

    _image_ready = pyqtSignal(int, object)

    def __init__(
        self, owner: QObject, *, fetcher: Callable[[str], bytes] | None = None,
        disk_cache: Any = None, max_workers: int = 4,
    ):
        super().__init__(owner, max_workers=max_workers, thread_name_prefix="gallery-media")
        self._fetcher, self._disk_cache = fetcher, disk_cache
        self._cache: OrderedDict[tuple[str, int, int], QImage] = OrderedDict()
        self._image_ready.connect(self._deliver, Qt.ConnectionType.QueuedConnection)

    def _cache_get(self, key: tuple[str, int, int]) -> QImage | None:
        with self._lock:
            img = self._cache.get(key)
            if img is not None:
                self._cache.move_to_end(key)
            return img

    def _cache_put(self, key: tuple[str, int, int], img: QImage) -> None:
        if img.isNull():
            return
        with self._lock:
            self._cache[key] = img
            self._cache.move_to_end(key)
            while len(self._cache) > MAX_MEDIA_CACHE_ENTRIES:
                self._cache.popitem(last=False)

    def _fetch_url_bytes(self, url: str) -> bytes:
        if self._disk_cache is not None and hasattr(self._disk_cache, "get"):
            try:
                cached = self._disk_cache.get(url)
                if cached:
                    return bytes(cached)
            except Exception as err:
                _logger.debug("disk cache read failed for %s: %s", url, err)
        if self._fetcher is not None:
            data = bytes(self._fetcher(url) or b"")
        else:
            if urllib.parse.urlparse(url).scheme not in ("http", "https"):
                return b""
            handlers: tuple[Any, ...] = ()
            try:
                from utils.tls import https_handlers

                handlers = tuple(https_handlers())
            except Exception:
                handlers = ()
            req = urllib.request.Request(url, method="GET")
            with urllib.request.build_opener(*handlers).open(req, timeout=MEDIA_TIMEOUT_SEC) as resp:
                data = resp.read(MAX_MEDIA_BYTES + 1)
                if len(data) > MAX_MEDIA_BYTES:
                    return b""
        if data and self._disk_cache is not None and hasattr(self._disk_cache, "put"):
            try:
                self._disk_cache.put(url, data)
            except Exception as err:
                _logger.debug("disk cache write failed for %s: %s", url, err)
        return data

    def load_for_work(
        self, work: Any, *, prefer_full: bool = False, size: QSize | None = None, on_ready: Callable[[QPixmap], None],
    ) -> None:
        """Resolve work media (in-memory, local_path, thumb_url, full_url) safely."""
        direct = _get(work, "pixmap", None) or _get(work, "thumb_pixmap", None) or _get(work, "thumb_bytes", None)
        if direct is not None:
            pix = _pixmap_from_any(direct, size=size)
            if not pix.isNull():
                on_ready(pix)
                return

        local_path = str(_get(work, "local_path", "") or _get(work, "image_path", "") or "")
        url_keys = ("full_url", "thumb_url", "work_thumb_url") if prefer_full else ("thumb_url", "work_thumb_url", "full_url")
        url = next((str(_get(work, k, "") or "") for k in url_keys if _get(work, k, "")), "")
        target = local_path if (local_path and os.path.isfile(local_path)) else url
        if not target:
            return

        cache_key = (target, size.width() if size else 0, size.height() if size else 0)
        cached = self._cache_get(cache_key)
        if cached is not None:
            on_ready(QPixmap.fromImage(cached))
            return

        def _make_worker(req_id: int) -> Callable[[], None]:
            def _worker() -> None:
                img = QImage()
                try:
                    raw_src = local_path if target == local_path else self._fetch_url_bytes(target)
                    if raw_src:
                        img = _image_from_any(raw_src, size=size)
                    if not img.isNull():
                        self._cache_put(cache_key, img)
                except Exception:
                    img = QImage()
                try:
                    self._image_ready.emit(req_id, img)
                except RuntimeError:
                    self._drop_pending(req_id)

            return _worker

        self._enqueue(on_ready, _make_worker)

    def _deliver(self, req_id: int, img: Any) -> None:
        try:
            with self._lock:
                self._inflight = max(0, self._inflight - 1)
                cb = self._pending.pop(req_id, None)
                shutdown = self._shutdown
            if shutdown or cb is None or not isinstance(img, QImage) or img.isNull():
                return
            try:
                cb(QPixmap.fromImage(img))
            except RuntimeError:
                pass
        finally:
            self._notify_if_idle()


def _bind_thumb_slot(loader: _BoundedMediaLoader, work: Any, size: QSize) -> QLabel:
    lbl = _lbl(align=Qt.AlignmentFlag.AlignCenter, visible=False)
    loader.load_for_work(
        work, size=size,
        on_ready=lambda pix, t=lbl: (t.setPixmap(pix), t.setVisible(True)) if is_qobject_alive(t) else None,
    )
    return lbl


def _submit_action_toggle(
    runner: _DialogTaskRunner, client: Any, target_id: str, next_state: bool, *,
    true_method: str, false_method: str, key: str,
    on_success: Callable[[Any], None] | None = None, on_rollback: Callable[[Exception], None] | None = None,
) -> None:
    def _call() -> None:
        method = true_method if next_state else false_method
        if hasattr(client, method):
            getattr(client, method)(target_id)

    runner.submit(_call, key=key, on_success=on_success, on_error=on_rollback)


def apply_optional_post_publish_boost(
    client: Any, work_id: str, confirm_result: Any, boost_package: BoostPackage | None, idem_key: str,
) -> str:
    done_msg = t_gallery("gallery_publish_status_done")
    if boost_package is None or not work_id:
        return done_msg
    if bool(_get(confirm_result, "boost_applied", False)):
        return f"{done_msg} · {t_gallery('gallery_boost_success', impressions=boost_package.impressions)}"
    if not hasattr(client, "boost_work"):
        return f"{done_msg} · {t_gallery('gallery_boost_unavailable')}"
    try:
        client.boost_work(
            work_id, package_id=boost_package.package_id, impressions=boost_package.impressions,
            points=boost_package.points, idempotency_key=f"{idem_key}:boost",
        )
        return f"{done_msg} · {t_gallery('gallery_boost_success', impressions=boost_package.impressions)}"
    except Exception as exc:
        code = _error_code_from_exc(exc)
        return (
            f"{done_msg} · {t_gallery('gallery_boost_unavailable')}"
            if code in ("boost_unavailable", "not_found")
            else f"{done_msg} ({translate_error(code)})"
        )


def emit_pre_confirm_failure(exc: Exception, emit_fn: Callable[..., None]) -> None:
    code, points_deducted = _error_code_from_exc(exc), bool(getattr(exc, "points_deducted", False))
    if code == "content_rejected":
        reason = translate_rejection_reason(str(_error_details_from_exc(exc).get("reason") or "policy_violation"))
        msg = t_gallery("gallery_publish_rejected_zero_deducted", reason=reason)
    else:
        msg = t_gallery(
            "gallery_publish_status_failed" if points_deducted else "gallery_publish_zero_deducted",
            reason=translate_error(code),
        )
    emit_fn("failed", msg, points_deducted)


def do_confirm_step(
    client: Any, upload_id: str, idem_key: str, emit_fn: Callable[..., None], *,
    previous_outcome_unknown: bool = False, boost_package: BoostPackage | None = None,
) -> Any:
    try:
        result = client.confirm_upload(upload_id, idempotency_key=idem_key)
        work_id = _work_id(_get(result, "work", result))
        emit_fn("done", apply_optional_post_publish_boost(client, work_id, result, boost_package, idem_key), True, work_id)
        return result
    except Exception as exc:
        if previous_outcome_unknown or _is_ambiguous_confirm_error(exc):
            emit_fn(
                "confirm_unknown",
                t_gallery("gallery_publish_confirm_unknown_hint", reason=translate_error(_error_code_from_exc(exc))),
                None,
            )
            return None
        emit_pre_confirm_failure(exc, emit_fn)
        return None


def run_single_upload_worker(
    client: Any, media_helper: Any, idx: int, item: PublishQueueItem, *, title: str, exif: dict[str, str],
    attribution: str, watermark_enabled: bool, allow_download: bool, openfocus_badge: bool,
    boost_package: BoostPackage | None = None, ensure_terms: Callable[[], str], emit_progress: Callable[[Any], None],
) -> Any:
    """Execute one queued image upload off-thread with strict per-row isolation."""
    idem_key, upload_id = item.idempotency_key or str(uuid.uuid4()), item.upload_id

    def _emit(stage: str, msg: str = "", points_deducted: bool | None = False, work_id: str = "") -> None:
        emit_progress((idx, stage, msg, points_deducted, work_id, upload_id, idem_key))

    def _fail_zero(code: str) -> None:
        _emit("failed", t_gallery("gallery_publish_zero_deducted", reason=translate_error(code)), False)

    if client is None:
        _fail_zero("gallery_disabled")
        return None
    if item.stage == "confirm_unknown" and upload_id:
        if not hasattr(client, "confirm_upload"):
            _emit("confirm_unknown", t_gallery("gallery_publish_confirm_unknown_hint", reason=translate_error("internal_error")), None)
            return None
        _emit("confirm_unknown", t_gallery("gallery_publish_status_confirming"), None)
        return do_confirm_step(client, upload_id, idem_key, _emit, previous_outcome_unknown=True)

    _emit("inspecting", t_gallery("gallery_publish_status_inspecting"), False)
    try:
        thumb_webp, full_webp, media_meta = _encode_webp_pair(
            item.source, attribution=attribution, watermark_enabled=watermark_enabled, media_helper=media_helper,
        )
        if not thumb_webp or not full_webp:
            raise ValueError("invalid_media")
    except Exception as exc:
        code = _error_code_from_exc(exc)
        _fail_zero("invalid_media" if code == "internal_error" else code)
        return None

    try:
        terms_version = ensure_terms()
    except Exception as exc:
        emit_pre_confirm_failure(exc, _emit)
        return None
    if not terms_version:
        _fail_zero("gallery_terms_required")
        return None

    public_exif = filter_public_exif({**dict(media_meta.get("exif") or {}), **exif})
    if "iso" in public_exif:
        public_exif["iso"] = f"ISO {public_exif['iso']}"
    meta: dict[str, Any] = {
        "title": title, "width": media_meta.get("width", 0), "height": media_meta.get("height", 0),
        "full_bytes": len(full_webp), "thumb_bytes": len(thumb_webp), "exif": public_exif,
        "allow_download": allow_download, "openfocus_badge": openfocus_badge,
        "watermark_enabled": watermark_enabled, "watermark_position": DEFAULT_WATERMARK_POSITION,
        "terms_version": terms_version,
    }
    if boost_package is not None:
        meta.update({
            "boost_package_id": boost_package.package_id,
            "boost_impressions": boost_package.impressions,
            "boost_points": boost_package.points,
        })

    if all(hasattr(client, m) for m in ("inspect_upload", "put_presigned_webp", "confirm_upload")):
        try:
            inspect_resp = client.inspect_upload(thumb_webp, meta)
            upload_id = str(_get(inspect_resp, "upload_id", "") or "")
            full_url, full_headers, thumb_url, thumb_headers = _extract_upload_urls(inspect_resp)
            if not upload_id or not full_url or not thumb_url:
                _fail_zero("invalid_request")
                return None
            _emit("uploading", t_gallery("gallery_publish_status_uploading"), False)
            client.put_presigned_webp(full_url, full_webp, headers=full_headers, stage="uploading")
            client.put_presigned_webp(thumb_url, thumb_webp, headers=thumb_headers, stage="uploading")
        except Exception as exc:
            emit_pre_confirm_failure(exc, _emit)
            return None
        _emit("confirming", t_gallery("gallery_publish_status_confirming"), None)
        return do_confirm_step(client, upload_id, idem_key, _emit, boost_package=boost_package)

    if not hasattr(client, "upload_work_atomic"):
        _fail_zero("gallery_disabled")
        return None

    current_stage = "inspecting"

    def _on_stage(stage: str) -> None:
        nonlocal current_stage
        current_stage = stage
        _emit(stage, t_gallery(f"gallery_publish_status_{stage}"), None if stage == "confirming" else False)

    try:
        result = client.upload_work_atomic(thumb_webp, full_webp, meta, on_stage=_on_stage, idempotency_key=idem_key)
        work_id = _work_id(_get(result, "work", result))
        _emit("done", apply_optional_post_publish_boost(client, work_id, result, boost_package, idem_key), True, work_id)
        return result
    except Exception as exc:
        err_stage = str(getattr(exc, "stage", "") or current_stage)
        err_upload_id = str(getattr(exc, "upload_id", "") or _error_details_from_exc(exc).get("upload_id", "") or "")
        if err_upload_id:
            upload_id = err_upload_id
        if err_stage in ("confirm", "confirming") and _is_ambiguous_confirm_error(exc):
            _emit("confirm_unknown", t_gallery("gallery_publish_confirm_unknown_hint", reason=translate_error(_error_code_from_exc(exc))), None)
            return None
        emit_pre_confirm_failure(exc, _emit)
        return None
