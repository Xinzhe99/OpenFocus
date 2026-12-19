"""Standalone OpenFocus Gallery Hub, Author Showcase, Upload Prompt, and Honor Card dialogs.

All UI copy resolves through ``locales.gallery_i18n`` (12 languages). Every
network request and upload media preparation runs off the Qt GUI thread via
``_DialogTaskRunner`` / ``_BoundedMediaLoader`` so slow connections never freeze
the interface.
"""
from __future__ import annotations

from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
import logging
import os
import threading
from typing import Any, Callable, Mapping, Sequence
import urllib.parse
import urllib.request
import uuid

from PyQt6 import sip
from PyQt6.QtCore import QEvent, QEventLoop, QObject, QRectF, QSize, Qt, QTimer, QUrl, pyqtSignal
from PyQt6.QtGui import (
    QColor, QDesktopServices, QFont, QFontMetrics, QImage, QPainter, QPainterPath, QPixmap,
)
from PyQt6.QtWidgets import (
    QApplication, QCheckBox, QComboBox, QDialog, QFormLayout, QFrame, QGridLayout, QHBoxLayout,
    QLabel, QLayout, QLineEdit, QListWidget, QListWidgetItem, QMessageBox, QPlainTextEdit,
    QPushButton, QScrollArea, QSizePolicy, QTabWidget, QToolButton, QVBoxLayout, QWidget,
)

from core.gallery_media import (
    DEFAULT_WATERMARK_POSITION, WATERMARK_POSITIONS, extract_exif_summary, filter_public_exif,
    format_exif_summary, prepare_gallery_upload,
)
from core.gallery_state import BoostPackage, CatalogEntry, DEFAULT_BOOST_PACKAGES, GalleryAnnouncement
from locales import trans
from locales.gallery_i18n import (
    AI_TAG_KEYS, LEADERBOARD_PERIOD_KEYS, REPORT_REASON_KEYS, current_ui_language,
    normalize_lang_code, original_comment_tooltip, resolve_comment_translation,
    should_display_comment_for_mode, t_gallery, translate_badge, translate_error, translate_period,
    translate_rejection_reason, translate_report_reason, translate_tag,
)
from ui._qt_builders import button_bar, make_button, make_card, make_hbox, make_vbox
from utils.design_tokens import RADIUS, SPACE, palette, rgba
from utils.file_dialogs import FileDialog
from utils.frame_pixels import block_signals, is_qobject_alive, safe_disconnect
from utils.gallery_client import (
    _accepted_kwargs, _extract_upload_target, call_get_comments, call_post_comment,
)
from utils.logging_setup import get_logger
from utils.ui_utils import ask_confirmation

_logger = get_logger(__name__)

MAX_BATCH_UPLOAD = 10
DEFAULT_UPLOAD_COST_POINTS = 0
DEFAULT_COMMENT_MAX_CHARS = 500
MEDIA_TIMEOUT_SEC = 5.0
MAX_MEDIA_BYTES = 8 * 1024 * 1024
MAX_MEDIA_CACHE_ENTRIES = 64
_IMAGE_FILE_FILTER = "Images (*.png *.jpg *.jpeg *.webp *.tif *.tiff *.bmp);;All Files (*)"
_DEFINITIVE_NO_CHARGE_ERRORS = frozenset({
    "unauthorized", "account_disabled", "gallery_disabled", "gallery_terms_required", "forbidden",
    "invalid_request", "invalid_media", "file_too_large", "content_rejected", "insufficient_points",
    "upload_not_found", "upload_expired", "upload_incomplete", "batch_limit_exceeded",
})
_PERIOD_REWARD_KEYS: dict[str, tuple[str, ...]] = {
    "7d": ("7d", "weekly"), "1m": ("1m", "monthly"), "6m": ("6m", "half_yearly"),
    "1y": ("1y", "yearly"), "3y": ("3y",), "5y": ("5y",),
    "weekly": ("weekly", "7d"), "monthly": ("monthly", "1m"),
    "half_yearly": ("half_yearly", "6m"), "yearly": ("yearly", "1y"),
}
_EXIF_FIELDS: tuple[tuple[str, str], ...] = (
    ("camera", "gallery_publish_exif_camera"), ("lens", "gallery_publish_exif_lens"),
    ("focal_length", "gallery_publish_exif_focal"), ("aperture", "gallery_publish_exif_aperture"),
    ("shutter", "gallery_publish_exif_shutter"), ("iso", "gallery_publish_exif_iso"),
)


def _set_cid(widget: QWidget, cid: str, *, object_name: str | None = None) -> None:
    """Assign stable ``controlId`` and ``objectName`` for ``openfocus ctl``."""
    widget.setProperty("controlId", cid)
    widget.setObjectName(object_name or cid)


def _clear_layout(layout: QLayout) -> None:
    """Remove and schedule deletion of all child widgets in a Qt layout."""
    while layout.count():
        widget = layout.takeAt(0).widget()
        if widget is not None:
            widget.setParent(None)
            widget.deleteLater()


def _get(obj: Any, key: str, default: Any = None) -> Any:
    return obj.get(key, default) if isinstance(obj, Mapping) else getattr(obj, key, default)


def _work_id(work: Any) -> str:
    return str(_get(work, "work_id", "") or _get(work, "id", ""))


def _is_ad_work(work: Any) -> bool:
    """Return True for Square feed ad cards (never real gallery works)."""
    if work is None:
        return False
    return (
        bool(_get(work, "is_ad", False))
        or bool(str(_get(work, "ad_id", "") or "").strip())
        or _work_id(work).startswith("ad_")
    )


def _is_safe_https_url(url: Any) -> bool:
    """Strictly allow only https:// URLs with a non-empty network location."""
    cleaned = url.strip() if isinstance(url, str) else ""
    if not cleaned:
        return False
    try:
        parsed = urllib.parse.urlparse(cleaned)
    except ValueError:
        return False
    return parsed.scheme.lower() == "https" and bool(parsed.netloc)


def _btn(
    text: str, on_click: Callable[..., Any] | None = None, *, cid: str | None = None,
    object_name: str | None = None, primary: bool = False, flat: bool = False,
    checkable: bool = False, checked: bool = False, auto_default: bool | None = False,
    pointer: bool = False, visible: bool = True, props: Mapping[str, Any] | None = None, **kwargs: Any,
) -> QPushButton:
    """Create a configured QPushButton reusing ``ui._qt_builders.make_button``."""
    btn = make_button(
        text, on_click, checkable=checkable, checked=checked, auto_default=auto_default,
        control_id=cid, object_name=(object_name or cid) if (object_name or cid) else None, **kwargs,
    )
    if flat:
        btn.setFlat(True)
    if primary:
        btn.setProperty("primary", True)
    if pointer:
        btn.setCursor(Qt.CursorShape.PointingHandCursor)
    if not visible:
        btn.setVisible(False)
    for k, v in (props or {}).items():
        btn.setProperty(k, v)
    return btn


def _lbl(
    text: str = "", *, cid: str | None = None, object_name: str | None = None,
    word_wrap: bool = False, align: Qt.AlignmentFlag | None = None,
    text_role: str | None = None, visible: bool = True,
) -> QLabel:
    lbl = QLabel(text)
    if cid:
        _set_cid(lbl, cid, object_name=object_name)
    elif object_name:
        lbl.setObjectName(object_name)
    if word_wrap:
        lbl.setWordWrap(True)
    if align is not None:
        lbl.setAlignment(align)
    if text_role:
        lbl.setProperty("textRole", text_role)
    if not visible:
        lbl.setVisible(False)
    return lbl


def _line_edit(
    cid: str, *, object_name: str | None = None, placeholder: str = "", text: str = "",
    max_len: int | None = None, clear_btn: bool = False, on_changed: Callable[..., Any] | None = None,
    on_edited: Callable[..., Any] | None = None, on_return: Callable[..., Any] | None = None,
) -> QLineEdit:
    edit = QLineEdit()
    _set_cid(edit, cid, object_name=object_name)
    if placeholder:
        edit.setPlaceholderText(placeholder)
    if text:
        edit.setText(text)
    if max_len is not None:
        edit.setMaxLength(max_len)
    if clear_btn:
        edit.setClearButtonEnabled(True)
    for sig, slot in ((edit.textChanged, on_changed), (edit.textEdited, on_edited), (edit.returnPressed, on_return)):
        if slot is not None:
            sig.connect(slot)
    return edit


def _check_box(i18n_key: str, cid: str, checked: bool = False, slot: Callable[..., Any] | None = None) -> QCheckBox:
    cb = QCheckBox(t_gallery(i18n_key))
    _set_cid(cb, cid)
    cb.setChecked(checked)
    if slot is not None:
        cb.toggled.connect(slot)
    return cb


def _scroll_panel(
    layout_cls: type = QVBoxLayout, *, host_cid: str | None = None,
    margins: int | tuple[int, int, int, int] | None = None, spacing: int | None = None,
) -> tuple[QScrollArea, QWidget, Any]:
    scroll = QScrollArea()
    scroll.setWidgetResizable(True)
    scroll.setFrameShape(QScrollArea.Shape.NoFrame)
    host = QWidget()
    if host_cid:
        _set_cid(host, host_cid)
    lay = layout_cls(host)
    if margins is not None:
        lay.setContentsMargins(*((margins,) * 4 if isinstance(margins, int) else margins))
    if spacing is not None:
        lay.setSpacing(spacing)
    scroll.setWidget(host)
    return scroll, host, lay


def _bind_thumb_slot(loader: _BoundedMediaLoader, work: Any, size: QSize) -> QLabel:
    lbl = _lbl(align=Qt.AlignmentFlag.AlignCenter, visible=False)
    loader.load_for_work(
        work, size=size,
        on_ready=lambda pix, t=lbl: (t.setPixmap(pix), t.setVisible(True)) if is_qobject_alive(t) else None,
    )
    return lbl


def _build_boost_tier_buttons(
    layout: QHBoxLayout, packages: Sequence[BoostPackage], selected_id: str,
    cid_prefix: str, on_select: Callable[[BoostPackage], None], target: dict[str, QPushButton],
) -> None:
    _clear_layout(layout)
    target.clear()
    for pkg in packages:
        label = pkg.label or t_gallery("gallery_boost_tier_label", impressions=pkg.impressions, points=pkg.points)
        if pkg.recommended and cid_prefix == "gallery_boost_tier":
            label = f"★ {label}"
        btn = _btn(
            label, lambda _=False, p=pkg: on_select(p), cid=f"{cid_prefix}_{pkg.package_id}",
            checkable=True, checked=pkg.package_id == selected_id, pointer=True, props={"boostTier": True},
        )
        layout.addWidget(btn, 1)
        target[pkg.package_id] = btn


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


def _open_boost_dialog_for(
    parent: QWidget, work: Any, *, client: Any, state_store: Any, packages: Sequence[Any],
    points_balance: int | None, theme: str, on_account: Callable[[], Any],
    on_boosted: Callable[[str, int, Any], Any],
) -> BoostWorkDialog:
    dlg = BoostWorkDialog(
        work, client=client, state_store=state_store, packages=packages,
        points_balance=points_balance, parent=parent, theme=theme,
    )
    dlg.account_center_requested.connect(on_account)
    dlg.boost_completed.connect(on_boosted)
    dlg.show()
    return dlg


def _parse_items(resp: Any) -> list[Any]:
    items = _get(resp, "items", resp) if isinstance(resp, Mapping) else resp
    return list(items or ())


def _append_unique_works(target: list[Any], incoming: Sequence[Any]) -> list[Any]:
    seen = {_work_id(w) for w in target if _work_id(w)}
    added: list[Any] = []
    for work in incoming:
        wid = _work_id(work)
        if not wid or wid not in seen:
            if wid:
                seen.add(wid)
            target.append(work)
            added.append(work)
    return added


def _resolve_catalog_entry(
    raw: Any, lang: str, fallback_fn: Callable[[str], str], i18n_prefix: str,
) -> tuple[str, str] | None:
    """Resolve ``(key, localized_label)`` from a CatalogEntry, mapping, or string key."""
    code = normalize_lang_code(lang) or "en"
    if isinstance(raw, CatalogEntry):
        key, label = raw.key.strip(), raw.labels.get(code) or raw.labels.get("en") or ""
    elif isinstance(raw, Mapping):
        if raw.get("enabled") is False:
            return None
        key = str(raw.get("key") or raw.get("id") or "").strip()
        labels = raw.get("labels") if isinstance(raw.get("labels"), Mapping) else {}
        label = str(
            labels.get(code) or labels.get("en") or raw.get(code) or raw.get("en") or raw.get("label") or ""
        ).strip()
    else:
        key, label = str(raw or "").strip(), ""
    if not key:
        return None
    if not label:
        translated = fallback_fn(key)
        label = key.replace("_", " ").title() if translated == f"{i18n_prefix}{key}" else translated
    return key, label


def _build_catalog_specs(
    raw_specs: Sequence[Any], lang: str, fallback_fn: Callable[[str], str], i18n_prefix: str,
) -> list[tuple[str, str]]:
    seen: set[str] = set()
    out: list[tuple[str, str]] = []
    for raw in raw_specs:
        resolved = _resolve_catalog_entry(raw, lang, fallback_fn, i18n_prefix)
        if resolved is not None and resolved[0] not in seen:
            seen.add(resolved[0])
            out.append(resolved)
    return out


def _resolve_announcement_parts(ann: Any, lang: str) -> tuple[str, str, str, str]:
    parsed = GalleryAnnouncement.from_dict(ann) if isinstance(ann, Mapping) else ann
    if isinstance(parsed, GalleryAnnouncement):
        return (parsed.announcement_id, parsed.localized_title(lang), parsed.localized_body(lang), parsed.link_url)
    return ("", "", "", "")


def _work_title(work: Any) -> str:
    return str(_get(work, "title", "") or "").strip() or t_gallery("gallery_untitled_work")


def _work_liked(work: Any) -> bool:
    val = _get(work, "viewer_liked", None)
    return bool(_get(work, "liked_by_me", False) if val is None else val)


def _work_tags(work: Any) -> list[str]:
    tags = _get(work, "ai_tags", None)
    return [str(t) for t in ((_get(work, "tags", ()) if tags is None else tags) or ())]


def _work_author(work: Any) -> tuple[str, str, tuple[str, ...]]:
    """Normalize author fields from flat keys or nested ``author`` objects."""
    nested = _get(work, "author", None)
    author_id = str(
        _get(work, "author_id", "") or _get(work, "user_id", "")
        or (_get(nested, "user_id", "") or _get(nested, "id", "") if nested is not None else "")
    )
    nickname = str(
        _get(work, "author_nickname", "") or _get(work, "author_name", "")
        or (_get(nested, "nickname", "") or _get(nested, "name", "") if nested is not None else "")
        or t_gallery("gallery_author_label")
    )
    raw_badges = _get(work, "author_badges", None) or (_get(nested, "badges", None) if nested is not None else None) or ()
    return author_id, nickname, tuple(str(b) for b in raw_badges)


def _comment_author(comment: Any) -> str:
    nested = _get(comment, "author", None)
    name = (
        _get(comment, "author_nickname", "") or _get(comment, "author_name", "")
        or (_get(nested, "nickname", "") or _get(nested, "name", "") if nested is not None else "")
    )
    return str(name or t_gallery("gallery_author_label"))


def _error_code_from_exc(exc: Exception) -> str:
    for attr in ("error", "code", "error_code", "category"):
        val = getattr(exc, attr, None)
        if isinstance(val, str) and val:
            return val
    return "internal_error"


def _error_details_from_exc(exc: Exception) -> dict[str, Any]:
    details = getattr(exc, "details", None)
    return dict(details) if isinstance(details, Mapping) else {}


def _is_ambiguous_confirm_error(exc: Exception) -> bool:
    """Return True when a confirm error may have succeeded server-side."""
    code = _error_code_from_exc(exc)
    if code in _DEFINITIVE_NO_CHARGE_ERRORS:
        return False
    is_transient = getattr(exc, "is_transient", None)
    if callable(is_transient):
        try:
            if is_transient():
                return True
        except Exception as err:
            _logger.debug("is_transient check failed: %s", err)
    return code in (
        "network_error", "timeout", "rate_limited", "provider_error", "internal_error",
        "http_error", "invalid_response",
    ) or isinstance(exc, (TimeoutError, ConnectionError, OSError))


def _array_to_uint8_rgb(arr: Any) -> Any:
    """Convert 8-bit, 16-bit, or float numpy image arrays safely to 8-bit RGB."""
    import numpy as np

    data = np.asarray(arr)
    if data.ndim == 2:
        data = np.stack([data, data, data], axis=-1)
    if data.ndim != 3 or data.shape[2] < 3:
        return None
    if data.dtype == np.uint16:
        data = (data >> 8).astype(np.uint8)
    elif np.issubdtype(data.dtype, np.floating):
        hi = float(np.nanmax(data)) if data.size else 1.0
        scale = 255.0 if hi <= 1.0 else (255.0 / 65535.0 if hi > 255.0 else 1.0)
        data = np.clip(np.rint(data * scale), 0, 255).astype(np.uint8)
    elif data.dtype != np.uint8:
        data = np.clip(data, 0, 255).astype(np.uint8)
    return np.ascontiguousarray(data[:, :, :3][:, :, ::-1])


def _rgb_to_qimage(rgb: Any) -> QImage:
    h, w, _ = rgb.shape
    return QImage(rgb.data, w, h, w * 3, QImage.Format.Format_RGB888).copy()


def _load_path_qimage(path: str) -> QImage:
    img = QImage()
    if not (path and os.path.isfile(path)):
        return img
    if os.path.splitext(path)[1].lower() in (".tif", ".tiff", ".png"):
        try:
            from utils.image_utils import imread_unicode
            raw = imread_unicode(path)
            if raw is not None and raw.dtype != "uint8":
                rgb = _array_to_uint8_rgb(raw)
                if rgb is not None:
                    return _rgb_to_qimage(rgb)
        except Exception as err:
            _logger.debug("16-bit decode fallback for %s: %s", path, err)
    img.load(path)
    if not img.isNull():
        return img
    try:
        import numpy as np
        from PIL import Image
        with Image.open(path) as pil_img:
            arr = np.asarray(pil_img)
            if arr.ndim == 2:
                if arr.dtype == np.uint16 or pil_img.mode.startswith("I;16"):
                    arr = (arr.astype(np.uint32) >> 8).astype(np.uint8)
                rgb = np.ascontiguousarray(np.stack([arr, arr, arr], axis=-1))
            else:
                rgb = np.ascontiguousarray(np.asarray(pil_img.convert("RGB"), dtype=np.uint8))
            return _rgb_to_qimage(rgb)
    except Exception:
        _logger.debug("PIL fallback decode failed for %s", path, exc_info=True)
        return QImage()


def _image_from_any(source: Any, *, size: QSize | None = None) -> QImage:
    """Thread-safe conversion of QImage/bytes/path/8-bit or 16-bit ndarray to QImage."""
    img = QImage()
    if isinstance(source, QImage):
        img = QImage(source)
    elif isinstance(source, QPixmap):
        img = source.toImage()
    elif isinstance(source, (bytes, bytearray)):
        img.loadFromData(bytes(source))
    elif isinstance(source, (str, os.PathLike)):
        img = _load_path_qimage(os.fspath(source))
    elif source is not None and hasattr(source, "shape"):
        try:
            rgb = _array_to_uint8_rgb(source)
            if rgb is not None:
                img = _rgb_to_qimage(rgb)
        except Exception:
            img = QImage()
    if not img.isNull() and size is not None:
        img = img.scaled(size, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)
    return img


def _pixmap_from_any(source: Any, *, size: QSize | None = None) -> QPixmap:
    """Convert QPixmap, QImage, bytes, 8/16-bit ndarray, or path into QPixmap (GUI thread)."""
    if isinstance(source, QPixmap):
        pix = QPixmap(source)
        if not pix.isNull() and size is not None:
            pix = pix.scaled(size, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)
        return pix
    img = _image_from_any(source, size=size)
    return QPixmap.fromImage(img) if not img.isNull() else QPixmap()


def _wait_for_idle_signal(sender: QObject, is_idle: Callable[[], bool], idle_signal: Any, timeout: float = 5.0) -> bool:
    """Wait via a single QEventLoop until an async helper reports idle."""
    if sip.isdeleted(sender) or is_idle():
        return is_idle()
    app, remaining_ms = QApplication.instance(), int(timeout * 1000)
    if app is None or remaining_ms <= 0:
        return is_idle()
    loop = QEventLoop()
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


def _extract_exif_dict(source: Any, media_helper: Any = None) -> dict[str, str]:
    extractor = (
        media_helper.extract_exif_summary
        if media_helper is not None and hasattr(media_helper, "extract_exif_summary")
        else extract_exif_summary
    )
    try:
        res = extractor(source)
        if isinstance(res, Mapping):
            return {str(k): str(v) for k, v in res.items() if v not in (None, "")}
    except Exception:
        _logger.debug("EXIF summary extraction failed", exc_info=True)
    return {}


format_exif_line = format_exif_summary


def _paint_pill(painter: QPainter, rect: QRectF, bg: QColor, fg: QColor, text: str, radius: float) -> None:
    path = QPainterPath()
    path.addRoundedRect(rect, radius, radius)
    painter.fillPath(path, bg)
    painter.setPen(fg)
    if text:
        painter.drawText(rect, Qt.AlignmentFlag.AlignCenter, text)


def _make_font(px: int | None = None, pt: int | None = None, weight: QFont.Weight = QFont.Weight.DemiBold) -> QFont:
    font = QFont()
    if px is not None:
        font.setPixelSize(px)
    if pt is not None:
        font.setPointSize(pt)
    font.setWeight(weight)
    return font


def _draw_watermark_on_qimage(
    image: QImage, attribution: str, enabled: bool = False, *, position: str = DEFAULT_WATERMARK_POSITION,
) -> QImage:
    """Thread-safe ``© <attribution>`` watermark renderer on QImage (default top-left)."""
    clean_text = (attribution or "").strip()
    if image.isNull():
        return image
    if not enabled or not clean_text:
        return QImage(image)
    pos = position if position in WATERMARK_POSITIONS else DEFAULT_WATERMARK_POSITION
    result = image.convertToFormat(QImage.Format.Format_ARGB32_Premultiplied)
    label = clean_text if clean_text.startswith("©") else f"© {clean_text}"

    painter = QPainter(result)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    painter.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)
    font_px = max(11, min(20, int(min(result.width(), result.height()) * 0.045)))
    font = _make_font(px=font_px)
    painter.setFont(font)

    text_rect = QFontMetrics(font).boundingRect(label)
    margin = max(8, min(16, int(min(result.width(), result.height()) * 0.03)))
    box_w = min(result.width() - margin * 2, text_rect.width() + max(8, font_px // 2) * 2)
    box_h = text_rect.height() + max(4, font_px // 4) * 2
    x = max(margin, result.width() - box_w - margin) if "right" in pos else min(max(0, result.width() - box_w), margin)
    y = max(margin, result.height() - box_h - margin) if "bottom" in pos else min(max(0, result.height() - box_h), margin)
    box_rect = QRectF(float(x), float(y), float(box_w), float(box_h))

    _paint_pill(painter, box_rect, QColor(0, 0, 0, 148), QColor(0, 0, 0, 190), "", 6.0)
    painter.drawText(box_rect.adjusted(1.0, 1.0, 1.0, 1.0), Qt.AlignmentFlag.AlignCenter, label)
    painter.setPen(QColor(255, 255, 255, 242))
    painter.drawText(box_rect, Qt.AlignmentFlag.AlignCenter, label)
    painter.end()
    return result


def render_watermark_preview(
    source: Any, attribution: str, enabled: bool = False, *, position: str = DEFAULT_WATERMARK_POSITION,
) -> QPixmap:
    """Render a crisp ``© <attribution>`` watermark onto a QPixmap (default top-left)."""
    if isinstance(source, QPixmap):
        if source.isNull():
            return source
        img = source.toImage()
    else:
        img = _image_from_any(source)
        if img.isNull():
            return QPixmap()
    return QPixmap.fromImage(_draw_watermark_on_qimage(img, attribution, enabled=enabled, position=position))


def _encode_webp_pair(
    source: Any, *, attribution: str = "", watermark_enabled: bool = False,
    watermark_position: str = DEFAULT_WATERMARK_POSITION, media_helper: Any = None,
) -> tuple[bytes, bytes, dict[str, Any]]:
    """Prepare ``(thumb_webp, full_webp, meta)`` off the GUI thread."""
    prepare_fn = (
        media_helper.prepare_gallery_upload
        if media_helper is not None and hasattr(media_helper, "prepare_gallery_upload")
        else prepare_gallery_upload
    )
    upload_source = source
    if prepare_fn is prepare_gallery_upload and isinstance(source, (QImage, QPixmap)):
        qimg = source.toImage() if isinstance(source, QPixmap) else source
        if qimg.isNull():
            raise ValueError("invalid_media")
        from PIL import Image

        rgba_img = qimg.convertToFormat(QImage.Format.Format_RGBA8888)
        raw = rgba_img.constBits().asarray(rgba_img.sizeInBytes())
        upload_source = Image.frombytes("RGBA", (rgba_img.width(), rgba_img.height()), bytes(raw)).convert("RGB")
    prep_kwargs: dict[str, Any] = {"attribution": attribution, "watermark_enabled": watermark_enabled}
    prep_kwargs.update(_accepted_kwargs(prepare_fn, {"watermark_position": watermark_position}))
    prepared = prepare_fn(upload_source, **prep_kwargs)
    return (
        bytes(_get(prepared, "thumb_webp", b"")),
        bytes(_get(prepared, "main_webp", b"") or _get(prepared, "full_webp", b"")),
        {
            "width": int(_get(prepared, "width", 0) or 0),
            "height": int(_get(prepared, "height", 0) or 0),
            "exif": dict(_get(prepared, "exif", {}) or {}),
        },
    )


def _extract_upload_urls(inspect_resp: Mapping[str, Any]) -> tuple[str, dict[str, str], str, dict[str, str]]:
    return (*_extract_upload_target(inspect_resp, "full"), *_extract_upload_target(inspect_resp, "thumb"))


def _normalize_boost_packages(raw_packages: Any) -> list[BoostPackage]:
    if not isinstance(raw_packages, (list, tuple)):
        return list(DEFAULT_BOOST_PACKAGES)
    parsed = [
        pkg for item in raw_packages
        for pkg in (item if isinstance(item, BoostPackage) else (BoostPackage.from_dict(item) if isinstance(item, Mapping) else None),)
        if pkg is not None and pkg.package_id and pkg.impressions > 0 and pkg.points >= 0
    ]
    return parsed if parsed else list(DEFAULT_BOOST_PACKAGES)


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


def _dialog_stylesheet(theme: str = "dark") -> str:
    c, r = palette(theme), RADIUS
    rules = (
        ("QDialog", f"background: {c['bg']}; color: {c['text']};"),
        ("QWidget", f"color: {c['text']};"),
        ("QScrollArea", "background: transparent; border: none;"),
        ("QScrollArea > QWidget > QWidget", "background: transparent;"),
        ("QTabWidget::pane", f"border: none; background: {c['bg']};"),
        ("QFrame#hubNavRail", f"background: {c['surface']}; border-right: 1px solid {c['border']};"),
        ("QFrame#hubNavDivider", f"background: {c['border']}; max-height: 1px;"),
        ("QFrame#hubPointsCard", f"background: {c['surfaceSunken']}; border: 1px solid {c['border']}; border-radius: {r['md']}px;"),
        ("QLabel#hubBrandTitle", f"font-size: 13pt; font-weight: 700; color: {c['text']};"),
        ("QLabel#hubBrandSubtitle", f"font-size: 8.5pt; color: {c['textMuted']};"),
        ('QLabel[textRole="heading"]', "font-size: 13pt; font-weight: 700;"),
        ('QLabel[textRole="honorHeading"]', "font-size: 15pt; font-weight: 700;"),
        ('QLabel[textRole="trophy"]', "font-size: 30pt;"),
        ('QLabel[textRole="bold"], QLabel#publishBalanceTitle', f"font-weight: 600; color: {c['text']};"),
        ('QPushButton[navItem="true"]', f"background: transparent; color: {c['textMuted']}; border: none; border-radius: {r['md']}px; padding: 9px 12px; text-align: left; font-size: 10pt; font-weight: 500;"),
        ('QPushButton[navItem="true"]:hover', f"background: {c['surfaceHover']}; color: {c['text']};"),
        ('QPushButton[navItem="true"]:checked', f"background: {c['accentSoft']}; color: {c['accentSoftText']}; font-weight: 700;"),
        ("QLineEdit#squareSearchInput", f"background: {c['surface']}; color: {c['text']}; border: 1px solid {c['border']}; border-radius: {r['pill']}px; padding: 6px 14px; min-height: 20px; selection-background-color: {c['accent']}; selection-color: {c['textOnAccent']};"),
        ("QLineEdit#squareSearchInput:focus, QLineEdit:focus, QPlainTextEdit:focus, QComboBox:focus", f"border-color: {c['borderFocus']};"),
        ("QLineEdit, QPlainTextEdit, QComboBox, QListWidget", f"background: {c['controlBg']}; color: {c['text']}; border: 1px solid {c['border']}; border-radius: {r['sm']}px; padding: 4px 8px;"),
        ("QComboBox::drop-down", "border: none; width: 20px;"),
        ("QListWidget::item", f"padding: 6px 8px; border-radius: {r['xs']}px;"),
        ("QListWidget::item:selected", f"background: {c['accentSoft']}; color: {c['accentSoftText']};"),
        ("QFrame#galleryCard, QFrame#honorCardFrame, QFrame#publishCostCard, QFrame#publishBoostCard", f"background: {c['surface']}; border: 1px solid {c['border']}; border-radius: {r['md']}px;"),
        ("QFrame#discoveryCard", f"background: {c['surface']}; border: 1px solid {c['border']}; border-radius: {r['lg']}px;"),
        ("QFrame#discoveryCard:hover", f"border-color: {c['borderStrong']};"),
        ("QLabel#cardTitleLabel", f"color: {c['text']}; font-weight: 600; font-size: 9.5pt;"),
        ("QLabel#mutedLabel", f"color: {c['textMuted']};"),
        ("QLabel#warningBanner", f"background: {c['warningSoft']}; color: {c['warning']}; border: 1px solid {c['warning']}; border-radius: {r['sm']}px; padding: 6px 10px;"),
        ("QLabel#freeBadge", f"background: {c['successSoft']}; color: {c['success']}; border: 1px solid {c['success']}; border-radius: {r['xs']}px; padding: 2px 7px; font-size: 8.5pt; font-weight: 600;"),
        ("QLabel#badgeOpenFocus", f"background: {c['accentSoft']}; color: {c['accentSoftText']}; border: 1px solid {c['accent']}; border-radius: {r['xs']}px; padding: 2px 6px; font-size: 8pt; font-weight: 600;"),
        ("QLabel#badgeSource", f"background: {c['surfaceHover']}; color: {c['textMuted']}; border-radius: {r['xs']}px; padding: 2px 6px;"),
        ("QLabel#badgeAd", f"background: {c['surfaceHover']}; color: {c['textMuted']}; border: 1px solid {c['border']}; border-radius: {r['xs']}px; padding: 1px 6px; font-size: 8pt; font-weight: 600;"),
        ("QFrame#announcementBanner", f"background: {c['accentSoft']}; border: 1px solid {c['border']}; border-left: 3px solid {c['accent']}; border-radius: {r['sm']}px;"),
        ("QLabel#announcementTitle", f"color: {c['text']}; font-weight: 600; font-size: 9pt;"),
        ("QLabel#announcementBody", f"color: {c['textMuted']}; font-size: 8.5pt;"),
        ("QLabel#publishCostWarn", f"color: {c['warning']}; font-weight: 600;"),
        ("QPushButton", f"background: {c['surface']}; color: {c['text']}; border: 1px solid {c['border']}; border-radius: {r['sm']}px; padding: 5px 12px;"),
        ("QPushButton:hover", f"background: {c['surfaceHover']}; border-color: {c['borderStrong']};"),
        ("QPushButton:disabled", f"background: {c['controlDisabled']}; color: {c['textFaint']}; border-color: {c['border']};"),
        ('QPushButton[flat="true"]', f"background: transparent; border: none; color: {c['link']}; padding: 3px 6px;"),
        ('QPushButton[flat="true"]:hover', f"background: {c['surfaceHover']};"),
        ('QPushButton[cardAuthor="true"]', f"background: transparent; border: none; color: {c['textMuted']}; text-align: left; padding: 0px; font-size: 8.5pt;"),
        ('QPushButton[cardAuthor="true"]:hover', f"background: transparent; color: {c['text']};"),
        ('QPushButton[likeChip="true"]', f"background: transparent; border: none; color: {c['textMuted']}; padding: 2px 4px; font-size: 9pt; font-weight: 500;"),
        ('QPushButton[likeChip="true"]:hover', f"background: transparent; color: {c['danger']};"),
        ('QPushButton[likeChip="true"][liked="true"]', f"color: {c['danger']}; font-weight: 600;"),
        ('QPushButton[chip="true"]', f"background: {c['surface']}; color: {c['textMuted']}; border: 1px solid {c['border']}; border-radius: {r['pill']}px; padding: 4px 13px; min-height: 18px; font-size: 9pt; font-weight: 500;"),
        ('QPushButton[chip="true"]:hover', f"background: {c['surfaceHover']}; color: {c['text']};"),
        ('QPushButton[chip="true"]:checked', f"background: {c['text']}; color: {c['surface']}; border-color: {c['text']}; font-weight: 600;"),
        ('QPushButton[boostTier="true"]', f"background: {c['surfaceSunken']}; color: {c['text']}; border: 1px solid {c['border']}; border-radius: {r['sm']}px; padding: 7px 11px; font-weight: 500;"),
        ('QPushButton[boostTier="true"]:hover', f"background: {c['surfaceHover']}; border-color: {c['borderStrong']};"),
        ('QPushButton[boostTier="true"]:checked', f"background: {c['accentSoft']}; color: {c['accentSoftText']}; border: 1.5px solid {c['accent']}; font-weight: 700;"),
        ('QPushButton[primary="true"]', f"background: {c['accent']}; color: {c['textOnAccent']}; border: none; border-radius: {r['sm']}px; padding: 7px 16px; font-weight: 600;"),
        ('QPushButton[primary="true"]:hover', f"background: {c['accentHover']};"),
        ('QPushButton[primary="true"]:pressed', f"background: {c['accentPressed']};"),
        ('QPushButton[primary="true"]:disabled', f"background: {c['controlDisabled']}; color: {c['textFaint']};"),
        ("QScrollBar:vertical", "background: transparent; width: 8px; margin: 2px 0;"),
        ("QScrollBar::handle:vertical", f"background: {rgba(c['textMuted'], 0.30)}; border-radius: 4px; min-height: 28px;"),
        ("QScrollBar::handle:vertical:hover", f"background: {rgba(c['textMuted'], 0.50)};"),
        ("QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical, QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal", "width: 0px; height: 0px;"),
        ("QScrollBar:horizontal", "background: transparent; height: 6px; margin: 0 2px;"),
        ("QScrollBar::handle:horizontal", f"background: {rgba(c['textMuted'], 0.25)}; border-radius: 3px; min-width: 24px;"),
    )
    return "\n".join(f"{sel} {{ {body} }}" for sel, body in rules)


@dataclass
class PublishQueueItem:
    """Single queued image in the Publish Work tab."""

    source: Any
    label: str
    title: str = ""
    exif: dict[str, str] = field(default_factory=dict)
    manual_exif_overrides: dict[str, str] = field(default_factory=dict)
    stage: str = "pending"
    status_message: str = ""
    points_deducted: bool | None = False
    openfocus_badge: bool = False
    work_id: str = ""
    upload_id: str = ""
    idempotency_key: str = ""
    preview_base_qimage: QImage | None = field(default=None, repr=False, compare=False)


class _GalleryBaseDialog(QDialog):
    """Shared lifecycle, theme, and async-wait shell for gallery dialogs."""

    def _init_shell(
        self, cid: str, object_name: str, title: str, theme: str, *,
        size: tuple[int, int] | None = None, min_width: int | None = None, delete_on_close: bool = False,
    ) -> None:
        if delete_on_close:
            self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, True)
        _set_cid(self, cid, object_name=object_name)
        self._theme = theme
        self.setWindowTitle(title)
        if size is not None:
            self.resize(*size)
        if min_width is not None:
            self.setMinimumWidth(min_width)
        self.setStyleSheet(_dialog_stylesheet(theme))

    def apply_theme(self, theme: str) -> None:
        self._theme = theme
        self.setStyleSheet(_dialog_stylesheet(theme))
        self._on_theme_applied(theme)

    def _on_theme_applied(self, _theme: str) -> None:
        pass

    def _can_close(self) -> bool:
        return True

    def _on_shutdown(self) -> None:
        pass

    def _shutdown_dialog(self) -> None:
        self._on_shutdown()
        for attr in ("_runner", "_media_loader"):
            helper = getattr(self, attr, None)
            if helper is not None:
                helper.shutdown()

    def wait_for_idle(self, timeout: float = 5.0) -> bool:
        return all(
            getattr(self, attr).wait_for_idle(timeout)
            for attr in ("_runner", "_media_loader") if getattr(self, attr, None) is not None
        )

    def done(self, result: int) -> None:
        if not self._can_close():
            return
        self._shutdown_dialog()
        super().done(result)

    def closeEvent(self, event: QEvent) -> None:
        if not self._can_close():
            event.ignore()
            return
        self._shutdown_dialog()
        super().closeEvent(event)


class GalleryAgreementDialog(_GalleryBaseDialog):
    """Concise Gallery User Agreement viewer dialog."""

    def __init__(self, parent: QWidget | None = None, *, theme: str = "dark"):
        super().__init__(parent)
        self._init_shell("gallery_agreement_dialog", "galleryAgreementDialog", t_gallery("gallery_agreement_title"), theme, size=(520, 340))
        root = make_vbox(self, margins=SPACE["md"], spacing=SPACE["sm"])
        root.addWidget(_lbl(t_gallery("gallery_agreement_title"), text_role="heading"))
        body = QPlainTextEdit()
        _set_cid(body, "gallery_agreement_text")
        body.setReadOnly(True)
        body.setPlainText(t_gallery("gallery_agreement_body"))
        root.addWidget(body, 1)
        row, _ = button_bar([(t_gallery("gallery_btn_close"), self.accept, {"control_id": "btn_gallery_agreement_close", "object_name": "btn_gallery_agreement_close"})])
        root.addLayout(row)


class ReportContentDialog(_GalleryBaseDialog):
    """Structured content report dialog using canonical English reason keys."""

    def __init__(self, parent: QWidget | None = None, *, theme: str = "dark", report_reasons: Sequence[Any] | None = None):
        super().__init__(parent)
        self._init_shell("gallery_report_dialog", "galleryReportDialog", t_gallery("gallery_report_dialog_title"), theme, size=(420, 260))
        root = make_vbox(self, margins=SPACE["md"], spacing=SPACE["sm"])
        root.addWidget(QLabel(t_gallery("gallery_report_reason_label")))
        self.reason_combo = QComboBox()
        _set_cid(self.reason_combo, "gallery_report_reason_combo")
        specs = _build_catalog_specs(
            report_reasons if report_reasons else REPORT_REASON_KEYS,
            current_ui_language(), translate_report_reason, "gallery_report_reason_",
        ) or [(k, translate_report_reason(k)) for k in REPORT_REASON_KEYS]
        for key, label in specs:
            self.reason_combo.addItem(label, key)
        root.addWidget(self.reason_combo)

        self.detail_edit = QPlainTextEdit()
        _set_cid(self.detail_edit, "gallery_report_detail_input")
        self.detail_edit.setPlaceholderText(t_gallery("gallery_report_detail_placeholder"))
        self.detail_edit.setMaximumHeight(96)
        root.addWidget(self.detail_edit)

        row, btns = button_bar([
            (t_gallery("gallery_btn_cancel"), self.reject, {"control_id": "btn_gallery_report_cancel", "object_name": "btn_gallery_report_cancel"}),
            (t_gallery("gallery_report_submit"), self.accept, {"control_id": "btn_gallery_report_submit", "object_name": "btn_gallery_report_submit"}),
        ])
        btns[1].setProperty("primary", True)
        root.addLayout(row)

    @property
    def selected_reason(self) -> str:
        return str(self.reason_combo.currentData() or "other")

    @property
    def detail_text(self) -> str:
        return self.detail_edit.toPlainText().strip()


class UploadPromptDialog(_GalleryBaseDialog):
    """Lightweight post-fusion prompt offering one-click upload to Gallery."""

    upload_requested = pyqtSignal()

    def __init__(self, parent: QWidget | None = None, *, preview_source: Any = None, theme: str = "dark"):
        super().__init__(parent)
        self._init_shell("upload_prompt_dialog", "uploadPromptDialog", t_gallery("gallery_upload_prompt_title"), theme, min_width=400, delete_on_close=True)
        self.wants_upload, self._runner, self._preview_source = False, _DialogTaskRunner(self, None), preview_source

        root = make_vbox(self, margins=(SPACE["lg"], SPACE["md"], SPACE["lg"], SPACE["md"]), spacing=SPACE["sm"])
        root.addWidget(_lbl(t_gallery("gallery_upload_prompt_title"), word_wrap=True, text_role="heading"))
        self.preview_label: QLabel | None = None
        if preview_source is not None:
            preview = _lbl(cid="upload_prompt_preview", align=Qt.AlignmentFlag.AlignCenter, visible=False)
            self.preview_label = preview
            root.addWidget(preview)
            if isinstance(preview_source, QPixmap):
                pix = _pixmap_from_any(preview_source, size=QSize(340, 200))
                if not pix.isNull():
                    preview.setPixmap(pix)
                    preview.show()
                self._preview_source = None
            else:
                src_ref = preview_source

                def _apply_preview(img: Any) -> None:
                    self._preview_source = None
                    if isinstance(img, QImage) and not img.isNull() and is_qobject_alive(preview):
                        preview.setPixmap(QPixmap.fromImage(img))
                        preview.show()

                self._runner.submit(
                    lambda: _image_from_any(src_ref, size=QSize(340, 200)), key="upload_prompt_preview",
                    on_success=_apply_preview, on_error=lambda _exc: setattr(self, "_preview_source", None),
                )

        root.addWidget(_lbl(t_gallery("gallery_upload_prompt_body"), object_name="mutedLabel", word_wrap=True))
        self.dismiss_btn = _btn(t_gallery("gallery_upload_prompt_dismiss"), self.reject, cid="btn_upload_prompt_dismiss", auto_default=None)
        self.upload_btn = _btn(t_gallery("gallery_upload_prompt_upload"), self._on_upload_clicked, cid="btn_upload_prompt_accept", primary=True, auto_default=None)
        btns = make_hbox(margins=0, spacing=SPACE["sm"])
        btns.addStretch()
        btns.addWidget(self.dismiss_btn)
        btns.addWidget(self.upload_btn)
        root.addLayout(btns)

    def _on_shutdown(self) -> None:
        self._preview_source = None

    def _on_upload_clicked(self) -> None:
        self.wants_upload = True
        self.upload_requested.emit()
        self.accept()


class HonorCardDialog(_GalleryBaseDialog):
    """Champion celebration card for leaderboard winners; acknowledges on close."""

    acknowledged = pyqtSignal(str)

    def __init__(
        self, card: Any, *, on_acknowledge: Callable[[str], Any] | None = None, client: Any = None,
        media_fetcher: Callable[[str], bytes] | None = None, parent: QWidget | None = None, theme: str = "dark",
    ):
        super().__init__(parent)
        self._init_shell("honor_card_dialog", "honorCardDialog", t_gallery("gallery_honor_card_title"), theme, min_width=420)
        self.card, self.card_id = card, str(_get(card, "card_id", "") or _get(card, "id", ""))
        self._on_acknowledge, self._client, self._acked = on_acknowledge, client, False
        self._media_loader = _BoundedMediaLoader(self, fetcher=media_fetcher)

        author = str(_get(card, "author_nickname", "") or _get(card, "nickname", "") or "") or t_gallery("gallery_author_label")
        period_raw = str(_get(card, "period", "7d") or "7d")
        period_label = translate_period(period_raw) or period_raw
        rank = int(_get(card, "rank", 1) or 1)
        points = int(_get(card, "points_awarded", 0) or _get(card, "reward_points", 0) or _get(card, "points", 0) or 0)
        work_title = str(_get(card, "work_title", "") or "").strip()

        root = make_vbox(self, margins=(SPACE["lg"], SPACE["lg"], SPACE["lg"], SPACE["md"]), spacing=SPACE["sm"])
        frame, card_layout = make_card("honorCardFrame", margins=SPACE["lg"], spacing=SPACE["sm"])
        card_layout.addWidget(_lbl("🏆", align=Qt.AlignmentFlag.AlignCenter, text_role="trophy"))
        self.thumb_label = _bind_thumb_slot(self._media_loader, card, QSize(260, 140))
        card_layout.addWidget(self.thumb_label)
        self.congrats_label = _lbl(t_gallery("gallery_honor_card_congrats", author=author), cid="honor_card_congrats_label", align=Qt.AlignmentFlag.AlignCenter, word_wrap=True, text_role="honorHeading")
        self.rank_label = _lbl(t_gallery("gallery_honor_card_period_rank", rank=rank, period=period_label), cid="honor_card_rank_label", align=Qt.AlignmentFlag.AlignCenter, word_wrap=True)
        card_layout.addWidget(self.congrats_label)
        card_layout.addWidget(self.rank_label)
        if work_title:
            card_layout.addWidget(_lbl(f"“{work_title}”", object_name="mutedLabel", align=Qt.AlignmentFlag.AlignCenter))
        self.reward_label: QLabel | None = None
        if points > 0:
            self.reward_label = _lbl(t_gallery("gallery_honor_card_reward_points", points=points), cid="honor_card_reward_label", object_name="badgeOpenFocus", align=Qt.AlignmentFlag.AlignCenter)
            card_layout.addWidget(self.reward_label)
        root.addWidget(frame)

        btn_row = make_hbox(margins=0, spacing=SPACE["sm"])
        btn_row.addStretch()
        self.close_btn = _btn(t_gallery("gallery_honor_card_close"), self.accept, cid="btn_honor_card_close", primary=True, auto_default=None)
        btn_row.addWidget(self.close_btn)
        btn_row.addStretch()
        root.addLayout(btn_row)

    def _acknowledge_once(self) -> None:
        if self._acked:
            return
        self._acked = True
        if self._on_acknowledge is not None:
            try:
                self._on_acknowledge(self.card_id)
            except Exception as err:
                _logger.debug("Honor card acknowledge callback failed: %s", err)
        elif self._client is not None and hasattr(self._client, "ack_honor_card") and self.card_id:
            client, card_id = self._client, self.card_id
            threading.Thread(target=lambda: client.ack_honor_card(card_id) if hasattr(client, "ack_honor_card") else None, daemon=True).start()
        self.acknowledged.emit(self.card_id)

    def _on_shutdown(self) -> None:
        self._acknowledge_once()


class AuthorShowcaseDialog(_GalleryBaseDialog):
    """Displays another creator's showcase or a clean privacy-restricted empty state."""

    follow_changed = pyqtSignal(str, bool)
    work_selected = pyqtSignal(object)

    def __init__(
        self, author_id: str, *, author_name: str = "", client: Any = None,
        media_fetcher: Callable[[str], bytes] | None = None, initial_data: Mapping[str, Any] | None = None,
        current_user_id: str = "", parent: QWidget | None = None, theme: str = "dark",
    ):
        super().__init__(parent)
        self.author_id = str(author_id)
        self.author_name = author_name or t_gallery("gallery_author_label")
        self._client, self._current_user_id = client, str(current_user_id or "")
        self._viewer_following, self._privacy_restricted = False, False
        self._works: list[Any] = []
        self._next_cursor: str | None = None
        self._runner, self._media_loader = _DialogTaskRunner(self, client), _BoundedMediaLoader(self, fetcher=media_fetcher)

        self._init_shell("author_showcase_dialog", "authorShowcaseDialog", t_gallery("gallery_author_showcase_title", author=self.author_name), theme, size=(680, 520), delete_on_close=True)
        root = make_vbox(self, margins=SPACE["md"], spacing=SPACE["sm"])
        header_frame, header_row = make_card("galleryCard", QHBoxLayout, margins=(SPACE["md"], SPACE["sm"], SPACE["md"], SPACE["sm"]), spacing=SPACE["sm"])
        info_col = make_vbox(margins=0, spacing=2)
        self.name_label = _lbl(self.author_name, cid="author_name_label", text_role="heading")
        self.badges_label = _lbl("", object_name="mutedLabel", word_wrap=True)
        info_col.addWidget(self.name_label)
        info_col.addWidget(self.badges_label)
        header_row.addLayout(info_col, 1)
        self.follow_btn = _btn(t_gallery("gallery_author_follow"), self._toggle_follow, cid="author_follow_btn", primary=True, visible=not (self._current_user_id and self._current_user_id == self.author_id))
        header_row.addWidget(self.follow_btn)
        root.addWidget(header_frame)

        self.privacy_empty_label = _lbl(t_gallery("gallery_author_privacy_restricted"), cid="author_privacy_empty_state", object_name="authorPrivacyEmptyState", align=Qt.AlignmentFlag.AlignCenter, word_wrap=True, visible=False)
        root.addWidget(self.privacy_empty_label)
        self.works_scroll, self._works_host, self._works_grid = _scroll_panel(QGridLayout, spacing=SPACE["sm"])
        root.addWidget(self.works_scroll, 1)
        self.load_more_btn = _btn(t_gallery("gallery_load_more"), self.load_more_works, cid="author_load_more_btn", visible=False)
        root.addWidget(self.load_more_btn)

        bottom = make_hbox(margins=0, spacing=SPACE["sm"])
        self.status_label = _lbl("", object_name="mutedLabel")
        bottom.addWidget(self.status_label, 1)
        bottom.addWidget(_btn(t_gallery("gallery_btn_close"), self.accept, cid="btn_author_showcase_close"))
        root.addLayout(bottom)

        if initial_data is not None:
            self.apply_payload(initial_data)
        elif self._client is not None:
            self.load_author_works()

    @property
    def is_privacy_restricted(self) -> bool:
        return self._privacy_restricted

    @property
    def is_following(self) -> bool:
        return self._viewer_following

    def load_author_works(self, *, cursor: str | None = None, append: bool = False) -> None:
        if self._client is None or not hasattr(self._client, "get_user_works"):
            return

        def _fetch() -> Any:
            if cursor is not None:
                try:
                    return self._client.get_user_works(self.author_id, cursor=cursor)
                except TypeError:
                    return self._client.get_user_works(self.author_id)
            return self._client.get_user_works(self.author_id)

        def _on_error(exc: Exception) -> None:
            if _error_code_from_exc(exc) == "privacy_restricted":
                d = _error_details_from_exc(exc)
                self.apply_payload({"privacy_restricted": True, "profile": d.get("profile") or {}, "viewer_following": d.get("viewer_following", False), "items": []})
            elif not append:
                self.apply_payload({"items": []})

        self._runner.submit(_fetch, key="author_works", on_success=lambda p: self.apply_payload(p, append=append), on_error=_on_error)

    def load_more_works(self) -> None:
        if self._next_cursor:
            self.load_author_works(cursor=self._next_cursor, append=True)

    def apply_payload(self, payload: Any, *, append: bool = False) -> None:
        profile = _get(payload, "profile", None) or {}
        nickname = str(_get(profile, "nickname", "") or _get(payload, "nickname", "") or "")
        if nickname:
            self.author_name = nickname
            self.name_label.setText(nickname)
            self.setWindowTitle(t_gallery("gallery_author_showcase_title", author=nickname))
        badges = _get(profile, "badges", None) or _get(payload, "badges", ()) or ()
        if badges or not append:
            self.badges_label.setText(" · ".join(translate_badge(str(b)) for b in badges) if badges else "")

        following = _get(payload, "viewer_following", None)
        if following is None:
            following = _get(payload, "author_followed_by_me", None)
        if following is not None:
            self._viewer_following = bool(following)
            self._update_follow_button()

        self._privacy_restricted = bool(_get(payload, "privacy_restricted", False))
        if self._privacy_restricted:
            self._works, self._next_cursor = [], None
            self.load_more_btn.setVisible(False)
            self._clear_grid()
            self.works_scroll.setVisible(False)
            self.privacy_empty_label.setText(t_gallery("gallery_author_privacy_restricted"))
            self.privacy_empty_label.setVisible(True)
            return

        self.privacy_empty_label.setVisible(False)
        self.works_scroll.setVisible(True)
        items = _get(payload, "items", None)
        new_items = list((_get(payload, "works", ()) if items is None else items) or ())
        if append:
            _append_unique_works(self._works, new_items)
        else:
            self._works = new_items
        next_cur = _get(payload, "next_cursor", None)
        self._next_cursor = str(next_cur) if next_cur else None
        self.load_more_btn.setVisible(bool(self._next_cursor))
        self._render_works()

    def _update_follow_button(self) -> None:
        self.follow_btn.setText(t_gallery("gallery_author_unfollow" if self._viewer_following else "gallery_author_follow"))
        self.follow_btn.setProperty("primary", not self._viewer_following)
        self.follow_btn.style().unpolish(self.follow_btn)
        self.follow_btn.style().polish(self.follow_btn)

    def _toggle_follow(self) -> None:
        prev, target = self._viewer_following, not self._viewer_following
        self._viewer_following = target
        self._update_follow_button()
        if self._client is None:
            self.follow_changed.emit(self.author_id, target)
            return

        def _rollback(exc: Exception) -> None:
            self._viewer_following = prev
            self._update_follow_button()
            self.status_label.setText(translate_error(_error_code_from_exc(exc)))

        _submit_action_toggle(
            self._runner, self._client, self.author_id, target, true_method="follow_user", false_method="unfollow_user",
            key="author_follow", on_success=lambda _res: self.follow_changed.emit(self.author_id, target), on_rollback=_rollback,
        )

    def _clear_grid(self) -> None:
        _clear_layout(self._works_grid)

    def _render_works(self) -> None:
        self._clear_grid()
        if not self._works:
            self._works_grid.addWidget(_lbl(t_gallery("gallery_author_works_empty"), object_name="mutedLabel", align=Qt.AlignmentFlag.AlignCenter), 0, 0, 1, 2)
            return
        for idx, work in enumerate(self._works):
            card, col_lay = make_card("galleryCard", QVBoxLayout, margins=SPACE["sm"], spacing=SPACE["xs"])
            col_lay.addWidget(_bind_thumb_slot(self._media_loader, work, QSize(240, 130)))
            col_lay.addWidget(_btn(_work_title(work), lambda _=False, w=work: self.work_selected.emit(w), flat=True))
            likes = int(_get(work, "likes_count", 0) or _get(work, "like_count", 0) or 0)
            col_lay.addWidget(_lbl(t_gallery("gallery_leaderboard_likes", count=likes), object_name="mutedLabel"))
            self._works_grid.addWidget(card, idx // 2, idx % 2)


class BoostWorkDialog(_GalleryBaseDialog):
    """Lightweight dialog to purchase optional fusion-showcase exposure impressions."""

    boost_completed = pyqtSignal(str, int, object)
    account_center_requested = pyqtSignal()

    def __init__(
        self, work: Any, *, client: Any = None, state_store: Any = None, packages: Sequence[Any] | None = None,
        points_balance: int | None = None, parent: QWidget | None = None, theme: str = "dark",
    ):
        super().__init__(parent)
        self.work, self.work_id = work, _work_id(work)
        self._client, self._state_store, self._points_balance = client, state_store, points_balance
        self._packages = _normalize_boost_packages(packages)
        self._remaining = int(_get(work, "showcase_impressions_remaining", 0) or 0)
        self._selected_package = next((p for p in self._packages if p.recommended), self._packages[0])
        self._submitting = False
        cfg = getattr(state_store, "config", None) if state_store is not None else None
        raw_be = _get(cfg, "boost_enabled", True) if cfg is not None else True
        self._boost_enabled = bool(raw_be) if isinstance(raw_be, bool) else True
        self._runner = _DialogTaskRunner(self, client)

        self._init_shell("boost_work_dialog", "boostWorkDialog", t_gallery("gallery_boost_dialog_title"), theme, min_width=460, delete_on_close=True)
        root = make_vbox(self, margins=(SPACE["lg"], SPACE["lg"], SPACE["lg"], SPACE["md"]), spacing=SPACE["sm"])
        root.addWidget(_lbl(t_gallery("gallery_boost_dialog_title"), text_role="heading"))
        root.addWidget(_lbl(t_gallery("gallery_boost_dialog_subtitle", title=_work_title(work)), object_name="mutedLabel", word_wrap=True))

        meta_row = make_hbox(margins=0, spacing=SPACE["sm"])
        self.balance_label = _lbl("", cid="boost_dialog_balance_label", object_name="badgeOpenFocus")
        self.remaining_label = _lbl("", cid="boost_dialog_remaining_label", object_name="badgeSource")
        self.top_up_btn = _btn(t_gallery("gallery_hub_top_up_btn"), self.account_center_requested.emit, cid="boost_dialog_top_up_btn", flat=True, pointer=True)
        meta_row.addWidget(self.balance_label)
        meta_row.addWidget(self.remaining_label)
        meta_row.addStretch()
        meta_row.addWidget(self.top_up_btn)
        root.addLayout(meta_row)

        tiers_row = make_hbox(margins=0, spacing=SPACE["sm"])
        self.tier_buttons: dict[str, QPushButton] = {}
        _build_boost_tier_buttons(tiers_row, self._packages, self._selected_package.package_id, "gallery_boost_tier", self.select_package, self.tier_buttons)
        root.addLayout(tiers_row)

        self.insufficient_label = _lbl(t_gallery("gallery_publish_insufficient_points"), cid="boost_dialog_insufficient_label", object_name="publishCostWarn", word_wrap=True, visible=False)
        self.status_label = _lbl("", cid="boost_dialog_status_label", object_name="mutedLabel", word_wrap=True)
        root.addWidget(self.insufficient_label)
        root.addWidget(self.status_label)

        buttons = make_hbox(margins=0, spacing=SPACE["sm"])
        buttons.addStretch()
        self.cancel_btn = _btn(t_gallery("gallery_btn_cancel"), self.reject, cid="btn_boost_cancel")
        self.confirm_btn = _btn("", self._submit_boost, cid="btn_boost_confirm", primary=True)
        buttons.addWidget(self.cancel_btn)
        buttons.addWidget(self.confirm_btn)
        root.addLayout(buttons)

        self._refresh_ui()
        cfg_sig = getattr(self._state_store, "config_changed", None) if self._state_store is not None else None
        if cfg_sig is not None and hasattr(cfg_sig, "connect"):
            cfg_sig.connect(self._on_store_config_changed)

    @property
    def selected_package(self) -> BoostPackage:
        return self._selected_package

    def _on_shutdown(self) -> None:
        if self._state_store is not None:
            safe_disconnect(getattr(self._state_store, "config_changed", None), self._on_store_config_changed)

    def _on_store_config_changed(self, cfg: Any) -> None:
        if cfg is not None:
            raw_be = _get(cfg, "boost_enabled", True)
            self.set_boost_enabled(bool(raw_be) if isinstance(raw_be, bool) else True)

    def set_boost_enabled(self, enabled: bool) -> None:
        self._boost_enabled = bool(enabled)
        if not self._boost_enabled:
            if is_qobject_alive(self.status_label):
                self.status_label.setText(t_gallery("gallery_boost_unavailable"))
            self._refresh_ui()
            if self.isVisible():
                self.reject()
        else:
            self._refresh_ui()

    def select_package(self, pkg: BoostPackage) -> None:
        self._selected_package = pkg
        for pid, btn in self.tier_buttons.items():
            btn.setChecked(pid == pkg.package_id)
        self._refresh_ui()

    def _refresh_ui(self) -> None:
        bal = self._points_balance
        self.balance_label.setText(t_gallery("gallery_hub_points_badge", points=bal if bal is not None else "—"))
        self.remaining_label.setVisible(self._remaining > 0)
        if self._remaining > 0:
            self.remaining_label.setText(t_gallery("gallery_boost_remaining", count=self._remaining))
        self.confirm_btn.setText(t_gallery("gallery_boost_confirm", points=self._selected_package.points))
        insufficient = bal is not None and bal < self._selected_package.points
        self.insufficient_label.setVisible(insufficient)
        self.confirm_btn.setEnabled(self._boost_enabled and not self._submitting and not insufficient)

    def _submit_boost(self) -> None:
        if self._submitting:
            return
        if self._state_store is not None:
            cfg = getattr(self._state_store, "config", None)
            if cfg is not None and _get(cfg, "boost_enabled", True) is False:
                self._boost_enabled = False
        if not self._boost_enabled or self._client is None or not hasattr(self._client, "boost_work"):
            self.status_label.setText(t_gallery("gallery_boost_unavailable"))
            self._refresh_ui()
            return

        pkg = self._selected_package
        self._submitting = True
        self._refresh_ui()

        def _on_success(resp: Any) -> None:
            new_rem = int(_get(resp, "showcase_impressions_remaining", self._remaining + pkg.impressions) or (self._remaining + pkg.impressions))
            new_bal = _get(resp, "points_balance", None)
            if new_bal is None and self._points_balance is not None:
                new_bal = max(0, self._points_balance - pkg.points)
            self._remaining = new_rem
            if new_bal is not None:
                self._points_balance = int(new_bal)
            if self._state_store is not None:
                updater = getattr(self._state_store, "apply_work_boost_local", None)
                if callable(updater):
                    updater(self.work_id, showcase_impressions_remaining=new_rem, impressions_added=pkg.impressions, points_balance=self._points_balance)
                refresh = getattr(self._state_store, "refresh_account_after_points_change", None)
                if callable(refresh):
                    refresh()
            self.status_label.setText(t_gallery("gallery_boost_success", impressions=pkg.impressions))
            self.boost_completed.emit(self.work_id, new_rem, self._points_balance)
            self._refresh_ui()

        def _on_error(exc: Exception) -> None:
            code = _error_code_from_exc(exc)
            self.status_label.setText(t_gallery("gallery_boost_unavailable") if code in ("boost_unavailable", "not_found") else translate_error(code))

        def _on_finally() -> None:
            self._submitting = False
            if is_qobject_alive(self):
                self._refresh_ui()

        self._runner.submit(
            lambda: self._client.boost_work(self.work_id, package_id=pkg.package_id, impressions=pkg.impressions, points=pkg.points),
            key="boost_work", on_success=_on_success, on_error=_on_error, on_finally=_on_finally,
        )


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


class GalleryHubDialog(_GalleryBaseDialog):
    """Standalone OpenFocus Community Square & Gallery Hub (100% non-blocking GUI).

    Modern Xiaohongshu-style discovery shell with left navigation rail + 4 tabs:
      0. Discover / Community Square (search, category chips, rounded-card feed, pagination)
      1. Leaderboard (UTC 7d/1m/6m/1y/3y/5y ranking & reward tier info)
      2. Publish Work (free 0-pt community publish, optional paid fusion-showcase boost,
         10-image batch cap, top-left watermark default OFF, per-row EXIF preservation)
      3. My Showcase (own works, stats, boost exposure, inline Allow Download toggle, delete)
    """

    download_work_requested = pyqtSignal(object)
    work_published = pyqtSignal(object)
    publication_finished = pyqtSignal()
    account_center_requested = pyqtSignal()
    downloads_folder_requested = pyqtSignal()

    def __init__(
        self, *, client: Any = None, state_store: Any = None, media_helper: Any = None,
        media_fetcher: Callable[[str], bytes] | None = None, disk_cache: Any = None,
        parent: QWidget | None = None, theme: str = "dark", initial_tab: int = 0,
        prefill_images: Sequence[Any] | None = None, prefill_openfocus_badge: bool = False,
    ):
        super().__init__(parent)
        self._client, self._state_store = client, state_store
        self._media_helper, self._media_fetcher = media_helper, media_fetcher
        self._danmaku_translation_mode: str | None = None
        self._did_initial_refresh = False
        self._runner = _DialogTaskRunner(self, client)
        self._media_loader = _BoundedMediaLoader(self, fetcher=media_fetcher, disk_cache=disk_cache)

        self._active_tag: str | None = None
        self._active_sort, self._active_search, self._active_period = "latest", "", "7d"
        self._square_works: list[Any] = []
        self._square_next_cursor: str | None = None
        self._square_feed_generation = 0
        self._leaderboard_works: list[Any] = []
        self._my_works: list[Any] = []
        self._my_work_checkboxes: dict[str, QCheckBox] = {}
        self._my_work_boost_buttons: dict[str, QPushButton] = {}
        self._publish_queue: list[PublishQueueItem] = []
        self._publishing = False
        self._cached_profile: Any = {}
        self._selected_publish_boost: BoostPackage | None = None
        self._watermark_preview_has_overlay, self._watermark_preview_rendered_text = False, ""
        self._watermark_debounce_timer = self._single_shot(100, self._update_watermark_preview)
        self._search_debounce_timer = self._single_shot(200, self._apply_search_query)

        self._init_shell("gallery_hub_dialog", "galleryHubDialog", t_gallery("gallery_hub_title"), theme, size=(1080, 720))
        root = make_hbox(self, margins=0, spacing=0)
        self._nav_rail = self._build_nav_rail()
        root.addWidget(self._nav_rail)
        content_host = QWidget()
        content_lay = make_vbox(content_host, margins=SPACE["md"], spacing=0)
        self.tabs = QTabWidget()
        _set_cid(self.tabs, "gallery_hub_tabs", object_name="galleryHubTabs")
        self.tabs.setDocumentMode(True)
        self.tabs.tabBar().hide()
        content_lay.addWidget(self.tabs, 1)
        root.addWidget(content_host, 1)

        self._square_tab, self._leaderboard_tab = self._build_square_tab(), self._build_leaderboard_tab()
        self._publish_tab, self._my_showcase_tab = self._build_publish_tab(), self._build_my_showcase_tab()
        for widget, key in (
            (self._square_tab, "gallery_tab_square"), (self._leaderboard_tab, "gallery_tab_leaderboard"),
            (self._publish_tab, "gallery_tab_publish"), (self._my_showcase_tab, "gallery_tab_my_showcase"),
        ):
            self.tabs.addTab(widget, t_gallery(key))
        self.tabs.currentChanged.connect(self._on_tab_changed)

        self._toggle_store_signals(True)
        trans.languageChanged.connect(self._retranslate_billing)
        self._retranslate_billing()
        if prefill_images:
            self.add_publish_files(prefill_images, openfocus_badge=prefill_openfocus_badge)
            if prefill_openfocus_badge:
                self.openfocus_badge_check.setChecked(True)
        if 0 <= initial_tab < self.tabs.count():
            self.tabs.setCurrentIndex(initial_tab)
        self._sync_nav_selection(self.tabs.currentIndex())

    def _single_shot(self, ms: int, slot: Callable[[], None]) -> QTimer:
        t = QTimer(self)
        t.setSingleShot(True)
        t.setInterval(ms)
        t.timeout.connect(slot)
        return t

    def _build_nav_rail(self) -> QFrame:
        rail, lay = make_card("hubNavRail", QVBoxLayout, margins=(SPACE["md"], SPACE["lg"], SPACE["md"], SPACE["md"]), spacing=SPACE["xs"])
        _set_cid(rail, "gallery_hub_nav_rail", object_name="hubNavRail")
        rail.setFixedWidth(212)
        lay.addWidget(_lbl("OpenFocus", object_name="hubBrandTitle"))
        self._nav_subtitle = _lbl(t_gallery("gallery_tab_square"), object_name="hubBrandSubtitle")
        lay.addWidget(self._nav_subtitle)
        lay.addSpacing(SPACE["md"])

        self.nav_buttons: dict[int, QPushButton] = {}
        for tab_idx, cid, glyph, i18n_key in (
            (0, "gallery_nav_square", "✦", "gallery_nav_discover"),
            (2, "gallery_nav_publish", "＋", "gallery_tab_publish"),
            (1, "gallery_nav_leaderboard", "★", "gallery_tab_leaderboard"),
            (3, "gallery_nav_my_showcase", "◈", "gallery_tab_my_showcase"),
        ):
            btn = _btn(f" {glyph}   {t_gallery(i18n_key)}", lambda _=False, idx=tab_idx: self.tabs.setCurrentIndex(idx), cid=cid, checkable=True, pointer=True, props={"navItem": True})
            lay.addWidget(btn)
            self.nav_buttons[tab_idx] = btn

        lay.addSpacing(SPACE["sm"])
        divider = QFrame()
        divider.setObjectName("hubNavDivider")
        divider.setFrameShape(QFrame.Shape.HLine)
        lay.addWidget(divider)
        lay.addSpacing(SPACE["sm"])

        self.nav_downloads_btn = _btn(f" ↓   {t_gallery('gallery_nav_downloads')}", self.downloads_folder_requested.emit, cid="gallery_nav_downloads", pointer=True, props={"navItem": True})
        self.nav_account_btn = _btn(f" ○   {t_gallery('gallery_nav_account')}", self.account_center_requested.emit, cid="gallery_nav_account", pointer=True, props={"navItem": True})
        lay.addWidget(self.nav_downloads_btn)
        lay.addWidget(self.nav_account_btn)
        lay.addStretch(1)

        points_card, card_lay = make_card("hubPointsCard", QVBoxLayout, margins=SPACE["sm"], spacing=SPACE["xs"])
        self.hub_points_badge = _lbl("", cid="gallery_hub_points_badge", object_name="badgeOpenFocus", align=Qt.AlignmentFlag.AlignCenter)
        self.hub_points_badge.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.hub_top_up_btn = _btn("", self.account_center_requested.emit, cid="gallery_hub_top_up_btn", flat=True, pointer=True)
        card_lay.addWidget(self.hub_points_badge)
        card_lay.addWidget(self.hub_top_up_btn)
        lay.addWidget(points_card)
        return rail

    def _sync_nav_selection(self, index: int) -> None:
        for tab_idx, btn in self.nav_buttons.items():
            btn.setChecked(tab_idx == index)

    @property
    def is_publishing(self) -> bool:
        return self._publishing

    def _can_close(self) -> bool:
        return not self._publishing

    def _on_shutdown(self) -> None:
        self._watermark_debounce_timer.stop()
        self._search_debounce_timer.stop()
        safe_disconnect(trans.languageChanged, self._retranslate_billing)
        self._toggle_store_signals(False)

    def _on_theme_applied(self, theme: str) -> None:
        for cls in (_RoundedCoverButton, _AuthorAvatarDot):
            for w in self.findChildren(cls):
                if is_qobject_alive(w):
                    w.set_theme(theme)
        for child in self.findChildren((WorkDetailDialog, AuthorShowcaseDialog, BoostWorkDialog)):
            if is_qobject_alive(child):
                child.apply_theme(theme)
        if not self._publish_queue:
            self._update_watermark_preview()

    def _toggle_store_signals(self, connect: bool) -> None:
        if self._state_store is None:
            return
        for sig_name, slot in (("profile_changed", self._on_store_profile_changed), ("config_changed", self._on_store_config_changed)):
            sig = getattr(self._state_store, sig_name, None)
            if connect and sig is not None and hasattr(sig, "connect"):
                sig.connect(slot)
            elif not connect:
                safe_disconnect(sig, slot)

    def _on_store_profile_changed(self, profile: Any) -> None:
        self._cached_profile = profile or {}
        self._refresh_points_summary()

    def _on_store_config_changed(self, cfg: Any) -> None:
        if cfg is None:
            return
        tag_reset = self._rebuild_tag_chips()
        self._rebuild_announcements()
        self._rebuild_publish_boost_tiers()
        self._sync_boost_visibility()
        self._refresh_points_summary()
        self.lb_reward_banner.setText(self._leaderboard_reward_text(self._active_period))
        if tag_reset:
            self.refresh_square()

    def _is_boost_enabled(self) -> bool:
        raw = _get(self._get_config(), "boost_enabled", True)
        return bool(raw) if isinstance(raw, bool) else True

    def _sync_boost_visibility(self) -> None:
        enabled = self._is_boost_enabled()
        if hasattr(self, "publish_boost_card") and is_qobject_alive(self.publish_boost_card):
            self.publish_boost_card.setVisible(enabled)
        if not enabled and hasattr(self, "boost_enable_check") and is_qobject_alive(self.boost_enable_check):
            with block_signals(self.boost_enable_check):
                self.boost_enable_check.setChecked(False)
            if hasattr(self, "_publish_boost_tiers_host") and is_qobject_alive(self._publish_boost_tiers_host):
                self._publish_boost_tiers_host.setVisible(False)
        for btn in list(self._my_work_boost_buttons.values()):
            if is_qobject_alive(btn):
                btn.setVisible(enabled)
        for child in self.findChildren((WorkDetailDialog, BoostWorkDialog)):
            if is_qobject_alive(child):
                child.set_boost_enabled(enabled)

    def _get_boost_packages(self) -> list[BoostPackage]:
        return _normalize_boost_packages(_get(self._get_config(), "boost_packages", None))

    def _on_tab_changed(self, index: int) -> None:
        self._sync_nav_selection(index)
        self._refresh_current_tab()

    def showEvent(self, event: QEvent) -> None:
        super().showEvent(event)
        if not self._did_initial_refresh:
            self._did_initial_refresh = True
            self.refresh_silently()

    def refresh_silently(self) -> None:
        """Silently refresh profile/points and active tab off the GUI thread."""
        if self._state_store is not None and hasattr(self._state_store, "refresh_account_silently"):
            try:
                self._state_store.refresh_account_silently()
            except Exception as err:
                _logger.debug("refresh_account_silently failed: %s", err)
        elif self._client is not None and hasattr(self._client, "get_me"):
            self._runner.submit(self._client.get_me, key="hub_get_me", on_success=self._on_store_profile_changed)
        self._refresh_current_tab()

    def _refresh_current_tab(self) -> None:
        fn = {0: self.refresh_square, 1: self.refresh_leaderboard, 3: self.refresh_my_showcase}.get(self.tabs.currentIndex())
        if fn is not None:
            fn()

    def _current_nickname(self) -> str:
        return str(_get(self._get_profile(), "nickname", "") or "").strip()

    def _current_user_id(self) -> str:
        p = self._get_profile()
        return str(_get(p, "user_id", "") or _get(p, "id", "") or "").strip()

    def _get_profile(self) -> Any:
        if self._state_store is not None:
            for attr in ("profile", "account_profile"):
                val = getattr(self._state_store, attr, None)
                if val is not None:
                    return val
        return self._cached_profile

    def _get_config(self) -> Any:
        cfg = getattr(self._state_store, "config", None) if self._state_store is not None else None
        return cfg if cfg is not None else {}

    def _build_square_tab(self) -> QWidget:
        tab = QWidget()
        _set_cid(tab, "gallery_tab_square", object_name="galleryTabSquare")
        layout = make_vbox(tab, margins=(SPACE["xs"], 0, SPACE["xs"], 0), spacing=SPACE["sm"])
        top_row = make_hbox(margins=0, spacing=SPACE["sm"])
        self.search_input = _line_edit(
            "gallery_square_search_input", object_name="squareSearchInput",
            placeholder=t_gallery("gallery_search_placeholder"), clear_btn=True,
            on_changed=lambda _t: self._search_debounce_timer.start(), on_return=self._apply_search_query,
        )
        self.sort_combo = QComboBox()
        _set_cid(self.sort_combo, "gallery_sort_combo")
        for key in ("latest", "popular", "recommended"):
            self.sort_combo.addItem(t_gallery(f"gallery_sort_{key}"), key)
        self.sort_combo.currentIndexChanged.connect(self._on_sort_changed)
        self.square_refresh_btn = _btn(t_gallery("gallery_btn_refresh"), self.refresh_square, cid="gallery_square_refresh", pointer=True)
        top_row.addWidget(self.search_input, 1)
        top_row.addWidget(self.sort_combo)
        top_row.addWidget(self.square_refresh_btn)
        layout.addLayout(top_row)

        chip_scroll, _chip_host, self._chip_row = _scroll_panel(QHBoxLayout, margins=(0, 2, 0, 2), spacing=SPACE["sm"])
        chip_scroll.setFixedHeight(42)
        chip_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        chip_scroll.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.tag_chips: dict[str | None, QPushButton] = {}
        self._rebuild_tag_chips()
        layout.addWidget(chip_scroll)

        self.announcements_container = QWidget()
        _set_cid(self.announcements_container, "gallery_square_announcements")
        self._announcements_layout = make_vbox(self.announcements_container, margins=0, spacing=SPACE["xs"])
        self.announcements_container.setVisible(False)
        layout.addWidget(self.announcements_container)
        self._rebuild_announcements()

        self.square_scroll, self._square_grid_host, self._square_grid = _scroll_panel(
            QGridLayout, host_cid="gallery_square_grid", margins=(0, SPACE["xs"], SPACE["xs"], SPACE["md"])
        )
        self._square_grid.setHorizontalSpacing(SPACE["md"])
        self._square_grid.setVerticalSpacing(SPACE["md"])
        for col in range(3):
            self._square_grid.setColumnStretch(col, 1)
        layout.addWidget(self.square_scroll, 1)
        self.load_more_btn = _btn(t_gallery("gallery_load_more"), self.load_more_square, cid="gallery_square_load_more", pointer=True, visible=False)
        layout.addWidget(self.load_more_btn)
        return tab

    def _rebuild_tag_chips(self) -> bool:
        if not hasattr(self, "_chip_row"):
            return False
        prev_tag = self._active_tag
        _clear_layout(self._chip_row)
        self.tag_chips.clear()
        cfg, lang = self._get_config(), current_ui_language()
        raw_catalog = _get(cfg, "interest_catalog", None)
        catalog_map = dict(_build_catalog_specs(raw_catalog, lang, translate_tag, "gallery_tag_")) if isinstance(raw_catalog, Sequence) and not isinstance(raw_catalog, (str, bytes)) else {}
        raw_tags = _get(cfg, "ai_tag_keys", None)
        tag_specs: list[tuple[str, str]] = []
        if isinstance(raw_tags, Sequence) and not isinstance(raw_tags, (str, bytes)) and len(raw_tags) > 0:
            for key, default_lbl in _build_catalog_specs(raw_tags, lang, translate_tag, "gallery_tag_"):
                tag_specs.append((key, catalog_map.get(key, default_lbl)))
        elif catalog_map:
            tag_specs = list(catalog_map.items())
        else:
            tag_specs = [(k, translate_tag(k)) for k in AI_TAG_KEYS]

        if self._active_tag is not None and self._active_tag not in {k for k, _ in tag_specs}:
            self._active_tag = None

        specs: list[tuple[str | None, str, str]] = [(None, t_gallery("gallery_filter_all"), "gallery_tag_chip_all")]
        specs.extend((tk, label, f"gallery_tag_chip_{tk}") for tk, label in tag_specs)
        for tk, label, cid in specs:
            btn = _btn(label, lambda _=False, k=tk: self.select_tag_filter(k), cid=cid, checkable=True, checked=self._active_tag == tk, pointer=True, props={"chip": True})
            self._chip_row.addWidget(btn)
            self.tag_chips[tk] = btn
        self._chip_row.addStretch()
        return prev_tag is not None and self._active_tag is None

    def _rebuild_announcements(self) -> None:
        if not hasattr(self, "_announcements_layout"):
            return
        _clear_layout(self._announcements_layout)
        raw_anns = _get(self._get_config(), "announcements", None)
        if not isinstance(raw_anns, Sequence) or isinstance(raw_anns, (str, bytes)):
            self.announcements_container.setVisible(False)
            return
        lang, shown = current_ui_language(), 0
        for idx, ann in enumerate(raw_anns):
            ann_id, title_txt, body_txt, link_url = _resolve_announcement_parts(ann, lang)
            if not title_txt and not body_txt:
                continue
            cid_suffix = ann_id or str(idx)
            banner, b_row = make_card("announcementBanner", QHBoxLayout, margins=(SPACE["sm"], SPACE["xs"] + 2, SPACE["sm"], SPACE["xs"] + 2), spacing=SPACE["sm"])
            _set_cid(banner, f"gallery_announcement_{cid_suffix}", object_name="announcementBanner")
            text_col = make_vbox(margins=0, spacing=2)
            if title_txt:
                text_col.addWidget(_lbl(title_txt, object_name="announcementTitle", word_wrap=True))
            if body_txt:
                text_col.addWidget(_lbl(body_txt, object_name="announcementBody", word_wrap=True))
            b_row.addLayout(text_col, 1)
            if _is_safe_https_url(link_url) and (target_url := link_url.strip()):
                b_row.addWidget(_btn(t_gallery("gallery_btn_open"), lambda _=False, target=target_url: QDesktopServices.openUrl(QUrl(target)), cid=f"gallery_announcement_link_{cid_suffix}", flat=True, pointer=True))
            self._announcements_layout.addWidget(banner)
            shown += 1
        self.announcements_container.setVisible(shown > 0)

    def _apply_search_query(self) -> None:
        self._search_debounce_timer.stop()
        query = self.search_input.text().strip() if hasattr(self, "search_input") else ""
        if query == self._active_search:
            return
        self._active_search = query
        if self._client is not None and hasattr(self._client, "get_feed"):
            self.refresh_square()
        else:
            self._render_square_grid()

    def _matches_search(self, work: Any) -> bool:
        q = self._active_search.casefold()
        if not q:
            return True
        title = _work_title(work).casefold()
        if _is_ad_work(work):
            return q in title
        _, author_name, _ = _work_author(work)
        tags_text = " ".join(f"{tk} {translate_tag(tk)}" for tk in _work_tags(work)).casefold()
        return q in title or q in author_name.casefold() or q in tags_text

    def select_tag_filter(self, tag_key: str | None) -> None:
        self._active_tag = tag_key
        for key, btn in self.tag_chips.items():
            btn.setChecked(key == tag_key)
        self.refresh_square()

    def _on_sort_changed(self, _index: int) -> None:
        self._active_sort = str(self.sort_combo.currentData() or "latest")
        self.refresh_square()

    def _call_get_feed(self, *, cursor: str | None = None) -> Any:
        fn = self._client.get_feed
        kwargs: dict[str, Any] = {"tag": self._active_tag, "sort": self._active_sort, "source": "square"}
        if cursor is not None:
            kwargs["cursor"] = cursor
        if self._active_search:
            kwargs.update(_accepted_kwargs(fn, {"q": self._active_search}))
        return fn(**kwargs)

    def _apply_feed_page(self, gen: int, resp: Any, *, append: bool) -> None:
        if gen != self._square_feed_generation:
            return
        next_cur = _get(resp, "next_cursor", None) if isinstance(resp, Mapping) else None
        self._square_next_cursor = str(next_cur) if next_cur else None
        incoming = _parse_items(resp)
        if not append or not self._square_works:
            if is_qobject_alive(self.load_more_btn):
                self.load_more_btn.setEnabled(True)
            self.set_square_works(incoming)
            return
        visible_before = sum(1 for w in self._square_works if self._matches_search(w))
        added = _append_unique_works(self._square_works, incoming)
        for offset, work in enumerate(w for w in added if self._matches_search(w)):
            idx = visible_before + offset
            self._square_grid.addWidget(self._build_work_card(work), idx // 3, idx % 3, Qt.AlignmentFlag.AlignTop)
        self.load_more_btn.setVisible(bool(self._square_next_cursor))

    def refresh_square(self) -> None:
        self._square_feed_generation += 1
        gen = self._square_feed_generation
        if self._client is None or not hasattr(self._client, "get_feed"):
            self.set_square_works(self._square_works)
            return
        self._square_next_cursor = None
        if is_qobject_alive(self.load_more_btn):
            self.load_more_btn.setEnabled(False)
            self.load_more_btn.setVisible(False)

        def _on_err(_exc: Exception) -> None:
            if gen == self._square_feed_generation:
                self._square_next_cursor = None
                if is_qobject_alive(self.load_more_btn):
                    self.load_more_btn.setEnabled(True)
                self.set_square_works([])

        self._runner.submit(self._call_get_feed, key="square_feed", on_success=lambda r: self._apply_feed_page(gen, r, append=False), on_error=_on_err)

    def load_more_square(self) -> None:
        """Fetch next page using ``next_cursor`` off-thread and append works."""
        cursor = self._square_next_cursor
        if not cursor or self._client is None or not hasattr(self._client, "get_feed"):
            return
        gen = self._square_feed_generation
        self.load_more_btn.setEnabled(False)
        self._runner.submit(
            lambda: self._call_get_feed(cursor=cursor), key="square_feed_more",
            on_success=lambda r: self._apply_feed_page(gen, r, append=True),
            on_finally=lambda: self.load_more_btn.setEnabled(True) if (gen == self._square_feed_generation and is_qobject_alive(self.load_more_btn)) else None,
        )

    def set_square_works(self, works: Sequence[Any]) -> None:
        self._square_works = list(works)
        self._render_square_grid()

    def _render_square_grid(self) -> None:
        _clear_layout(self._square_grid)
        self.load_more_btn.setVisible(bool(self._square_next_cursor))
        visible = [w for w in self._square_works if self._matches_search(w)]
        if not visible:
            self._square_grid.addWidget(_lbl(t_gallery("gallery_empty_square"), object_name="mutedLabel", align=Qt.AlignmentFlag.AlignCenter), 0, 0, 1, 3)
            return
        for idx, work in enumerate(visible):
            self._square_grid.addWidget(self._build_work_card(work), idx // 3, idx % 3, Qt.AlignmentFlag.AlignTop)

    def _open_ad_target(self, work: Any) -> bool:
        target_url = str(_get(work, "target_url", "") or "").strip()
        return bool(QDesktopServices.openUrl(QUrl(target_url))) if _is_safe_https_url(target_url) else False

    def _build_work_card(self, work: Any) -> QFrame:
        wid, is_ad = _work_id(work), _is_ad_work(work)
        card, lay = make_card("discoveryCard", QVBoxLayout, margins=(0, 0, 0, SPACE["sm"]), spacing=SPACE["xs"])
        _set_cid(card, f"gallery_work_card_{wid}", object_name="discoveryCard")
        card.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)

        w_px, h_px = int(_get(work, "width", 0) or 0), int(_get(work, "height", 0) or 0)
        thumb_btn = _RoundedCoverButton(
            _work_title(work), theme=self._theme, aspect_ratio=(w_px / float(h_px)) if (w_px > 0 and h_px > 0) else None,
            source_badge="ad" if is_ad else _get(work, "source_badge", None),
            openfocus_badge=False if is_ad else bool(_get(work, "openfocus_badge", False)),
        )
        _set_cid(thumb_btn, f"gallery_work_thumb_{wid}")
        on_open = (lambda _=False, w=work: self._open_ad_target(w)) if is_ad else (lambda _=False, w=work: self.open_work_detail(w))
        thumb_btn.clicked.connect(on_open)
        lay.addWidget(thumb_btn)
        self._media_loader.load_for_work(work, size=QSize(340, 340), on_ready=lambda pix, b=thumb_btn: b.set_cover_pixmap(pix) if is_qobject_alive(b) else None)

        body = make_vbox(margins=(SPACE["sm"] + 2, SPACE["xs"], SPACE["sm"] + 2, 0), spacing=6)
        title_lbl = _lbl(_work_title(work), object_name="cardTitleLabel", word_wrap=True)
        title_lbl.setMaximumHeight(42)
        title_lbl.setCursor(Qt.CursorShape.PointingHandCursor)
        title_lbl.mousePressEvent = lambda _ev, fn=on_open: fn()
        body.addWidget(title_lbl)

        footer = make_hbox(margins=0, spacing=6)
        if is_ad:
            ad_badge = _lbl(t_gallery("gallery_ad_badge"), cid=f"gallery_work_ad_badge_{wid}", object_name="badgeAd")
            ad_badge.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
            footer.addWidget(ad_badge)
            footer.addStretch(1)
            body.addLayout(footer)
            lay.addLayout(body)
            return card

        author_id, author_name, _ = _work_author(work)
        footer.addWidget(_AuthorAvatarDot(author_name, theme=self._theme))
        author_btn = _btn(author_name, lambda _=False, aid=author_id, aname=author_name: self.open_author_showcase(aid, aname), flat=True, pointer=True, props={"cardAuthor": True})
        author_btn.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        footer.addWidget(author_btn, 1)

        state = [_work_liked(work), int(_get(work, "likes_count", 0) or _get(work, "like_count", 0) or 0)]
        like_btn = _btn("", cid=f"gallery_work_like_{wid}", pointer=True, props={"likeChip": True})
        like_btn.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)

        def _paint_like() -> None:
            like_btn.setText(f"{'♥' if state[0] else '♡'} {state[1]}")
            like_btn.setProperty("liked", state[0])
            like_btn.style().unpolish(like_btn)
            like_btn.style().polish(like_btn)

        def _toggle_card_like() -> None:
            prev_liked, prev_cnt = state[0], state[1]
            next_liked = not prev_liked
            state[0], state[1] = next_liked, max(0, prev_cnt + (1 if next_liked else -1))
            if isinstance(work, dict):
                work["viewer_liked"], work["likes_count"] = next_liked, state[1]
            _paint_like()
            if self._client is None:
                return

            def _rollback(_exc: Exception) -> None:
                state[0], state[1] = prev_liked, prev_cnt
                if isinstance(work, dict):
                    work["viewer_liked"], work["likes_count"] = prev_liked, prev_cnt
                if is_qobject_alive(like_btn):
                    _paint_like()

            _submit_action_toggle(self._runner, self._client, wid, next_liked, true_method="like_work", false_method="unlike_work", key=f"card_like_{wid}", on_rollback=_rollback)

        _paint_like()
        like_btn.clicked.connect(_toggle_card_like)
        footer.addWidget(like_btn)
        body.addLayout(footer)
        lay.addLayout(body)
        return card

    def set_danmaku_translation_mode(self, mode: str) -> None:
        self._danmaku_translation_mode = mode
        for dialog in self.findChildren(WorkDetailDialog):
            if dialog.isVisible():
                dialog.set_danmaku_translation_mode(mode)

    def open_work_detail(self, work: Any) -> WorkDetailDialog | None:
        if _is_ad_work(work):
            self._open_ad_target(work)
            return None
        dlg = WorkDetailDialog(
            work, client=self._client, state_store=self._state_store, media_fetcher=self._media_fetcher,
            current_user_id=self._current_user_id(), points_balance=self._current_points_balance(),
            boost_packages=self._get_boost_packages(), boost_enabled=self._is_boost_enabled(),
            parent=self, theme=self._theme, translation_mode=self._danmaku_translation_mode,
        )
        dlg.author_clicked.connect(self.open_author_showcase)
        dlg.download_requested.connect(self.download_work_requested.emit)
        dlg.account_center_requested.connect(self.account_center_requested.emit)
        dlg.work_boosted.connect(self._on_work_boosted_from_dialog)
        dlg.show()
        return dlg

    def open_work_by_id(self, work_id: str) -> WorkDetailDialog | None:
        """Open work detail by ID (fetches off-thread if not yet loaded locally)."""
        if str(work_id or "").startswith("ad_"):
            for work in self._square_works:
                if _work_id(work) == work_id:
                    self._open_ad_target(work)
                    break
            return None
        for collection in (self._square_works, self._leaderboard_works, self._my_works):
            for work in collection:
                if _work_id(work) == work_id:
                    return self.open_work_detail(work)
        if self._client is not None and hasattr(self._client, "get_work"):
            self._runner.submit(
                lambda: self._client.get_work(work_id), key="open_work_by_id",
                on_success=lambda r: self.open_work_detail(_get(r, "work", r) if isinstance(r, Mapping) else r) if r is not None else None,
            )
        return None

    def open_author_showcase(
        self, author_id: str, author_name: str = "", *, initial_data: Mapping[str, Any] | None = None,
    ) -> AuthorShowcaseDialog:
        dlg = AuthorShowcaseDialog(
            author_id, author_name=author_name, client=self._client, media_fetcher=self._media_fetcher,
            initial_data=initial_data, current_user_id=self._current_user_id(), parent=self, theme=self._theme,
        )
        dlg.work_selected.connect(self.open_work_detail)
        dlg.show()
        return dlg

    def _build_leaderboard_tab(self) -> QWidget:
        tab = QWidget()
        _set_cid(tab, "gallery_tab_leaderboard", object_name="galleryTabLeaderboard")
        layout = make_vbox(tab, margins=SPACE["sm"], spacing=SPACE["sm"])
        layout.addWidget(_lbl(t_gallery("gallery_leaderboard_title"), text_role="heading"))
        period_row = make_hbox(margins=0, spacing=SPACE["sm"])
        self.period_buttons: dict[str, QPushButton] = {}
        for period in LEADERBOARD_PERIOD_KEYS:
            btn = _btn(translate_period(period), lambda _=False, p=period: self.select_leaderboard_period(p), cid=f"gallery_lb_period_{period}", checkable=True, checked=period == self._active_period, props={"chip": True})
            period_row.addWidget(btn)
            self.period_buttons[period] = btn
        period_row.addStretch()
        layout.addLayout(period_row)
        self.lb_reward_banner = _lbl(self._leaderboard_reward_text(self._active_period), cid="gallery_lb_reward_banner", object_name="mutedLabel", word_wrap=True)
        layout.addWidget(self.lb_reward_banner)
        self.leaderboard_list = QListWidget()
        _set_cid(self.leaderboard_list, "gallery_leaderboard_list")
        self.leaderboard_list.itemDoubleClicked.connect(self._on_lb_item_activated)
        layout.addWidget(self.leaderboard_list, 1)
        return tab

    def _leaderboard_reward_text(self, period: str) -> str:
        hint = t_gallery("gallery_leaderboard_rewards_hint")
        rewards = _get(self._get_config(), "leaderboard_rewards", None)
        if not isinstance(rewards, Mapping):
            return hint
        tier = next((rewards[k] for k in _PERIOD_REWARD_KEYS.get(period, (period,)) if k in rewards), None)
        if tier is None:
            return hint
        is_num = lambda v: isinstance(v, (int, float)) and not isinstance(v, bool)
        nums: list[int] = []
        if isinstance(tier, Sequence) and not isinstance(tier, (str, bytes)):
            nums = [int(x) for x in tier if is_num(x)]
        elif isinstance(tier, Mapping):
            f, s, t = tier.get("first", tier.get("champion", 0)), tier.get("second"), tier.get("third")
            nums = [int(x) for x in (f, s, t) if is_num(x)] if all(is_num(x) for x in (f, s, t)) else ([int(f)] if is_num(f) else [])
        elif is_num(tier):
            nums = [int(tier)]
        detail = ""
        if len(nums) >= 3 and any(n > 0 for n in nums[:3]):
            detail = t_gallery("gallery_leaderboard_podium_rewards", first=nums[0], second=nums[1], third=nums[2])
        elif nums and nums[0] > 0:
            detail = t_gallery("gallery_leaderboard_champion_reward", points=nums[0])
        return f"{hint} ({detail})" if detail else hint

    def select_leaderboard_period(self, period: str) -> None:
        if period not in LEADERBOARD_PERIOD_KEYS:
            return
        self._active_period = period
        for p, btn in self.period_buttons.items():
            btn.setChecked(p == period)
        self.lb_reward_banner.setText(self._leaderboard_reward_text(period))
        self.refresh_leaderboard()

    def refresh_leaderboard(self) -> None:
        if self._client is None or not hasattr(self._client, "get_leaderboard"):
            self.set_leaderboard_works(self._leaderboard_works)
            return
        period = self._active_period
        self._runner.submit(lambda: _parse_items(self._client.get_leaderboard(period=period)), key="leaderboard", on_success=self.set_leaderboard_works, on_error=lambda _exc: self.set_leaderboard_works([]))

    def set_leaderboard_works(self, works: Sequence[Any]) -> None:
        self._leaderboard_works = list(works)
        self.leaderboard_list.clear()
        if not self._leaderboard_works:
            placeholder = QListWidgetItem(t_gallery("gallery_leaderboard_empty"))
            placeholder.setFlags(Qt.ItemFlag.NoItemFlags)
            self.leaderboard_list.addItem(placeholder)
            return
        medals = {1: "🥇", 2: "🥈", 3: "🥉"}
        for idx, work in enumerate(self._leaderboard_works, start=1):
            rank = int(_get(work, "rank", idx) or idx)
            _aid, author, _ = _work_author(work)
            likes = int(_get(work, "likes_count", 0) or _get(work, "like_count", 0) or 0)
            item = QListWidgetItem(f"{medals.get(rank, '')} {t_gallery('gallery_leaderboard_rank', rank=rank)}  {_work_title(work)} — {author}  ({t_gallery('gallery_leaderboard_likes', count=likes)})".strip())
            item.setData(Qt.ItemDataRole.UserRole, work)
            self.leaderboard_list.addItem(item)

    def _on_lb_item_activated(self, item: QListWidgetItem) -> None:
        work = item.data(Qt.ItemDataRole.UserRole)
        if work is not None:
            self.open_work_detail(work)

    def _build_publish_tab(self) -> QWidget:
        tab = QWidget()
        _set_cid(tab, "gallery_tab_publish", object_name="galleryTabPublish")
        outer = make_hbox(tab, margins=SPACE["sm"], spacing=SPACE["md"])

        left_col = make_vbox(margins=0, spacing=SPACE["sm"])
        picker_row = make_hbox(margins=0, spacing=SPACE["sm"])
        self.add_files_btn = _btn(t_gallery("gallery_publish_add_files"), self._pick_publish_files, cid="gallery_publish_add_btn")
        self.clear_files_btn = _btn(t_gallery("gallery_publish_clear"), self.clear_publish_queue, cid="gallery_publish_clear_btn")
        self.selected_count_label = _lbl(t_gallery("gallery_publish_selected_count", count=0, max_batch=MAX_BATCH_UPLOAD), cid="gallery_publish_selected_count", object_name="mutedLabel")
        for w in (self.add_files_btn, self.clear_files_btn, self.selected_count_label):
            picker_row.addWidget(w)
        picker_row.addStretch()
        left_col.addLayout(picker_row)

        self.batch_warning_label = _lbl("", cid="gallery_publish_batch_warning", object_name="warningBanner", word_wrap=True, visible=False)
        left_col.addWidget(self.batch_warning_label)
        self.publish_queue_list = QListWidget()
        _set_cid(self.publish_queue_list, "gallery_publish_queue")
        self.publish_queue_list.setMaximumHeight(160)
        self.publish_queue_list.currentRowChanged.connect(self._on_publish_selection_changed)
        left_col.addWidget(self.publish_queue_list)
        left_col.addWidget(_lbl(t_gallery("gallery_publish_preview_title"), text_role="bold"))
        self.watermark_preview_label = _lbl(t_gallery("gallery_publish_preview_empty"), cid="gallery_publish_watermark_preview", align=Qt.AlignmentFlag.AlignCenter)
        self.watermark_preview_label.setMinimumSize(320, 220)
        self.watermark_preview_label.setFrameShape(QFrame.Shape.StyledPanel)
        left_col.addWidget(self.watermark_preview_label, 1)
        outer.addLayout(left_col, 5)

        right_scroll, _right_host, right_col = _scroll_panel(QVBoxLayout, margins=(0, 0, SPACE["xs"], 0), spacing=SPACE["sm"])
        title_form = QFormLayout()
        self.publish_title_edit = _line_edit("gallery_publish_title", placeholder=t_gallery("gallery_publish_title_placeholder"))
        title_form.addRow(t_gallery("gallery_publish_title_label"), self.publish_title_edit)
        right_col.addLayout(title_form)

        self.watermark_enabled_check = _check_box("gallery_publish_watermark_enable", "gallery_publish_watermark_check", False, self._update_watermark_preview)
        right_col.addWidget(self.watermark_enabled_check)
        wm_row = make_hbox(margins=0, spacing=SPACE["sm"])
        self.watermark_text_edit = _line_edit("gallery_publish_watermark_input", placeholder=t_gallery("gallery_publish_watermark_placeholder"), text=self._current_nickname(), on_changed=lambda _t: self._watermark_debounce_timer.start())
        self.use_nickname_btn = _btn(t_gallery("gallery_publish_use_nickname"), self._fill_watermark_with_nickname, cid="gallery_publish_use_nickname_btn")
        wm_row.addWidget(self.watermark_text_edit, 1)
        wm_row.addWidget(self.use_nickname_btn)
        right_col.addLayout(wm_row)

        self.auto_exif_label = _lbl(t_gallery("gallery_publish_exif_none"), cid="gallery_publish_auto_exif", object_name="mutedLabel", word_wrap=True)
        right_col.addWidget(self.auto_exif_label)
        self.advanced_exif_toggle = QToolButton()
        _set_cid(self.advanced_exif_toggle, "gallery_publish_advanced_toggle")
        self.advanced_exif_toggle.setText(t_gallery("gallery_publish_advanced_toggle"))
        self.advanced_exif_toggle.setCheckable(True)
        self.advanced_exif_toggle.setArrowType(Qt.ArrowType.RightArrow)
        self.advanced_exif_toggle.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.advanced_exif_toggle.toggled.connect(self._toggle_advanced_exif)
        right_col.addWidget(self.advanced_exif_toggle)

        self.advanced_exif_panel = QWidget()
        _set_cid(self.advanced_exif_panel, "gallery_publish_advanced_panel")
        self.advanced_exif_panel.setVisible(False)
        exif_form = QFormLayout(self.advanced_exif_panel)
        exif_form.setContentsMargins(SPACE["sm"], SPACE["xs"], 0, SPACE["xs"])
        self.manual_exif_edits: dict[str, QLineEdit] = {}
        for field_key, label_key in _EXIF_FIELDS:
            edit = _line_edit(f"gallery_publish_exif_{field_key}", on_edited=lambda val, fk=field_key: self._set_manual_exif(self.publish_queue_list.currentRow(), fk, val))
            exif_form.addRow(t_gallery(label_key), edit)
            self.manual_exif_edits[field_key] = edit
        right_col.addWidget(self.advanced_exif_panel)

        self.allow_download_check = _check_box("gallery_publish_allow_download", "gallery_publish_allow_download", True)
        self.openfocus_badge_check = _check_box("gallery_publish_openfocus_badge", "gallery_publish_openfocus_badge", False)
        right_col.addWidget(self.allow_download_check)
        right_col.addWidget(self.openfocus_badge_check)

        agree_row = make_hbox(margins=0, spacing=SPACE["sm"])
        self.agreement_check = _check_box("gallery_publish_agreement_check", "gallery_publish_agreement_check", True, self._update_publish_button_state)
        self.agreement_view_btn = _btn(t_gallery("gallery_publish_agreement_view"), self.open_agreement_dialog, cid="gallery_publish_agreement_btn", flat=True)
        agree_row.addWidget(self.agreement_check, 1)
        agree_row.addWidget(self.agreement_view_btn)
        right_col.addLayout(agree_row)

        cost_card, cost_lay = make_card("publishCostCard", QVBoxLayout, margins=SPACE["sm"], spacing=4)
        cost_hdr = make_hbox(margins=0, spacing=SPACE["sm"])
        self.publish_balance_label = _lbl("", cid="gallery_publish_balance_label", object_name="publishBalanceTitle", word_wrap=True)
        self.publish_free_badge = _lbl(t_gallery("gallery_publish_free_badge"), cid="gallery_publish_free_badge", object_name="freeBadge")
        self.publish_free_badge.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        cost_hdr.addWidget(self.publish_balance_label, 1)
        cost_hdr.addWidget(self.publish_free_badge)
        cost_lay.addLayout(cost_hdr)
        self.cost_hint_label = _lbl("", cid="gallery_publish_cost_hint", object_name="mutedLabel", word_wrap=True)
        self.insufficient_points_label = _lbl("", cid="gallery_publish_insufficient_points", object_name="publishCostWarn", word_wrap=True, visible=False)
        cost_lay.addWidget(self.cost_hint_label)
        cost_lay.addWidget(self.insufficient_points_label)
        right_col.addWidget(cost_card)

        boost_card, boost_lay = make_card("publishBoostCard", QVBoxLayout, margins=SPACE["sm"], spacing=SPACE["xs"])
        _set_cid(boost_card, "gallery_publish_boost_card", object_name="publishBoostCard")
        self.publish_boost_card = boost_card
        self.boost_enable_check = _check_box("gallery_publish_boost_enable", "gallery_publish_boost_check", False, self._on_publish_boost_toggled)
        self.boost_hint_label = _lbl(t_gallery("gallery_publish_boost_hint"), object_name="mutedLabel", word_wrap=True)
        boost_lay.addWidget(self.boost_enable_check)
        boost_lay.addWidget(self.boost_hint_label)
        self._publish_boost_tiers_host = QWidget()
        self._publish_boost_tiers_layout = make_hbox(self._publish_boost_tiers_host, margins=(0, SPACE["xs"], 0, 0), spacing=SPACE["xs"])
        self._publish_boost_tiers_host.setVisible(False)
        self.publish_boost_tier_buttons: dict[str, QPushButton] = {}
        boost_lay.addWidget(self._publish_boost_tiers_host)
        right_col.addWidget(boost_card)
        self._rebuild_publish_boost_tiers()
        self._sync_boost_visibility()

        self.publish_feedback_label = _lbl("", cid="gallery_publish_feedback", word_wrap=True)
        self.publish_btn = _btn(t_gallery("gallery_publish_start"), self.publish_all, cid="gallery_publish_submit_btn", primary=True)
        right_col.addWidget(self.publish_feedback_label)
        right_col.addWidget(self.publish_btn)
        right_col.addStretch()
        outer.addWidget(right_scroll, 5)
        self._update_publish_button_state()
        return tab

    def _toggle_advanced_exif(self, checked: bool) -> None:
        self.advanced_exif_panel.setVisible(checked)
        self.advanced_exif_toggle.setArrowType(Qt.ArrowType.DownArrow if checked else Qt.ArrowType.RightArrow)

    def _set_manual_exif(self, row: int, field_key: str, value: str, *, sync_widget: bool = False) -> None:
        if 0 <= row < len(self._publish_queue):
            clean = value.strip()
            overrides = self._publish_queue[row].manual_exif_overrides
            if clean:
                overrides[field_key] = clean
            else:
                overrides.pop(field_key, None)
            if sync_widget and self.publish_queue_list.currentRow() == row and field_key in self.manual_exif_edits:
                self.manual_exif_edits[field_key].setText(clean)

    def set_manual_exif_override(self, row: int, field_key: str, value: str) -> None:
        """Explicitly set a manual EXIF override for a single queued row."""
        self._set_manual_exif(row, field_key, value, sync_widget=True)

    def _pick_publish_files(self) -> None:
        paths, _ = FileDialog.getOpenFileNames(self, t_gallery("gallery_publish_add_files"), "", _IMAGE_FILE_FILTER)
        if paths:
            self.add_publish_files(paths)

    def open_publish_with_image(
        self, image_or_path: Any, *, title: str = "", exif: Mapping[str, str] | None = None,
        openfocus_badge: bool = True, switch_to_tab: bool = True,
    ) -> None:
        """Public alias to open Publish prefilled with an image."""
        self.prefill_fused_image(image_or_path, title=title, exif=exif, openfocus_badge=openfocus_badge, switch_to_tab=switch_to_tab)

    def _rebuild_publish_boost_tiers(self) -> None:
        if not hasattr(self, "_publish_boost_tiers_layout"):
            return
        packages = self._get_boost_packages()
        prev_id = self._selected_publish_boost.package_id if self._selected_publish_boost else ""
        matched = next((p for p in packages if p.package_id == prev_id), None) or next((p for p in packages if p.recommended), packages[0])
        self._selected_publish_boost = matched
        _build_boost_tier_buttons(
            self._publish_boost_tiers_layout, packages, matched.package_id,
            "gallery_publish_boost_tier", self.select_publish_boost_package, self.publish_boost_tier_buttons,
        )

    def _on_publish_boost_toggled(self, checked: bool) -> None:
        self._publish_boost_tiers_host.setVisible(checked)
        self._refresh_points_summary()

    def select_publish_boost_package(self, pkg: BoostPackage) -> None:
        self._selected_publish_boost = pkg
        for pid, btn in self.publish_boost_tier_buttons.items():
            btn.setChecked(pid == pkg.package_id)
        self._refresh_points_summary()

    def active_publish_boost_package(self) -> BoostPackage | None:
        return self._selected_publish_boost if (self._is_boost_enabled() and hasattr(self, "boost_enable_check") and self.boost_enable_check.isChecked()) else None

    def prefill_fused_image(
        self, image_or_path: Any, *, title: str = "", exif: Mapping[str, str] | None = None,
        openfocus_badge: bool = True, switch_to_tab: bool = True,
    ) -> None:
        """Pre-populate Tab 3 for right-click 'Upload to Gallery' with a fused image."""
        if self._publishing:
            return
        self.clear_publish_queue()
        self.add_publish_files([image_or_path], title=title, exif=exif, openfocus_badge=openfocus_badge)
        self.openfocus_badge_check.setChecked(bool(openfocus_badge))
        if title:
            self.publish_title_edit.setText(title)
        if switch_to_tab:
            self.tabs.setCurrentIndex(2)

    def add_publish_files(
        self, sources: Sequence[Any], *, title: str = "", exif: Mapping[str, str] | None = None, openfocus_badge: bool = False,
    ) -> int:
        """Append images to the publish queue, strictly capping total items at 10."""
        if self._publishing:
            return 0
        remaining = max(0, MAX_BATCH_UPLOAD - len(self._publish_queue))
        source_list = list(sources)
        accepted, has_explicit_exif = source_list[:remaining], bool(exif)
        new_items: list[PublishQueueItem] = []
        for idx, src in enumerate(accepted):
            label = (
                (os.path.basename(os.fspath(src)) or f"image_{len(self._publish_queue) + 1}")
                if isinstance(src, (str, os.PathLike))
                else (title or f"OpenFocus_fused_{len(self._publish_queue) + idx + 1}.webp")
            )
            item = PublishQueueItem(
                source=src, label=label, title=title, exif=dict(exif) if has_explicit_exif else {},
                openfocus_badge=openfocus_badge,
                preview_base_qimage=_image_from_any(src, size=QSize(360, 240)) if isinstance(src, QPixmap) else None,
            )
            self._publish_queue.append(item)
            new_items.append(item)

        self.batch_warning_label.setVisible(len(source_list) > remaining)
        if len(source_list) > remaining:
            self.batch_warning_label.setText(t_gallery("gallery_publish_batch_capped", max_batch=MAX_BATCH_UPLOAD))
        self._refresh_publish_queue_ui()
        if self._publish_queue and self.publish_queue_list.currentRow() < 0:
            self.publish_queue_list.setCurrentRow(0)
            self._on_publish_selection_changed(0)
        else:
            self._update_watermark_preview()
        self._update_publish_button_state()

        for item in new_items:
            if item.preview_base_qimage is not None and (has_explicit_exif or isinstance(item.source, QPixmap)):
                if not has_explicit_exif:
                    item.exif = _extract_exif_dict(item.source, self._media_helper)
                continue
            src_ref, need_img, need_exif = item.source, item.preview_base_qimage is None, not has_explicit_exif

            def _on_prepped(res: tuple[QImage | None, dict[str, str]], q_item: PublishQueueItem = item) -> None:
                if res[0] is not None:
                    q_item.preview_base_qimage = res[0]
                if res[1] and not q_item.exif:
                    q_item.exif = res[1]
                try:
                    row_idx = self._publish_queue.index(q_item)
                except ValueError:
                    return
                if (max(0, self.publish_queue_list.currentRow()) if self._publish_queue else -1) == row_idx:
                    self._on_publish_selection_changed(row_idx)

            self._runner.submit(
                lambda s=src_ref, wi=need_img, we=need_exif: (
                    _image_from_any(s, size=QSize(360, 240)) if wi else None,
                    _extract_exif_dict(s, self._media_helper) if we else {},
                ),
                on_success=_on_prepped,
            )
        return len(accepted)

    def clear_publish_queue(self) -> None:
        if self._publishing:
            return
        self._publish_queue.clear()
        self.batch_warning_label.setVisible(False)
        self.publish_feedback_label.setText("")
        self._refresh_publish_queue_ui()
        self._on_publish_selection_changed(-1)
        self._update_watermark_preview()
        self._update_publish_button_state()

    @property
    def publish_queue(self) -> list[PublishQueueItem]:
        return list(self._publish_queue)

    def _stage_label(self, item: PublishQueueItem) -> str:
        if item.stage in ("failed", "confirm_unknown"):
            return item.status_message or t_gallery(f"gallery_publish_status_{item.stage}", reason="")
        return t_gallery(f"gallery_publish_status_{item.stage}")

    def _refresh_publish_queue_ui(self) -> None:
        current = self.publish_queue_list.currentRow()
        with block_signals(self.publish_queue_list):
            self.publish_queue_list.clear()
            for item in self._publish_queue:
                self.publish_queue_list.addItem(f"{item.label}  —  {self._stage_label(item)}")
            if 0 <= current < len(self._publish_queue):
                self.publish_queue_list.setCurrentRow(current)
        self.selected_count_label.setText(t_gallery("gallery_publish_selected_count", count=len(self._publish_queue), max_batch=MAX_BATCH_UPLOAD))
        has_unknown = any(it.stage == "confirm_unknown" for it in self._publish_queue)
        self.publish_btn.setText(t_gallery("gallery_publish_retry_confirm" if has_unknown else "gallery_publish_start"))

    def _on_publish_selection_changed(self, row: int) -> None:
        valid = 0 <= row < len(self._publish_queue)
        merged = self._merged_exif_for_item(self._publish_queue[row]) if valid else {}
        summary = format_exif_line(merged) if valid else ""
        self.auto_exif_label.setText(t_gallery("gallery_publish_exif_auto", summary=summary) if summary else t_gallery("gallery_publish_exif_none"))
        for key, edit in self.manual_exif_edits.items():
            with block_signals(edit):
                edit.setText(str(merged.get(key, ""))) if valid else edit.clear()
                edit.setModified(False)
        self._update_watermark_preview()

    def _fill_watermark_with_nickname(self) -> None:
        nickname = self._current_nickname()
        if nickname:
            with block_signals(self.watermark_text_edit):
                self.watermark_text_edit.setText(nickname)
            self._update_watermark_preview()

    def _update_watermark_preview(self) -> None:
        self._watermark_debounce_timer.stop()
        enabled = self.watermark_enabled_check.isChecked()
        self.watermark_text_edit.setEnabled(enabled)
        self.use_nickname_btn.setEnabled(enabled)

        row = max(0, self.publish_queue_list.currentRow()) if self._publish_queue else -1
        if 0 <= row < len(self._publish_queue):
            item = self._publish_queue[row]
            if item.preview_base_qimage is None and isinstance(item.source, QPixmap):
                item.preview_base_qimage = _image_from_any(item.source, size=QSize(360, 240))
            base_img = item.preview_base_qimage
        else:
            base_img = QImage(320, 200, QImage.Format.Format_ARGB32_Premultiplied)
            base_img.fill(QColor(palette(self._theme)["canvas"]))

        attribution = self.watermark_text_edit.text().strip()
        if base_img is None or base_img.isNull():
            self._watermark_preview_has_overlay, self._watermark_preview_rendered_text = False, ""
            self.watermark_preview_label.setText(t_gallery("gallery_publish_preview_empty"))
            return
        self._watermark_preview_has_overlay = bool(enabled and attribution)
        self._watermark_preview_rendered_text = (attribution if attribution.startswith("©") else f"© {attribution}") if self._watermark_preview_has_overlay else ""
        self.watermark_preview_label.setPixmap(QPixmap.fromImage(_draw_watermark_on_qimage(base_img, attribution, enabled=enabled, position=DEFAULT_WATERMARK_POSITION)))

    def _current_points_balance(self) -> int | None:
        profile = self._get_profile()
        if not profile:
            return None
        for key in ("points_balance", "points"):
            raw = _get(profile, key, None)
            if raw is not None and not isinstance(raw, bool):
                try:
                    return int(raw)
                except (TypeError, ValueError):
                    continue
        return None

    def _upload_cost_points(self) -> int:
        cfg = self._get_config()
        raw = _get(cfg, "upload_cost_points", None)
        if raw is None:
            raw = _get(cfg, "publish_cost", DEFAULT_UPLOAD_COST_POINTS)
        try:
            return max(0, int(raw if raw is not None else DEFAULT_UPLOAD_COST_POINTS))
        except (TypeError, ValueError):
            return DEFAULT_UPLOAD_COST_POINTS

    def _retranslate_billing(self) -> None:
        self.hub_top_up_btn.setText(t_gallery("gallery_hub_top_up_btn"))
        self.insufficient_points_label.setText(t_gallery("gallery_publish_insufficient_points"))
        for attr, key in (("publish_free_badge", "gallery_publish_free_badge"), ("boost_enable_check", "gallery_publish_boost_enable"), ("boost_hint_label", "gallery_publish_boost_hint")):
            if hasattr(self, attr):
                getattr(self, attr).setText(t_gallery(key))
        self._rebuild_tag_chips()
        self._rebuild_announcements()
        self._rebuild_publish_boost_tiers()
        self._sync_boost_visibility()
        self._refresh_points_summary()
        if hasattr(self, "lb_reward_banner"):
            self.lb_reward_banner.setText(self._leaderboard_reward_text(self._active_period))

    def _refresh_points_summary(self) -> None:
        balance, unit_cost = self._current_points_balance(), self._upload_cost_points()
        boost_pkg = self.active_publish_boost_package()
        boost_cost = int(boost_pkg.points) if boost_pkg is not None else 0
        effective_unit = unit_cost + boost_cost

        if hasattr(self, "hub_points_badge"):
            has_session = getattr(self._client, "has_session", None)
            self.hub_points_badge.setText(
                t_gallery("gallery_hub_points_badge", points=balance if balance is not None else "—")
                if (balance is not None or (callable(has_session) and has_session()))
                else t_gallery("gallery_hub_points_signed_out")
            )
        if hasattr(self, "publish_free_badge"):
            self.publish_free_badge.setVisible(unit_cost == 0 and boost_cost == 0)
        if hasattr(self, "publish_balance_label"):
            bal_disp = balance if balance is not None else "\u2014"
            if unit_cost == 0 and boost_cost == 0:
                bal_txt = t_gallery("gallery_publish_free_balance_summary", balance=bal_disp)
            elif unit_cost == 0 and boost_cost > 0:
                bal_txt = t_gallery("gallery_boost_cost_summary", balance=bal_disp, cost=boost_cost)
            else:
                bal_txt = t_gallery("gallery_publish_cost_summary", balance=bal_disp, cost=effective_unit)
            self.publish_balance_label.setText(bal_txt)
        pending_count = sum(item.stage in ("pending", "inspecting", "uploading", "confirming") for item in self._publish_queue)
        total = pending_count * effective_unit
        if hasattr(self, "cost_hint_label"):
            if pending_count > 0:
                hint_txt = t_gallery("gallery_publish_free_batch_summary", count=pending_count) if total == 0 else t_gallery("gallery_publish_batch_estimate", count=pending_count, total=total)
            else:
                hint_txt = t_gallery("gallery_publish_free_hint") if effective_unit == 0 else t_gallery("gallery_publish_cost_hint", cost=effective_unit)
            self.cost_hint_label.setText(hint_txt)
        if hasattr(self, "insufficient_points_label"):
            self.insufficient_points_label.setVisible(pending_count > 0 and total > 0 and balance is not None and balance < total)

    def _update_publish_button_state(self) -> None:
        has_pending = any(item.stage != "done" for item in self._publish_queue)
        self.publish_btn.setEnabled(not self._publishing and has_pending and self.agreement_check.isChecked())
        self.add_files_btn.setEnabled(not self._publishing)
        self.clear_files_btn.setEnabled(not self._publishing and bool(self._publish_queue))
        self._refresh_points_summary()

    def open_agreement_dialog(self) -> GalleryAgreementDialog:
        dlg = GalleryAgreementDialog(self, theme=self._theme)
        dlg.show()
        return dlg

    def _merged_exif_for_item(self, item: PublishQueueItem) -> dict[str, str]:
        return {**item.exif, **{k: v for k, v in item.manual_exif_overrides.items() if v}}

    def publish_all(self, *, wait: bool = False) -> list[PublishQueueItem]:
        """Run off-thread per-image atomic upload flow (inspect -> upload -> confirm)."""
        if self._publishing:
            return list(self._publish_queue)
        if not self.agreement_check.isChecked():
            self.publish_feedback_label.setText(t_gallery("gallery_publish_agreement_required"))
            return list(self._publish_queue)
        if not self._publish_queue:
            return []

        cfg, profile = self._get_config(), self._get_profile()
        terms_version = str(_get(cfg, "gallery_terms_version", "") or "")
        accepted_terms = str(_get(profile, "gallery_terms_accepted_version", "") or "")
        opts = {
            "attribution": self.watermark_text_edit.text().strip(),
            "watermark_enabled": self.watermark_enabled_check.isChecked(),
            "allow_download": self.allow_download_check.isChecked(),
            "boost_package": self.active_publish_boost_package(),
        }
        default_title = self.publish_title_edit.text().strip()
        openfocus_badge = self.openfocus_badge_check.isChecked()
        jobs: list[tuple[int, PublishQueueItem, str, dict[str, str], bool]] = []
        for idx, item in enumerate(self._publish_queue):
            if item.stage == "done":
                continue
            if item.stage == "failed":
                item.stage = "pending"
            jobs.append((idx, item, default_title or item.title or os.path.splitext(item.label)[0], self._merged_exif_for_item(item), openfocus_badge or item.openfocus_badge))
        if not jobs:
            return list(self._publish_queue)

        self._publishing = True
        self._update_publish_button_state()

        def _worker(emit_progress: Callable[[Any], None]) -> list[tuple[int, Any]]:
            results: list[tuple[int, Any]] = []
            batch_terms, terms_synced = terms_version, False

            def _ensure_terms() -> str:
                nonlocal batch_terms, terms_synced
                if not batch_terms:
                    batch_terms = str(_get(self._client.get_config(), "gallery_terms_version", "") or "")
                if batch_terms and not terms_synced:
                    if accepted_terms != batch_terms:
                        self._client.update_profile(accept_gallery_terms_version=batch_terms)
                    terms_synced = True
                return batch_terms

            for idx, item, item_title, item_exif, item_badge in jobs:
                res = self._run_single_upload_worker(
                    idx, item, title=item_title, exif=item_exif, openfocus_badge=item_badge,
                    ensure_terms=_ensure_terms, emit_progress=emit_progress, **opts,
                )
                if res is not None:
                    results.append((idx, res))
            return results

        def _on_progress(payload: Any) -> None:
            idx, stage, status_msg, points_deducted, work_id, upload_id, idem_key = payload
            if 0 <= idx < len(self._publish_queue):
                row_item = self._publish_queue[idx]
                row_item.stage, row_item.status_message, row_item.points_deducted = stage, status_msg, points_deducted
                if work_id:
                    row_item.work_id = work_id
                if upload_id:
                    row_item.upload_id = upload_id
                if idem_key:
                    row_item.idempotency_key = idem_key
                if status_msg and stage in ("failed", "confirm_unknown"):
                    self.publish_feedback_label.setText(status_msg)
            self._refresh_publish_queue_ui()
            self._refresh_points_summary()

        def _on_success(published_results: list[tuple[int, Any]]) -> None:
            for _idx, res in published_results:
                self.work_published.emit(res)
            if published_results or any(item.stage == "confirm_unknown" for item in self._publish_queue):
                refresh = getattr(self._state_store, "refresh_account_after_points_change", None)
                if callable(refresh):
                    refresh()
            self._refresh_publish_queue_ui()

        def _on_finally() -> None:
            self._publishing = False
            self._update_publish_button_state()
            self._refresh_publish_queue_ui()
            self.publication_finished.emit()

        if self._runner.submit(_worker, key="publish_batch", on_progress=_on_progress, on_success=_on_success, on_finally=_on_finally) < 0:
            _on_finally()
        if wait:
            self._runner.wait_for_idle()
        return list(self._publish_queue)

    def _run_single_upload_worker(
        self, idx: int, item: PublishQueueItem, *, title: str, exif: dict[str, str],
        attribution: str, watermark_enabled: bool, allow_download: bool, openfocus_badge: bool,
        boost_package: BoostPackage | None = None, ensure_terms: Callable[[], str], emit_progress: Callable[[Any], None],
    ) -> Any:
        """Execute one queued image upload off-thread with strict per-row isolation."""
        client, idem_key, upload_id = self._client, item.idempotency_key or str(uuid.uuid4()), item.upload_id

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
            return self._do_confirm_step(client, upload_id, idem_key, _emit, previous_outcome_unknown=True)

        _emit("inspecting", t_gallery("gallery_publish_status_inspecting"), False)
        try:
            thumb_webp, full_webp, media_meta = _encode_webp_pair(item.source, attribution=attribution, watermark_enabled=watermark_enabled, media_helper=self._media_helper)
            if not thumb_webp or not full_webp:
                raise ValueError("invalid_media")
        except Exception as exc:
            code = _error_code_from_exc(exc)
            _fail_zero("invalid_media" if code == "internal_error" else code)
            return None

        try:
            terms_version = ensure_terms()
        except Exception as exc:
            self._emit_pre_confirm_failure(exc, _emit)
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
            "watermark_enabled": watermark_enabled, "watermark_position": DEFAULT_WATERMARK_POSITION, "terms_version": terms_version,
        }
        if boost_package is not None:
            meta.update({"boost_package_id": boost_package.package_id, "boost_impressions": boost_package.impressions, "boost_points": boost_package.points})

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
                self._emit_pre_confirm_failure(exc, _emit)
                return None
            _emit("confirming", t_gallery("gallery_publish_status_confirming"), None)
            return self._do_confirm_step(client, upload_id, idem_key, _emit, boost_package=boost_package)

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
            _emit("done", self._apply_optional_post_publish_boost(client, work_id, result, boost_package, idem_key), True, work_id)
            return result
        except Exception as exc:
            err_stage = str(getattr(exc, "stage", "") or current_stage)
            err_upload_id = str(getattr(exc, "upload_id", "") or _error_details_from_exc(exc).get("upload_id", "") or "")
            if err_upload_id:
                upload_id = err_upload_id
            if err_stage in ("confirm", "confirming") and _is_ambiguous_confirm_error(exc):
                _emit("confirm_unknown", t_gallery("gallery_publish_confirm_unknown_hint", reason=translate_error(_error_code_from_exc(exc))), None)
                return None
            self._emit_pre_confirm_failure(exc, _emit)
            return None

    @staticmethod
    def _apply_optional_post_publish_boost(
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
            client.boost_work(work_id, package_id=boost_package.package_id, impressions=boost_package.impressions, points=boost_package.points, idempotency_key=f"{idem_key}:boost")
            return f"{done_msg} · {t_gallery('gallery_boost_success', impressions=boost_package.impressions)}"
        except Exception as exc:
            code = _error_code_from_exc(exc)
            return f"{done_msg} · {t_gallery('gallery_boost_unavailable')}" if code in ("boost_unavailable", "not_found") else f"{done_msg} ({translate_error(code)})"

    def _do_confirm_step(
        self, client: Any, upload_id: str, idem_key: str, emit_fn: Callable[..., None], *,
        previous_outcome_unknown: bool = False, boost_package: BoostPackage | None = None,
    ) -> Any:
        try:
            result = client.confirm_upload(upload_id, idempotency_key=idem_key)
            work_id = _work_id(_get(result, "work", result))
            emit_fn("done", self._apply_optional_post_publish_boost(client, work_id, result, boost_package, idem_key), True, work_id)
            return result
        except Exception as exc:
            if previous_outcome_unknown or _is_ambiguous_confirm_error(exc):
                emit_fn("confirm_unknown", t_gallery("gallery_publish_confirm_unknown_hint", reason=translate_error(_error_code_from_exc(exc))), None)
                return None
            self._emit_pre_confirm_failure(exc, emit_fn)
            return None

    @staticmethod
    def _emit_pre_confirm_failure(exc: Exception, emit_fn: Callable[..., None]) -> None:
        code, points_deducted = _error_code_from_exc(exc), bool(getattr(exc, "points_deducted", False))
        if code == "content_rejected":
            reason = translate_rejection_reason(str(_error_details_from_exc(exc).get("reason") or "policy_violation"))
            msg = t_gallery("gallery_publish_rejected_zero_deducted", reason=reason)
        else:
            msg = t_gallery("gallery_publish_status_failed" if points_deducted else "gallery_publish_zero_deducted", reason=translate_error(code))
        emit_fn("failed", msg, points_deducted)

    def _build_my_showcase_tab(self) -> QWidget:
        tab = QWidget()
        _set_cid(tab, "gallery_tab_my_showcase", object_name="galleryTabMyShowcase")
        layout = make_vbox(tab, margins=SPACE["sm"], spacing=SPACE["sm"])
        top = make_hbox(margins=0, spacing=SPACE["sm"])
        self.my_showcase_status = _lbl("", object_name="mutedLabel")
        top.addWidget(self.my_showcase_status, 1)
        top.addWidget(_btn(t_gallery("gallery_btn_refresh"), self.refresh_my_showcase, cid="gallery_my_showcase_refresh"))
        layout.addLayout(top)
        self.my_showcase_scroll, self._my_showcase_host, self._my_showcase_layout = _scroll_panel(QVBoxLayout, host_cid="gallery_my_showcase_list", spacing=SPACE["sm"])
        layout.addWidget(self.my_showcase_scroll, 1)
        return tab

    def refresh_my_showcase(self) -> None:
        if self._client is None or not hasattr(self._client, "get_my_works"):
            self.set_my_works(self._my_works)
            return
        self._runner.submit(lambda: _parse_items(self._client.get_my_works()), key="my_showcase", on_success=self.set_my_works, on_error=lambda _exc: self.set_my_works([]))

    def set_my_works(self, works: Sequence[Any]) -> None:
        self._my_works = list(works)
        self._my_work_checkboxes.clear()
        self._my_work_boost_buttons.clear()
        _clear_layout(self._my_showcase_layout)
        if not self._my_works:
            self._my_showcase_layout.addWidget(_lbl(t_gallery("gallery_my_works_empty"), object_name="mutedLabel", align=Qt.AlignmentFlag.AlignCenter))
            self._my_showcase_layout.addStretch()
            return
        for work in self._my_works:
            wid = _work_id(work)
            row_card, row = make_card("galleryCard", QHBoxLayout, margins=SPACE["sm"], spacing=SPACE["sm"])
            row.addWidget(_bind_thumb_slot(self._media_loader, work, QSize(56, 56)))
            info = make_vbox(margins=0, spacing=2)
            info.addWidget(_lbl(_work_title(work), text_role="bold"))
            info.addWidget(_lbl(t_gallery(
                "gallery_my_works_stats",
                likes=int(_get(work, "likes_count", 0) or _get(work, "like_count", 0) or 0),
                comments=int(_get(work, "comments_count", 0) or _get(work, "comment_count", 0) or 0),
                downloads=int(_get(work, "downloads_count", 0) or _get(work, "download_count", 0) or 0),
            ), object_name="mutedLabel"))
            rem_views = int(_get(work, "showcase_impressions_remaining", 0) or 0)
            if rem_views > 0:
                boost_badge = _lbl(t_gallery("gallery_boost_remaining", count=rem_views), cid=f"gallery_my_work_boost_badge_{wid}", object_name="badgeOpenFocus")
                boost_badge.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
                info.addWidget(boost_badge)
            row.addLayout(info, 1)

            allow_cb = _check_box("gallery_publish_allow_download", f"gallery_my_work_allow_dl_{wid}", bool(_get(work, "allow_download", True)), lambda checked, w_id=wid: self._on_toggle_my_work_download(w_id, checked))
            self._my_work_checkboxes[wid] = allow_cb
            row.addWidget(allow_cb)
            boost_btn = _btn(t_gallery("gallery_boost_btn"), lambda _=False, w=work: self.open_boost_dialog(w), cid=f"gallery_my_work_boost_{wid}", primary=True, pointer=True, visible=self._is_boost_enabled())
            self._my_work_boost_buttons[wid] = boost_btn
            row.addWidget(boost_btn)
            row.addWidget(_btn(t_gallery("gallery_my_works_delete"), lambda _=False, w=work: self._confirm_delete_my_work(w), cid=f"gallery_my_work_delete_{wid}"))
            self._my_showcase_layout.addWidget(row_card)
        self._my_showcase_layout.addStretch()

    def open_boost_dialog(self, work: Any) -> BoostWorkDialog | None:
        """Open the optional Fusion-Showcase Exposure Boost dialog for a published work."""
        if not self._is_boost_enabled():
            return None
        return _open_boost_dialog_for(
            self, work, client=self._client, state_store=self._state_store, packages=self._get_boost_packages(),
            points_balance=self._current_points_balance(), theme=self._theme,
            on_account=self.account_center_requested.emit, on_boosted=self._on_work_boosted_from_dialog,
        )

    def _on_work_boosted_from_dialog(self, work_id: str, new_remaining: int, new_balance: Any) -> None:
        if new_balance is not None and isinstance(self._cached_profile, dict):
            self._cached_profile["points_balance"] = int(new_balance)
        changed = False
        for work in self._my_works:
            if _work_id(work) == work_id:
                if isinstance(work, dict):
                    work["showcase_impressions_remaining"] = new_remaining
                changed = True
        if changed:
            self.set_my_works(self._my_works)
        self.my_showcase_status.setText(t_gallery("gallery_boost_remaining", count=new_remaining))
        self._refresh_points_summary()

    def _on_toggle_my_work_download(self, work_id: str, allow_download: bool) -> None:
        prev_state = next((bool(_get(w, "allow_download", not allow_download)) for w in self._my_works if _work_id(w) == work_id), not allow_download)

        def _commit_local(val: bool) -> None:
            for work in self._my_works:
                if _work_id(work) == work_id:
                    if isinstance(work, dict):
                        work["allow_download"] = val
                    elif hasattr(work, "allow_download"):
                        try:
                            setattr(work, "allow_download", val)
                        except Exception:
                            _logger.debug("allow_download attribute set failed", exc_info=True)

        def _rollback(exc: Exception) -> None:
            cb = self._my_work_checkboxes.get(work_id)
            if is_qobject_alive(cb):
                with block_signals(cb):
                    cb.setChecked(prev_state)
            _commit_local(prev_state)
            self.my_showcase_status.setText(translate_error(_error_code_from_exc(exc)))

        if self._client is None or not hasattr(self._client, "update_work"):
            _commit_local(allow_download)
            return
        self._runner.submit(
            lambda: self._client.update_work(work_id, allow_download=allow_download),
            key=f"update_work_{work_id}", on_success=lambda _res: _commit_local(allow_download), on_error=_rollback,
        )

    def _confirm_delete_my_work(self, work: Any, *, skip_confirm: bool = False) -> bool:
        wid, title = _work_id(work), _work_title(work)
        if not skip_confirm and not ask_confirmation(
            self, t_gallery("gallery_my_works_delete_confirm_title"),
            t_gallery("gallery_my_works_delete_confirm_body", title=title), cancel=QMessageBox.StandardButton.No,
        ):
            return False

        def _remove_local() -> None:
            self._my_works = [w for w in self._my_works if _work_id(w) != wid]
            self.set_my_works(self._my_works)
            self.my_showcase_status.setText(t_gallery("gallery_my_works_deleted"))

        if self._client is None or not hasattr(self._client, "delete_work"):
            _remove_local()
            return True
        self._runner.submit(
            lambda: self._client.delete_work(wid), key=f"delete_work_{wid}",
            on_success=lambda _res: _remove_local(),
            on_error=lambda exc: self.my_showcase_status.setText(translate_error(_error_code_from_exc(exc))),
        )
        return True
