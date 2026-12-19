"""Clipboard payloads for sharing output results."""
from __future__ import annotations

import os

from PyQt6.QtCore import QByteArray, QLocale, QMimeData, Qt, QUrl
from PyQt6.QtGui import QImage
from PyQt6.QtWidgets import QApplication, QMessageBox

from locales import trans
from utils.image_utils import _Deferred, composite_transparent_for_display, to_display_uint8
from utils.logging_setup import get_logger

_logger = get_logger(__name__)

cv2, np = _Deferred("cv2"), _Deferred("numpy")

JPEG_QUALITY = 95


def encode_jpeg_preview(image: np.ndarray, *, quality: int = JPEG_QUALITY) -> bytes:
    """Encode a grayscale/BGR/BGRA display image as baseline JPEG bytes."""
    if image is None or getattr(image, "size", 0) == 0:
        raise ValueError(trans.t("msg_share_jpeg_failed"))
    if image.dtype != np.uint8:
        image = to_display_uint8(image)
    if image.ndim == 3 and image.shape[2] == 4:
        image = composite_transparent_for_display(image)
    if image.ndim == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(trans.t("msg_share_jpeg_failed"))
    ok, encoded = cv2.imencode(".jpg", np.ascontiguousarray(image),
                               [cv2.IMWRITE_JPEG_QUALITY, max(1, min(100, int(quality)))])
    if not ok:
        raise ValueError(trans.t("msg_share_jpeg_failed"))
    return encoded.tobytes()


def jpeg_mime_data(jpeg_bytes: bytes) -> QMimeData:
    """Build a clipboard payload with JPEG bytes and their decoded QImage."""
    payload = QByteArray(jpeg_bytes)
    image = QImage.fromData(payload, "JPEG")
    if image.isNull():
        raise ValueError(trans.t("msg_share_jpeg_failed"))
    mime = QMimeData()
    mime.setData("image/jpeg", payload)
    mime.setImageData(image)
    return mime


def file_urls_mime_data(paths) -> QMimeData:
    """Build a file-list clipboard payload from persistent local paths."""
    local_paths = [os.path.abspath(os.fspath(path)) for path in paths if path]
    mime = QMimeData()
    mime.setUrls([QUrl.fromLocalFile(path) for path in local_paths])
    mime.setText('\n'.join(local_paths))
    return mime


def clipboard_mime_matches(expected: QMimeData, actual: QMimeData | None) -> bool:
    """Whether the clipboard actually took ``expected`` rather than rejecting it."""
    if expected is None or actual is None:
        return False
    if expected.hasUrls():
        return (actual.hasUrls()
                and sorted(u.toString() for u in actual.urls()) == sorted(u.toString() for u in expected.urls())
                and (not expected.hasText() or actual.text().replace("\r\n", "\n") == expected.text()))
    if expected.hasFormat("image/jpeg"):
        return actual.hasImage() and actual.hasFormat("image/jpeg") and actual.data("image/jpeg") == expected.data("image/jpeg")
    return False


def set_clipboard_payload(mime: QMimeData, clipboard=None) -> bool:
    """Set a clipboard payload and verify ownership actually succeeded."""
    clipboard = clipboard or QApplication.clipboard()
    if clipboard is None:
        return False
    try:
        clipboard.setMimeData(mime)
        return clipboard_mime_matches(mime, clipboard.mimeData())
    except Exception:
        _logger.debug("clipboard payload verification failed", exc_info=True)
        return False


def show_status_path_message(window, message: str, path: str, timeout: int = 8000) -> None:
    """Show a transient status message with an inline Show in Folder button."""
    status_bar = getattr(window, 'statusBar', None)
    bar = status_bar() if callable(status_bar) else None
    if bar is None:
        return
    clean = str(message).replace('\n', ' ')
    show_with_path = getattr(bar, 'show_path_message', None)
    if callable(show_with_path) and path:
        show_with_path(clean, path, timeout)
    else:
        bar.showMessage(clean, timeout)


def copy_export_paths(paths):
    return set_clipboard_payload(file_urls_mime_data(paths))


def report_export_saved(window, paths, *, reveal_path=None, elapsed_ms=None, auto_copy=False,
                        title=None, text='', detail='', icon=QMessageBox.Icon.Information, timeout=8000):
    """Show completion from published paths, with the destination as a reveal target."""
    from utils.frame_pixels import window_unavailable
    if window_unavailable(window) or not (paths := tuple(os.path.abspath(p) for p in paths)):
        return
    target = os.path.abspath(reveal_path) if reveal_path else paths[0]
    try:
        size = sum(os.stat(p).st_size for p in paths)
    except OSError:
        size = None
    locale = QLocale()
    summary = [trans.t('export_saved_files').format(count=locale.toString(len(paths)))]
    if size is not None:
        summary.append(trans.t('export_saved_bytes').format(size=locale.toString(size)))
    if elapsed_ms is not None:
        summary.append(trans.t('export_saved_elapsed').format(seconds=locale.toString(elapsed_ms / 1000, 'f', 3)))
    stats = ' · '.join(summary)
    pref = getattr(window, 'export_copy_path', 'default')
    clipboard_feedback = ''
    if icon == QMessageBox.Icon.Information and (pref == 'always' or (pref != 'never' and auto_copy)):
        clipboard_feedback = trans.t('export_path_copied' if copy_export_paths(paths) else 'msg_share_clipboard_failed')
    if title is None:
        status_bar = getattr(window, 'statusBar', None)
        bar = status_bar() if callable(status_bar) else None
        if bar is None:
            return
        message = ' · '.join(p for p in (text, stats, target, clipboard_feedback) if p)
        show_export = getattr(bar, 'show_export_message', None)
        show_export(message, target, paths, timeout) if callable(show_export) else show_status_path_message(window, message, target, timeout)
        return

    from utils.ui_utils import style_message_box
    box = QMessageBox(window)
    box.setWindowTitle(title)
    box.setTextFormat(Qt.TextFormat.PlainText)
    box.setText(text)
    target_line = target if target not in text and target not in detail else ''
    box.setInformativeText('\n'.join(p for p in (stats, target_line, detail, clipboard_feedback) if p))
    box.setIcon(icon)
    box.setStandardButtons(QMessageBox.StandardButton.Ok)
    box.setDefaultButton(QMessageBox.StandardButton.Ok)
    copy_btn = box.addButton(trans.t('export_copy_path'), QMessageBox.ButtonRole.ActionRole)
    open_btn = box.addButton(trans.t('action_open_folder'), QMessageBox.ButtonRole.ActionRole)
    style_message_box(box)
    box.exec()
    if window_unavailable(window):
        return
    if box.clickedButton() is copy_btn:
        copied = copy_export_paths(paths)
        window.statusBar().showMessage(trans.t('export_path_copied' if copied else 'msg_share_clipboard_failed'), timeout)
    elif box.clickedButton() is open_btn:
        from utils.file_manager import select_in_file_manager
        select_in_file_manager(target, parent=window, on_finished=lambda _ok: None)


def report_export_cancelled(window, paths, reveal_path, elapsed_ms):
    message = trans.t('compare_cancelled')
    if paths:
        report_export_saved(window, paths, reveal_path=reveal_path, elapsed_ms=elapsed_ms,
                            text=message, icon=QMessageBox.Icon.Warning)
    else:
        show_status_path_message(window, message, '')


def notify_saved_path(window, path, *, elapsed_ms=None):
    """Show single-image save feedback with its existing automatic-copy default."""
    report_export_saved(window, (path,), elapsed_ms=elapsed_ms, auto_copy=True, text=trans.t('msg_success'))
