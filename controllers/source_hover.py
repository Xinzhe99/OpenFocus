"""Lazy, bounded source-list tooltip metadata reads."""
import html
import os
import re

from PyQt6.QtCore import QEvent, QObject, QRunnable, QThreadPool, pyqtSignal
from PyQt6.QtGui import QCursor
from PyQt6.QtWidgets import QToolTip

from locales import trans
from utils.frame_pixels import is_qobject_alive, window_unavailable
from utils.logging_setup import get_logger

_logger = get_logger(__name__)

_FIELDS = (
    (271, 'source_hover_make'),
    (272, 'source_hover_model'),
    (36867, 'source_hover_date'),
    (33434, 'source_hover_exposure'),
    (33437, 'source_hover_aperture'),
    (34855, 'source_hover_iso'),
    (37386, 'source_hover_focal'),
)


def _read_details(path, page, fingerprint):
    """Read headers only; do not return metadata for a replaced source."""
    from PIL import Image
    from core.image_loader import _read_raw_exif_bytes, is_raw_source
    from utils.image_utils import read_image_exif

    result = {'fields': []}
    try:
        stat = os.stat(path)
        stamp = (stat.st_size, stat.st_mtime_ns)
        if fingerprint is not None and tuple(fingerprint) != stamp:
            return result
        if page is not None and page < 0:
            import tifffile
            from core.image_loader import tiff_source_pages
            with tifffile.TiffFile(path) as tif:
                page = next(index for ordinal, (index, _) in enumerate(tiff_source_pages(tif), 1)
                            if ordinal == -page)
        if is_raw_source(path):
            raw = _read_raw_exif_bytes(path)
            exif = Image.Exif()
            if raw:
                exif.load(raw)
        else:
            with Image.open(path) as image:
                if page is not None and image.format == 'TIFF':
                    image.seek(page)
                width, height = image.size
                exif = read_image_exif(image)
                if exif.get(274, 1) in (5, 6, 7, 8):
                    width, height = height, width
                result['size'] = (width, height)
        nested = dict(exif.get_ifd(0x8769)) if hasattr(exif, 'get_ifd') and 0x8769 in exif else {}
        for tag, key in _FIELDS:
            value = exif.get(tag, nested.get(tag))
            if value is None or isinstance(value, (bytes, bytearray, tuple, list, dict)):
                continue
            text = str(value).strip()
            try:
                if tag == 33434:
                    from fractions import Fraction
                    text = f'{Fraction(float(value)).limit_denominator(100000)} s'
                elif tag in (33437, 37386):
                    text = ('f/{:g}' if tag == 33437 else '{:g} mm').format(float(value))
            except (ValueError, TypeError, OverflowError, ZeroDivisionError):
                pass
            if text and len(text) <= 160 and all(c.isprintable() for c in text):
                result['fields'].append((key, text))
        stat = os.stat(path)
        if (stat.st_size, stat.st_mtime_ns) != stamp:
            return {'fields': []}
    except Exception:
        _logger.debug("source hover details read failed: %s", path, exc_info=True)
        return {'fields': []}
    return result


class _Signals(QObject):
    done = pyqtSignal(object, object)


class _Read(QRunnable):
    def __init__(self, request, signals):
        super().__init__()
        self.request, self.signals = request, signals

    def run(self):
        self.signals.done.emit(self.request, _read_details(*self.request[3:6]))


class SourceHover(QObject):
    def __init__(self, manager, view):
        super().__init__(view)
        self.manager = manager
        self.view = view
        self.generation = 0
        self.serial = 0
        self.running = False
        self.pending = None
        self.signals = _Signals()
        self.signals.done.connect(self._finished)
        view.viewport().installEventFilter(self)
        view.verticalScrollBar().valueChanged.connect(self.invalidate)
        view.horizontalScrollBar().valueChanged.connect(self.invalidate)

    def _reset_pending(self):
        self.serial += 1
        self.pending = None

    def invalidate(self):
        self.generation += 1
        self._reset_pending()
        QToolTip.hideText()

    def eventFilter(self, watched, event):
        etype = event.type()
        if etype == QEvent.Type.ToolTip:
            item = self.view.itemAt(event.pos())
            if item is None:
                self._reset_pending()
                QToolTip.hideText()
            else:
                self.show_row(self.view.row(item), event.globalPos())
            return True
        if etype == QEvent.Type.Hide:
            self.invalidate()
        elif etype in (QEvent.Type.Leave, QEvent.Type.MouseMove):
            self._reset_pending()
        return False

    def show_row(self, row, position):
        window = self.manager.window
        frames = getattr(window, 'raw_images', ())
        names = getattr(window, 'image_filenames', ())
        if not (0 <= row < len(frames) and row < len(names)):
            return
        item = self.view.item(row)
        if item is None or item.isHidden():
            return
        frame = frames[row]
        paths = getattr(window, 'image_source_paths', ()) or ()
        path = getattr(frame, 'path', None) or (paths[row] if row < len(paths) else '')
        name = str(names[row])
        page = getattr(frame, 'page', None)
        if page is None and path and str(path).lower().endswith(('.tif', '.tiff')):
            match = re.search(r'_page_(\d+)\.tiff?$', name, re.IGNORECASE)
            if match:
                page = -int(match.group(1))
        self.serial += 1
        request = (
            self.generation, self.serial, row, path, page,
            getattr(frame, 'fingerprint', None), name,
            getattr(frame, 'shape', ()), getattr(frame, 'native_shape', ()),
            position, frame,
        )
        self._show_tooltip(item, request, {})
        if not path:
            return
        if self.running:
            self.pending = request
        else:
            self._start(request)

    def _start(self, request):
        self.running = True
        QThreadPool.globalInstance().start(_Read(request, self.signals))

    def _show_tooltip(self, item, request, details):
        text = self._format(request, details, item.toolTip())
        QToolTip.showText(request[9], text, self.view.viewport(), self.view.visualItemRect(item))

    def _finished(self, request, details):
        self.running = False
        window = getattr(self.manager, 'window', None)
        if not is_qobject_alive(self.view) or window_unavailable(window) or not self.view.isVisible():
            self.pending = None
            return
        generation, serial, row = request[:3]
        frames = getattr(window, 'raw_images', ())
        item = self.view.itemAt(self.view.viewport().mapFromGlobal(QCursor.pos()))
        if (generation == self.generation and serial == self.serial
                and row < len(frames) and frames[row] is request[10]
                and item is not None and self.view.row(item) == row):
            self._show_tooltip(item, request, details)
        pending, self.pending = self.pending, None
        if pending is not None and pending[:2] == (self.generation, self.serial):
            self._start(pending)

    @staticmethod
    def _format(request, details, review):
        _, _, _, path, page, _, name, shape, native, _, _ = request
        lines = [html.escape(name)]
        if review:
            lines.append(html.escape(review))
        if path:
            lines.append(html.escape(str(path)))
        if page is not None and str(path).lower().endswith(('.tif', '.tiff')):
            lines.append(f"{trans.t('source_hover_page')}: {-page if page < 0 else page + 1}")
        if len(shape) >= 2:
            lines.append(f"{trans.t('source_hover_working')}: {shape[1]} × {shape[0]}")
        size = (native[1], native[0]) if len(native) >= 2 else details.get('size')
        if size:
            lines.append(f"{trans.t('source_hover_original')}: {size[0]} × {size[1]}")
        lines.extend(f"{trans.t(key)}: {html.escape(value)}" for key, value in details.get('fields', ()))
        return '<br>'.join(lines)
