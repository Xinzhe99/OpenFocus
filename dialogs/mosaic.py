"""Source placement, bounded planning, control points and mosaic export."""
from dataclasses import dataclass, replace
import math
import os
import threading

import cv2
import numpy as np
from PyQt6.QtCore import QEvent, QPointF, QRectF, QSignalBlocker, Qt, QThread, QTimer, pyqtSignal
from PyQt6.QtGui import QIcon, QPainter, QPalette, QTransform
import PyQt6.QtWidgets as _qt_widgets
from PyQt6.QtWidgets import (
    QAbstractItemView, QApplication, QComboBox, QDialog, QDialogButtonBox, QDoubleSpinBox,
    QFormLayout, QGraphicsItem, QGraphicsPixmapItem, QGraphicsScene, QGraphicsView, QLabel,
    QListWidget, QListWidgetItem, QProgressBar, QScrollArea, QSlider, QSpinBox, QSplitter,
    QTabWidget, QWidget,
)

from core.microscope_scan import fuse_scan, read_scan_csv, write_microscope_tiff
from core.mosaic import (
    auto_align, canvas_bounds, grid_transforms, initial_transforms, make_frame,
    plan_mosaic, preview_mosaic, render_mosaic,
)
from core.registration import RegistrationCancelled
from core.resource_policy import heavy_job, require_memory
from dialogs.mosaic_control_points import MosaicControlPointsDialog
from dialogs.mosaic_mask import MosaicMaskDialog
from dialogs.mosaic_panels import MosaicSettingsPanel
from dialogs.mosaic_scan import MosaicScanPreview
from locales import trans
from ui._qt_builders import make_button, make_hbox, make_vbox
from ui.context_help import register_help_target
from utils.file_dialogs import FileDialog, filter_suffix
from utils.image_utils import cv2_to_pixmap, imwrite_auto
from utils.memory import InsufficientMemoryError
from utils.path_identity import same_path
from utils.platform_utils import configure_native_worker_stack
from utils.settings_store import (
    get_last_dialog_dir, image_save_dir, image_save_filter, remember_image_save, set_last_dialog_dir,
)

_GRID_COMBOS = (
    ("grid_order", "mosaic_capture_order", (("mosaic_by_row", "byrow"), ("mosaic_by_column", "bycolumn"))),
    ("grid_direction", "mosaic_capture_direction", (("mosaic_unidirectional", "unidirectional"), ("mosaic_zigzag", "zigzag"))),
    ("grid_corner", "mosaic_start_corner", (
        ("mosaic_top_left", "topleft"), ("mosaic_top_right", "topright"),
        ("mosaic_bottom_left", "bottomleft"), ("mosaic_bottom_right", "bottomright"),
    )),
)
_GRID_POS_SPINS = (
    ("grid_rows", "mosaic_grid_rows", QSpinBox, 1, 10000, None, None, None, None, False),
    ("grid_cols", "mosaic_grid_cols", QSpinBox, 1, 10000, 2, None, None, None, False),
    ("grid_overlap", "mosaic_grid_overlap", QDoubleSpinBox, 0, 95, 20, None, None, " %", False),
    ("x_spin", "label_x", QDoubleSpinBox, -1000000000, 1000000000, None, 1, 1, None, True),
    ("y_spin", "label_y", QDoubleSpinBox, -1000000000, 1000000000, None, 1, 1, None, True),
    ("scale_spin", "mosaic_scale", QDoubleSpinBox, 0.01, 10000, 100, 3, None, " %", False),
    ("rotation_spin", "mosaic_rotation", QDoubleSpinBox, -180, 180, None, 3, None, " °", False),
)


def _check_cancel(cancel):
    if cancel is not None and cancel():
        raise RegistrationCancelled()


def _wrap_scroll(widget: QWidget) -> QScrollArea:
    scroll = QScrollArea()
    scroll.setWidgetResizable(True)
    scroll.setWidget(widget)
    return scroll


def _preview_budget(shapes):
    """Return retained BGR, Qt pixels, generation and conversion bytes."""
    areas, temporary = [], 0
    for height, width in shapes:
        scale = min(1.0, 1024 / max(height, width))
        w, h = max(1, round(width * scale)), max(1, round(height * scale))
        area = w * h
        areas.append(area)
        temporary = max(temporary, 64 * area + 16 * (w + h))
    return sum(areas) * 3, sum(areas) * 4, temporary, max(areas, default=0) * 4


def _admit_previews(shapes, decoder_bytes=0):
    require_memory(sum(_preview_budget(shapes)) + decoder_bytes)


def _decode_pages(path, cancel, headers=None):
    """Use the shared iterator with independent disk-backed storage per page."""
    from core.frame_storage import store_frame
    from core.image_loader import _DecodeCancelled, iter_decoded_sources
    from core.source_frames import frame_resolution_bytes, scan_source

    _check_cancel(cancel)
    headers = scan_source(path, header_only=True, should_cancel=cancel) if headers is None else headers
    require_memory(max((frame_resolution_bytes(f) for f in headers), default=0))
    decoder = iter_decoded_sources([path], 1.0, thread_count=1, should_cancel=cancel, allow_transparent_png=True, disk_backed=True)
    try:
        item = next(decoder)
        if item.error is not None:
            raise item.error
        if not item.pages:
            raise ValueError(trans.t("mosaic_source_decode_failed").format(path=path))
        pages = []
        for image in item.pages:
            _check_cancel(cancel)
            pages.append(image if isinstance(image, np.memmap) else store_frame(image, prefer_ram=False))
        return tuple(pages)
    except _DecodeCancelled as error:
        raise RegistrationCancelled() from error
    finally:
        decoder.close()


def _source_exif(path, page=0):
    from core.image_loader import _read_exif_bytes
    if not page:
        return bytes(_read_exif_bytes(path) or b"")
    from PIL import Image
    from utils.image_utils import export_exif, read_image_exif
    with Image.open(path) as image:
        image.seek(page)
        metadata = read_image_exif(image)
        safe = export_exif(metadata.tobytes()) if metadata else None
        return safe.tobytes() if safe is not None else b""


def _exposure_time(exif):
    if not exif:
        return None
    from PIL import Image
    try:
        metadata = Image.Exif()
        metadata.load(exif)
        value = metadata.get(33434)
        if value is None:
            value = metadata.get_ifd(34665).get(33434)
        if isinstance(value, tuple) and len(value) == 2:
            value = value[0] / value[1]
        seconds = float(value)
        return seconds if math.isfinite(seconds) and seconds > 0 else None
    except (ValueError, TypeError, KeyError, OSError, ZeroDivisionError, SyntaxError):
        return None


def _mask_preview(mask, shape):
    if mask is None:
        return None
    height, width = shape
    step = max(1, math.ceil(mask.shape[0] / height), math.ceil(mask.shape[1] / width))
    sample = mask[::step, ::step]
    if sample.dtype.kind == "b":
        sample = sample.astype(np.uint8) * 255
    return cv2.resize(sample, (width, height), interpolation=cv2.INTER_NEAREST)


def _paint_mask(base, shape, strokes, cancel, progress):
    """Commit pending native circles into a new mapping; never mutate the base."""
    if not strokes:
        return base
    from core.frame_storage import create_frame
    dtype = base.dtype if base is not None and base.dtype.kind != "b" else np.dtype(np.uint8)
    maximum, (height, width) = np.iinfo(dtype).max, shape
    require_memory(min(128, height) * width * 24)
    mask = create_frame(shape, dtype)
    for y in range(0, height, 128):
        _check_cancel(cancel)
        mask[y:y + 128] = (maximum if base is None else
                           base[y:y + 128].astype(dtype) * maximum if base.dtype.kind == "b" else base[y:y + 128])
    total = max(1, len(strokes))
    for index, (cx, cy, radius, include) in enumerate(strokes):
        _check_cancel(cancel)
        left, right = max(0, math.ceil(cx - radius)), min(width, math.floor(cx + radius) + 1)
        top, bottom = max(0, math.ceil(cy - radius)), min(height, math.floor(cy + radius) + 1)
        if left < right and top < bottom:
            xx = (np.arange(left, right, dtype=np.float64) - cx) ** 2
            for y in range(top, bottom, 128):
                _check_cancel(cancel)
                end = min(bottom, y + 128)
                yy = (np.arange(y, end, dtype=np.float64) - cy) ** 2
                mask[y:end, left:right][yy[:, None] + xx[None, :] <= radius * radius] = maximum if include else 0
        progress(index + 1, total)
    mask.flush()
    return mask


@dataclass(frozen=True)
class _ExportResult:
    plan: object
    path: str


class _Worker(QThread):
    result = pyqtSignal(object)
    error = pyqtSignal(str)
    cancelled = pyqtSignal()
    progress = pyqtSignal(int, int)

    def __init__(self, operation, parent=None):
        super().__init__(parent)
        configure_native_worker_stack(self)
        self.operation, self._stop = operation, threading.Event()

    def cancel(self):
        self._stop.set()

    def run(self):
        try:
            with heavy_job(self._stop.is_set):
                value = self.operation(self._stop.is_set, self.progress.emit)
            if self._stop.is_set() and not isinstance(value, _ExportResult):
                raise RegistrationCancelled()
        except (RegistrationCancelled, InterruptedError):
            self.cancelled.emit()
        except Exception as exc:
            self.cancelled.emit() if self._stop.is_set() else self.error.emit(str(exc))
        else:
            self.result.emit(value)


class _TileItem(QGraphicsPixmapItem):
    def __init__(self, index, pixmap, callback):
        super().__init__(pixmap)
        self.index, self.callback = index, callback
        flags = QGraphicsItem.GraphicsItemFlag
        self.setFlags(flags.ItemIsMovable | flags.ItemIsSelectable | flags.ItemSendsGeometryChanges)
        self.setTransformationMode(Qt.TransformationMode.SmoothTransformation)

    def itemChange(self, change, value):
        value = super().itemChange(change, value)
        ch = QGraphicsItem.GraphicsItemChange
        if change in (ch.ItemPositionHasChanged, ch.ItemSelectedHasChanged):
            self.callback(self, change)
        return value


class _Canvas(QGraphicsView):
    def __init__(self, scene, parent=None):
        super().__init__(scene, parent)
        self.setRenderHints(QPainter.RenderHint.Antialiasing | QPainter.RenderHint.SmoothPixmapTransform)
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.setMinimumSize(280, 240)

    def wheelEvent(self, event):
        factor = 1.15 if event.angleDelta().y() > 0 else 1 / 1.15
        self.scale(factor, factor)
        event.accept()


class _MosaicList(QListWidget):
    """Paint the empty-state invitation without intercepting list events."""

    def __init__(self, parent=None):
        super().__init__(parent)
        trans.languageChanged.connect(self._refresh_hint)

    def _refresh_hint(self):
        self.viewport().update()

    def paintEvent(self, event):
        super().paintEvent(event)
        if self.count():
            return
        painter = QPainter(self.viewport())
        font = self.font()
        if font.pointSizeF() > 0:
            font.setPointSizeF(max(8.0, font.pointSizeF() - 1.0))
        font.setBold(False)
        painter.setFont(font)
        painter.setPen(self.palette().color(QPalette.ColorGroup.Disabled, QPalette.ColorRole.Text))
        painter.drawText(self.viewport().rect().adjusted(14, 12, -14, -12),
                         Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap, trans.t("mosaic_drop_hint"))


class MosaicDialog(QDialog):
    """Arrange fused images and calibrated microscope views independently of the source stack."""

    def __init__(self, window_main, parent=None):
        super().__init__(parent or window_main)
        self.window_main = window_main
        self.setWindowTitle(trans.t("mosaic_title"))
        self.setWindowFlags(self.windowFlags() | Qt.WindowType.WindowMaximizeButtonHint)
        if screen := (self.screen() or QApplication.primaryScreen()):
            avail = screen.availableGeometry()
            self.resize(min(1600, max(480, avail.width() - 80)), min(950, max(360, avail.height() - 100)))
        else:
            self.resize(1500, 900)
        self.frames, self.transforms, self._placed, self.items = [], [], [], []
        self.connected, self.preview_opacities, self._output_source_paths = [], [], []
        self.worker = self._plan = self._alignment = self._preview_item = self.qa = None
        self._cp_dialog = self._mask_dialog = self._mask_imported = self._scan_calibration = self._scan_preview = None
        self._close_pending = self._updating = False
        self._revision, self._plan_revision = 0, -1
        self.control_points = self._selected_points = self._scan_source_paths = ()
        self._build_ui()
        self.setAcceptDrops(True)
        for target in (self.list, self.list.viewport(), self.canvas, self.canvas.viewport()):
            target.setAcceptDrops(True)
            target.installEventFilter(self)
        self.scene.selectionChanged.connect(self._scene_selection_changed)
        self._refresh_controls()

    def _btn(self, key: str, slot=None, *, object_name: str | None = None, tooltip_key: str | None = None):
        btn = make_button(trans.t(key), slot, object_name=object_name, auto_default=False,
                          tooltip=trans.t(tooltip_key) if tooltip_key else None)
        self._button_keys.append((btn, key, tooltip_key))
        return btn

    def _source_row(self, form, key, widget):
        label = QLabel(trans.t(key))
        label.setWordWrap(True)
        label.setBuddy(widget)
        form.addRow(label, widget)
        self._source_labels.append((label, key))

    def _build_ui(self):
        outer = make_vbox(self)
        self._source_labels, self._button_keys = [], []
        splitter = QSplitter(Qt.Orientation.Horizontal)
        outer.addWidget(splitter, 1)

        panel = QWidget()
        panel.setMinimumWidth(220)
        left = make_vbox(panel, margins=0)
        self.list = _MosaicList()
        self.list.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.list.setDragDropMode(QAbstractItemView.DragDropMode.NoDragDrop)
        self.list.setMinimumHeight(120)
        left.addWidget(self.list, 1)

        import_row = make_hbox(margins=0)
        self.add_files = self._btn("mosaic_add_files", self._add_files)
        self.add_outputs = self._btn("mosaic_add_outputs", self._add_outputs)
        import_row.addWidget(self.add_files)
        import_row.addWidget(self.add_outputs)
        left.addLayout(import_row)

        for attr, key, slot, obj, tip in (
            ("remove", "batch_btn_remove", self._remove_selected, None, None),
            ("mask_button", "mosaic_mask", self._edit_mask, None, None),
            ("add_folder", "action_open_folder", self._add_folder, None, None),
            ("add_scan", "microscope_scan", self._add_scan, "mosaicImportMicroscopeScan", "ctx_help_mosaic_scan_body"),
        ):
            btn = self._btn(key, slot, object_name=obj, tooltip_key=tip)
            setattr(self, attr, btn)
            left.addWidget(btn)

        manual_hint = "\n\n".join((trans.t("mosaic_intro"), trans.t("mosaic_manual")))
        spin_widgets = {}
        for attr, label_key, cls, lo, hi, val, dec, step, sfx, use_tip in _GRID_POS_SPINS:
            spin = cls()
            spin.setRange(lo, hi)
            if dec is not None:
                spin.setDecimals(dec)
            if step is not None:
                spin.setSingleStep(step)
            if sfx is not None:
                spin.setSuffix(sfx)
            if val is not None:
                spin.setValue(val)
            if use_tip:
                spin.setToolTip(manual_hint)
            setattr(self, attr, spin)
            spin_widgets[attr] = (label_key, spin)

        grid = QFormLayout()
        grid.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
        for attr in ("grid_rows", "grid_cols"):
            self._source_row(grid, *spin_widgets[attr])
        for attr, label_key, items in _GRID_COMBOS:
            combo = QComboBox()
            for key, value in items:
                combo.addItem(trans.t(key), value)
            setattr(self, attr, combo)
            self._source_row(grid, label_key, combo)
        self._source_row(grid, *spin_widgets["grid_overlap"])
        left.addLayout(grid)

        self.grid_apply = self._btn("mosaic_apply_grid", self._apply_grid)
        self.grid_hint = QLabel()
        self.grid_hint.setWordWrap(True)
        left.addWidget(self.grid_apply)
        left.addWidget(self.grid_hint)

        position = QFormLayout()
        position.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
        self.opacity = QSlider(Qt.Orientation.Horizontal)
        self.opacity.setRange(10, 100)
        self.opacity.setValue(100)
        self.opacity.setToolTip(trans.t("mosaic_preview_hint"))
        for attr in ("x_spin", "y_spin", "scale_spin", "rotation_spin"):
            self._source_row(position, *spin_widgets[attr])
        self._source_row(position, "mosaic_opacity", self.opacity)
        left.addLayout(position)

        self.auto = self._btn("mosaic_auto", self._auto_align)
        self.fit = self._btn("label_fit", self._fit)
        self.size_label = QLabel("")
        self.size_label.setWordWrap(True)
        left.addWidget(self.size_label)

        assistant = QWidget()
        assistant_layout = make_vbox(assistant)
        self._assistant_intro = QLabel(trans.t("mosaic_intro"))
        self._assistant_intro.setWordWrap(True)
        assistant_layout.addWidget(self._assistant_intro)
        self._assistant_buttons = []
        for key, callback in (("mosaic_add_files", self._add_files), ("action_open_folder", self._add_folder),
                              ("mosaic_add_outputs", self._add_outputs), ("microscope_scan", self._add_scan)):
            is_scan = key == "microscope_scan"
            btn = self._btn(key, callback, object_name="mosaicAssistantImportMicroscopeScan" if is_scan else None,
                            tooltip_key="ctx_help_mosaic_scan_body" if is_scan else None)
            assistant_layout.addWidget(btn)
            self._assistant_buttons.append((btn, key))

        self.cp_button = self._btn("mosaic_control_points", self._edit_control_points)
        for widget in (self.auto, self.cp_button, self.fit):
            assistant_layout.addWidget(widget)
        assistant_layout.addStretch()

        self.tabs = QTabWidget()
        self.settings = MosaicSettingsPanel()
        self.tabs.addTab(assistant, trans.t("mosaic_assistant"))
        self.tabs.addTab(_wrap_scroll(panel), trans.t("mosaic_sources"))
        self.tabs.addTab(_wrap_scroll(self.settings), trans.t("mosaic_editor"))
        self.tabs.setMinimumWidth(300)
        splitter.addWidget(self.tabs)

        self.scene = QGraphicsScene(self)
        self.canvas = _Canvas(self.scene)
        self.canvas.setToolTip(manual_hint)
        splitter.addWidget(self.canvas)
        splitter.setStretchFactor(1, 1)
        splitter.setSizes([410, 1120])

        self.status = QLabel(trans.t("mosaic_empty"))
        self.status.setWordWrap(True)
        outer.addWidget(self.status)
        self.progress = QProgressBar()
        self.progress.setVisible(False)
        outer.addWidget(self.progress)

        footer = make_hbox(margins=0)
        footer.addStretch(1)
        for attr, key, slot in (("preview_button", "mosaic_preview", self._preview), ("cancel", "btn_cancel", self._cancel),
                                ("save", "mosaic_save", self._save), ("close_button", "btn_close", self.close)):
            btn = self._btn(key, slot)
            setattr(self, attr, btn)
            footer.addWidget(btn)
        self.cancel.setVisible(False)
        outer.addLayout(footer)

        for widget, topic in (
            (self.add_scan, "mosaic_scan"), (self._assistant_buttons[-1][0], "mosaic_scan"),
            (panel, "mosaic_layout"), (assistant, "mosaic_align"), (self.canvas, "mosaic_align"),
            (self.auto, "mosaic_align"), (self.cp_button, "mosaic_control_points"),
            (self.mask_button, "mosaic_mask"), (self.preview_button, "mosaic_export"), (self.save, "mosaic_export"),
        ):
            register_help_target(widget, topic)

        for sig, slot in (
            (self.grid_rows.valueChanged, self._refresh_controls), (self.grid_cols.valueChanged, self._refresh_controls),
            (self.list.currentRowChanged, self._select_row), (self.x_spin.valueChanged, self._position_changed),
            (self.y_spin.valueChanged, self._position_changed), (self.scale_spin.valueChanged, self._geometry_changed),
            (self.rotation_spin.valueChanged, self._geometry_changed), (self.opacity.valueChanged, self._opacity_changed),
            (self.settings.changed, self._settings_changed), (self.settings.overlaysChanged, self._overlay_changed),
            (self.settings.sourceSelected, self.list.setCurrentRow), (trans.languageChanged, self._retranslate),
        ):
            sig.connect(slot)

    def _refresh_controls(self):
        busy, selected = self.worker is not None, 0 <= self.list.currentRow() < len(self.frames)
        planar, calibrated = self.settings.projection.currentData() is None, self._scan_calibration is not None
        normal_import = not busy and not calibrated
        scan_import = not busy and not self.frames and self._scan_preview is None
        count = self.grid_rows.value() * self.grid_cols.value()
        grid_enabled = normal_import and planar
        self.grid_hint.setText(trans.t("mosaic_grid_hint").format(cells=count, count=len(self.frames)))
        self.grid_hint.setVisible(not calibrated)
        for widgets, enabled in (
            ((self.add_files, self.add_outputs, self.add_folder), normal_import),
            ((self.add_scan,), scan_import),
            ((self.grid_apply,), grid_enabled and bool(self.frames) and count == len(self.frames)),
            ((self.grid_rows, self.grid_cols, self.grid_order, self.grid_direction, self.grid_corner, self.grid_overlap), grid_enabled),
            ((self.x_spin, self.y_spin, self.scale_spin, self.rotation_spin), not busy and planar and selected),
            ((self.remove, self.opacity, self.mask_button), not busy and selected),
            ((self.auto, self.cp_button), not busy and len(self.frames) >= 2),
            ((self.fit,), bool(self.frames)),
            ((self.save, self.preview_button), not busy and bool(self.frames)),
            ((self.list, self.settings), not busy),
            ((self.settings.projection, self.settings.hdr_mode), not calibrated),
            ((self.cancel,), busy),
        ):
            for w in widgets:
                w.setEnabled(enabled)
        for button, key in self._assistant_buttons:
            button.setEnabled(scan_import if key == "microscope_scan" else normal_import)
        if self._cp_dialog is not None:
            self._cp_dialog.set_busy(busy)
        for item in self.items:
            item.setFlag(QGraphicsItem.GraphicsItemFlag.ItemIsMovable, not busy and planar)
            item.setFlag(QGraphicsItem.GraphicsItemFlag.ItemIsSelectable, not busy)
        self.cancel.setVisible(busy)
        self.progress.setVisible(busy)

    def _run(self, operation, status, success, settled=None, *, telemetry_feature=None):
        if self.worker is not None:
            return
        import time as _time
        from ui.progress import show_waiting
        from utils.feature_telemetry import is_feature_telemetry_enabled, profile_stack_inputs, record_feature_event

        started_at = _time.monotonic()
        frame_profile = (
            profile_stack_inputs(
                frames=[getattr(f, "image", f) for f in self.frames],
                paths=[getattr(f, "source_path", "") for f in self.frames if getattr(f, "source_path", "")],
            ) if telemetry_feature is not None and is_feature_telemetry_enabled() else {}
        )

        def emit_telemetry(outcome, error_code=None):
            if telemetry_feature is not None:
                extra = {"error_code": error_code} if error_code is not None else {}
                record_feature_event(feature=telemetry_feature, outcome=outcome, source="gui",
                                     duration_ms=int(round((_time.monotonic() - started_at) * 1000)), **extra, **frame_profile)

        self.status.setText(status)
        show_waiting(self.progress)
        worker = self.worker = _Worker(operation, self)
        worker.progress.connect(self._progress)

        def deliver(value):
            if self.worker is worker and not self._close_pending and (not worker._stop.is_set() or isinstance(value, _ExportResult)):
                try:
                    success(value)
                    emit_telemetry("success")
                except Exception as error:
                    emit_telemetry("failed", error)
                    self._error(str(error))

        def failed(error):
            emit_telemetry("failed", error)
            if not self._close_pending:
                self._error(error)

        def on_cancelled():
            emit_telemetry("cancelled")
            self.status.setText(trans.t("compare_cancelled"))

        def finished():
            if self.worker is worker:
                self.worker = None
                if settled is not None:
                    settled()
                self._refresh_controls()
                self._select_row(self.list.currentRow(), restore_placement=False)
                if self._close_pending:
                    self.close()

        worker.result.connect(deliver)
        worker.error.connect(failed)
        worker.cancelled.connect(on_cancelled)
        worker.finished.connect(finished)
        worker.finished.connect(worker.deleteLater)
        self._refresh_controls()
        worker.start()

    def _progress(self, value, total):
        self.progress.setRange(0, max(1, total))
        self.progress.setValue(value)

    def _error(self, error):
        self.status.setText(trans.t("alignment_report_failed"))
        _qt_widgets.QMessageBox.warning(self, trans.t("mosaic_title"), f"{self.status.text()}\n{error}")

    @staticmethod
    def _drop_paths(event):
        return [path for url in event.mimeData().urls() if url.isLocalFile() and (path := url.toLocalFile())]

    def dragEnterEvent(self, event):
        event.acceptProposedAction() if (self.worker is None and self._scan_calibration is None and self._drop_paths(event)) else event.ignore()

    def dragMoveEvent(self, event):
        self.dragEnterEvent(event)

    def dropEvent(self, event):
        paths = self._drop_paths(event)
        if self.worker is not None or self._scan_calibration is not None or not paths:
            event.ignore()
            return
        event.setDropAction(Qt.DropAction.CopyAction)
        event.accept()
        self._import_paths(paths, skipped=len(event.mimeData().urls()) - len(paths))

    def eventFilter(self, watched, event):
        etype = event.type()
        if etype in (QEvent.Type.DragEnter, QEvent.Type.DragMove):
            self.dragEnterEvent(event)
            return True
        if etype == QEvent.Type.Drop:
            self.dropEvent(event)
            return True
        if (etype == QEvent.Type.KeyPress and event.key() in (Qt.Key.Key_Delete, Qt.Key.Key_Backspace)
                and event.modifiers() == Qt.KeyboardModifier.NoModifier):
            self._remove_selected()
            return True
        return super().eventFilter(watched, event)

    def _add_folder(self):
        if self.worker is None and self._scan_calibration is None:
            if path := FileDialog.getExistingDirectory(self, trans.t("action_open_folder"), get_last_dialog_dir()):
                set_last_dialog_dir(path)
                self._import_paths([path])

    def _add_files(self):
        if self.worker is None and self._scan_calibration is None:
            paths, _ = FileDialog.getOpenFileNames(self, trans.t("mosaic_add_files"), get_last_dialog_dir(), trans.t("batch_image_filter"))
            if paths:
                set_last_dialog_dir(paths[0])
                self._import_paths(paths)

    def _add_scan(self):
        if self.worker is not None or self.frames or self._scan_preview is not None:
            return
        path, _ = FileDialog.getOpenFileName(self, trans.t("microscope_open_csv"), get_last_dialog_dir(), trans.t("microscope_csv_filter"))
        if not path:
            return
        set_last_dialog_dir(path)
        manifests = []

        def show_preview():
            if not manifests or self._close_pending:
                return
            scan = manifests.pop()
            self.status.clear()
            preview = self._scan_preview = MosaicScanPreview(scan, self)
            preview.accepted.connect(lambda: self._start_scan(scan))
            preview.finished.connect(lambda _c: (
                setattr(self, "_scan_preview", None),
                self.status.setText(trans.t("mosaic_empty")) if self.worker is None and not self.frames else None,
                self._refresh_controls(),
            ))
            preview.open()

        self._run(lambda cancel, _p: read_scan_csv(path, should_cancel=cancel), trans.t("microscope_inspecting"), manifests.append, settled=show_preview)

    def _start_scan(self, scan):
        def complete(result):
            self._append_frames(result.frames, placements=result.transforms)
            self.settings.projection.setCurrentIndex(0)
            self.settings.hdr_mode.setCurrentIndex(self.settings.hdr_mode.findData("off"))
            self._scan_calibration, self._scan_source_paths = result.calibration, scan.source_paths
            self._update_size()
            self.status.setText(trans.t("microscope_fused").format(count=len(result.frames)))

        self._run(lambda cancel, progress: fuse_scan(scan, should_cancel=cancel, progress=progress), trans.t("microscope_fusing"), complete)

    def _import_paths(self, sources, skipped=0):
        if self.worker is not None or self._scan_calibration is not None or not sources:
            return
        sources, skipped_count = tuple(sources), skipped
        existing = tuple(frame.source_path for frame in self.frames if frame.source_path)

        def load(cancel, progress):
            from core.image_loader import ImageStackLoader, _read_icc_profile
            from core.source_frames import frame_resolution_bytes, scan_source
            from utils.sorting import natural_sort_key

            paths, seen, skipped_total = [], list(existing), skipped_count

            def include(path):
                nonlocal skipped_total
                _check_cancel(cancel)
                if os.path.splitext(path)[1].lower() not in ImageStackLoader.SUPPORTED_FORMATS or any(same_path(path, p) for p in seen):
                    skipped_total += 1
                else:
                    paths.append(path)
                    seen.append(path)

            for source in sources:
                _check_cancel(cancel)
                if os.path.isdir(source):
                    names = sorted(os.listdir(source), key=natural_sort_key)
                    skipped_total += not names
                    for name in names:
                        path = os.path.join(source, name)
                        include(path) if os.path.isfile(path) else (skipped_total := skipped_total + 1)
                elif os.path.isfile(source):
                    include(source)
                else:
                    skipped_total += 1
            paths.sort(key=natural_sort_key)
            headers = [scan_source(path, header_only=True, should_cancel=cancel) for path in paths]
            remaining = [tuple(header.shape[:2]) for group in headers for header in group]
            decoder = max((frame_resolution_bytes(h) for group in headers for h in group), default=0)
            _admit_previews(remaining, decoder)
            result = []
            for index, path in enumerate(paths):
                _check_cancel(cancel)
                pages = _decode_pages(path, cancel, headers[index])
                remaining = [tuple(image.shape[:2]) for image in pages] + remaining[len(headers[index]):]
                _admit_previews(remaining, decoder)
                for page, image in enumerate(pages):
                    exif = _source_exif(path, page)
                    name = os.path.basename(path) + (f" [{page + 1}]" if len(pages) > 1 else "")
                    result.append(make_frame(name, image, path, preview_size=1024,
                                             icc_profile=_read_icc_profile(path, page=page),
                                             exif=exif, exposure_time=_exposure_time(exif)))
                    remaining.pop(0)
                progress(index + 1, len(paths))
            return result, skipped_total

        self._run(load, trans.t("msg_loading_stack"), lambda res: (
            self._append_frames(res[0]),
            self.status.setText(trans.t("mosaic_import_status").format(added=len(res[0]), skipped=res[1], total=len(self.frames))),
        ))

    def _add_outputs(self):
        if self.worker is not None or self._scan_calibration is not None:
            return
        manager, output_list = getattr(self.window_main, "output_manager", None), getattr(self.window_main, "output_list", None)
        records = ([r for row in range(output_list.count())
                    if (r := manager.record_for_row(row)) is not None and isinstance(r.image, np.ndarray)]
                   if manager is not None and output_list is not None else [])
        if not records:
            _qt_widgets.QMessageBox.information(self, trans.t("mosaic_title"), trans.t("msg_export_all_none"))
            return
        picker = QDialog(self)
        picker.setWindowTitle(trans.t("label_outputs_all"))
        layout = make_vbox(picker)
        choices = QListWidget()
        choices.setToolTip(trans.t("mosaic_choose_hint"))
        choices.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        for record in records:
            choices.addItem(record.label)
        layout.addWidget(choices)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(picker.accept)
        buttons.rejected.connect(picker.reject)
        layout.addWidget(buttons)
        if picker.exec() != QDialog.DialogCode.Accepted:
            return
        if not (chosen := [records[choices.row(item)] for item in choices.selectedItems()]):
            return
        snapshots = tuple(
            (str(r.label), r.image, bytes(getattr(r.context, "icc_profile", r.icc_profile) or b""),
             bytes(getattr(r, "source_exif", b"") or b""), tuple(r.source_paths), str(r.export_path or ""))
            for r in chosen
        )

        def prepare(cancel, progress):
            from core.frame_storage import create_frame
            result, protected = [], []
            _admit_previews([img.shape[:2] for _, img, *_ in snapshots], max((img.nbytes for _, img, *_ in snapshots), default=0))
            for index, (label, image, icc, exif, source_paths, exported) in enumerate(snapshots):
                _check_cancel(cancel)
                copied = create_frame(image.shape, image.dtype)
                for y in range(0, image.shape[0], 128):
                    _check_cancel(cancel)
                    copied[y:y + 128] = image[y:y + 128]
                if isinstance(copied, np.memmap):
                    copied.flush()
                result.append(make_frame(label, copied, preview_size=1024, icc_profile=icc, exif=exif, exposure_time=_exposure_time(exif)))
                protected.extend(path for path in (*source_paths, exported) if path)
                progress(index + 1, len(snapshots))
            return result, tuple(protected)

        self._run(prepare, trans.t("msg_loading_stack"),
                  lambda val: (self._append_frames(val[0]), self._output_source_paths.extend(val[1])))

    def _append_frames(self, frames, *, placements=None):
        if not frames:
            return
        old, prev_frames = self._current_transforms(), self.frames
        prev_conn, prev_opacities, selected = self.connected, self.preview_opacities, self.list.currentRow()
        old_pixmaps, pixmaps = self._prepare_pixmaps(prev_frames), self._prepare_pixmaps([*prev_frames, *frames])
        preview = self._preview_item
        preview_state = (preview.pixmap(), preview.transform(), preview.pos(), preview.zValue()) if preview is not None else None
        try:
            self.frames = [*prev_frames, *frames]
            initial = initial_transforms(self.frames)[len(old):] if placements is None else placements
            self.transforms = [*old, *initial]
            self.preview_opacities = [*prev_opacities, *([1.0] * len(frames))]
            self.connected = [placements is not None] * len(self.frames)
            self.settings.set_frames(self.frames)
            self._rebuild(pixmaps)
        except Exception:
            self.frames, self.transforms, self.connected, self.preview_opacities = prev_frames, old, prev_conn, prev_opacities
            self.settings.set_frames(self.frames)
            self._rebuild(old_pixmaps)
            self.list.setCurrentRow(selected)
            if preview_state is not None:
                pixmap, transform, pos, z = preview_state
                item = self._preview_item = self.scene.addPixmap(pixmap)
                item.setTransform(transform)
                item.setPos(pos)
                item.setZValue(z)
                item.setTransformationMode(Qt.TransformationMode.SmoothTransformation)
                for tile in self.items:
                    tile.setVisible(False)
            raise
        self._placed.extend(placements is not None or index == 0 for index in range(len(old), len(self.frames)))
        self._invalidate_plan()
        self.list.setCurrentRow(len(self.frames) - 1)
        self.status.clear()
        QTimer.singleShot(0, self._fit)

    def _remove_selected(self):
        if self.worker is not None or not 0 <= (index := self.list.currentRow()) < len(self.frames):
            return
        self.transforms = self._current_transforms()
        for seq in (self.frames, self.transforms, self._placed, self.connected, self.preview_opacities):
            del seq[index]
        if not self.frames:
            self._scan_calibration, self._scan_source_paths = None, ()
        self.control_points = tuple(
            replace(cp, frame_a=cp.frame_a - (cp.frame_a > index), frame_b=cp.frame_b - (cp.frame_b > index))
            for cp in self.control_points if cp.frame_a != index and cp.frame_b != index
        )
        self._selected_points, self.qa = (), None
        self.settings.set_frames(self.frames)
        self._invalidate_plan()
        self._rebuild()
        self.list.setCurrentRow(min(index, len(self.frames) - 1))
        self.status.setText("" if self.frames else trans.t("mosaic_empty"))

    def _apply_grid(self):
        if self.worker is not None or not self.grid_apply.isEnabled():
            return
        self._invalidate_plan()
        self.transforms = grid_transforms(
            self.frames, self.grid_rows.value(), self.grid_cols.value(),
            order=self.grid_order.currentData(), direction=self.grid_direction.currentData(),
            start_corner=self.grid_corner.currentData(), overlap_pct=self.grid_overlap.value(),
        )
        self._placed, self.connected = [True] * len(self.frames), [False] * len(self.frames)
        self._rebuild()
        self.status.setText(trans.t("mosaic_grid_applied"))
        self._fit()

    def _prepare_pixmaps(self, frames):
        existing = {id(item._preview): (item._preview, item.pixmap()) for item in self.items}
        if areas := [f.preview.shape[0] * f.preview.shape[1] for f in frames
                     if id(f.preview) not in existing or existing[id(f.preview)][0] is not f.preview]:
            require_memory(4 * (sum(areas) + max(areas)))
        result = []
        for frame in frames:
            cached = existing.get(id(frame.preview))
            pixmap = cached[1] if cached is not None and cached[0] is frame.preview else cv2_to_pixmap(frame.preview)
            if pixmap.isNull():
                raise InsufficientMemoryError(trans.t("mosaic_preview_creation_failed"))
            result.append(pixmap)
        return result

    def _frame_label(self, index: int, frame) -> str:
        label = frame.name + ("  " + trans.t("mosaic_mask_present") if frame.mask is not None else "")
        return label + ("  " + trans.t("mosaic_unmatched_mark") if index > 0 and not self.connected[index] else "")

    def _rebuild(self, pixmaps=None):
        pixmaps = self._prepare_pixmaps(self.frames) if pixmaps is None else pixmaps
        selected = self.list.currentRow()
        self._updating = True
        try:
            self.scene.clear()
            self._preview_item = None
            self.list.clear()
            self.items = []
            for index, (frame, matrix) in enumerate(zip(self.frames, self.transforms)):
                pixmap = pixmaps[index]
                entry = QListWidgetItem(QIcon(pixmap), self._frame_label(index, frame))
                entry.setToolTip(frame.source_path or frame.name)
                self.list.addItem(entry)
                item = _TileItem(index, pixmap, self._item_changed)
                item._preview = frame.preview
                item.setToolTip(frame.name)
                item.setOpacity(self.preview_opacities[index])
                sx, sy = frame.image.shape[1] / frame.preview.shape[1], frame.image.shape[0] / frame.preview.shape[0]
                item.setTransform(QTransform(
                    matrix[0, 0] * sx, matrix[1, 0] * sx, 0, matrix[0, 1] * sy, matrix[1, 1] * sy, 0,
                    matrix[0, 2] - 0.5 * (matrix[0, 0] + matrix[0, 1]), matrix[1, 2] - 0.5 * (matrix[1, 0] + matrix[1, 1]), 1,
                ))
                item.setZValue(index)
                self.scene.addItem(item)
                self.items.append(item)
            self._update_size()
        finally:
            self._updating = False
        self._refresh_controls()
        self.list.setCurrentRow(min(selected, len(self.frames) - 1))
        self._select_row(self.list.currentRow())

    def _current_transforms(self):
        result = []
        for matrix, item in zip(self.transforms, self.items):
            current = matrix.copy()
            current[0, 2] += item.pos().x()
            current[1, 2] += item.pos().y()
            result.append(current)
        return result

    def _item_changed(self, item, change):
        if self._updating or self.worker is not None:
            return
        if change == QGraphicsItem.GraphicsItemChange.ItemPositionHasChanged:
            self._placed[item.index] = True
            self._invalidate_plan()
            self.connected = [False] * len(self.frames)
            for index, frame in enumerate(self.frames):
                self.list.item(index).setText(frame.name + ("  " + trans.t("mosaic_unmatched_mark") if index else ""))
            self.status.setText(trans.t("mosaic_manual"))
            self._update_size()
            if item.index == self.list.currentRow():
                self._sync_position(item.index)

    def _scene_selection_changed(self):
        if not self._updating and self.worker is None:
            selected = self.scene.selectedItems()
            index = selected[0].index if selected else -1
            self.list.setCurrentRow(index)
            self._select_row(index)

    def _select_row(self, index, restore_placement=True):
        if self._updating or self.worker is not None:
            return
        if restore_placement:
            self._show_placement()
        self.settings.select_frame(index)
        self._updating = True
        try:
            self.scene.clearSelection()
            if 0 <= index < len(self.items):
                self.items[index].setSelected(True)
                self._sync_position(index)
                with QSignalBlocker(self.opacity):
                    self.opacity.setValue(round(self.items[index].opacity() * 100))
        finally:
            self._updating = False
        self._refresh_controls()

    def _sync_position(self, index):
        transform = self._current_transforms()[index]
        with QSignalBlocker(self.x_spin), QSignalBlocker(self.y_spin):
            self.x_spin.setValue(float(transform[0, 2]))
            self.y_spin.setValue(float(transform[1, 2]))
        with QSignalBlocker(self.scale_spin), QSignalBlocker(self.rotation_spin):
            self.scale_spin.setValue(math.hypot(transform[0, 0], transform[1, 0]) * 100)
            self.rotation_spin.setValue(math.degrees(math.atan2(transform[1, 0], transform[0, 0])))

    def _position_changed(self):
        index = self.list.currentRow()
        if not (self._updating or self.worker is not None or not 0 <= index < len(self.items)):
            matrix = self.transforms[index]
            self.items[index].setPos(QPointF(self.x_spin.value() - matrix[0, 2], self.y_spin.value() - matrix[1, 2]))

    def _geometry_changed(self):
        index = self.list.currentRow()
        if self._updating or self.worker is not None or not 0 <= index < len(self.items):
            return
        self._invalidate_plan()
        self.transforms = self._current_transforms()
        angle, scale = math.radians(self.rotation_spin.value()), self.scale_spin.value() / 100
        a, b = scale * math.cos(angle), scale * math.sin(angle)
        self.transforms[index][:2, :2] = ((a, -b), (b, a))
        self._placed[index] = True
        self.connected = [False] * len(self.frames)
        self._rebuild()
        self.status.setText(trans.t("mosaic_manual"))

    def _opacity_changed(self, value):
        index = self.list.currentRow()
        if self.worker is None and 0 <= index < len(self.items):
            self.items[index].setOpacity(value / 100.0)
            self.preview_opacities[index] = value / 100.0

    def _update_size(self):
        if not self.frames:
            self.size_label.clear()
            return
        try:
            left, top, right, bottom = canvas_bounds(self.frames, self._current_transforms())
            calibration = self._scan_calibration
            if calibration is not None and (missing := calibration.missing_bounds):
                left, top = min(left, math.floor(missing[0])), min(top, math.floor(missing[1]))
                right, bottom = max(right, math.ceil(missing[2])), max(bottom, math.ceil(missing[3]))
            size = trans.t("mosaic_size").format(width=right - left, height=bottom - top)
            if calibration is not None:
                x, y = calibration.pixel_size_um
                size += "\n" + trans.t("microscope_spacing").format(x=f"{x:.12g}", y=f"{y:.12g}")
            self.size_label.setText(size)
        except (ValueError, OverflowError):
            self.size_label.setText(trans.t("mosaic_invalid"))

    def _fit(self):
        bounds = self._preview_item.sceneBoundingRect() if self._preview_item is not None else self.scene.itemsBoundingRect()
        if self._preview_item is None and self._scan_calibration is not None and (missing := self._scan_calibration.missing_bounds):
            x0, y0, x1, y1 = missing
            bounds = bounds.united(QRectF(x0 - 0.5, y0 - 0.5, x1 - x0, y1 - y0))
        if not bounds.isEmpty():
            self.scene.setSceneRect(bounds.adjusted(-20, -20, 20, 20))
            self.canvas.fitInView(self.scene.sceneRect(), Qt.AspectRatioMode.KeepAspectRatio)

    def _auto_align(self):
        self._align(tuple(cp for cp in self.control_points if cp.source == "manual"), detect_features=True)

    def _align(self, points, *, detect_features=False):
        if self.worker is not None or len(self.frames) < 2:
            return
        try:
            frames, transforms, spec, revision = self._snapshot()
            cameras = spec.cameras
            optimize_fov = bool(self.settings.optimize_fov.isChecked()) if cameras else False
        except (ValueError, TypeError) as error:
            self._error(str(error))
            return
        points, calibrated = tuple(points), self._scan_calibration is not None
        use_placements = all(c.yaw or c.pitch for c in cameras[1:]) if cameras else all(self._placed)

        def complete(result):
            if revision != self._revision:
                return
            self.transforms, self.connected = [matrix.copy() for matrix in result.transforms], list(result.connected)
            if not cameras:
                self._placed = [p or c for p, c in zip(self._placed, result.connected)]
            self.control_points, self._selected_points = tuple(result.control_points), ()
            if result.cameras:
                self.settings.set_cameras(result.cameras)
            self._invalidate_plan()
            self._alignment, self.qa = result, result.qa
            self._rebuild()
            if self._cp_dialog is not None:
                self._cp_dialog.set_result(self.transforms, self.qa, self.control_points, cameras=result.cameras)
            if self.qa is not None:
                self.status.setText(trans.t("mosaic_qa_status").format(
                    points=self.qa.cp_count, weak=sum(pair.weak for pair in self.qa.pairs),
                    disconnected=len(self.qa.disconnected_indices), residual=self.qa.residual_p95,
                ))
            else:
                self.status.setText(trans.t("mosaic_unmatched").format(count=sum(not v for v in result.connected)))
            self._fit()

        self._run(
            lambda cancel, progress: auto_align(
                frames, transforms, cancel, progress, control_points=points, cameras=cameras,
                optimize_fov=optimize_fov, detect_features=detect_features,
                overlap_only=calibrated, use_placements=use_placements,
            ),
            trans.t("render_stage_align"), complete, telemetry_feature="stitch",
        )

    def _snapshot(self):
        frames = tuple(self.frames)
        transforms = tuple(matrix.copy() for matrix in self._current_transforms())
        spec = self.settings.render_spec(frames)
        if self._scan_calibration is not None:
            spec = replace(spec, output=self._scan_calibration.output_spec(spec.output))
        return frames, transforms, spec, self._revision

    def _plan_snapshot(self, revision):
        plan = self._plan if self._plan_revision == revision else None
        return plan, self._alignment, self._scan_calibration is not None

    @staticmethod
    def _resolve_plan(plan, alignment, calibrated, frames, transforms, spec, cancel, progress):
        if plan is not None:
            return plan
        return plan_mosaic(
            frames, transforms, spec=spec, alignment=alignment,
            should_cancel=cancel, progress=progress, streamed_output=calibrated,
        )

    def _invalidate_plan(self, *, clear_alignment=True):
        if clear_alignment:
            self._alignment = self.qa = None
        self._revision += 1
        self._plan, self._plan_revision = None, -1
        self._show_placement()

    def _show_placement(self):
        had_preview = self._preview_item is not None
        if had_preview:
            self.scene.removeItem(self._preview_item)
            self._preview_item = None
        for item in self.items:
            item.setVisible(True)
        if had_preview:
            self._fit()

    def _settings_changed(self):
        if self._updating:
            return
        panorama = self.settings.projection.currentData() is not None
        try:
            changed_camera = bool(self._alignment is not None and (
                bool(self._alignment.cameras) != panorama
                or (self._alignment.cameras and tuple(self._alignment.cameras) != self.settings.camera_specs())
            ))
        except (TypeError, ValueError):
            changed_camera = True
        self._invalidate_plan(clear_alignment=changed_camera)
        self._refresh_controls()

    def _overlay_changed(self):
        if self.worker is None and self._plan is not None:
            self._preview()

    def _preview(self):
        if self.worker is not None or not self.frames:
            return
        try:
            frames, transforms, spec, revision = self._snapshot()
            options = self.settings.overlay_options()
        except (ValueError, TypeError) as error:
            self._error(str(error))
            return
        plan, alignment, calibrated = self._plan_snapshot(revision)
        max_edge = 1024
        points = tuple(self.control_points[i] for i in self._selected_points if 0 <= i < len(self.control_points))

        def preview(cancel, progress):
            captured = self._resolve_plan(plan, alignment, calibrated, frames, transforms, spec, cancel, progress)
            return captured, preview_mosaic(captured, max_edge=max_edge, selected_points=points, should_cancel=cancel, **options)

        def complete(value):
            captured, image = value
            if revision != self._revision:
                return
            pixmap = cv2_to_pixmap(image)
            if pixmap.isNull():
                raise InsufficientMemoryError(trans.t("mosaic_preview_creation_failed"))
            self._plan, self._plan_revision = captured, revision
            self._show_placement()
            self._updating = True
            try:
                self.scene.clearSelection()
                for item in self.items:
                    item.setVisible(False)
                self._preview_item = self.scene.addPixmap(pixmap)
                self._preview_item.setTransformationMode(Qt.TransformationMode.SmoothTransformation)
                step = max(1, math.ceil(max(captured.size) / max_edge))
                self._preview_item.setTransform(QTransform.fromScale(step, step))
                self._preview_item.setPos(captured.origin[0] - 0.5, captured.origin[1] - 0.5)
                self._preview_item.setZValue(len(self.items) + 1)
            finally:
                self._updating = False
            self.size_label.setText(trans.t("mosaic_size").format(width=captured.size[0], height=captured.size[1]))
            self.status.setText(trans.t("mosaic_preview_ready").format(width=captured.size[0], height=captured.size[1]))
            self._fit()

        self._run(preview, trans.t("mosaic_preview"), complete)

    def _edit_control_points(self):
        if self.worker is not None or len(self.frames) < 2 or self._cp_dialog is not None:
            return
        try:
            cameras = self.settings.camera_specs() if self.settings.projection.currentData() is not None else ()
        except (ValueError, TypeError) as error:
            self._error(str(error))
            return
        dialog = self._cp_dialog = MosaicControlPointsDialog(
            tuple(self.frames), tuple(matrix.copy() for matrix in self._current_transforms()),
            self.control_points, self, cameras=cameras,
        )
        dialog.set_result(self._current_transforms(), self.qa, cameras=cameras)
        dialog.pointsChanged.connect(self._points_changed)
        dialog.selectionChanged.connect(self._point_selection_changed)
        dialog.optimizeRequested.connect(self._align)
        dialog.cancelRequested.connect(self._cancel)
        try:
            dialog.exec()
        finally:
            self._cp_dialog, self._selected_points = None, ()
            dialog.deleteLater()
        self._overlay_changed()

    def _points_changed(self, points):
        self.control_points, self.qa, self._selected_points = tuple(points), None, ()
        self._invalidate_plan()

    def _point_selection_changed(self, indices):
        self._selected_points = tuple(int(index) for index in indices)
        self._overlay_changed()

    def _edit_mask(self):
        index = self.list.currentRow()
        if self.worker is not None or not 0 <= index < len(self.frames):
            return
        frame = self.frames[index]
        dialog = self._mask_dialog = MosaicMaskDialog(
            frame.preview, frame.image.shape[:2], _mask_preview(frame.mask, frame.preview.shape[:2]), self,
        )
        self._mask_imported = None
        dialog.maskImportRequested.connect(lambda path: self._import_mask(path, frame, dialog))
        dialog.cancelRequested.connect(self._cancel)
        accepted = dialog.exec() == QDialog.DialogCode.Accepted
        imported, strokes, clear_base = self._mask_imported, tuple(dialog.strokes), bool(dialog.clear_base)
        self._mask_dialog = self._mask_imported = None
        self.worker.finished.connect(dialog.deleteLater) if self.worker is not None else dialog.deleteLater()
        if not accepted or (imported is None and not strokes and not clear_base):
            return
        base = None if clear_base else imported if imported is not None else frame.mask

        def complete(mask):
            self.transforms = self._current_transforms()
            self.frames[index] = replace(frame, mask=mask)
            self._invalidate_plan()
            self._rebuild()
            self.list.setCurrentRow(index)

        self._run(lambda cancel, progress: _paint_mask(base, frame.image.shape[:2], strokes, cancel, progress),
                  trans.t("mosaic_mask"), complete)

    def _import_mask(self, path, frame, dialog):
        if self.worker is not None:
            dialog.set_import_failed()
            return
        shape, preview_shape, pending = frame.image.shape[:2], frame.preview.shape[:2], []

        def load(cancel, progress):
            pages = _decode_pages(path, cancel)
            if len(pages) != 1:
                raise ValueError(trans.t("mosaic_mask_single_image"))
            image = pages[0]
            if image.shape[:2] != shape:
                raise ValueError(trans.t("mosaic_mask_native_dimensions"))
            from core.frame_storage import create_frame
            mask = create_frame(shape, image.dtype)
            for y in range(0, shape[0], 128):
                _check_cancel(cancel)
                strip = image[y:y + 128]
                if strip.ndim == 3:
                    strip = strip[:, :, 3] if strip.shape[2] == 4 else (strip[:, :, 0] if strip.shape[2] == 1 else cv2.cvtColor(strip, cv2.COLOR_BGR2GRAY))
                mask[y:y + 128] = strip
                progress(min(y + 128, shape[0]), shape[0])
            mask.flush()
            return mask, _mask_preview(mask, preview_shape)

        def settled():
            if pending:
                mask, preview = pending[0]
                self._mask_imported = mask
                if path not in self._output_source_paths:
                    self._output_source_paths.append(path)
                dialog.set_mask_preview(preview)
            else:
                dialog.set_import_failed()

        self._run(load, trans.t("mosaic_mask_import"), pending.append, settled=settled)

    def _save(self):
        if self.worker is not None or not self.frames:
            return
        calibration = self._scan_calibration
        filters = trans.t("microscope_tiff_filter" if calibration is not None else "mosaic_save_filter")
        path, selected_filter = FileDialog.getSaveFileName(
            self, trans.t("mosaic_save"), image_save_dir(), filters,
            filters if calibration is not None else image_save_filter(filters),
        )
        if not path:
            return
        if not os.path.splitext(path)[1]:
            path += "." + (filter_suffix(selected_filter) or "tif")
        ext = os.path.splitext(path)[1].lower()
        protected = tuple(f.source_path for f in self.frames if f.source_path) + tuple(self._output_source_paths) + self._scan_source_paths
        for invalid, err_key in (
            (calibration is not None and ext not in (".tif", ".tiff"), "microscope_tiff_only"),
            (ext not in (".tif", ".tiff", ".png"), "mosaic_save_type"),
            (any(same_path(source, path) for source in protected), "mosaic_source_conflict"),
        ):
            if invalid:
                _qt_widgets.QMessageBox.warning(self, trans.t("mosaic_title"), trans.t(err_key))
                return
        try:
            frames, transforms, spec, revision = self._snapshot()
        except (ValueError, TypeError) as error:
            self._error(str(error))
            return
        plan, alignment, calibrated = self._plan_snapshot(revision)
        write_error = trans.t("msg_save_failed_info_write")
        remember_image_save(path, selected_filter)

        def export(cancel, progress):
            captured = self._resolve_plan(plan, alignment, calibrated, frames, transforms, spec, cancel, progress)
            if calibration is not None:
                write_microscope_tiff(path, captured, calibration, should_cancel=cancel, progress=progress)
                return _ExportResult(captured, path)
            image, _ = render_mosaic(frames, transforms, plan=captured, should_cancel=cancel, progress=progress)
            _check_cancel(cancel)
            if not imwrite_auto(path, image, exif=captured.exif, icc_profile=captured.icc_profile,
                                should_cancel=cancel, stream_tiff=ext in (".tif", ".tiff")):
                raise OSError(write_error)
            return _ExportResult(captured, path)

        def complete(result):
            if revision == self._revision:
                self._plan, self._plan_revision = result.plan, revision
            self.status.setText(trans.t("depth_saved").format(path=result.path))

        self._run(export, trans.t("mosaic_exporting"), complete, telemetry_feature="stitch")

    def _retranslate(self):
        self.setWindowTitle(trans.t("mosaic_title"))
        for index, key in enumerate(("mosaic_assistant", "mosaic_sources", "mosaic_editor")):
            self.tabs.setTabText(index, trans.t(key))
        for button, key, tooltip_key in self._button_keys:
            button.setText(trans.t(key))
            if tooltip_key:
                button.setToolTip(trans.t(tooltip_key))
        self._assistant_intro.setText(trans.t("mosaic_intro"))
        self.opacity.setToolTip(trans.t("mosaic_preview_hint"))
        for label, key in self._source_labels:
            label.setText(trans.t(key))
        for attr, _, items in _GRID_COMBOS:
            combo = getattr(self, attr)
            for index, (key, _) in enumerate(items):
                combo.setItemText(index, trans.t(key))
        manual_hint = "\n\n".join((trans.t("mosaic_intro"), trans.t("mosaic_manual")))
        for widget in (self.canvas, self.x_spin, self.y_spin):
            widget.setToolTip(manual_hint)
        for index, frame in enumerate(self.frames):
            self.list.item(index).setText(self._frame_label(index, frame))
        self._update_size()
        self._refresh_controls()

    def _cancel(self):
        if self.worker is not None:
            self.worker.cancel()
            self.cancel.setEnabled(False)
            self.status.setText(trans.t("compare_stopping"))

    def reject(self):
        if self.worker is not None:
            self._close_pending = True
            self._cancel()
        else:
            super().reject()

    def closeEvent(self, event):
        if self.worker is not None:
            self._close_pending = True
            self._cancel()
            event.ignore()
        else:
            super().closeEvent(event)


def open_mosaic_dialog(window):
    dialog = MosaicDialog(window)
    dialog.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
    dialog.open()
