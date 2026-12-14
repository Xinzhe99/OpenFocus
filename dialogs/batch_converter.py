"""Independent batch still-image conversion workspace."""
from collections import Counter, deque
import os
from pathlib import Path
from threading import Condition
from time import perf_counter

from PyQt6.QtCore import QEvent, QItemSelectionModel, QSignalBlocker, QSize, QThread, Qt, pyqtSignal
from PyQt6.QtGui import QColor, QIcon, QImage, QKeySequence, QPainter, QPixmap, QShortcut
from PyQt6.QtWidgets import (
    QComboBox, QDialog, QFormLayout, QLabel, QLineEdit, QListWidget, QListWidgetItem,
    QMenu, QMessageBox, QProgressBar, QScrollArea, QSpinBox, QWidget,
)
from threadpoolctl import threadpool_limits

from core.batch_converter import (
    INPUT_EXTENSIONS, OUTPUT_EXTENSIONS, OUTPUT_FORMAT_ORDER,
    convert_batch, output_directory, same_output_format, thumbnail_rgb,
)
from core.raw_develop import load_raw_develop_settings
from core.resource_policy import heavy_job
from dialogs._converter_recovery import load_workspace, save_workspace
from locales import trans
from ui._qt_builders import make_button, make_hbox, make_vbox
from ui.context_help import register_help_target
from utils.file_dialogs import FileDialog, expand_dialog_path
from utils.logging_setup import get_logger
from utils.settings_store import get_converter_output_format, set_converter_output_format
from utils.sorting import natural_sort_key

_OUTPUT_MODES = (
    ("sibling", "converter_out_sibling"), ("subfolder", "batch_out_subfolder"),
    ("same", "batch_out_same"), ("custom", "batch_out_custom"),
)
_FORMAT_RISK_KEYS = {
    "DNG": "converter_dng_risk", "JPEG": "converter_jpeg_risk",
    "BMP": "converter_8bit_risk", "WebP": "converter_8bit_risk",
    "TIFF": "converter_transparency_risk",
}
_TERMINAL_STATUSES = ("success", "skipped", "failed", "partial", "cancelled", "not_started")


class ConverterWorker(QThread):
    item = pyqtSignal(object)
    progress = pyqtSignal(int)
    complete = pyqtSignal(object)

    def __init__(self, sources, directory, ext, *, output_mode, max_edge, scale, retries=None):
        super().__init__()
        self.sources, self.directory, self.ext = sources, directory, ext
        self.output_mode, self.max_edge, self.scale, self.retries = output_mode, max_edge, scale, retries

    def run(self):
        raw_settings = load_raw_develop_settings()
        if self.retries is None:
            result = convert_batch(
                self.sources, self.directory, self.ext,
                self.isInterruptionRequested, self.item.emit, self.progress.emit,
                output_mode=self.output_mode, max_edge=self.max_edge, scale=self.scale,
                skip_same_format=True, recovery_paths=(None,) * len(self.sources), raw_settings=raw_settings,
            )
            spec = (self.output_mode, self.directory, self.ext, self.max_edge, self.scale)
            for record in result["items"]:
                record["spec"] = spec
            self.complete.emit(result)
            return
        records, offset, scheduler_error = [None] * len(self.sources), 0, None
        counts = Counter(dict.fromkeys(_TERMINAL_STATUSES, 0))
        for spec, entries in self.retries.items():
            mode, directory, ext, max_edge, scale = spec
            indices, paths = zip(*entries)

            def emit(event):
                event["index"] = indices[event["index"]]
                self.item.emit(event)

            result = convert_batch(
                tuple(self.sources[i] for i in indices), directory, ext,
                self.isInterruptionRequested, emit, lambda p: self.progress.emit(offset + p),
                output_mode=mode, max_edge=max_edge, scale=scale, skip_same_format=True, recovery_paths=paths,
                raw_settings=raw_settings,
            )
            for index, record in zip(indices, result["items"]):
                record["index"], record["spec"] = index, spec
                records[index] = record
            offset += len(entries)
            counts.update(result["counts"])
            scheduler_error = scheduler_error or result["scheduler_error"]
        self.complete.emit(dict(
            items=records, counts=counts, scheduler_error=scheduler_error,
            user_cancelled=self.isInterruptionRequested(),
        ))


class ThumbnailWorker(QThread):
    ready = pyqtSignal(int, QImage, str, str)
    capacity = 16

    def __init__(self, parent=None):
        super().__init__(parent)
        self._condition = Condition()
        self._queue = deque()

    def enqueue(self, token, path):
        with self._condition:
            if self.isInterruptionRequested() or len(self._queue) >= self.capacity:
                return False
            self._queue.append((token, path))
            self._condition.notify()
            return True

    def stop(self):
        self.requestInterruption()
        with self._condition:
            self._queue.clear()
            self._condition.notify()

    def discard(self, tokens):
        with self._condition:
            self._queue = deque(entry for entry in self._queue if entry[0] not in tokens)

    def run(self):
        log = get_logger(__name__)
        while not self.isInterruptionRequested():
            with self._condition:
                while not self._queue and not self.isInterruptionRequested():
                    self._condition.wait()
                if self.isInterruptionRequested():
                    return
                token, path = self._queue.popleft()
            image, error, tiff_ext, started = QImage(), "", "", perf_counter()
            try:
                with heavy_job(self.isInterruptionRequested), threadpool_limits(limits=1):
                    if Path(path).suffix.lower() in (".tif", ".tiff"):
                        tiff_ext = ".dng" if same_output_format(path, ".dng") else ".tif"
                    pixels = thumbnail_rgb(path)
                h, w = pixels.shape[:2]
                image = QImage(pixels.data, w, h, pixels.strides[0], QImage.Format.Format_RGB888).copy()
            except Exception as exc:
                error = str(exc)
                log.debug("Thumbnail unavailable for %s: %s", path, error)
            log.debug("Thumbnail %s elapsed_ms=%.3f cancelled=%s", path, (perf_counter() - started) * 1000, self.isInterruptionRequested())
            if not self.isInterruptionRequested():
                self.ready.emit(token, image, error, tiff_ext)


class BatchConverterDialog(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle(trans.t("converter_title"))
        screen = self.screen()
        if screen is not None:
            avail = screen.availableGeometry()
            self.resize(min(760, max(480, avail.width() - 48)), min(580, max(360, avail.height() - 64)))
        else:
            self.resize(760, 580)
        self.setAcceptDrops(True)
        self._busy = self._close_pending = self._workspace_dirty = False
        self.worker = self._conversion_results = self.thumbnail_worker = self._raster_size_index = None
        self.sources, self._terminal_rows = [], set()
        self._format_counts, self._history, self._pending, self._failures, self._thumbnail_items = Counter(), {}, {}, {}, {}
        self._thumbnail_cursor = self._next_token = 0
        self._thumbnail_placeholder = self._thumbnail_icon(QImage())

        outer = make_vbox(self)
        scroll = QScrollArea(widgetResizable=True)
        outer.addWidget(scroll)
        register_help_target(self, "batch_converter")
        body = QWidget()
        scroll.setWidget(body)
        layout = make_vbox(body)

        top_bar = make_hbox()
        self.add_files = make_button(trans.t("converter_add_files"), self._add_files, auto_default=False)
        self.add_folder = make_button(trans.t("batch_btn_add"), self._add_folder, auto_default=False)
        top_bar.addWidget(self.add_files)
        top_bar.addWidget(self.add_folder)
        top_bar.addStretch()
        self.queue_count = QLabel()
        top_bar.addWidget(self.queue_count)
        layout.addLayout(top_bar)

        self.list = QListWidget(
            iconSize=QSize(96, 72), uniformItemSizes=True, acceptDrops=True,
            contextMenuPolicy=Qt.ContextMenuPolicy.CustomContextMenu,
        )
        self.list.setSelectionMode(QListWidget.SelectionMode.ExtendedSelection)
        self.list.viewport().setAcceptDrops(True)
        self.list.viewport().installEventFilter(self)
        self.list.customContextMenuRequested.connect(self._queue_menu)
        self.list.itemDoubleClicked.connect(self._show_result_details)
        self.list.setAccessibleName(trans.t("converter_title"))
        self.list.setToolTip(trans.t("converter_remove_hint"))
        self.empty_hint = QLabel(trans.t("converter_drop_hint"), self.list.viewport(), wordWrap=True)
        self.empty_hint.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.empty_hint.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.delete_shortcut, self.backspace_shortcut = (
            self._make_remove_shortcut(k) for k in (Qt.Key.Key_Delete, Qt.Key.Key_Backspace)
        )
        layout.addWidget(self.list, 1)

        form = QFormLayout(fieldGrowthPolicy=QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        layout.addLayout(form)
        self.output_mode = QComboBox()
        for mode, key in _OUTPUT_MODES:
            self.output_mode.addItem(trans.t(key), mode)
        form.addRow(trans.t("batch_output_location"), self.output_mode)

        self._directory_values = {"sibling": "_converted", "subfolder": "OpenFocus_Output", "same": "", "custom": ""}
        self._directory_mode = "sibling"
        self.directory_label = QLabel()
        self.directory_row = QWidget()
        dir_layout = make_hbox(self.directory_row, margins=0)
        self.directory = QLineEdit("_converted")
        self.directory_label.setBuddy(self.directory)
        self.browse = make_button(trans.t("batch_btn_browse"), self._browse, auto_default=False)
        dir_layout.addWidget(self.directory, 1)
        dir_layout.addWidget(self.browse)
        form.addRow(self.directory_label, self.directory_row)

        self.format = QComboBox()
        self.format.addItems(OUTPUT_FORMAT_ORDER)
        self.format.setCurrentText(get_converter_output_format())
        self.format.setAccessibleName(trans.t("batch_output_format"))
        self.format.setToolTip(trans.t("converter_output_scope") + "\n" + trans.t("converter_warning"))

        format_row = make_hbox()
        format_row.addWidget(self.format)
        format_row.addStretch()
        format_label = QLabel(trans.t("batch_output_format"))
        format_label.setBuddy(self.format)
        form.addRow(format_label, format_row)

        self.output_size = QComboBox()
        self.output_size.addItem(trans.t("converter_original"), "original")
        for k in (2, 4, 8):
            self.output_size.addItem(trans.t("converter_long_edge").format(k=k, pixels=k * 1024), k * 1024)
        self.output_size.addItem(trans.t("converter_percentage"), "percent")
        self.percent = QSpinBox(minimum=1, maximum=100, value=50, suffix=" %")
        self.percent.setAccessibleName(trans.t("converter_percentage"))
        size_row = make_hbox()
        size_row.addWidget(self.output_size)
        size_row.addWidget(self.percent)
        size_row.addStretch()
        size_label = QLabel(trans.t("mosaic_output_scale"))
        size_label.setBuddy(self.output_size)
        form.addRow(size_label, size_row)

        self.format_example = QLineEdit(readOnly=True, frame=False)
        form.addRow(trans.t("converter_output_example"), self.format_example)
        self.format_warning = QLabel(wordWrap=True, objectName="mutedLabel")
        layout.addWidget(self.format_warning)
        self.progress = QProgressBar()
        self.progress.hide()
        layout.addWidget(self.progress)
        self.summary = QLabel("", wordWrap=True)
        layout.addWidget(self.summary)

        bottom = make_hbox()
        close = make_button(trans.t("btn_close"), self.close, object_name="secondaryButton", auto_default=False)
        self.retry = make_button(
            trans.t("converter_retry_failed"), self._retry_failed,
            tooltip=trans.t("converter_retry_original_settings"), object_name="secondaryButton", auto_default=False,
        )
        self.retry.hide()
        self.cancel = make_button(
            trans.t("btn_cancel"), self._cancel, object_name="secondaryButton", enabled=False, auto_default=False,
        )
        self.start = make_button(trans.t("converter_start"), self._start, object_name="primaryButton", auto_default=False)
        bottom.addWidget(close)
        bottom.addStretch(1)
        for btn in (self.retry, self.cancel, self.start):
            bottom.addWidget(btn)
        layout.addLayout(bottom)

        self.controls = (
            self.add_files, self.add_folder, self.output_mode, self.directory,
            self.browse, self.format, self.output_size, self.percent, self.start,
        )
        for sig in (
            self.list.itemSelectionChanged, self.output_size.currentIndexChanged,
            self.percent.valueChanged, self.directory.textChanged,
        ):
            sig.connect(self._update_controls)
        self.output_mode.currentIndexChanged.connect(self._change_output_mode)
        self.directory.returnPressed.connect(self._start_if_ready)
        self.format.currentTextChanged.connect(self._format_changed)

        self._sync_size_for_format()
        self._change_output_mode()
        self._restore_workspace()
        self._initial_choices = self._choices()

    def _make_remove_shortcut(self, key):
        shortcut = QShortcut(QKeySequence(key), self.list)
        shortcut.setContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
        shortcut.activated.connect(self._remove)
        return shortcut

    def _choices(self):
        directories = dict(self._directory_values)
        directories[self._directory_mode] = self.directory.text()
        size = self._raster_size_index if self._raster_size_index is not None else self.output_size.currentIndex()
        return dict(mode=self._directory_mode, directories=directories, size=size, percent=self.percent.value())

    def _restore_workspace(self):
        state = load_workspace()
        if isinstance(choices := state.get("choices", {}), dict):
            if isinstance(dirs := choices.get("directories", {}), dict):
                for k in self._directory_values:
                    if isinstance(dirs.get(k), str):
                        self._directory_values[k] = dirs[k]
                self.directory.setText(self._directory_values[self._directory_mode])
            if isinstance(mode := choices.get("mode"), str) and mode in self._directory_values:
                self.output_mode.setCurrentIndex(self.output_mode.findData(mode))
            if type(size := choices.get("size")) is int and 0 <= size < self.output_size.count():
                if self.format.currentText() == "DNG":
                    self._raster_size_index = size
                else:
                    self.output_size.setCurrentIndex(size)
            if type(choices.get("percent")) is int and 1 <= choices["percent"] <= 100:
                self.percent.setValue(choices["percent"])

        sources, history = state.get("sources"), state.get("history")
        if not isinstance(sources, list) or not isinstance(history, dict):
            return
        seen = set()
        for source in sources:
            if (
                not isinstance(source, str) or not os.path.isabs(source) or "\0" in source
                or Path(source).suffix.lower() not in INPUT_EXTENSIONS or source in seen
            ):
                continue
            seen.add(source)
            item = self._add_row(source)
            if isinstance(records := history.get(source), list):
                for record in records:
                    if self._valid_record(record):
                        self._remember_result(source, record)
                if source in self._history:
                    self._render_result(item, source, self._history[source][-1])
        self._update_controls()
        self._pump_thumbnails()

    @staticmethod
    def _valid_record(record):
        if not isinstance(record, dict) or record.get("status") not in _TERMINAL_STATUSES:
            return False
        spec, paths = record.get("spec"), record.get("recovery_paths")
        return (
            isinstance(spec, list) and len(spec) == 5
            and spec[0] in ("sibling", "subfolder", "same", "custom")
            and isinstance(spec[1], str) and "\0" not in spec[1]
            and spec[2] in OUTPUT_EXTENSIONS.values() and spec[3] in (None, 2048, 4096, 8192)
            and type(spec[4]) in (int, float) and 0 < spec[4] <= 1
            and (paths is None or (isinstance(paths, list) and len(paths) == 2 and isinstance(paths[0], str)
                                   and (paths[1] is None or isinstance(paths[1], str))))
            and all(isinstance(record.get(k), list) and all(isinstance(t, str) for t in record[k]) for k in ("outputs", "errors"))
        )

    def _format_changed(self, image_format):
        self._sync_size_for_format()
        self._update_controls()
        set_converter_output_format(image_format)

    def _sync_size_for_format(self):
        if self.format.currentText() == "DNG":
            self._raster_size_index, index = self.output_size.currentIndex(), 0
        elif self._raster_size_index is not None:
            index, self._raster_size_index = self._raster_size_index, None
        else:
            return
        with QSignalBlocker(self.output_size):
            self.output_size.setCurrentIndex(index)

    def _change_output_mode(self):
        mode = self.output_mode.currentData()
        self._directory_values[self._directory_mode] = self.directory.text()
        self._directory_mode = mode
        self.directory.setText(self._directory_values[mode])
        self.directory.setPlaceholderText({"sibling": "_converted", "subfolder": "OpenFocus_Output"}.get(mode, ""))
        key = {"sibling": "converter_suffix", "subfolder": "batch_subfolder_name"}.get(mode, "batch_output_location")
        self.directory_label.setText(trans.t(key))
        self.directory.setAccessibleName(trans.t(key))
        self.directory_label.setVisible(mode != "same")
        self.directory_row.setVisible(mode != "same")
        self.browse.setVisible(mode == "custom")
        self._update_controls()

    def _update_format_warning(self, image_format, notice):
        key = _FORMAT_RISK_KEYS.get(image_format)
        text = trans.t(key).format(format=image_format) if key else ""
        if image_format == "DNG":
            text += " " + trans.t("converter_dng_original_size")
        combined = "\n".join(filter(None, (notice, text)))
        self.format_warning.setText(combined)
        self.format_warning.setVisible(bool(combined))

    def _directory_value(self):
        text = self.directory.text().strip()
        return expand_dialog_path(text, os.getcwd()) if self.output_mode.currentData() == "custom" and text else text

    def _resize_options(self):
        size = self.output_size.currentData()
        return (size if isinstance(size, int) else None, self.percent.value() / 100 if size == "percent" else 1.0)

    def _update_controls(self):
        editable = not self._busy and not self._close_pending
        for control in self.controls:
            control.setEnabled(editable)
        selected = self.list.selectedItems()
        self.delete_shortcut.setEnabled(editable and bool(selected))
        self.backspace_shortcut.setEnabled(editable and bool(selected))
        image_format = self.format.currentText()
        self.output_size.setEnabled(editable and image_format != "DNG")
        self.percent.setVisible(self.output_size.currentData() == "percent")
        mode = self.output_mode.currentData()
        self.directory.setEnabled(editable and mode != "same")
        self.browse.setEnabled(editable and mode == "custom")

        pending_source = next(iter(self._pending), None)
        source = pending_source or (self.sources[0] if self.sources else None)
        if selected and 0 <= (row := self.list.row(selected[0])) < len(self.sources):
            source = self.sources[row]
        ext = OUTPUT_EXTENSIONS[image_format]
        preview = notice = ""
        if source:
            try:
                preview = os.path.join(output_directory(source, mode, self._directory_value()), Path(source).stem + ext)
            except (ValueError, OSError) as exc:
                notice = str(exc)
        self.format_example.setText(preview)
        self.format_example.setToolTip(preview)
        self.directory.setToolTip(notice)

        matching = self._format_counts[ext]
        all_unchanged = bool(matching) and matching == len(self.sources) and self._resize_options() == (None, 1.0)
        if not notice and matching:
            notice = trans.t("converter_no_changes" if all_unchanged else "converter_skip_unchanged")
        self._update_format_warning(image_format, notice)

        can_start = bool(preview)
        if editable and pending_source and source not in self._pending:
            try:
                output_directory(pending_source, mode, self._directory_value())
                can_start = True
            except (ValueError, OSError):
                can_start = False
        self.start.setEnabled(editable and bool(pending_source) and can_start and not all_unchanged)
        self.retry.setEnabled(editable and bool(self._failures))
        self.retry.setVisible(bool(self._failures))
        self.queue_count.setText(trans.t("converter_queue_count").format(count=len(self.sources)))
        self.empty_hint.setVisible(not self.sources)
        self.empty_hint.setGeometry(self.list.viewport().rect())

    def _start_if_ready(self):
        if self.start.isEnabled():
            self._start()

    def keyPressEvent(self, event):
        if event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            self._start_if_ready()
            event.accept()
            return
        super().keyPressEvent(event)

    @staticmethod
    def _drop_paths(event):
        mime = event.mimeData()
        return [p for u in mime.urls() if u.isLocalFile() and (p := u.toLocalFile())] if mime and mime.hasUrls() else []

    def dragEnterEvent(self, event):
        event.acceptProposedAction() if not self._busy and not self._close_pending and self._drop_paths(event) else event.ignore()

    def dragMoveEvent(self, event):
        self.dragEnterEvent(event)

    def dropEvent(self, event):
        paths = self._drop_paths(event)
        if self._busy or self._close_pending or not paths:
            event.ignore()
            return
        self._append(paths, skipped=len(event.mimeData().urls()) - len(paths))
        event.acceptProposedAction()

    def eventFilter(self, watched, event):
        if watched is self.list.viewport():
            etype = event.type()
            if etype in (QEvent.Type.DragEnter, QEvent.Type.DragMove):
                self.dragEnterEvent(event)
                return True
            if etype == QEvent.Type.Drop:
                self.dropEvent(event)
                return True
            if etype == QEvent.Type.Resize:
                self.empty_hint.setGeometry(self.list.viewport().rect())
            if etype == QEvent.Type.MouseButtonPress and event.button() == Qt.MouseButton.RightButton:
                return True
        return super().eventFilter(watched, event)

    def _queue_menu(self, pos):
        if self._busy or self._close_pending or (item := self.list.itemAt(pos)) is None:
            return
        if not item.isSelected():
            self.list.setCurrentItem(item, QItemSelectionModel.SelectionFlag.ClearAndSelect)
        menu = QMenu(self.list)
        menu.addAction(trans.t("converter_remove_queue")).triggered.connect(self._remove)
        menu.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        menu.popup(self.list.viewport().mapToGlobal(pos))

    def _append(self, paths, skipped=0):
        if self._busy or self._close_pending or (not (paths := list(paths)) and not skipped):
            return
        candidates = []
        for path in [Path(p) for p in paths]:
            try:
                if path.is_dir():
                    children = list(path.iterdir())
                    candidates.extend(children)
                    skipped += int(not children)
                else:
                    candidates.append(path)
            except OSError:
                skipped += 1
        images = sorted((p for p in candidates if p.suffix.lower() in INPUT_EXTENSIONS), key=natural_sort_key)
        skipped += len(candidates) - len(images)
        seen = {os.path.normcase(os.path.realpath(p)) for p in self.sources}
        added = 0
        for path in images:
            key = os.path.normcase(os.path.realpath(path))
            if key in seen or not path.is_file():
                skipped += 1
                continue
            seen.add(key)
            self._add_row(os.path.abspath(path))
            added += 1
        self._workspace_dirty |= bool(added)
        self.summary.setText(trans.t("converter_import_status").format(added=added, skipped=skipped, total=len(self.sources)))
        self._update_controls()
        self._pump_thumbnails()

    def _add_row(self, source):
        self.sources.append(source)
        self._pending[source] = None
        item = QListWidgetItem(source)
        item.setSizeHint(QSize(240, 88))
        item.setIcon(self._thumbnail_placeholder)
        item.setToolTip(source)
        token, self._next_token = self._next_token, self._next_token + 1
        item.setData(Qt.ItemDataRole.UserRole, token)
        if Path(source).suffix.lower() not in (".tif", ".tiff"):
            if ext := next((e for e in OUTPUT_EXTENSIONS.values() if same_output_format(source, e)), None):
                item.setData(Qt.ItemDataRole.UserRole + 3, ext)
                self._format_counts[ext] += 1
        self._thumbnail_items[token] = item
        self.list.addItem(item)
        return item

    def _add_files(self):
        if not self._busy and not self._close_pending:
            paths, _ = FileDialog.getOpenFileNames(self, trans.t("converter_add_files"))
            self._append(paths)

    def _add_folder(self):
        if not self._busy and not self._close_pending and (folder := FileDialog.getExistingDirectory(self, trans.t("batch_btn_add"))):
            self._append([folder])

    def _remove(self):
        if self._busy or self._close_pending:
            return
        rows = sorted((idx.row() for idx in self.list.selectionModel().selectedRows()), reverse=True)
        tokens = set()
        with QSignalBlocker(self.list):
            for row in rows:
                item = self.list.takeItem(row)
                source = self.sources.pop(row)
                for store in (self._history, self._pending, self._failures):
                    store.pop(source, None)
                tokens.add(token := item.data(Qt.ItemDataRole.UserRole))
                if ext := item.data(Qt.ItemDataRole.UserRole + 3):
                    self._format_counts[ext] -= 1
                self._thumbnail_items.pop(token, None)
                if row < self._thumbnail_cursor:
                    self._thumbnail_cursor -= 1
        if self.thumbnail_worker:
            self.thumbnail_worker.discard(tokens)
        if tokens:
            self._workspace_dirty = True
            self.summary.clear()
        self._pump_thumbnails()
        self._update_controls()

    def _browse(self):
        if not self._busy and not self._close_pending and self.output_mode.currentData() == "custom":
            if path := FileDialog.getExistingDirectory(self, trans.t("batch_output_location")):
                self.directory.setText(path)

    def _start(self):
        if self.start.isEnabled():
            self._run([i for i, source in enumerate(self.sources) if source in self._pending])

    def _prepare_retry(self):
        rows, groups = [], {}
        for row, source in enumerate(self.sources):
            if (record := self._failures.get(source)) is not None:
                groups.setdefault(tuple(record["spec"]), []).append((len(rows), record.get("recovery_paths")))
                rows.append(row)
        return rows, groups

    def _retry_failed(self):
        if self.retry.isEnabled():
            rows, groups = self._prepare_retry()
            self._run(rows, groups)

    def _run(self, rows, retries=None):
        self._run_rows = rows
        self._terminal_rows.clear()
        self._busy = True
        self._update_controls()
        self.cancel.setEnabled(True)
        self.progress.setRange(0, len(rows))
        self.progress.setValue(0)
        self.progress.show()
        self.summary.clear()
        max_edge, scale = self._resize_options()
        self.worker = ConverterWorker(
            tuple(self.sources[r] for r in rows), self._directory_value(),
            OUTPUT_EXTENSIONS[self.format.currentText()],
            output_mode=self.output_mode.currentData(), retries=retries, max_edge=max_edge, scale=scale,
        )
        self.worker.item.connect(self._item)
        self.worker.progress.connect(self.progress.setValue)
        self.worker.complete.connect(self._complete)
        self.worker.finished.connect(self._finished)
        self.worker.start()

    def _item(self, event):
        raw_idx = event["index"]
        if raw_idx in self._terminal_rows or (row := self.list.item(index := self._run_rows[raw_idx])) is None:
            return
        if (status := event["status"]) == "running":
            text = trans.t("converter_item_state").format(
                completed=event["completed"], pages=event["pages"], failed=event["failed"],
            )
        else:
            self._terminal_rows.add(raw_idx)
            text = trans.t("converter_status_" + status)
        if event["error"]:
            text += " — " + event["error"]
        row.setText(Path(self.sources[index]).name + "\n" + text)
        row.setToolTip(self.sources[index])

    def _show_result_details(self, row):
        source = self.sources[self.list.row(row)]
        if records := self._history.get(source):
            attempts = []
            for record in records:
                details = [trans.t("converter_status_" + record["status"]), record["spec"][2]]
                if (paths := record.get("recovery_paths")) and paths[1]:
                    details.append(paths[1])
                details.extend((*record["outputs"], *record["errors"]))
                attempts.append("\n".join(details))
            QMessageBox.information(self, trans.t("converter_title"), source + "\n\n" + "\n\n".join(attempts))

    def _remember_result(self, source, record):
        self._history.setdefault(source, []).append(record)
        status = record["status"]
        if status in ("cancelled", "not_started") or (status == "failed" and record.get("stop_reason") == "user_cancel"):
            return
        self._pending.pop(source, None)
        if status == "failed" and not record["outputs"]:
            self._failures[source] = record
        else:
            self._failures.pop(source, None)

    @staticmethod
    def _render_result(row, source, record):
        text = trans.t("converter_status_" + record["status"])
        if record["errors"]:
            text += " — " + record["errors"][-1]
        row.setText(Path(source).name + "\n" + text)

    def _cancel(self):
        if self.worker:
            self.worker.requestInterruption()
            self.cancel.setEnabled(False)
            self.summary.setText(trans.t("depth_cancelling"))

    def _complete(self, result):
        self._conversion_results = result
        for index, record in zip(self._run_rows, result["items"]):
            self._remember_result(self.sources[index], record)
        self._workspace_dirty = True
        counts = result["counts"]
        from utils.feature_telemetry import record_feature_event

        outcome = (
            "failed" if result["scheduler_error"] or counts["failed"] or counts["partial"]
            else "cancelled" if result.get("user_cancelled", False) else "success"
        )
        error_code = result["scheduler_error"] or None
        if error_code is None and outcome == "failed":
            error_code = next((rec["errors"][-1] for rec in result["items"] if rec.get("errors")), None)
        record_feature_event(feature="batch_converter", outcome=outcome, source="gui", error_code=error_code)
        summary = " · ".join(f"{trans.t('converter_status_' + s)}: {counts[s]}" for s in _TERMINAL_STATUSES)
        if result["scheduler_error"]:
            summary += "\n" + trans.t("converter_scheduler_error").format(error=result["scheduler_error"])
        self.summary.setText(summary)

    def _finished(self):
        self._busy = False
        self._update_controls()
        self.cancel.setEnabled(False)
        if self._close_pending:
            self.close()

    def _thumbnail_icon(self, image):
        from ui import styles as ui_styles
        from utils.design_tokens import palette

        canvas = QPixmap(96, 72)
        canvas.fill(QColor(palette(ui_styles.widget_theme(self))["surfaceSunken"]))
        if not image.isNull():
            preview = QPixmap.fromImage(image).scaled(
                96, 72, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation,
            )
            painter = QPainter(canvas)
            painter.drawPixmap((96 - preview.width()) // 2, (72 - preview.height()) // 2, preview)
            painter.end()
        return QIcon(canvas)

    def _pump_thumbnails(self):
        if self._close_pending or not self.sources:
            return
        if self.thumbnail_worker is None:
            self.thumbnail_worker = ThumbnailWorker(self)
            self.thumbnail_worker.ready.connect(self._thumbnail_ready)
            self.thumbnail_worker.finished.connect(self._thumbnail_finished)
            self.thumbnail_worker.start()
        while self._thumbnail_cursor < self.list.count():
            token = self.list.item(self._thumbnail_cursor).data(Qt.ItemDataRole.UserRole)
            if not self.thumbnail_worker.enqueue(token, self.sources[self._thumbnail_cursor]):
                break
            self._thumbnail_cursor += 1

    def _thumbnail_ready(self, token, image, error, tiff_ext):
        if (item := self._thumbnail_items.get(token)) is not None:
            item.setIcon(self._thumbnail_placeholder if image.isNull() else self._thumbnail_icon(image))
            if error:
                item.setToolTip(item.toolTip() + "\n" + trans.t("converter_no_preview"))
            if tiff_ext:
                item.setData(Qt.ItemDataRole.UserRole + 3, tiff_ext)
                self._format_counts[tiff_ext] += 1
                self._update_controls()
        self._pump_thumbnails()

    def _thumbnail_finished(self):
        if self._close_pending and not self._busy:
            self.close()

    def _request_close(self):
        self._close_pending = True
        self._update_controls()
        if self.worker and self.worker.isRunning():
            self._cancel()
        if self.thumbnail_worker and self.thumbnail_worker.isRunning():
            self.thumbnail_worker.stop()
        return (self._busy and self.worker is not None) or (self.thumbnail_worker and self.thumbnail_worker.isRunning())

    def _save_workspace(self):
        choices = self._choices()
        if (self._workspace_dirty or choices != self._initial_choices) and save_workspace(choices, self.sources, self._history):
            self._workspace_dirty, self._initial_choices = False, choices

    def reject(self):
        if not self._request_close():
            self._save_workspace()
            super().reject()

    def closeEvent(self, event):
        if self._request_close():
            event.ignore()
        else:
            self._save_workspace()
            super().closeEvent(event)
