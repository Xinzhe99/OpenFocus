import os
import re
import tempfile
from copy import copy
from typing import Any

from PyQt6 import sip
from PyQt6.QtCore import QEvent, QMimeData, QRectF, Qt, QSignalBlocker, QUrl
from PyQt6.QtGui import QDrag, QIcon, QPainter, QPainterPath, QPalette, QPen, QPixmap
from PyQt6.QtWidgets import QApplication, QAbstractItemView, QListWidget

_STACK_THUMBNAIL_ROLE = int(Qt.ItemDataRole.UserRole) + 3
_FORMAT_EXT_ALIASES = {".jpg": (".jpg", ".jpeg"), ".jpeg": (".jpg", ".jpeg"), ".tif": (".tif", ".tiff"), ".tiff": (".tif", ".tiff")}


class OutputListWidget(QListWidget):
    """Drag image or directory artifacts using their explicit output records."""

    def __init__(self, parent: Any | None = None) -> None:
        super().__init__(parent)
        self._window: Any | None = None
        self._temp_files: list[str] = []
        self._temp_dirs: list[str] = []
        self._drag_active = self._drag_cleanup_requested = self._dropping_reorder = self._order_changed = False
        self.setEditTriggers(QAbstractItemView.EditTrigger.EditKeyPressed)
        self.itemChanged.connect(self._apply_output_name)
        self.model().rowsMoved.connect(self._rows_moved)

    def set_window(self, window: Any) -> None:
        if self._drag_active and window is not self._window:
            self._drag_cleanup_requested = True
        self._window = window

    def _apply_output_name(self, item) -> None:
        if item.flags() & Qt.ItemFlag.ItemIsEditable and self._window is not None:
            self._window.output_manager.apply_output_name(item)

    def _rows_moved(self, _parent, first, last, _dest_parent, destination) -> None:
        if self._window is None:
            return
        manager = self._window.output_manager
        manager.move_output_rows(first, last, destination)
        if self._dropping_reorder:
            self._order_changed = True
        else:
            manager.refresh_reordered_output_comparison()

    def dropEvent(self, event) -> None:  # noqa: N802
        self._dropping_reorder, self._order_changed = True, False
        try:
            with QSignalBlocker(self):
                super().dropEvent(event)
        finally:
            self._dropping_reorder = False
        if self._order_changed:
            self._window.output_manager.refresh_reordered_output_comparison()

    def _start_reorder_drag(self) -> None:
        mode, action = self.dragDropMode(), self.defaultDropAction()
        self.setDragDropMode(QAbstractItemView.DragDropMode.InternalMove)
        self.setDefaultDropAction(Qt.DropAction.MoveAction)
        try:
            super().startDrag(Qt.DropAction.MoveAction)
        finally:
            if not sip.isdeleted(self):
                self.setDefaultDropAction(action)
                self.setDragDropMode(mode)

    def set_aligned_stack_icon(self, item, thumbnail=None) -> None:
        item.setData(_STACK_THUMBNAIL_ROLE, thumbnail)
        self._paint_aligned_stack_icon(item, thumbnail)

    def _paint_aligned_stack_icon(self, item, thumbnail) -> None:
        pixmap = QPixmap(40, 40)
        pixmap.fill(Qt.GlobalColor.transparent)
        painter = QPainter(pixmap)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        outline = QPainterPath()
        outline.moveTo(5, 12)
        for x, y in ((5, 9), (16, 9), (19, 12), (35, 12), (35, 34), (5, 34)):
            outline.lineTo(x, y)
        outline.closeSubpath()
        painter.setPen(QPen(self.palette().color(QPalette.ColorRole.Text), 0.8))
        painter.setBrush(self.palette().brush(QPalette.ColorRole.Base))
        painter.drawPath(outline)
        if thumbnail is not None and not thumbnail.isNull():
            fitted = thumbnail.size().scaled(24, 15, Qt.AspectRatioMode.KeepAspectRatio)
            target = QRectF(0, 0, fitted.width(), fitted.height())
            target.moveCenter(QRectF(8, 16, 24, 15).center())
            painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
            painter.drawImage(target, thumbnail)
        painter.end()
        item.setIcon(QIcon(pixmap))

    def changeEvent(self, event) -> None:  # noqa: N802
        super().changeEvent(event)
        if self.count() and event.type() in (QEvent.Type.PaletteChange, QEvent.Type.ApplicationPaletteChange):
            from controllers.output_manager import OUTPUT_RECORD_ROLE

            for row in range(self.count()):
                item = self.item(row)
                record = item.data(OUTPUT_RECORD_ROLE)
                if record is not None and record.kind == "aligned":
                    self._paint_aligned_stack_icon(item, item.data(_STACK_THUMBNAIL_ROLE))

    def cleanup_temp_files(self) -> None:
        if self._drag_active:
            self._drag_cleanup_requested = True
            return
        self._clear_drag_artifacts()

    def _clear_drag_artifacts(self) -> None:
        import shutil

        for path in self._temp_files:
            try:
                os.remove(path)
            except OSError:
                pass
        for path in self._temp_dirs:
            shutil.rmtree(path, ignore_errors=True)
        self._temp_files, self._temp_dirs = [], []

    @staticmethod
    def _drag_format_matches(path: str, fmt: str) -> bool:
        target = (fmt or ".jpg").lower()
        return os.path.splitext(path)[1].lower() in _FORMAT_EXT_ALIASES.get(target, (target,))

    def _reusable_drag_path(self, record, fmt: str) -> str:
        if record is None or self._window is None:
            return ""
        persistent_fn = getattr(getattr(self._window, "output_manager", None), "_share_persistent_path", None)
        path = persistent_fn(record) if callable(persistent_fn) else ""
        if not path or not self._drag_format_matches(path, fmt):
            return ""
        from utils import watermark

        if watermark.export_cfg(self._window, target="output", record=record) and not getattr(record, "watermark_baked", False):
            if getattr(record, "exported_annotations", None) is None:
                return ""
        return path

    def _aligned_drag_folder(self, folder, record, *, progress=None):
        from utils import watermark

        folder = getattr(record, "export_path", None) or folder
        folder_exists = bool(folder and os.path.isdir(folder))
        needs_wm = watermark.record_export_cfg(record) and not getattr(record, "watermark_baked", False)
        frames = getattr(record, "aligned_frames", ())
        if folder_exists and not needs_wm and (not frames or (record.exported and not record.changed_since_export)):
            return folder
        if not frames and not folder_exists:
            return None
        from core.frame_storage import storage_directory

        parent = storage_directory()
        os.makedirs(parent, exist_ok=True)
        stage = tempfile.mkdtemp(prefix="openfocus-aligned-drag-", dir=parent)
        self._temp_dirs.append(stage)
        exp = self._window.export_manager
        staged = (
            exp.save_aligned_frames_as(
                frames, record.aligned_names, record.label, destination=stage,
                extension="png", record=record, progress=progress, show_status=False,
            ) if frames else exp.save_aligned_stack_as(
                folder, record.label, destination=stage, record=record, progress=progress, show_status=False,
            )
        )
        return staged if staged and os.path.isdir(staged) else None

    def _snapshot_drag_task(self, row: int, base_name: str, record, fmt: str):
        if (window := self._window) is None:
            return None
        raw_image = (
            record.image if record is not None
            else window.fusion_results[row] if 0 <= row < len(window.fusion_results)
            else window.fusion_result if row == 0 else None
        )
        if raw_image is None:
            return None
        labels = scale_cfg = None
        if record is None or not record.annotations_baked:
            from utils import scalebar

            labels, scale_cfg = window.label_manager.snapshot(), scalebar.export_cfg(window, target="output", record=record)
        from utils import watermark

        wm_cfg = watermark.export_cfg(window, target="output", record=record)
        return (raw_image, base_name, copy(record) if record is not None else None, labels, scale_cfg, wm_cfg, fmt)

    @staticmethod
    def _prepare_drag_image(raw_image, record, labels, scale_cfg, wm_cfg, *, should_cancel=None):
        from core.source_frames import resolve_frame
        from utils import watermark

        if (image := resolve_frame(raw_image, should_cancel=should_cancel)) is None:
            return None
        if record is not None and record.linear_dng_metadata is not None:
            from utils.linear_dng import develop_linear

            image = develop_linear(image, record.linear_dng_metadata)
        elif record is not None and not record.annotations_baked:
            from core.raw_look import finish_raw_look

            image = finish_raw_look(image, getattr(record.context, "icc_profile", record.icc_profile))
        if record is None or not record.annotations_baked:
            from utils import scalebar

            if labels is not None:
                image = labels.prepare_bgr_image("output", image, 0, output_id=record.output_id if record else None)
            image = scalebar.burn(image, scale_cfg, strict=True)
        return watermark.burn(image, wm_cfg)

    def startDrag(self, supportedActions: Qt.DropAction) -> None:  # noqa: N802
        kb_fn = getattr(QApplication, "keyboardModifiers", None)
        ctrl = callable(kb_fn) and bool(kb_fn() & Qt.KeyboardModifier.ControlModifier)
        if self._window is not None and not self._drag_active and ctrl:
            return self._start_reorder_drag()
        supportedActions &= Qt.DropAction.CopyAction
        selected = self.selectedItems() if supportedActions and self._window is not None and not self._drag_active else []
        if not selected:
            return
        self._clear_drag_artifacts()
        self._drag_active, buttons, handed_off = True, QApplication.mouseButtons(), False
        try:
            urls = self._prepare_drag_urls(selected)
            if not urls or self._drag_aborted() or (buttons and not (QApplication.mouseButtons() & buttons)):
                return
            mime_data = QMimeData()
            mime_data.setUrls(urls)
            drag = QDrag(self)
            drag.setMimeData(mime_data)
            handed_off = True
            from utils.diagnostics import suspend_native_faulthandler

            with suspend_native_faulthandler():
                drag.exec(supportedActions)
        finally:
            self._drag_active = False
            if not handed_off or self._drag_aborted():
                self._clear_drag_artifacts()
            self._drag_cleanup_requested = False

    def _drag_aborted(self) -> bool:
        return self._drag_cleanup_requested or sip.isdeleted(self) or bool(getattr(self._window, "_shutting_down", False))

    def _prepare_drag_urls(self, selected_items):
        from controllers.output_manager import ALIGNED_DIR_ROLE
        from locales import trans
        from ui.ui_utils import show_error_box
        from ui.frame_pixels import PixelProgress, run_pixel_worker

        fmt = getattr(self._window, "drag_export_format", ".jpg") or ".jpg"
        paths, aligned_tasks, encode_tasks, errors = [], [], [], []
        for item in selected_items:
            if (row := self.row(item)) < 0:
                continue
            try:
                record = self._window.output_manager.record_for_item(item)
                if record is not None and record.kind == "aligned":
                    aligned_tasks.append((len(paths), item.data(ALIGNED_DIR_ROLE), copy(record)))
                    paths.append(None)
                elif path := self._reusable_drag_path(record, fmt):
                    paths.append(path)
                elif (task := self._snapshot_drag_task(row, record.label if record is not None else item.text(), record, fmt)) is not None:
                    encode_tasks.append((len(paths), task))
                    paths.append(None)
            except Exception as exc:
                errors.append(str(exc))

        for slot, folder, record in aligned_tasks:
            progress = PixelProgress()
            try:
                paths[slot] = self._aligned_drag_folder(folder, record, progress=progress)
            except Exception as exc:
                errors.append(str(exc))
            if progress.cancelled or self._drag_aborted():
                return []

        if encode_tasks:
            progress = PixelProgress() if len(encode_tasks) > 1 else None
            should_cancel = lambda: self._drag_cleanup_requested or (progress is not None and progress.cancelled)

            def encode_all():
                results, total = [], len(encode_tasks)
                for idx, (slot, (raw_img, base_name, record, labels, scale_cfg, wm_cfg, task_fmt)) in enumerate(encode_tasks):
                    if should_cancel():
                        break
                    try:
                        img = self._prepare_drag_image(raw_img, record, labels, scale_cfg, wm_cfg, should_cancel=should_cancel)
                        if img is not None and not should_cancel():
                            results.append((slot, self._write_temp_jpg(img, base_name, record, fmt=task_fmt), None))
                    except Exception as exc:
                        results.append((slot, None, str(exc)))
                    if progress is not None:
                        progress.update(idx + 1, total)
                return results

            kw = {"progress": progress, "cancellable": True} if progress is not None else {}
            for slot, path, error in run_pixel_worker(self._window, trans.t("action_save"), encode_all, **kw):
                if error is not None:
                    errors.append(error)
                elif path:
                    self._temp_files.append(path)
                    paths[slot] = path
            if progress is not None and progress.cancelled:
                return []

        if errors and not self._drag_aborted():
            show_error_box(self._window, trans.t("msg_save_failed_title"), trans.t("msg_save_failed_text"), "\n".join(errors))
        return [QUrl.fromLocalFile(os.path.abspath(p)) for p in paths if p and os.path.exists(p)]

    def _get_output_image_for_row(self, row: int):
        if self._window is None:
            return None
        record = self._window.output_manager.record_for_row(row)
        if (task := self._snapshot_drag_task(row, "", record, "")) is None:
            return None
        image, _, record, labels, scale_cfg, wm_cfg, _ = task
        return self._prepare_drag_image(image, record, labels, scale_cfg, wm_cfg)

    def _write_temp_jpg(self, image, base_name: str, record=None, *, fmt: str | None = None) -> str | None:
        from utils.image_utils import get_imwrite_params

        if fmt is None:
            fmt = getattr(self._window, "drag_export_format", ".jpg") if self._window is not None else ".jpg"
        if image.ndim == 3 and image.shape[2] == 4 and fmt.lower() != ".png":
            from locales import trans

            raise ValueError(trans.t("transparent_desktop_unsupported").format(path=""))
        params, file_path = get_imwrite_params(fmt), None
        try:
            from utils.image_utils import imwrite_auto

            with tempfile.NamedTemporaryFile(suffix=fmt, prefix=f"{self._sanitize_filename(base_name)}_", delete=False) as tmp:
                file_path = tmp.name
            profile = b""
            if record is not None:
                if record.annotations_baked and record.export_path:
                    from core.image_loader import _read_icc_profile

                    profile = _read_icc_profile(record.export_path)
                else:
                    from core.raw_look import finished_profile

                    profile = finished_profile(getattr(record.context, "icc_profile", record.icc_profile))
            if not imwrite_auto(file_path, image, params, icc_profile=profile):
                raise OSError(file_path)
            return file_path
        except Exception:
            if file_path and os.path.isfile(file_path):
                os.remove(file_path)
            raise

    @staticmethod
    def _sanitize_filename(name: str) -> str:
        return re.sub(r"\s+", "_", re.sub(r"[\\/:*?\"<>|]", "_", name.strip() or "OpenFocus_Result"))[:80]
