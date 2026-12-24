"""Background preview worker and stack-descriptor helpers for batch frame-range selection."""
from __future__ import annotations

from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
import os
import threading
from typing import Any, Optional

import numpy as np
from PyQt6.QtCore import QThread, pyqtSignal
from PyQt6.QtWidgets import QWidget

from core.batch_frame_range import (
    BatchFrameRange,
    MODE_ALL,
    MODE_RANGE,
    PreviewStackDescriptor,
    compute_frame_sharpness,
    decode_preview_handle,
    list_preview_frames,
)
from core.video_import import is_video_file
from locales import trans
from utils.logging_setup import get_logger
from utils.platform_utils import configure_native_worker_stack

_logger = get_logger(__name__)
_PREVIEW_MAX_EDGE = 960
_SHARPNESS_MAX_EDGE = 320
_FRAME_CACHE_LIMIT = 24
_ORPHAN_RANGE_WORKERS: set[QThread] = set()


def release_orphan_worker(worker: QThread) -> None:
    if worker in _ORPHAN_RANGE_WORKERS:
        _ORPHAN_RANGE_WORKERS.remove(worker)
        worker.deleteLater()


def format_range_summary(cfg: BatchFrameRange, total: Optional[int] = None, min_frames: int = 2) -> str:
    if cfg.mode == MODE_ALL:
        return ""
    if total is not None and total > 0:
        lo_idx, hi_idx, kept, valid = cfg.preview_indices(total, min_frames=min_frames)
        if not valid:
            return trans.t("batch_range_summary_too_few").format(kept=kept, total=total, min_frames=min_frames)
        return trans.t("batch_range_summary_sample").format(
            kept=kept, total=total, start=lo_idx + 1, end=hi_idx + 1,
        )
    if cfg.mode == MODE_RANGE:
        if cfg.end > 0:
            return trans.t("batch_range_summary_fixed").format(start=cfg.start, end=cfg.end)
        return trans.t("batch_range_summary_from_start").format(start=cfg.start)
    return trans.t("batch_range_summary_trim").format(lead=cfg.trim_start, trail=cfg.trim_end)


def collect_batch_preview_stacks(dialog) -> tuple[list[PreviewStackDescriptor], int]:
    """Build lightweight sample-stack descriptors from the current BatchProcessingDialog state."""
    mode = dialog.get_import_mode()
    mask_path = dialog.sensor_cleanup.path.text().strip()
    exclude = (mask_path,) if mask_path else ()
    stacks: list[PreviewStackDescriptor] = []
    initial_index = 0

    if mode == "multiple_folders":
        selected_rows = [dialog.folder_list.row(it) for it in dialog.folder_list.selectedItems()]
        if selected_rows:
            initial_index = min(selected_rows)
        for path in dialog._folder_paths:
            if os.path.isfile(path) and is_video_file(path):
                stacks.append(PreviewStackDescriptor("video", os.path.basename(path), path, exclude))
            else:
                stacks.append(PreviewStackDescriptor(
                    "folder", os.path.basename(os.path.normpath(path)) or path, path, exclude,
                ))
    elif mode == "single_folder":
        if not dialog.single_folder_stacks and dialog.single_folder_images_with_times and not dialog._adaptive_busy:
            dialog.update_single_folder_preview()
        base = os.path.basename(getattr(dialog, "single_folder_folder_path", "") or "") or trans.t("batch_mode_single")
        for idx, entries in enumerate(dialog.single_folder_stacks):
            stacks.append(PreviewStackDescriptor("split_stack", f"{base}_{idx + 1:03d} ({len(entries)})", list(entries)))
    elif mode == "ome_tiff":
        for path in dialog._ome_paths:
            for item in dialog._ome_series.get(path, ()):
                for group in item.groups():
                    stacks.append(PreviewStackDescriptor("ome_group", f"{group.name} ({item.depth})", group))

    if initial_index >= len(stacks):
        initial_index = 0
    return stacks, initial_index


class RangePreviewWorker(QThread):
    """Single latest-wins worker for sample-stack listing, bounded frame decoding, and sharpness curve."""

    stackListed = pyqtSignal(int, list)
    frameReady = pyqtSignal(int, int, object, str)
    sharpnessUpdated = pyqtSignal(int, list, int, int)
    failed = pyqtSignal(int, str)

    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__(parent)
        configure_native_worker_stack(self)
        self._cond = threading.Condition()
        self._stop_flag = False
        self._gen = 0
        self._pending_stack: Optional[tuple[int, PreviewStackDescriptor]] = None
        self._pending_frame: Optional[tuple[int, int]] = None
        self._frames: list[tuple[str, Any]] = []
        self._frame_cache: OrderedDict[int, np.ndarray] = OrderedDict()
        self._sharpness_scores: list[Optional[float]] = []
        self._sharpness_done = False

    def request_stack(self, gen: int, descriptor: PreviewStackDescriptor) -> None:
        with self._cond:
            self._gen = int(gen)
            self._pending_stack = (int(gen), descriptor)
            self._pending_frame = None
            self._cond.notify_all()

    def request_frame(self, gen: int, index: int) -> None:
        with self._cond:
            if int(gen) != self._gen:
                return
            self._pending_frame = (int(gen), int(index))
            self._cond.notify_all()

    def stop(self, timeout_ms: int = 2500) -> bool:
        with self._cond:
            self._stop_flag = True
            self._gen += 1
            self._pending_stack = None
            self._pending_frame = None
            self._cond.notify_all()
        return self.wait(timeout_ms) if self.isRunning() else True

    def _stale(self, gen: int) -> bool:
        return self._stop_flag or self._gen != gen

    def run(self) -> None:
        while True:
            with self._cond:
                while (not self._stop_flag and self._pending_stack is None
                       and self._pending_frame is None
                       and (self._sharpness_done or len(self._frames) < 2)):
                    self._cond.wait()
                if self._stop_flag:
                    return
                if self._pending_stack is not None:
                    stack_req = self._pending_stack
                    self._pending_stack = None
                    frame_req = None
                    run_sharp = False
                elif self._pending_frame is not None:
                    stack_req = None
                    frame_req = self._pending_frame
                    self._pending_frame = None
                    run_sharp = False
                else:
                    stack_req = None
                    frame_req = None
                    run_sharp = True
                    sharp_gen = self._gen

            if stack_req is not None:
                self._handle_stack(*stack_req)
            elif frame_req is not None:
                self._handle_frame(*frame_req)
            elif run_sharp:
                self._handle_sharpness(sharp_gen)

    def _handle_stack(self, gen: int, descriptor: PreviewStackDescriptor) -> None:
        self._frames = []
        self._frame_cache.clear()
        self._sharpness_scores = []
        self._sharpness_done = True
        try:
            frames = list_preview_frames(descriptor, should_cancel=lambda: self._stale(gen))
        except Exception as exc:
            if not self._stale(gen):
                self.failed.emit(gen, str(exc))
            return
        if self._stale(gen):
            return
        self._frames = frames
        self._sharpness_scores = [None] * len(frames)
        self._sharpness_done = len(frames) < 2
        self.stackListed.emit(gen, [name for name, _ in frames])

    def _cache_put(self, index: int, image: np.ndarray) -> None:
        self._frame_cache[index] = image
        self._frame_cache.move_to_end(index)
        while len(self._frame_cache) > _FRAME_CACHE_LIMIT:
            self._frame_cache.popitem(last=False)

    def _handle_frame(self, gen: int, index: int) -> None:
        if self._stale(gen) or not (0 <= index < len(self._frames)):
            return
        name, handle = self._frames[index]
        if (cached := self._frame_cache.get(index)) is not None:
            self._frame_cache.move_to_end(index)
            self.frameReady.emit(gen, index, cached, name)
            return
        try:
            img = decode_preview_handle(handle, max_edge=_PREVIEW_MAX_EDGE, should_cancel=lambda: self._stale(gen))
        except Exception as exc:
            _logger.debug("Batch range preview frame decode failed (%s): %s", name, exc)
            img = None
        if self._stale(gen):
            return
        if img is not None:
            self._cache_put(index, img)
            if index < len(self._sharpness_scores) and self._sharpness_scores[index] is None:
                self._sharpness_scores[index] = compute_frame_sharpness(img, max_edge=_SHARPNESS_MAX_EDGE)
        self.frameReady.emit(gen, index, img, name)

    def _interrupt_sharpness(self, gen: int) -> bool:
        return self._stale(gen) or self._pending_stack is not None or self._pending_frame is not None

    def _handle_sharpness(self, gen: int) -> None:
        total = len(self._frames)
        if total < 2:
            self._sharpness_done = True
            return
        kind = self._frames[0][1][0] if self._frames[0][1] else ""
        if kind == "video_frame":
            self._sharpness_video(gen)
        elif kind in ("tiff_page", "ome_page"):
            self._sharpness_tiff(gen, kind)
        elif kind == "file":
            self._sharpness_files(gen)
        else:
            self._sharpness_sequential(gen)

    def _emit_sharpness_progress(self, gen: int) -> None:
        if self._stale(gen):
            return
        done = sum(1 for v in self._sharpness_scores if v is not None)
        scores = [0.0 if v is None else float(v) for v in self._sharpness_scores]
        self.sharpnessUpdated.emit(gen, scores, done, len(self._sharpness_scores))

    def _sharpness_files(self, gen: int) -> None:
        missing = [i for i, v in enumerate(self._sharpness_scores) if v is None]
        if not missing:
            self._sharpness_done = True
            self._emit_sharpness_progress(gen)
            return
        workers = max(1, min(4, len(missing), os.cpu_count() or 2))
        batch_size = max(4, workers * 2)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for offset in range(0, len(missing), batch_size):
                if self._interrupt_sharpness(gen):
                    return
                chunk = missing[offset:offset + batch_size]

                def _score_one(idx: int) -> tuple[int, float]:
                    if self._stale(gen):
                        return idx, 0.0
                    img = decode_preview_handle(
                        self._frames[idx][1], max_edge=_SHARPNESS_MAX_EDGE,
                        should_cancel=lambda: self._stale(gen),
                    )
                    return idx, compute_frame_sharpness(img, max_edge=_SHARPNESS_MAX_EDGE) if img is not None else 0.0

                for idx, score in pool.map(_score_one, chunk):
                    if self._stale(gen):
                        return
                    self._sharpness_scores[idx] = score
                self._emit_sharpness_progress(gen)
        self._sharpness_done = all(v is not None for v in self._sharpness_scores)
        if self._sharpness_done:
            self._emit_sharpness_progress(gen)

    def _sharpness_video(self, gen: int) -> None:
        from core.video_import import _open_video_capture
        video_path = self._frames[0][1][1]
        cap, _ = _open_video_capture(video_path)
        try:
            if not cap.isOpened():
                self._sharpness_done = True
                return
            for idx in range(len(self._frames)):
                if self._interrupt_sharpness(gen):
                    return
                ret, frame = cap.read()
                if not ret or frame is None:
                    break
                if self._sharpness_scores[idx] is None:
                    self._sharpness_scores[idx] = compute_frame_sharpness(frame, max_edge=_SHARPNESS_MAX_EDGE)
                if (idx + 1) % 6 == 0 or idx == len(self._frames) - 1:
                    self._emit_sharpness_progress(gen)
        finally:
            cap.release()
        for idx, val in enumerate(self._sharpness_scores):
            if val is None:
                self._sharpness_scores[idx] = 0.0
        self._sharpness_done = True
        self._emit_sharpness_progress(gen)

    def _sharpness_tiff(self, gen: int, kind: str) -> None:
        import tifffile
        path = self._frames[0][1][1]
        try:
            with tifffile.TiffFile(path) as tif:
                for idx, (_, handle) in enumerate(self._frames):
                    if self._interrupt_sharpness(gen):
                        return
                    if self._sharpness_scores[idx] is not None:
                        continue
                    page_idx = int(handle[2])
                    arr = tif.pages[page_idx].asarray(maxworkers=1)
                    if kind == "ome_page" and int(handle[3]) == 3 and int(tif.pages[page_idx].planarconfig) == 2:
                        arr = np.moveaxis(arr, 0, -1)
                    self._sharpness_scores[idx] = compute_frame_sharpness(arr, max_edge=_SHARPNESS_MAX_EDGE)
                    if (idx + 1) % 6 == 0 or idx == len(self._frames) - 1:
                        self._emit_sharpness_progress(gen)
        except Exception as exc:
            _logger.debug("TIFF sharpness sweep failed: %s", exc)
        for idx, val in enumerate(self._sharpness_scores):
            if val is None:
                self._sharpness_scores[idx] = 0.0
        self._sharpness_done = True
        self._emit_sharpness_progress(gen)

    def _sharpness_sequential(self, gen: int) -> None:
        for idx, (_, handle) in enumerate(self._frames):
            if self._interrupt_sharpness(gen):
                return
            if self._sharpness_scores[idx] is not None:
                continue
            score = None
            if handle and handle[0] == "entry" and handle[1] is not None:
                preview = getattr(handle[1], "preview", None)
                if preview is not None and getattr(preview, "sharpness", None) is not None:
                    score = float(preview.sharpness)
            if score is None:
                img = decode_preview_handle(handle, max_edge=_SHARPNESS_MAX_EDGE, should_cancel=lambda: self._stale(gen))
                score = compute_frame_sharpness(img, max_edge=_SHARPNESS_MAX_EDGE) if img is not None else 0.0
            self._sharpness_scores[idx] = score
            if (idx + 1) % 6 == 0 or idx == len(self._frames) - 1:
                self._emit_sharpness_progress(gen)
        self._sharpness_done = True
        self._emit_sharpness_progress(gen)
