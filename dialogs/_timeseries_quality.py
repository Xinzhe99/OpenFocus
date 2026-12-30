"""Async dual quality-filter workers & dialog mixin for TimeseriesCompareDialog."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import os
import subprocess
import sys
from typing import Optional

from PyQt6 import sip
from PyQt6.QtCore import QObject, QSignalBlocker, QThread, QUrl, pyqtSignal
from PyQt6.QtGui import QDesktopServices

from core import _timeseries_anomaly as anomaly_mod
from core import stack_motion as motion_mod
from core import timeseries_compare as tc
from dialogs._timeseries_quality_widgets import (  # noqa: F401
    _STATE_BOTH, _STATE_INTER, _STATE_INTRA, _STATE_KEPT, _STATE_MANUAL, _STATE_OUT,
    TimeseriesQualityPanel, _TimelineDistributionStrip,
)
from locales import trans
from utils.logging_setup import get_logger

logger = get_logger(__name__)


class _IntraMotionScanWorker(QThread):
    """Scores each timepoint's raw Z-stack for intra-stack motion using C++17 kernel."""

    progress = pyqtSignal(int, int, int)
    batchReady = pyqtSignal(int, dict)
    completed = pyqtSignal(int)

    def __init__(self, generation: int, pairs: tuple[tc.MatchedPair, ...],
                 cached: dict[str, Optional[float]], parent: Optional[QObject] = None) -> None:
        super().__init__(parent)
        self.generation = generation
        self._pairs = pairs
        self._cached = dict(cached)

    def run(self) -> None:
        total = len(self._pairs)
        pending: list[tuple[int, tc.MatchedPair]] = []
        done = 0
        for idx, pair in enumerate(self._pairs, 1):
            if self.isInterruptionRequested():
                return
            if pair.raw.path in self._cached:
                done += 1
            else:
                pending.append((idx, pair))
        self.progress.emit(self.generation, done, total)
        if not pending:
            self.completed.emit(self.generation)
            return

        workers = min(6, max(2, (os.cpu_count() or 4) // 2))

        def _score_one(item: tuple[int, tc.MatchedPair]) -> tuple[int, str, Optional[float]]:
            idx, pair = item
            if self.isInterruptionRequested():
                return idx, pair.raw.path, None
            try:
                if pair.raw.kind == tc.KIND_VIDEO:
                    val = motion_mod.score_video_file(pair.raw.path, should_cancel=self.isInterruptionRequested)
                else:
                    val = motion_mod.score_image_files(pair.raw.frames, should_cancel=self.isInterruptionRequested)
                return idx, pair.raw.path, val
            except InterruptedError:
                return idx, pair.raw.path, None
            except Exception:
                logger.debug("Intra-stack motion scan failed for %s", pair.raw.path, exc_info=True)
                return idx, pair.raw.path, None

        batch: dict[str, Optional[float]] = {}
        pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="openfocus-ts-intra")
        try:
            futures = [pool.submit(_score_one, item) for item in pending]
            for fut in as_completed(futures):
                if self.isInterruptionRequested():
                    return
                _idx, key, val = fut.result()
                batch[key] = val
                done += 1
                if len(batch) >= 12 or done == total:
                    self.batchReady.emit(self.generation, dict(batch))
                    self.progress.emit(self.generation, done, total)
                    batch.clear()
        finally:
            pool.shutdown(wait=False, cancel_futures=True)
        if not self.isInterruptionRequested():
            self.completed.emit(self.generation)


class _InterAnomalyScanWorker(QThread):
    """Scores fused frames against a guard-gapped rolling temporal median baseline."""

    progress = pyqtSignal(int, int, int)
    completed = pyqtSignal(int, dict)

    def __init__(self, generation: int, pairs: tuple[tc.MatchedPair, ...],
                 parent: Optional[QObject] = None) -> None:
        super().__init__(parent)
        self.generation = generation
        self._pairs = pairs

    def run(self) -> None:
        total = len(self._pairs)
        if total == 0:
            self.completed.emit(self.generation, {})
            return
        self.progress.emit(self.generation, 0, total)
        workers = min(6, max(2, (os.cpu_count() or 4) // 2))
        thumbs: list = [None] * total

        def _read_one(i: int) -> tuple[int, object]:
            if self.isInterruptionRequested():
                return i, None
            try:
                return i, anomaly_mod.read_fused_thumb_rgb(
                    self._pairs[i].fused.path, should_cancel=self.isInterruptionRequested,
                )
            except InterruptedError:
                return i, None
            except Exception:
                logger.debug("Inter-stack thumbnail read failed for %s", self._pairs[i].fused.path, exc_info=True)
                return i, None

        done = 0
        pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="openfocus-ts-inter")
        try:
            futures = [pool.submit(_read_one, i) for i in range(total)]
            for fut in as_completed(futures):
                if self.isInterruptionRequested():
                    return
                idx, thumb = fut.result()
                thumbs[idx] = thumb
                done += 1
                if done % 20 == 0 or done == total:
                    self.progress.emit(self.generation, done, total)
        finally:
            pool.shutdown(wait=False, cancel_futures=True)

        if self.isInterruptionRequested():
            return
        try:
            scores = anomaly_mod.score_temporal_thumbnails(thumbs, should_cancel=self.isInterruptionRequested)
        except InterruptedError:
            return
        except Exception:
            logger.debug("Inter-stack temporal scoring failed", exc_info=True)
            return
        result = {self._pairs[i].fused.path: scores[i] for i in range(total)}
        if not self.isInterruptionRequested():
            self.completed.emit(self.generation, result)


class _TimeseriesQualityMixin:
    """Manages intra-stack staticity + inter-stack occlusion filtering for TimeseriesCompareDialog."""

    def _init_quality_filter_state(self) -> None:
        self._force_keep_tps: set[int] = set()
        self._auto_intra_tps: set[int] = set()
        self._auto_inter_tps: set[int] = set()
        self._intra_scores_by_path: dict[str, Optional[float]] = {}
        self._inter_scores_by_path: dict[str, Optional[float]] = {}
        self._intra_gen = 0
        self._inter_gen = 0
        self._intra_worker: Optional[_IntraMotionScanWorker] = None
        self._inter_worker: Optional[_InterAnomalyScanWorker] = None

    def _stop_intra_scan(self) -> None:
        self._intra_gen += 1
        worker, self._intra_worker = self._intra_worker, None
        if worker is not None and not sip.isdeleted(worker):
            worker.requestInterruption()
            if worker.isRunning():
                worker.wait(1500)

    def _stop_inter_scan(self) -> None:
        self._inter_gen += 1
        worker, self._inter_worker = self._inter_worker, None
        if worker is not None and not sip.isdeleted(worker):
            worker.requestInterruption()
            if worker.isRunning():
                worker.wait(1500)

    def _stop_quality_scans(self) -> None:
        self._stop_intra_scan()
        self._stop_inter_scan()

    def _reset_quality_state_for_new_dataset(self) -> None:
        self._stop_quality_scans()
        self._force_keep_tps.clear()
        self._auto_intra_tps.clear()
        self._auto_inter_tps.clear()
        self._inter_scores_by_path.clear()

    def _start_intra_scan(self, *, force: bool = False) -> None:
        if self._closing or not self._report.pairs:
            return
        if force:
            for pair in self._report.pairs:
                self._intra_scores_by_path.pop(pair.raw.path, None)
        self._stop_intra_scan()
        self._intra_gen += 1
        gen = self._intra_gen
        total = len(self._report.pairs)
        self.quality_panel.set_intra_scanning(True, trans.t("ts_qf_scanning").format(done=0, total=total))
        worker = _IntraMotionScanWorker(gen, self._report.pairs, self._intra_scores_by_path, self)
        worker.progress.connect(self._on_intra_progress)
        worker.batchReady.connect(self._on_intra_batch)
        worker.completed.connect(self._on_intra_completed)
        worker.finished.connect(lambda w=worker: self._on_intra_thread_finished(w))
        self._intra_worker = worker
        worker.start()

    def _on_intra_thread_finished(self, worker: _IntraMotionScanWorker) -> None:
        if self._intra_worker is worker:
            self._intra_worker = None
        if not sip.isdeleted(worker):
            worker.deleteLater()

    def _on_intra_progress(self, generation: int, done: int, total: int) -> None:
        if not self._closing and generation == self._intra_gen:
            self.quality_panel.set_intra_scanning(True, trans.t("ts_qf_scanning").format(done=done, total=total))

    def _on_intra_batch(self, generation: int, batch: dict) -> None:
        if not self._closing and generation == self._intra_gen:
            self._intra_scores_by_path.update(batch)
            self._recompute_auto_filters()
            self._sync_controls()

    def _on_intra_completed(self, generation: int) -> None:
        if not self._closing and generation == self._intra_gen:
            self._recompute_auto_filters()
            self._sync_controls()

    def _start_inter_scan(self, *, force: bool = False) -> None:
        if self._closing or not self._report.pairs:
            return
        if force:
            self._inter_scores_by_path.clear()
        elif all(pair.fused.path in self._inter_scores_by_path for pair in self._report.pairs):
            self._recompute_auto_filters()
            self._sync_controls()
            return
        self._stop_inter_scan()
        self._inter_gen += 1
        gen = self._inter_gen
        total = len(self._report.pairs)
        self.quality_panel.set_inter_scanning(True, trans.t("ts_qf_scanning").format(done=0, total=total))
        worker = _InterAnomalyScanWorker(gen, self._report.pairs, self)
        worker.progress.connect(self._on_inter_progress)
        worker.completed.connect(self._on_inter_completed)
        worker.finished.connect(lambda w=worker: self._on_inter_thread_finished(w))
        self._inter_worker = worker
        worker.start()

    def _on_inter_thread_finished(self, worker: _InterAnomalyScanWorker) -> None:
        if self._inter_worker is worker:
            self._inter_worker = None
        if not sip.isdeleted(worker):
            worker.deleteLater()

    def _on_inter_progress(self, generation: int, done: int, total: int) -> None:
        if not self._closing and generation == self._inter_gen:
            self.quality_panel.set_inter_scanning(True, trans.t("ts_qf_scanning").format(done=done, total=total))

    def _on_inter_completed(self, generation: int, scores: dict) -> None:
        if not self._closing and generation == self._inter_gen:
            self._inter_scores_by_path.update(scores)
            self._recompute_auto_filters()
            self._sync_controls()

    def _on_intra_toggled(self, enabled: bool) -> None:
        if enabled:
            self._start_intra_scan(force=False)
        else:
            self._stop_intra_scan()
        self._recompute_auto_filters()
        self._sync_controls()

    def _on_inter_toggled(self, enabled: bool) -> None:
        if enabled:
            self._start_inter_scan(force=False)
        else:
            self._stop_inter_scan()
        self._recompute_auto_filters()
        self._sync_controls()

    def _on_quality_threshold_changed(self, _value: int) -> None:
        self._recompute_auto_filters()
        self._sync_controls()

    def _on_intra_stop_clicked(self) -> None:
        self._stop_intra_scan()
        self._recompute_auto_filters()
        self._sync_controls()

    def _on_inter_stop_clicked(self) -> None:
        self._stop_inter_scan()
        self._recompute_auto_filters()
        self._sync_controls()

    def _sync_quality_after_scan(self) -> None:
        self._recompute_auto_filters()
        if self._report.pairs:
            if self.quality_panel.intra_chk.isChecked():
                self._start_intra_scan(force=False)
            if self.quality_panel.inter_chk.isChecked():
                self._start_inter_scan(force=False)

    def _intra_index_scores(self) -> dict[int, Optional[float]]:
        return {idx: self._intra_scores_by_path.get(p.raw.path) for idx, p in enumerate(self._report.pairs, 1)}

    def _inter_index_scores(self) -> dict[int, Optional[float]]:
        return {idx: self._inter_scores_by_path.get(p.fused.path) for idx, p in enumerate(self._report.pairs, 1)}

    def _recompute_auto_filters(self) -> None:
        pairs = self._report.pairs
        total = len(pairs)
        intra_on = self.quality_panel.intra_chk.isChecked()
        inter_on = self.quality_panel.inter_chk.isChecked()
        intra_max = float(self.quality_panel.intra_spin.value())
        inter_max = float(self.quality_panel.inter_spin.value())

        auto_intra: set[int] = set()
        auto_inter: set[int] = set()
        intra_scored = 0
        inter_scored = 0
        for idx, pair in enumerate(pairs, 1):
            s_in = self._intra_scores_by_path.get(pair.raw.path)
            if s_in is not None:
                intra_scored += 1
                if intra_on and s_in > intra_max and idx not in self._force_keep_tps:
                    auto_intra.add(idx)
            s_out = self._inter_scores_by_path.get(pair.fused.path)
            if s_out is not None:
                inter_scored += 1
                if inter_on and s_out > inter_max and idx not in self._force_keep_tps:
                    auto_inter.add(idx)

        self._auto_intra_tps = auto_intra
        self._auto_inter_tps = auto_inter

        intra_running = self._intra_worker is not None and self._intra_worker.isRunning()
        inter_running = self._inter_worker is not None and self._inter_worker.isRunning()
        if not intra_running:
            text = (
                "" if not total else trans.t("ts_qf_disabled") if not intra_on
                else trans.t("ts_qf_filtered_summary").format(filtered=len(auto_intra), total=intra_scored or total)
            )
            self.quality_panel.set_intra_scanning(False, text)
        if not inter_running:
            text = (
                "" if not total else trans.t("ts_qf_disabled") if not inter_on
                else trans.t("ts_qf_filtered_summary").format(filtered=len(auto_inter), total=inter_scored or total)
            )
            self.quality_panel.set_inter_scanning(False, text)

    def _effective_excluded_tps(self) -> set[int]:
        return self._excluded_tps | self._auto_intra_tps | self._auto_inter_tps

    def _update_timeline_strip(self) -> None:
        pairs = self._report.pairs
        self.quality_panel.set_flagged_nav_enabled(bool(self._effective_excluded_tps()))
        self.timeline_strip.set_state(
            total=len(pairs),
            current=self.tp_spin.value(),
            start=self.start_tp_spin.value(),
            end=self.end_tp_spin.value(),
            manual=self._excluded_tps,
            intra=self._auto_intra_tps,
            inter=self._auto_inter_tps,
            force_keep=self._force_keep_tps,
            names=tuple(p.name for p in pairs),
            intra_scores=self._intra_index_scores(),
            inter_scores=self._inter_index_scores(),
        )

    def _overlay_notice_for_tp(self, idx: int) -> str:
        lo, hi = self.start_tp_spin.value(), self.end_tp_spin.value()
        if idx in self._excluded_tps:
            return trans.t("ts_overlay_excluded")
        in_intra = idx in self._auto_intra_tps
        in_inter = idx in self._auto_inter_tps
        if in_intra and in_inter:
            return trans.t("ts_overlay_auto_both")
        if in_intra:
            score = self._intra_scores_by_path.get(self._report.pairs[idx - 1].raw.path)
            return trans.t("ts_overlay_auto_intra").format(
                score=f"{score:.1f}" if score is not None else "?",
                limit=self.quality_panel.intra_spin.value(),
            )
        if in_inter:
            score = self._inter_scores_by_path.get(self._report.pairs[idx - 1].fused.path)
            return trans.t("ts_overlay_auto_inter").format(
                score=f"{score:.1f}" if score is not None else "?",
                limit=self.quality_panel.inter_spin.value(),
            )
        if idx < lo or idx > hi:
            return trans.t("ts_overlay_out_of_range")
        return ""

    def _jump_flagged(self, delta: int) -> None:
        flagged = sorted(self._effective_excluded_tps())
        if not flagged:
            return
        cur = self.tp_spin.value()
        nxt = next((i for i in flagged if i > cur), flagged[0]) if delta > 0 else next((i for i in reversed(flagged) if i < cur), flagged[-1])
        self.tp_spin.setValue(nxt)

    def _on_timeline_selected(self, value: int) -> None:
        self._stop_playback()
        self.tp_spin.setValue(value)

    def _toggle_exclude_current(self) -> None:
        if not self._report.pairs:
            return
        cur = self.tp_spin.value()
        if cur in self._effective_excluded_tps():
            self._excluded_tps.discard(cur)
            if cur in self._auto_intra_tps or cur in self._auto_inter_tps:
                self._force_keep_tps.add(cur)
        elif cur in self._force_keep_tps:
            self._force_keep_tps.discard(cur)
        else:
            self._excluded_tps.add(cur)
        self._recompute_auto_filters()
        self._sync_controls()

    def _open_manage_excluded(self) -> None:
        if not self._report.pairs:
            return
        from dialogs._timeseries_widgets import _ManageExcludedDialog
        def _on_mgr_change() -> None:
            self._recompute_auto_filters()
            self._sync_controls()
        dlg = _ManageExcludedDialog(
            self._report.pairs, self._excluded_tps,
            auto_intra=self._auto_intra_tps, auto_inter=self._auto_inter_tps,
            force_keep=self._force_keep_tps,
            intra_scores=self._intra_index_scores(), inter_scores=self._inter_index_scores(),
            on_jump=lambda idx: self.tp_spin.setValue(idx),
            on_change=_on_mgr_change,
            parent=self,
        )
        try:
            dlg.exec()
        finally:
            dlg.deleteLater()

    def _reset_selection(self) -> None:
        n = len(self._report.pairs)
        self._excluded_tps.clear()
        self._force_keep_tps.clear()
        with QSignalBlocker(self.start_tp_spin), QSignalBlocker(self.end_tp_spin):
            self.start_tp_spin.setValue(1)
            self.end_tp_spin.setValue(max(1, n))
        self._recompute_auto_filters()
        self._sync_controls()

    def _reveal_path(self, path: str) -> None:
        if not path:
            return
        if sys.platform == "win32" and os.path.isfile(path):
            try:
                subprocess.Popen(["explorer", "/select,", os.path.normpath(path)])
                return
            except OSError:
                logger.debug("explorer /select failed for %s", path, exc_info=True)
        folder = path if os.path.isdir(path) else os.path.dirname(path)
        if folder and os.path.isdir(folder):
            QDesktopServices.openUrl(QUrl.fromLocalFile(folder))
