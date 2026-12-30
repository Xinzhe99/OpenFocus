"""Batch static-stack motion filter controls and cancellable background scanner."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import os
from typing import Any, Optional, Sequence

from PyQt6.QtCore import QSignalBlocker, QThread, Qt, pyqtSignal
from PyQt6.QtWidgets import QCheckBox, QComboBox, QLabel, QSizePolicy, QSlider, QSpinBox, QWidget

from core.stack_motion import (
    BatchMotionFilter,
    DEFAULT_MAX_MOTION,
    MOTION_MAX,
    MOTION_MIN,
    MOTION_PRESET_BALANCED,
    MOTION_PRESET_RELAXED,
    MOTION_PRESET_STRICT,
    score_batch_source,
    source_cache_key,
)
from locales import trans
from ui._qt_builders import make_button, make_group, make_hbox, make_vbox
from ui.context_help import register_help_target
from utils.logging_setup import get_logger

logger = get_logger(__name__)

_PRESETS = (
    ("strict", "batch_motion_preset_strict", MOTION_PRESET_STRICT),
    ("balanced", "batch_motion_preset_balanced", MOTION_PRESET_BALANCED),
    ("relaxed", "batch_motion_preset_relaxed", MOTION_PRESET_RELAXED),
    ("custom", "batch_motion_preset_custom", None),
)


class _MotionScanWorker(QThread):
    """Lightweight bounded-RAM thread pool scoring batch stacks asynchronously."""

    stackScored = pyqtSignal(int, str, object)
    progressUpdated = pyqtSignal(int, int, int)
    scanFinished = pyqtSignal(int)

    def __init__(
        self,
        generation: int,
        items: Sequence[tuple[str, Any]],
        *,
        exclude_paths: tuple[str, ...] = (),
        frame_range: Any = None,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self._generation = int(generation)
        self._items = list(items)
        self._exclude_paths = tuple(exclude_paths)
        self._frame_range = frame_range

    def run(self) -> None:
        total = len(self._items)
        if not total:
            self.scanFinished.emit(self._generation)
            return
        max_workers = max(1, min(6, os.cpu_count() or 4))
        done = 0

        def _score_one(key: str, src: Any) -> tuple[str, Optional[float]]:
            if self.isInterruptionRequested():
                return key, None
            try:
                score = score_batch_source(
                    src,
                    exclude_paths=self._exclude_paths,
                    frame_range=self._frame_range,
                    should_cancel=self.isInterruptionRequested,
                )
                return key, score
            except InterruptedError:
                return key, None
            except Exception:
                logger.debug("Background motion scoring failed for %s", key, exc_info=True)
                return key, None

        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            futs = [pool.submit(_score_one, key, src) for key, src in self._items]
            for fut in as_completed(futs):
                if self.isInterruptionRequested():
                    for pending in futs:
                        pending.cancel()
                    break
                key, score = fut.result()
                done += 1
                self.stackScored.emit(self._generation, key, score)
                if done == total or done % 4 == 0 or total <= 24:
                    self.progressUpdated.emit(self._generation, done, total)
        self.scanFinished.emit(self._generation)


class BatchMotionFilterControls(QWidget):
    """Self-contained static-stack filter widget with live threshold slider and background scan."""

    filterChanged = pyqtSignal()

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._scores: dict[str, Optional[float]] = {}
        self._keep_keys: set[str] = set()
        self._current_items: list[tuple[str, Any]] = []
        self._exclude_paths: tuple[str, ...] = ()
        self._frame_range: Any = None
        self._scan_gen = 0
        self._worker: Optional[_MotionScanWorker] = None
        self._scanning = False
        self._scan_done = 0
        self._scan_total = 0

        root = make_vbox(self, margins=0, spacing=0)
        card, lay = make_group(trans.t("batch_motion_group"), spacing=8)
        root.addWidget(card)

        self.chk_enabled = QCheckBox(trans.t("batch_motion_enable"), card)
        self.chk_enabled.setToolTip(trans.t("batch_motion_enable_hint"))
        self.chk_enabled.setProperty("controlId", "chk_batch_motion_filter")
        self.chk_enabled.toggled.connect(self._on_enabled_toggled)
        lay.addWidget(self.chk_enabled)

        self._body = QWidget(card)
        body_lay = make_vbox(self._body, margins=(20, 0, 0, 0), spacing=6)

        preset_row = make_hbox(margins=0, spacing=8)
        preset_lbl = QLabel(trans.t("batch_motion_preset_label"), self._body)
        self.preset_combo = QComboBox(self._body)
        self.preset_combo.setProperty("controlId", "batch_motion_preset_combo")
        self.preset_combo.setToolTip(trans.t("batch_motion_threshold_hint"))
        for code, key, _val in _PRESETS:
            self.preset_combo.addItem(trans.t(key), code)
        self.preset_combo.setCurrentIndex(1)  # balanced (25)
        self.preset_combo.currentIndexChanged.connect(self._on_preset_changed)
        preset_lbl.setBuddy(self.preset_combo)
        preset_row.addWidget(preset_lbl)
        preset_row.addWidget(self.preset_combo, 1)
        body_lay.addLayout(preset_row)

        slider_row = make_hbox(margins=0, spacing=8)
        thresh_lbl = QLabel(trans.t("batch_motion_threshold_label"), self._body)
        self.threshold_slider = QSlider(Qt.Orientation.Horizontal, self._body)
        self.threshold_slider.setRange(MOTION_MIN, MOTION_MAX)
        self.threshold_slider.setValue(DEFAULT_MAX_MOTION)
        self.threshold_slider.setToolTip(trans.t("batch_motion_threshold_hint"))
        self.threshold_slider.setProperty("controlId", "batch_motion_slider")
        self.threshold_spin = QSpinBox(self._body)
        self.threshold_spin.setRange(MOTION_MIN, MOTION_MAX)
        self.threshold_spin.setValue(DEFAULT_MAX_MOTION)
        self.threshold_spin.setKeyboardTracking(False)
        self.threshold_spin.setToolTip(trans.t("batch_motion_threshold_hint"))
        self.threshold_spin.setProperty("controlId", "batch_motion_spin")
        thresh_lbl.setBuddy(self.threshold_spin)
        self.threshold_slider.valueChanged.connect(self._on_slider_changed)
        self.threshold_spin.valueChanged.connect(self._on_spin_changed)
        slider_row.addWidget(thresh_lbl)
        slider_row.addWidget(self.threshold_slider, 1)
        slider_row.addWidget(self.threshold_spin)
        body_lay.addLayout(slider_row)

        status_row = make_hbox(margins=0, spacing=6)
        self.status_label = QLabel("", self._body)
        self.status_label.setObjectName("mutedLabel")
        self.status_label.setWordWrap(True)
        self.status_label.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        self.btn_stop_scan = make_button(
            trans.t("batch_motion_stop_scan"), self.stop_scan,
            object_name="secondaryButton", parent=self._body,
        )
        self.btn_stop_scan.setVisible(False)
        status_row.addWidget(self.status_label, 1)
        status_row.addWidget(self.btn_stop_scan)
        body_lay.addLayout(status_row)

        lay.addWidget(self._body)
        self._body.setVisible(False)
        register_help_target(card, "batch_frame_range")

    # -- Public API --

    def is_enabled(self) -> bool:
        return self.chk_enabled.isChecked()

    def threshold(self) -> float:
        return float(self.threshold_spin.value())

    def score_for_key(self, key: str) -> Optional[float]:
        return self._scores.get(key)

    def is_kept_override(self, key: str) -> bool:
        return key in self._keep_keys

    def toggle_keep_override(self, key: str) -> None:
        if not key:
            return
        if key in self._keep_keys:
            self._keep_keys.discard(key)
        else:
            self._keep_keys.add(key)
        self._refresh_status()
        self.filterChanged.emit()

    def will_skip_key(self, key: str) -> bool:
        if not self.is_enabled() or key in self._keep_keys:
            return False
        score = self._scores.get(key)
        return score is not None and score > self.threshold()

    def motion_filter_dict(self) -> dict[str, Any]:
        return BatchMotionFilter(
            enabled=self.is_enabled(),
            max_motion=self.threshold(),
            keep_keys=tuple(sorted(self._keep_keys)),
        ).to_dict()

    def cached_scores(self) -> dict[str, float]:
        return {k: float(v) for k, v in self._scores.items() if v is not None}

    def summary_counts(self) -> tuple[int, int, int]:
        """Return ``(skipped, scored, total)`` for the current stack list."""
        total = len(self._current_items)
        scored = skipped = 0
        thresh = self.threshold()
        for key, _src in self._current_items:
            val = self._scores.get(key)
            if val is not None:
                scored += 1
                if key not in self._keep_keys and val > thresh:
                    skipped += 1
        return skipped, scored, total

    def set_sources(
        self,
        sources: Sequence[Any],
        *,
        exclude_paths: Sequence[str] = (),
        frame_range: Any = None,
        invalidate_scores: bool = False,
    ) -> None:
        items = [(source_cache_key(src), src) for src in sources]
        self._current_items = items
        self._exclude_paths = tuple(exclude_paths)
        self._frame_range = frame_range
        if invalidate_scores:
            self._scores.clear()
        if self.is_enabled():
            self._start_scan_if_needed()
        else:
            self.stop_scan()
        self._refresh_status()

    def stop_scan(self) -> None:
        self._scan_gen += 1
        self._scanning = False
        self.btn_stop_scan.setVisible(False)
        worker = self._worker
        self._worker = None
        if worker is not None and worker.isRunning():
            worker.requestInterruption()
            worker.wait(2000)
        self._refresh_status()

    # -- Internal slots --

    def _on_enabled_toggled(self, checked: bool) -> None:
        self._body.setVisible(checked)
        if checked:
            self._start_scan_if_needed()
        else:
            self.stop_scan()
        self._refresh_status()
        self.filterChanged.emit()

    def _on_preset_changed(self) -> None:
        code = self.preset_combo.currentData()
        for p_code, _key, val in _PRESETS:
            if p_code == code and val is not None:
                with QSignalBlocker(self.threshold_slider), QSignalBlocker(self.threshold_spin):
                    self.threshold_slider.setValue(val)
                    self.threshold_spin.setValue(val)
                self._refresh_status()
                self.filterChanged.emit()
                return

    def _sync_preset_for_value(self, value: int) -> None:
        target = "custom"
        for code, _key, preset_val in _PRESETS:
            if preset_val == value:
                target = code
                break
        with QSignalBlocker(self.preset_combo):
            idx = self.preset_combo.findData(target)
            if idx >= 0:
                self.preset_combo.setCurrentIndex(idx)

    def _on_slider_changed(self, value: int) -> None:
        with QSignalBlocker(self.threshold_spin):
            self.threshold_spin.setValue(value)
        self._sync_preset_for_value(value)
        self._refresh_status()
        self.filterChanged.emit()

    def _on_spin_changed(self, value: int) -> None:
        with QSignalBlocker(self.threshold_slider):
            self.threshold_slider.setValue(value)
        self._sync_preset_for_value(value)
        self._refresh_status()
        self.filterChanged.emit()

    def _start_scan_if_needed(self) -> None:
        missing = [(k, s) for k, s in self._current_items if k not in self._scores]
        if not missing:
            self._scanning = False
            self.btn_stop_scan.setVisible(False)
            return
        self.stop_scan()
        self._scan_gen += 1
        gen = self._scan_gen
        self._scanning = True
        self._scan_done = len(self._current_items) - len(missing)
        self._scan_total = len(self._current_items)
        self.btn_stop_scan.setVisible(True)
        worker = _MotionScanWorker(
            gen, missing,
            exclude_paths=self._exclude_paths,
            frame_range=self._frame_range,
            parent=self,
        )
        worker.stackScored.connect(self._on_stack_scored)
        worker.progressUpdated.connect(self._on_scan_progress)
        worker.scanFinished.connect(self._on_scan_finished)
        self._worker = worker
        worker.start()

    def _on_stack_scored(self, generation: int, key: str, score: object) -> None:
        if generation != self._scan_gen:
            return
        self._scores[key] = float(score) if score is not None else None

    def _on_scan_progress(self, generation: int, done: int, total: int) -> None:
        if generation != self._scan_gen:
            return
        base = max(0, self._scan_total - total)
        self._scan_done = min(self._scan_total, base + done)
        self._refresh_status()
        self.filterChanged.emit()

    def _on_scan_finished(self, generation: int) -> None:
        if generation != self._scan_gen:
            return
        self._scanning = False
        self._worker = None
        self.btn_stop_scan.setVisible(False)
        self._refresh_status()
        self.filterChanged.emit()

    def _refresh_status(self) -> None:
        if not self.is_enabled():
            self.status_label.setText("")
            return
        skipped, scored, total = self.summary_counts()
        if total == 0:
            self.status_label.setText(trans.t("batch_motion_status_empty"))
            return
        kept = max(0, total - skipped)
        if self._scanning:
            self.status_label.setText(
                trans.t("batch_motion_status_scanning").format(
                    done=scored, total=total, skipped=skipped,
                )
            )
            return
        text = trans.t("batch_motion_status_summary").format(
            skipped=skipped, total=total, kept=kept,
        )
        active_overrides = sum(
            1 for k, _ in self._current_items
            if k in self._keep_keys and (self._scores.get(k) or 0.0) > self.threshold()
        )
        if active_overrides:
            text += " · " + trans.t("batch_motion_status_overrides").format(count=active_overrides)
        self.status_label.setText(text)


def sync_dialog_motion_sources(dialog, *, invalidate_scores: bool = False) -> None:
    """Feed the currently selected batch stacks into ``dialog.motion_filter_controls``."""
    ctrl = getattr(dialog, "motion_filter_controls", None)
    if ctrl is None:
        return
    mode = dialog.get_import_mode()
    if mode == "multiple_folders":
        sources: Sequence[Any] = list(getattr(dialog, "_folder_paths", ()))
    elif mode == "single_folder":
        sources = [list(s) for s in getattr(dialog, "single_folder_stacks", ())]
    else:
        sources = ()
    mask_path = ""
    if (sc := getattr(dialog, "sensor_cleanup", None)) is not None:
        mask_path = sc.path.text().strip()
    exclude = (mask_path,) if mask_path else ()
    frame_range = None
    if (frc := getattr(dialog, "frame_range_controls", None)) is not None:
        frame_range = frc.frame_range()
    ctrl.set_sources(sources, exclude_paths=exclude, frame_range=frame_range, invalidate_scores=invalidate_scores)
    refresh_folder_list_motion_badges(dialog)


def refresh_folder_list_motion_badges(dialog) -> None:
    """Update folder_list item labels and muted styling with live motion scores."""
    from PyQt6.QtGui import QBrush, QColor
    from ui import styles
    from utils.design_tokens import palette

    ctrl = getattr(dialog, "motion_filter_controls", None)
    folder_list = getattr(dialog, "folder_list", None)
    paths = getattr(dialog, "_folder_paths", ())
    if ctrl is None or folder_list is None:
        return
    enabled = ctrl.is_enabled()
    muted = QBrush(QColor(palette(styles.widget_theme(dialog) or styles.CURRENT_THEME)["textMuted"]))
    default_brush = QBrush()
    for row, fp in enumerate(paths):
        item = folder_list.item(row)
        if item is None:
            continue
        base = os.path.basename(os.path.normpath(fp))
        key = source_cache_key(fp)
        score = ctrl.score_for_key(key) if enabled else None
        if not enabled or score is None:
            item.setText(f"{base}\n{fp}")
            item.setForeground(default_brush)
            continue
        score_str = f"{score:.0f}"
        if ctrl.will_skip_key(key):
            badge = trans.t("batch_motion_badge_skip").format(score=score_str)
            item.setText(f"{base}  [{badge}]\n{fp}")
            item.setForeground(muted)
        elif ctrl.is_kept_override(key) and score > ctrl.threshold():
            badge = trans.t("batch_motion_badge_kept").format(score=score_str)
            item.setText(f"{base}  [{badge}]\n{fp}")
            item.setForeground(default_brush)
        else:
            badge = trans.t("batch_motion_badge_ok").format(score=score_str)
            item.setText(f"{base}  [{badge}]\n{fp}")
            item.setForeground(default_brush)


def bind_folder_list_motion_menu(dialog) -> None:
    """Attach right-click manual keep/auto-filter toggle menu to ``dialog.folder_list``."""
    from PyQt6.QtWidgets import QMenu

    folder_list = getattr(dialog, "folder_list", None)
    if folder_list is None:
        return
    folder_list.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)

    def _show_menu(pos) -> None:
        ctrl = getattr(dialog, "motion_filter_controls", None)
        if ctrl is None or not ctrl.is_enabled():
            return
        selected = folder_list.selectedItems()
        if not selected:
            if (clicked := folder_list.itemAt(pos)) is not None:
                selected = [clicked]
        if not selected:
            return
        rows = [folder_list.row(it) for it in selected]
        paths = getattr(dialog, "_folder_paths", ())
        keys = [source_cache_key(paths[r]) for r in rows if 0 <= r < len(paths)]
        if not keys:
            return
        all_kept = all(ctrl.is_kept_override(k) for k in keys)
        menu = QMenu(folder_list)
        label_key = "batch_motion_menu_restore_auto" if all_kept else "batch_motion_menu_force_keep"
        act = menu.addAction(trans.t(label_key))
        if menu.exec(folder_list.mapToGlobal(pos)) is act:
            for k in keys:
                if all_kept == ctrl.is_kept_override(k):
                    ctrl.toggle_keep_override(k)

    folder_list.customContextMenuRequested.connect(_show_menu)
