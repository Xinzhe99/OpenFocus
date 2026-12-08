"""Label management: a list of captions, each with its own scope and style.

Previously this controller held exactly two configurations (source stack and
"registered" stack) and adding a label overwrote the one for the chosen
target. It also could not edit or delete a single caption, and the two target
names hid the fact that fused and retouched outputs share the "registered"
slot.

The model now lives in utils.label_model (LabelSet). This module owns the
dialog, the commit transaction and the render/export entry points every other
module calls. Target names are explicit: input / registered / output.
"""
from __future__ import annotations

import copy
import math
import os
from bisect import bisect_left
from typing import Any, Optional

from PyQt6.QtCore import QSignalBlocker, QTimer, Qt
from PyQt6.QtGui import QFont, QKeySequence, QShortcut
from PyQt6.QtWidgets import (
    QButtonGroup,
    QCheckBox,
    QColorDialog,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFontComboBox,
    QFormLayout,
    QFrame,
    QGroupBox,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSpinBox,
    QToolButton,
    QWidget,
)

from locales import trans
from ui._qt_builders import button_bar, make_button, make_hbox, make_vbox, set_confirmation_button_order
from ui.styles import get_add_label_dialog_style
from utils import LabelAdder, build_label_text, cv2_to_pixmap, pixmap_to_cv2, show_success_box, show_warning_box
from utils.design_tokens import FONT, RADIUS, SPACE, palette
from utils.fonts import default_annotation_font_size
from utils.label_model import Label, LabelSet, normalize_target
from utils.logging_setup import get_logger
from utils.validators import LabelConfig, parse_label_range
from widgets.preview_frame_slider import PreviewFrameSlider
from widgets.stepper import StepperSpinBox, hide_spin_buttons
from widgets.workspace import WorkspaceSplitter

logger = get_logger(__name__)

_PREVIEW_SCRUB_INTERVAL_MS = 30

_DIALOG_CLEAR_NONE_ATTRS = (
    "_range_mode", "_output_scope", "_range_binding", "_font_family_binding",
    "target_stack_combo", "format_edit", "macro_bar", "macro_preview_label",
    "extract_filename_time_checkbox", "filename_time_status_label",
    "use_filename_time_button", "starting_value_spin", "interval_spin",
    "x_location_spin", "y_location_spin", "font_size_spin", "font_family_combo",
    "range_edit", "transparent_bg_checkbox", "bg_color_button", "font_color_button",
    "preview", "preview_status", "_preview_target", "_preview_hint",
    "_native_preview_status", "_zoom_buttons", "_first_applicable", "_delete_button",
    "_details_toggle", "_details", "_form_host", "_target_form", "_range_form",
    "_dialog_list", "_dialog_error", "_range_status", "_ok_button", "_draft",
    "_preview_prev", "_preview_next", "_preview_index", "_preview_total",
    "_preview_slider", "_preview_scrub_timer", "_dialog_range_cache", "_preview_indices_cache",
    "_saved_editor_config",
)


def _cfg_w(widget, *, obj: str | None = None, cid: str | None = None, tip: str | None = None,
           acc: str | None = None, placeholder: str | None = None, checked: bool | None = None,
           wrap: bool = False):
    if obj:
        widget.setObjectName(obj)
    if cid:
        widget.setProperty("controlId", cid)
    if tip:
        widget.setToolTip(tip)
    if acc:
        widget.setAccessibleName(acc)
    if placeholder:
        widget.setPlaceholderText(placeholder)
    if checked is not None:
        widget.setChecked(checked)
    if wrap:
        widget.setWordWrap(True)
    return widget


def _compact_combo(combo: QComboBox, items=(), *, acc: str | None = None) -> QComboBox:
    combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
    combo.setMinimumContentsLength(10)
    combo.currentTextChanged.connect(combo.setToolTip)
    for key, value in items:
        combo.addItem(trans.t(key), value)
    if acc:
        combo.setAccessibleName(acc)
    return combo


def _make_heading(key: str) -> QLabel:
    label = QLabel(trans.t(key))
    font = label.font()
    font.setPointSize(FONT["subtitle"])
    font.setBold(True)
    label.setFont(font)
    label.setWordWrap(True)
    return label


def _make_preview_caption(*, muted: bool = True) -> QLabel:
    label = _cfg_w(QLabel(), obj="mutedLabel" if muted else None, wrap=True)
    label.setTextFormat(Qt.TextFormat.PlainText)
    label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
    label.setMaximumHeight(2 * label.fontMetrics().lineSpacing())
    return label


def _make_form_group(title_key: str, parent_layout) -> QFormLayout:
    box = QGroupBox(trans.t(title_key))
    lay = QFormLayout(box)
    lay.setHorizontalSpacing(SPACE["md"])
    lay.setVerticalSpacing(SPACE["sm"])
    lay.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
    lay.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
    parent_layout.addWidget(box)
    return lay


def _make_scroll_pane(*, no_focus: bool = False, min_size: tuple[int, int] | None = None):
    scroll = QScrollArea()
    scroll.setWidgetResizable(True)
    scroll.setFrameShape(QScrollArea.Shape.NoFrame)
    if no_focus:
        scroll.setFocusPolicy(Qt.FocusPolicy.NoFocus)
    if min_size is not None:
        scroll.setMinimumSize(*min_size)
    host = QWidget()
    col = make_vbox(host, margins=(0, 0, SPACE["xs"], 0), spacing=SPACE["sm"])
    scroll.setWidget(host)
    return scroll, col


class LabelManager:
    """Owns the label set, its dialog and every render/export call site."""

    def __init__(self, window: Any) -> None:
        self.window = window
        self._labels = LabelSet()
        self._revision = 0
        self._draw_errors: dict[str, str] = {}
        self._clear_dialog_state()

    @property
    def labels(self) -> LabelSet:
        return self._labels

    @property
    def revision(self) -> int:
        return self._revision

    def _bump_revision(self) -> None:
        self._revision += 1
        self._draw_errors.clear()
        window = self.window
        if hasattr(window, "invalidate_annotation_caches"):
            window.invalidate_annotation_caches()
        elif hasattr(window, "_wipe_pix_cache"):
            window._wipe_pix_cache.clear()

    def _delete_target_labels(self, target: str) -> None:
        if any(label.target == target for label in self._labels):
            draft = self._labels.copy()
            draft.remove_target(target)
            self._replace_labels(draft)

    def delete_registered_labels(self) -> None:
        self._delete_target_labels("registered")

    def delete_output_labels(self) -> None:
        self._delete_target_labels("output")

    def delete_input_labels(self) -> None:
        self._delete_target_labels("input")

    def delete_all_labels(self) -> None:
        if len(self._labels):
            self._replace_labels(LabelSet())

    def reset_labels(self) -> None:
        """Drop captions before the stack change publishes its views and snapshot."""
        if len(self._labels):
            self._labels.clear()
            self._bump_revision()
        self._sync_delete_actions()

    def _refresh_window_views(self, *, source: bool, output: bool, prefer_output_item: bool) -> None:
        window = self.window
        if source and getattr(window, "stack_images", None) and getattr(window, "current_display_index", -1) >= 0:
            try:
                window.update_source_view(window.current_display_index)
            except Exception:
                pass
        if output:
            try:
                item = getattr(window, "output_list", None) if prefer_output_item else None
                item = item.currentItem() if item is not None else None
                if item is not None:
                    window.output_manager.display_output_image_in_result_view(item)
                elif getattr(window, "fusion_result", None) is not None:
                    window.display_fusion_result()
                elif not prefer_output_item and getattr(window, "registration_results", None) and getattr(window, "current_result_index", -1) >= 0:
                    window.update_result_view(window.current_result_index)
            except Exception:
                pass

    def _after_model_change(self, refresh_source: bool = False, refresh_output: bool = False) -> None:
        self._bump_revision()
        self._sync_delete_actions()
        window = self.window
        if hasattr(window, "_mark_project_dirty"):
            window._mark_project_dirty()
        try:
            from utils import recovery
            recovery.write_snapshot(window)
        except Exception:
            pass
        self._refresh_window_views(source=refresh_source, output=refresh_output, prefer_output_item=False)

    def _sync_delete_actions(self) -> None:
        """Mirror stored labels, including disabled ones, into target actions."""
        window = self.window
        for attr, target in (
            ("del_input_label_action", "input"),
            ("del_reg_label_action", "registered"),
            ("del_output_label_action", "output"),
        ):
            if (action := getattr(window, attr, None)) is not None:
                action.setEnabled(any(label.target == target for label in self._labels))
        if hasattr(window, "del_all_labels_action"):
            window.del_all_labels_action.setEnabled(len(self._labels) > 0)

    def export_state(self) -> dict:
        """Serialize the canonical model; legacy input is migrated on read."""
        return {"version": 2, "labels_v2": self._labels.to_dict()}

    def import_state(self, state: dict) -> None:
        """Restore captions, migrating the legacy two-slot format."""
        try:
            if not state:
                self._labels = LabelSet()
            elif isinstance(state.get("labels_v2"), list):
                self._labels = LabelSet.from_dict(state["labels_v2"])
            else:
                self._labels = self._migrate_legacy(state)
            self._bump_revision()
            self._sync_delete_actions()
            self._refresh_canvases()
        except Exception as exc:
            logger.warning("label import failed: %s", exc)

    @staticmethod
    def _migrate_legacy(state: dict) -> LabelSet:
        """Old projects: input slot -> source, registered -> registered+output."""
        labels = LabelSet()
        for key, target in (("input", "input"), ("registered", "registered")):
            block = state.get(key) or {}
            config = dict(block.get("config") or {})
            if not config:
                continue
            config.pop("target_stack", None)
            config["target"] = target
            config["enabled"] = bool(block.get("enabled", True))
            labels.add(Label.from_dict(config))
            if target == "registered":
                labels.add(Label.from_dict({**config, "target": "output"}))
        return labels

    def scale_stack_labels(self, x_ratio: float, y_ratio: float) -> None:
        """Resize annotations inside the caller's existing stack undo step."""
        changed = False
        for label in self._labels:
            if label.target == "output":
                continue
            cfg = label.config
            cfg.x_location = int(round(cfg.x_location * x_ratio))
            cfg.y_location = int(round(cfg.y_location * y_ratio))
            cfg.font_size = max(1, int(round(cfg.font_size * min(x_ratio, y_ratio))))
            changed = True
        if changed:
            self._bump_revision()

    def _iter_output_records(self, *, reverse: bool = False):
        manager = getattr(self.window, "output_manager", None)
        widget = getattr(self.window, "output_list", None)
        if manager is not None and widget is not None and callable(getattr(widget, "count", None)) and callable(getattr(manager, "record_for_row", None)):
            for row in (range(widget.count() - 1, -1, -1) if reverse else range(widget.count())):
                yield manager.record_for_row(row)

    def _selected_output(self):
        manager, widget = getattr(self.window, "output_manager", None), getattr(self.window, "output_list", None)
        return manager.record_for_item(widget.currentItem()) if manager is not None and widget is not None else None

    def _selected_registered_record(self):
        """Return the owning aligned OutputRecord for the active registration stack."""
        reg_frames = getattr(self.window, "registration_results", None) or ()

        def _matches(record) -> bool:
            if record is None or getattr(record, "kind", None) != "aligned":
                return False
            aligned = getattr(record, "aligned_frames", None) or ()
            return not reg_frames or (len(aligned) == len(reg_frames) and all(a is b for a, b in zip(aligned, reg_frames)))

        selected = self._selected_output()
        if _matches(selected):
            return selected
        if not reg_frames:
            return None
        return next((c for c in self._iter_output_records(reverse=True) if _matches(c)), None)

    def _output_record(self, output_id):
        record = self._selected_output()
        if not output_id or (record is not None and record.output_id == output_id):
            return record
        return next((c for c in self._iter_output_records() if c is not None and c.output_id == output_id), None)

    def _record_for_target(self, wanted: str, output_id=None):
        wm_target = "source" if wanted == "input" else wanted
        if wanted == "output":
            return wm_target, self._output_record(output_id)
        return wm_target, (self._selected_registered_record() if wanted == "registered" else None)

    @staticmethod
    def _record_frame_name(record, index: int = 0) -> str:
        if record is None:
            return ""
        aligned_names = getattr(record, "aligned_names", None) or ()
        if 0 <= index < len(aligned_names) and aligned_names[index]:
            return str(aligned_names[index])
        frames = getattr(getattr(record, "context", None), "frames", None)
        if frames and 0 <= index < len(frames):
            frame = frames[index]
            return str(getattr(frame, "name", "") or getattr(getattr(frame, "source", None), "path", "") or "")
        return ""

    def frame_ids(self, target: str) -> list[str]:
        """Stable file/page identities; ordering follows the target stack."""
        if hasattr(self, "_snapshot_frame_ids"):
            return self._snapshot_frame_ids.get(target, [])
        if target == "registered" and (identities := getattr(self.window, "registration_frame_ids", None)) is not None:
            return list(identities)
        names = getattr(self.window, "image_filenames", None) or ()
        return [self._source_frame_id(index, name) for index, name in enumerate(names)]

    def _source_frame_id(self, index: int, name: str) -> str:
        paths = getattr(self.window, "image_source_paths", None) or ()
        path = paths[index] if index < len(paths) and paths[index] else os.path.join(getattr(self.window, "current_folder_path", "") or "", name)
        return os.path.normcase(os.path.abspath(path)) + "::" + name

    def _frame_id_at(self, target: str, index: int):
        identities = (
            self._snapshot_frame_ids.get(target, ()) if hasattr(self, "_snapshot_frame_ids")
            else getattr(self.window, "registration_frame_ids", None) if target == "registered"
            else None
        )
        if identities is not None:
            return identities[index] if 0 <= index < len(identities) else None
        names = getattr(self.window, "image_filenames", None) or ()
        return self._source_frame_id(index, names[index]) if 0 <= index < len(names) else None

    def _input_filename_at(self, index: int) -> str:
        if index < 0:
            return ""
        window = self.window
        for attr in ("image_filenames", "image_source_paths"):
            seq = getattr(window, attr, None) or ()
            if index < len(seq) and seq[index]:
                return str(seq[index])
        raw = getattr(window, "raw_images", None) or ()
        return str(getattr(raw[index], "path", "") or "") if index < len(raw) else ""

    def _output_filename(self, record) -> str:
        return self._record_frame_name(record, 0) or self._input_filename_at(0)

    def _frame_filenames(self, target: str) -> list[str]:
        """Per-frame filenames or paths aligned with the target stack."""
        wanted = normalize_target(target)
        if hasattr(self, "_snapshot_filenames"):
            return list(self._snapshot_filenames.get(wanted, ()))
        window = self.window
        if wanted == "input":
            count = max(
                len(getattr(window, "image_filenames", None) or ()),
                len(getattr(window, "image_source_paths", None) or ()),
                len(getattr(window, "raw_images", None) or ()),
            )
            return [self._input_filename_at(i) for i in range(count)]
        if wanted == "registered":
            if reg_names := list(getattr(window, "registration_filenames", None) or ()):
                return [str(n or "") for n in reg_names]
            input_names = self._frame_filenames("input")
            if reg_indices := list(getattr(window, "registered_source_indices", None) or ()):
                return [input_names[idx] if 0 <= int(idx) < len(input_names) else "" for idx in reg_indices]
            record = self._selected_registered_record()
            if record is not None:
                if aligned_names := getattr(record, "aligned_names", None) or ():
                    return [str(n or "") for n in aligned_names]
                ctx = getattr(record, "context", None)
                if ctx is not None and getattr(ctx, "frames", None):
                    return [self._record_frame_name(record, i) for i in range(len(ctx.frames))]
            return input_names
        first = self._output_filename(self._selected_output())
        return [first] if first else []

    def _frame_filename_at(self, target: str, index: int, output_id=None) -> str:
        wanted = normalize_target(target)
        if (single := getattr(self, "_snapshot_single_meta", None)) is not None:
            return str(single["filename"])
        if hasattr(self, "_snapshot_filenames"):
            if wanted == "output":
                oid = output_id if output_id is not None else getattr(self, "_snapshot_output_id", None)
                output_meta = getattr(self, "_snapshot_output_meta", None) or {}
                if oid and oid in output_meta and output_meta[oid].get("filename"):
                    return str(output_meta[oid]["filename"])
                names = self._snapshot_filenames.get("output", ())
                return str(names[0]) if names else ""
            names = self._snapshot_filenames.get(wanted, ())
            return str(names[index]) if 0 <= index < len(names) else ""
        if wanted == "output":
            return self._output_filename(self._output_record(output_id))
        if wanted == "input":
            return self._input_filename_at(index)
        if index < 0:
            return ""
        reg_names = getattr(self.window, "registration_filenames", None) or ()
        if index < len(reg_names) and reg_names[index]:
            return str(reg_names[index])
        reg_indices = getattr(self.window, "registered_source_indices", None) or ()
        if index < len(reg_indices):
            return self._input_filename_at(int(reg_indices[index]))
        return self._record_frame_name(self._selected_registered_record(), index) or self._input_filename_at(index)

    def _snapshot_method_name(self) -> str:
        fn = getattr(self.window, "current_fusion_method", None)
        if callable(fn):
            try:
                code = fn()
                if code and code != "none":
                    from core.algorithms import get_fusion
                    return get_fusion(code).display_name
            except (KeyError, ValueError, RuntimeError, AttributeError):
                logger.debug("could not resolve fusion method for label snapshot", exc_info=True)
        return ""

    @staticmethod
    def _record_snapshot_entry(record, fallback_filename: str, fallback_exif: bytes,
                               fallback_method: str, fallback_frames: Optional[int]) -> dict:
        ctx = getattr(record, "context", None) if record is not None else None
        exif_bytes = getattr(ctx, "source_exif", b"") or getattr(record, "source_exif", b"") or fallback_exif or b""
        method = ""
        alg = getattr(ctx, "algorithm", "") or getattr(getattr(record, "fusion_details", None), "algorithm", "")
        if alg and alg != "unknown":
            try:
                from core.algorithms import get_fusion
                method = get_fusion(alg).display_name
            except Exception:
                method = str(alg)
        frames_count = len(ctx.frames) if (ctx is not None and getattr(ctx, "frames", None)) else fallback_frames
        return {
            "exif": bytes(exif_bytes) if exif_bytes else b"",
            "method": method or fallback_method,
            "frames": frames_count,
            "filename": LabelManager._record_frame_name(record, 0) or fallback_filename,
        }

    def snapshot(self, *, frame_ids_override=None):
        frozen = LabelManager(self.window)
        frozen._labels = self._labels.copy()
        frozen._snapshot_frame_ids = {t: tuple(self.frame_ids(t)) for t in ("input", "registered")}
        for target, identities in (frame_ids_override or {}).items():
            frozen._snapshot_frame_ids[normalize_target(target)] = tuple(identities or ())
        frozen._snapshot_output_id = (
            self._snapshot_output_id if hasattr(self, "_snapshot_output_id")
            else getattr(self._selected_output(), "output_id", None)
        )
        if hasattr(self, "_snapshot_filenames"):
            for attr, default in (
                ("_snapshot_filenames", {}), ("_snapshot_exifs", {}),
                ("_snapshot_output_meta", {}), ("_snapshot_frames_count", {}),
            ):
                setattr(frozen, attr, dict(getattr(self, attr, default)))
            frozen._snapshot_method = getattr(self, "_snapshot_method", "")
            return frozen

        window = self.window
        input_names = tuple(self._frame_filenames("input"))
        selected_rec = self._selected_output()
        out_name = self._output_filename(selected_rec)
        frozen._snapshot_filenames = {
            "input": input_names,
            "registered": tuple(self._frame_filenames("registered")),
            "output": (out_name,) if out_name else (),
        }
        source_exifs = tuple(bytes(e) if e else b"" for e in (getattr(window, "image_source_exifs", None) or ()))
        loader_exif = bytes(getattr(getattr(window, "image_loader", None), "source_exif", b"") or b"")
        output_fallback_exif = next((e for e in source_exifs if e), loader_exif)

        reg_rec = self._selected_registered_record()
        reg_exifs, reg_fallback_exif = (), loader_exif
        if reg_rec is not None:
            ctx = getattr(reg_rec, "context", None)
            raw_reg = (getattr(ctx, "frame_exif", None) if ctx is not None else None) or getattr(reg_rec, "frame_exif", None)
            if raw_reg:
                reg_exifs = tuple(bytes(e) if e else b"" for e in raw_reg)
            elif getattr(reg_rec, "source_exif", b""):
                reg_fallback_exif = bytes(reg_rec.source_exif)
        if not reg_exifs:
            reg_indices = tuple(getattr(window, "registered_source_indices", None) or ())
            reg_exifs = (
                tuple(source_exifs[int(i)] if 0 <= int(i) < len(source_exifs) else b"" for i in reg_indices)
                if reg_indices and source_exifs else source_exifs
            )

        method = self._snapshot_method_name()
        raw_imgs = getattr(window, "raw_images", None) or ()
        raw_count = len(raw_imgs) if raw_imgs else None
        reg_aligned = getattr(reg_rec, "aligned_frames", None) if reg_rec is not None else None
        frozen._snapshot_exifs = {
            "input": source_exifs, "registered": reg_exifs, "loader": loader_exif,
            "reg_fallback": reg_fallback_exif, "output_fallback": output_fallback_exif,
        }
        frozen._snapshot_method = method
        frozen._snapshot_frames_count = {
            "input": raw_count, "registered": len(reg_aligned) if reg_aligned else raw_count, "output": raw_count,
        }
        output_meta = {}
        first_input = input_names[0] if input_names else ""
        for rec in (selected_rec, *self._iter_output_records()):
            oid = getattr(rec, "output_id", None) if rec is not None else None
            if oid and oid not in output_meta:
                output_meta[oid] = self._record_snapshot_entry(rec, first_input, output_fallback_exif, method, raw_count)
        frozen._snapshot_output_meta = output_meta
        return frozen

    def _preview_snapshot(self, label: Label, target: str, index: int, output_id=None, *, in_range: bool = True):
        """O(1) thread-safe single-frame snapshot for live dialog preview & native tiles."""
        wanted = normalize_target(target)
        frozen = LabelManager(self.window)
        config = copy.copy(label.config)
        config.frame_ids = None
        config.range = "" if in_range else str(index + 2)
        frozen._labels = LabelSet([Label(copy.deepcopy(config), label.label_id)])
        frozen._snapshot_frame_ids = {"input": (), "registered": ()}
        frozen._snapshot_output_id = output_id if wanted == "output" else None
        wm_target, record = self._record_for_target(wanted, output_id)
        from utils import watermark
        frozen._snapshot_single_meta = {
            "filename": self._frame_filename_at(wanted, index, output_id),
            "base_meta": watermark.context_exif_meta(
                self.window, target=wm_target, record=record, frame_index=index,
                filename="", extract_time_from_filename=False,
            ),
        }
        return frozen

    def applicable_labels(self, target: str, index: int, output_id=None):
        """Return enabled labels applicable to this exact output or frame."""
        wanted = normalize_target(target)
        index = 0 if wanted == "output" else index
        if wanted == "output" and output_id is None:
            output_id = (
                self._snapshot_output_id if hasattr(self, "_snapshot_output_id")
                else getattr(self._selected_output(), "output_id", None)
            )
        identity = self._frame_id_at(wanted, index) if wanted != "output" else None
        result = []
        for label in self._labels.for_target(wanted):
            config = label.config
            if wanted == "output" and config.output_id and config.output_id != output_id:
                continue
            if wanted != "output" and config.frame_ids is not None:
                if identity is None or identity not in config.frame_ids:
                    continue
            else:
                parsed = parse_label_range(config.range)
                if not parsed.valid:
                    raise ValueError(f"Invalid label range: {config.range}")
                if not parsed.matches(index):
                    continue
            result.append(label)
        return result

    def _exif_meta_for(self, target: str, index: int, output_id=None, *, extract_time_from_filename: bool = True) -> dict:
        wanted = normalize_target(target)
        if (single := getattr(self, "_snapshot_single_meta", None)) is not None:
            meta = dict(single["base_meta"])
            from core.exif_macros import _apply_filename_metadata
            _apply_filename_metadata(meta, single["filename"], extract_time_from_filename)
            return meta

        if hasattr(self, "_snapshot_filenames"):
            from core.exif_macros import extract_exif_metadata
            filename = self._frame_filename_at(wanted, index, output_id)
            exifs_map = getattr(self, "_snapshot_exifs", {})
            output_fallback = exifs_map.get("output_fallback", exifs_map.get("fallback", b""))
            method = getattr(self, "_snapshot_method", "")
            frames_count = getattr(self, "_snapshot_frames_count", {}).get(wanted)
            if wanted == "output":
                oid = output_id if output_id is not None else getattr(self, "_snapshot_output_id", None)
                entry = (getattr(self, "_snapshot_output_meta", None) or {}).get(oid) if oid else None
                exif_bytes = (entry.get("exif", b"") or output_fallback) if entry is not None else output_fallback
                if entry is not None:
                    method = entry.get("method", "") or method
                    if entry.get("frames") is not None:
                        frames_count = entry["frames"]
                    if entry.get("filename"):
                        filename = entry["filename"]
            else:
                seq = exifs_map.get(wanted, ())
                exif_bytes = (seq[index] if 0 <= index < len(seq)
                              else exifs_map.get("reg_fallback" if wanted == "registered" else "loader", b""))
            return extract_exif_metadata(
                exif_bytes, method=method, frames=frames_count, filename=filename,
                extract_time_from_filename=extract_time_from_filename,
            )

        from utils import watermark
        wm_target, record = self._record_for_target(wanted, output_id)
        return watermark.context_exif_meta(
            self.window, target=wm_target, record=record, frame_index=index,
            filename=self._frame_filename_at(wanted, index, output_id),
            extract_time_from_filename=extract_time_from_filename,
        )

    def _draw_for(self, image, target: str, index: int, output_id=None, source_shape=None, source_rect=None):
        """Resolve identity and numbering once for every display/export path."""
        wanted = normalize_target(target)
        index = 0 if wanted == "output" else index
        drawn, error = image, ""
        exif_meta_by_mode: dict[bool, dict] = {}
        for label in self.applicable_labels(wanted, index, output_id):
            config = label.config
            adder = LabelAdder()
            adder.config = copy.copy(config) if (config.frame_ids is not None and wanted != "output") else config
            if config.frame_ids is not None and wanted != "output":
                adder.config.range = ""
            if source_rect is not None:
                from utils.frame_pixels import preview_label_config
                x, y, width, height = source_rect
                adder.config = copy.copy(adder.config)
                adder.config.x_location -= x
                adder.config.y_location -= y
                adder.config = preview_label_config(adder.config, (height, width), image.shape)
            elif source_shape is not None and source_shape[:2] != image.shape[:2]:
                from utils.frame_pixels import preview_label_config
                adder.config = preview_label_config(adder.config, source_shape, image.shape)
            extract_fn = bool(getattr(adder.config, "extract_time_from_filename", True))
            if (exif_meta := exif_meta_by_mode.get(extract_fn)) is None:
                from core.exif_macros import has_exif_macros
                if has_exif_macros(adder.config.format) or has_exif_macros(adder.config.text):
                    exif_meta = self._exif_meta_for(wanted, index, output_id, extract_time_from_filename=extract_fn)
                    exif_meta_by_mode[extract_fn] = exif_meta
            adder.exif_meta = exif_meta
            drawn = adder.add_label_to_image(drawn, index)
            error = error or adder.last_error
        self._draw_errors[wanted] = error
        return drawn, error

    def apply_labels_to_source_pixmap(self, pixmap, index: int, scale_cfg=None, watermark_cfg=None, source_shape=None):
        """Annotated pixmap for the source canvas (labels + scale bar + mark)."""
        labels_enabled = self._labels.any_enabled("input")
        if (not (labels_enabled or scale_cfg or watermark_cfg) and pixmap is not None
                and not pixmap.hasAlphaChannel() and pixmap.devicePixelRatio() == 1.0):
            return pixmap
        image = pixmap_to_cv2(pixmap)
        if image is None:
            return pixmap
        source = getattr(self.window, "raw_images", ()) or ()
        if source_shape is None:
            source_shape = source[index].shape if 0 <= index < len(source) else image.shape
        if labels_enabled:
            image, _ = self._draw_for(image.copy(), "input", index, source_shape=source_shape)
        if scale_cfg:
            from utils import scalebar
            from utils.frame_pixels import preview_scale_config
            image = scalebar.burn(image, preview_scale_config(scale_cfg, source_shape, image.shape))
        if watermark_cfg:
            from utils import watermark
            wm_meta = watermark.context_exif_meta(self.window, target="source", frame_index=index)
            image = watermark.burn(
                image, watermark_cfg, canvas_size=(source_shape[1], source_shape[0]),
                exif_meta=wm_meta, value=index + 1,
            )
        return cv2_to_pixmap(image)

    def apply_labels_to_registered_image(self, image, index: int):
        """BGR image with registered-stack captions applied."""
        return self.display_bgr_image("registered", image, index)

    def prepare_bgr_image(self, target: str, image, index: int, output_id=None):
        """Return annotated pixels without modifying the borrowed input."""
        from core.source_frames import resolve_frame
        image = resolve_frame(image)
        wanted = normalize_target(target)
        if not self.applicable_labels(wanted, index, output_id):
            self._draw_errors[wanted] = ""
            return image
        if image.ndim == 3 and image.shape[2] == 4:
            raise ValueError(trans.t("transparent_desktop_unsupported").format(path=""))
        drawn, error = self._draw_for(image, wanted, index, output_id)
        if error:
            raise ValueError(trans.t("msg_label_draw_failed_title") + ": " + error)
        return drawn

    def display_bgr_image(self, target: str, image, index: int, scale_cfg=None, output_id=None,
                          source_shape=None, watermark_cfg=None, watermark_canvas=None,
                          annotations_baked: bool = False):
        """BGR image ready to be shown, copying only when something draws."""
        from utils.frame_pixels import preview_pixels as display_image, preview_scale_config
        source_shape = image.shape if source_shape is None else source_shape
        image = display_image(image)
        scale_cfg = None if annotations_baked else preview_scale_config(scale_cfg, source_shape, image.shape)
        wanted = normalize_target(target)
        labels_enabled = not annotations_baked and self._labels.any_enabled(wanted)
        transparent = image.ndim == 3 and image.shape[2] == 4
        alpha_image = image if transparent and (labels_enabled or scale_cfg) else None
        if alpha_image is not None:
            image = image[..., :3].copy()
        drawn = self._draw_for(image.copy(), wanted, index, output_id, source_shape=source_shape)[0] if labels_enabled else None
        result = image if drawn is None else drawn
        if scale_cfg:
            from utils import scalebar
            result = scalebar.burn(result, scale_cfg)
        if alpha_image is not None:
            combined = alpha_image.copy()
            combined[..., :3] = result
            result = combined
        if watermark_cfg:
            from utils import watermark
            canvas = watermark_canvas if watermark_canvas is not None else source_shape
            result = watermark.burn(
                result, watermark_cfg, canvas_size=(canvas[1], canvas[0]),
                exif_meta=self._exif_meta_for(wanted, index, output_id), value=index + 1,
            )
        if transparent and (labels_enabled or scale_cfg or watermark_cfg):
            from utils.image_utils import composite_transparent_for_display
            result = composite_transparent_for_display(result)
        return result

    def is_enabled_for_target(self, target: str) -> bool:
        return self._labels.any_enabled(normalize_target(target))

    def draw_error_for(self, target: str) -> str:
        """Failure of the most recent draw, cleared by a successful attempt."""
        return self._draw_errors.get(normalize_target(target), "")

    def show_add_label_dialog(self) -> None:
        """Open the label manager; edits commit only on Apply."""
        window = self.window
        dialog = QDialog(window)
        dialog.setWindowTitle(trans.t("label_manage_title"))

        from ui.styles import CURRENT_THEME
        from widgets.exif_macro_bar import ExifMacroChipBar, create_macro_preview_label, macro_chip_bar_stylesheet
        from widgets.label_preview import LabelPreview

        theme = palette(CURRENT_THEME)
        dialog.setStyleSheet(get_add_label_dialog_style(CURRENT_THEME) + macro_chip_bar_stylesheet(CURRENT_THEME) + f"""
            QFrame#labelPreviewCanvas {{
                background: {theme['canvas']}; border: 1px solid {theme['border']}; border-radius: {RADIUS['sm']}px;
            }}
            QLabel#mutedLabel {{ color: {theme['textMuted']}; }}
            QLabel#labelError {{ color: {theme['danger']}; }}
            QPushButton:checked {{ background: {theme['accentSoft']}; color: {theme['accentSoftText']}; }}
            QPushButton#primaryButton:enabled {{ background: {theme['accent']}; color: {theme['textOnAccent']}; }}
            QPushButton#primaryButton:enabled:hover {{ background: {theme['accentHover']}; }}
            QPushButton:focus {{ border-color: {theme['borderFocus']}; }}
            QPushButton:disabled {{ background: {theme['controlDisabled']}; color: {theme['textFaint']}; }}
        """)

        root = make_vbox(dialog, margins=(SPACE["md"], SPACE["md"], SPACE["md"], SPACE["sm"]), spacing=SPACE["sm"])
        workspace = WorkspaceSplitter()
        root.addWidget(workspace, 1)

        editor, editor_col = _make_scroll_pane(no_focus=True, min_size=(200, 96))
        workspace.addWidget(editor)
        list_title = _make_heading("label_list")
        editor_col.addWidget(list_title)
        self._dialog_list = _cfg_w(QListWidget(), acc=list_title.text())
        self._dialog_list.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self._dialog_list.setFixedHeight(4 * self._dialog_list.fontMetrics().lineSpacing() + SPACE["sm"])
        self._dialog_list.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        editor_col.addWidget(self._dialog_list)

        list_buttons, (add_button, self._delete_button) = button_bar(
            (
                (trans.t("label_add"), self._dialog_add_label),
                (trans.t("label_delete"), self._dialog_delete_label, {"enabled": False}),
            ),
            stretch_before=False, stretch_after=True,
        )
        delete_shortcut = QShortcut(QKeySequence(Qt.Key.Key_Delete), self._dialog_list)
        delete_shortcut.setContext(Qt.ShortcutContext.WidgetShortcut)
        delete_shortcut.activated.connect(self._dialog_delete_label)
        editor_col.addLayout(list_buttons)

        self._form_host = QWidget()
        form_col = make_vbox(self._form_host, margins=0, spacing=SPACE["sm"])
        editor_col.addWidget(self._form_host)

        self._target_form = _make_form_group("label_group_target", form_col)
        self.target_stack_combo = _compact_combo(
            QComboBox(), (("label_target_input", "input"), ("label_target_registered", "registered"), ("label_target_output", "output")),
        )
        if not getattr(window, "registration_results", None):
            item = self.target_stack_combo.model().item(1)
            item.setEnabled(False)
            item.setToolTip(trans.t("label_preview_no_target"))
        self._target_form.addRow(trans.t("label_target_stack"), self.target_stack_combo)
        self._output_scope = _compact_combo(QComboBox(), (("label_outputs_all", ""),))
        if (selected := self._selected_output()) is not None:
            self._output_scope.addItem(selected.label, selected.output_id)
        self._target_form.addRow(trans.t("label_target_output"), self._output_scope)
        self._range_status = _cfg_w(QLabel(""), obj="mutedLabel", wrap=True)
        self._target_form.addRow(self._range_status)

        text_form = _make_form_group("label_group_text", form_col)
        self.format_edit = _cfg_w(
            QLineEdit("{value}"), cid="label_format_edit",
            tip=trans.t("label_format_hint"), placeholder=trans.t("label_editor_text"),
        )
        text_form.addRow(trans.t("label_editor_text"), self.format_edit)
        self.macro_bar = ExifMacroChipBar(self.format_edit, theme=CURRENT_THEME, parent=dialog)
        self.macro_preview_label = create_macro_preview_label(dialog)
        self.extract_filename_time_checkbox = _cfg_w(
            QCheckBox(trans.t("label_extract_filename_time")),
            cid="label_extract_filename_time_checkbox", tip=trans.t("label_extract_filename_time_hint"), checked=True,
        )
        self.filename_time_status_label = _cfg_w(
            QLabel(""), obj="mutedLabel", cid="label_filename_time_status", wrap=True,
        )
        self.filename_time_status_label.setTextFormat(Qt.TextFormat.PlainText)
        quick_actions, (_, self.use_filename_time_button) = button_bar(
            (
                (trans.t("label_insert_value"), self._insert_frame_number, {"tooltip": trans.t("label_format_hint")}),
                (trans.t("label_use_filename_time"), self._apply_filename_time_quick_action,
                 {"tooltip": trans.t("label_use_filename_time_hint"), "control_id": "label_use_filename_time_button"}),
            ),
            stretch_before=False, stretch_after=True, spacing=SPACE["xs"],
        )
        for row_widget in (
            self.macro_bar, self.macro_preview_label, self.extract_filename_time_checkbox,
            self.filename_time_status_label, quick_actions,
        ):
            text_form.addRow(row_widget)

        look_form = _make_form_group("label_group_look", form_col)
        self.font_size_spin = StepperSpinBox(minimum=-9007199254740991, maximum=9007199254740991, decimals=0, step=1)
        self.font_family_combo = _compact_combo(QFontComboBox())
        self.font_family_combo.setEditable(True)
        self.font_family_combo.setCurrentFont(QFont("Arial"))
        self.transparent_bg_checkbox = _cfg_w(QCheckBox(trans.t("label_transparent_bg")), checked=True)
        self.bg_color_value, self.font_color_value = (0, 0, 0), (255, 255, 255)
        self.bg_color_button = make_button(trans.t("label_choose_bg"), self.choose_background_color)
        self.font_color_button = make_button(trans.t("label_choose_font_color"), self.choose_font_color)
        self._set_color_button_style(self.bg_color_button, 0, 0, 0)
        self._set_color_button_style(self.font_color_button, 255, 255, 255)
        look_form.addRow(trans.t("label_font_size"), self.font_size_spin)
        look_form.addRow(trans.t("label_font_family"), self.font_family_combo)
        look_form.addRow(self.font_color_button)
        look_form.addRow(self.transparent_bg_checkbox)
        look_form.addRow(self.bg_color_button)
        self.transparent_bg_checkbox.toggled.connect(self._sync_background_color_control)

        more = QToolButton()
        more.setText(trans.t("label_more_options"))
        more.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        more.setCheckable(True)
        more.setArrowType(Qt.ArrowType.RightArrow)
        form_col.addWidget(more, alignment=Qt.AlignmentFlag.AlignLeading)

        self._details = QWidget()
        detail_col = make_vbox(self._details, margins=0, spacing=SPACE["sm"])
        form_col.addWidget(self._details)
        self._details.hide()
        self._details_toggle = more
        more.toggled.connect(self._details.setVisible)
        more.toggled.connect(lambda opened: more.setArrowType(Qt.ArrowType.DownArrow if opened else Qt.ArrowType.RightArrow))

        numbering_form = QFormLayout()
        numbering_form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
        detail_col.addLayout(numbering_form)
        self.starting_value_spin = StepperSpinBox(minimum=0, maximum=9999, value=1)
        self.interval_spin = StepperSpinBox(minimum=1, maximum=9999, value=1)
        numbering_form.addRow(trans.t("label_start_val"), self.starting_value_spin)
        numbering_form.addRow(trans.t("label_interval"), self.interval_spin)

        self._range_form = _make_form_group("label_range", detail_col)
        self._range_mode = _compact_combo(
            QComboBox(), (("label_all_frames", "all"), ("label_range_current", "current"), ("label_range_custom", "custom")),
            acc=trans.t("label_range"),
        )
        self._range_form.addRow(self._range_mode)
        self.range_edit = _cfg_w(
            QLineEdit(), placeholder=trans.t("label_range_all_placeholder"), tip=trans.t("label_range_hint"),
        )
        self._range_form.addRow(trans.t("label_range_custom"), self.range_edit)

        position_form = _make_form_group("label_position", detail_col)
        self.x_location_spin = StepperSpinBox(minimum=-9007199254740991, maximum=9007199254740991, value=20)
        self.y_location_spin = StepperSpinBox(minimum=-9007199254740991, maximum=9007199254740991, value=80)
        for key, spin in (("label_x", self.x_location_spin), ("label_y", self.y_location_spin)):
            spin.setToolTip(trans.t("label_position_hint"))
            position_form.addRow(trans.t(key), spin)

        editor_col.addWidget(_cfg_w(QLabel(self._header_text()), obj="mutedLabel", wrap=True))
        editor_col.addStretch()

        preview_scroll, preview_col = _make_scroll_pane()
        preview_col.setSpacing(SPACE["xs"])
        workspace.addWidget(preview_scroll)
        preview_col.addWidget(_make_heading("label_preview"))
        self._preview_target = _make_preview_caption(muted=False)
        preview_col.addWidget(self._preview_target)
        self._preview_hint = _cfg_w(QLabel(trans.t("label_preview_drag")), obj="mutedLabel", wrap=True)
        preview_col.addWidget(self._preview_hint)

        canvas = _cfg_w(QFrame(), obj="labelPreviewCanvas")
        self.preview = _cfg_w(LabelPreview(), acc=trans.t("label_preview"))
        self.preview.setMinimumSize(164, 116)
        self.preview.position_changed.connect(self._move_preview_label)
        make_vbox(canvas, margins=0).addWidget(self.preview)
        preview_col.addWidget(canvas, 1)

        nav = make_hbox(margins=0)
        self._preview_prev = _cfg_w(make_button("<", lambda: self._step_preview(-1), object_name="previewNavButton", tooltip=trans.t("label_preview_prev")), acc=trans.t("label_preview_prev"))
        self._preview_next = _cfg_w(make_button(">", lambda: self._step_preview(1), object_name="previewNavButton", tooltip=trans.t("label_preview_next")), acc=trans.t("label_preview_next"))
        self._preview_index = _cfg_w(QSpinBox(), acc=trans.t("label_preview_frame"))
        self._preview_slider = PreviewFrameSlider(self._preview_index, self._preview_prev, self._preview_next)
        preview_col.addWidget(self._preview_slider)
        self._preview_scrub_timer = QTimer(dialog, singleShot=True, interval=_PREVIEW_SCRUB_INTERVAL_MS)
        self._preview_scrub_timer.timeout.connect(self._refresh_preview)
        self._preview_slider.frame_scrubbed.connect(self._schedule_preview_scrub)
        hide_spin_buttons(self._preview_index)
        self._preview_index.setKeyboardTracking(False)
        self._preview_slider.frame_edited.connect(self._refresh_preview)
        self._preview_total = QLabel("/ 0")
        for w in (self._preview_prev, self._preview_index, self._preview_total, self._preview_next):
            nav.addWidget(w)
        nav.addStretch()
        preview_col.addLayout(nav)

        preview_tools, (fit, actual) = button_bar(
            (
                (trans.t("label_fit"), lambda: self._set_preview_zoom("fit"), {"checkable": True, "checked": True}),
                (trans.t("retouch_zoom_100"), lambda: self._set_preview_zoom("actual"), {"checkable": True, "tooltip": trans.t("label_preview_100_hint")}),
            ),
            stretch_before=False, stretch_after=True,
        )
        self._zoom_buttons = QButtonGroup(dialog)
        for mode_id, button in enumerate((fit, actual)):
            self._zoom_buttons.addButton(button, mode_id)
        preview_col.addLayout(preview_tools)

        self._first_applicable = make_button(trans.t("label_first_applicable"), self._show_first_applicable)
        self._first_applicable.hide()
        preview_col.addWidget(self._first_applicable, alignment=Qt.AlignmentFlag.AlignLeading)

        self.preview_status = _make_preview_caption()
        preview_col.addWidget(self.preview_status)
        self._native_preview_status = _make_preview_caption()
        self._native_preview_status.hide()
        self.preview.status_changed.connect(self._update_native_preview_status)
        self.preview.fit_changed.connect(self._preview_fit_changed)
        preview_col.addWidget(self._native_preview_status)

        self._dialog_error = _cfg_w(QLabel(), obj="errorLabel", wrap=True)
        self._dialog_error.hide()
        root.addWidget(self._dialog_error)

        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        set_confirmation_button_order(buttons)
        self._ok_button = _cfg_w(buttons.button(QDialogButtonBox.StandardButton.Ok), obj="primaryButton")
        self._ok_button.setText(trans.t("label_apply_close"))
        buttons.button(QDialogButtonBox.StandardButton.Cancel).setText(trans.t("btn_cancel"))
        for button in dialog.findChildren(QPushButton):
            button.setAutoDefault(button is self._ok_button)
        buttons.accepted.connect(lambda: dialog.accept() if self._commit_dialog() else None)
        buttons.rejected.connect(dialog.reject)
        root.addWidget(buttons)
        self._ok_button.setDefault(True)

        self._draft = self._labels.copy()
        for sig in (
            self.format_edit.textChanged, self.range_edit.textChanged,
            self.starting_value_spin.valueChanged, self.interval_spin.valueChanged,
            self.x_location_spin.valueChanged, self.y_location_spin.valueChanged,
            self.transparent_bg_checkbox.toggled, self.extract_filename_time_checkbox.toggled,
        ):
            sig.connect(self._refresh_preview)
        self.font_size_spin.valueChanged.connect(self._font_size_edited)
        self.font_family_combo.currentFontChanged.connect(self._on_font_family_changed)
        self.target_stack_combo.currentIndexChanged.connect(self._on_target_changed)
        self._output_scope.currentIndexChanged.connect(self._on_target_changed)
        self._range_mode.currentIndexChanged.connect(self._on_range_mode_changed)
        self._dialog_list.itemChanged.connect(self._on_label_enabled)
        self._dialog_list.currentRowChanged.connect(self._load_selected_label)

        self._reload_dialog_list()
        if len(self._draft):
            self._dialog_list.setCurrentRow(0)
        else:
            self._dialog_add_label()
        (self.format_edit if self._editing_id else add_button).setFocus()
        workspace.setStretchFactor(0, 0)
        workspace.setStretchFactor(1, 1)
        workspace.fit_dialog(1080, 720)

        dialog.exec()
        self._preview_scrub_timer.stop()
        self.preview.close_preview()
        self._clear_dialog_state()
        dialog.deleteLater()

    def _header_text(self) -> str:
        window = self.window
        frames = len(getattr(window, "raw_images", None) or [])
        registered = len(getattr(window, "registration_results", None) or [])
        images = getattr(window, "raw_images", None) or []
        height, width = images[0].shape[:2] if images else (0, 0)
        depth = f"{images[0].dtype.itemsize * 8} bit" if images else ""
        return trans.t("label_manage_header").format(
            frames=frames, registered=registered, width=width, height=height, depth=depth,
        )

    def _reload_dialog_list(self, select_id: str = "") -> None:
        widget = self._dialog_list
        if widget is None:
            return
        with QSignalBlocker(widget):
            widget.clear()
            for label in self._draft:
                summary = self._label_summary(label)
                item = QListWidgetItem(summary)
                item.setToolTip(summary)
                item.setData(Qt.ItemDataRole.UserRole, label.label_id)
                item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
                item.setCheckState(Qt.CheckState.Checked if label.enabled else Qt.CheckState.Unchecked)
                widget.addItem(item)
                if select_id and label.label_id == select_id:
                    widget.setCurrentItem(item)
        if select_id:
            self._load_selected_label(widget.currentRow())

    def _label_summary(self, label: Label) -> str:
        from core.exif_macros import has_exif_macros
        fmt = (label.config.format or label.config.text or "").strip()
        exif_meta = (
            self._exif_meta_for(
                label.target, 0, label.config.output_id or None,
                extract_time_from_filename=bool(getattr(label.config, "extract_time_from_filename", True)),
            )
            if has_exif_macros(fmt) else None
        )
        text = build_label_text(label.config.format, label.config.text, 1, exif_meta=exif_meta)
        text = text or (fmt if has_exif_macros(fmt) else "") or trans.t("label_preview_empty")
        target = {
            "input": trans.t("label_target_input"),
            "registered": trans.t("label_target_registered"),
            "output": trans.t("label_target_output"),
        }.get(label.target, label.target)
        return f"{text}  ·  {target}  ·  {label.config.range or trans.t('label_all_frames')}"

    def _dialog_add_label(self) -> None:
        self._save_editor_to_draft()
        label = Label(LabelConfig())
        target = self._current_target()
        if not self._collect_frames(target)["images"]:
            target = next((c for c in ("input", "registered", "output") if self._collect_frames(c)["images"]), "input")
        label.config.target = target
        label.config.target_stack = 0 if label.target == "input" else 1
        self._new_label_anchors[label.label_id] = (label.config.x_location, label.config.y_location)
        self._draft.add(label)
        self._reload_dialog_list(select_id=label.label_id)
        self.format_edit.setFocus()
        self.format_edit.selectAll()

    def _dialog_delete_label(self) -> None:
        if (item := self._dialog_list.currentItem()) is None:
            return
        label_id = item.data(Qt.ItemDataRole.UserRole)
        self._new_label_anchors.pop(label_id, None)
        self._labels_to_remove.discard(label_id)
        self._editing_id = ""
        self._draft.remove(label_id)
        self._reload_dialog_list()
        if self._dialog_list.count():
            self._dialog_list.setCurrentRow(0)
        else:
            self._show_no_label()
            self._set_dialog_error("")
            self._ok_button.setEnabled(True)

    def _show_no_label(self) -> None:
        self._preview_scrub_timer.stop()
        self._preview_slider.set_frame_count(0)
        self._form_host.setEnabled(False)
        self._delete_button.setEnabled(self._dialog_list.currentItem() is not None)
        self.preview.set_preview(None, {"enabled": False}, 0)
        self._set_preview_caption(self._preview_target, "")
        self._set_preview_caption(self.preview_status, "")
        self._preview_total.setText("/ 0")
        for widget in self._zoom_buttons.buttons():
            widget.setEnabled(False)
        self._preview_hint.hide()
        self._first_applicable.hide()
        self._range_status.clear()
        if getattr(self, "filename_time_status_label", None) is not None:
            self.filename_time_status_label.clear()

    def _insert_frame_number(self) -> None:
        self.format_edit.insert("{value}")
        self.format_edit.setFocus()

    def _detected_filename_timestamp(self, target: str, index: int, output_id=None) -> tuple[str, dict[str, str]]:
        from core.exif_macros import parse_filename_timestamp
        parsed = parse_filename_timestamp(self._frame_filename_at(target, index, output_id))
        if not parsed:
            return "", {}
        date_s, time_s, time_ms_s = parsed.get("date", ""), parsed.get("time", ""), parsed.get("time_ms", "")
        display = f"{date_s} {time_ms_s}" if (date_s and time_ms_s and time_ms_s != time_s) else (
            parsed.get("datetime") or time_ms_s or time_s or date_s
        )
        return display, parsed

    def _apply_filename_time_quick_action(self) -> None:
        if self.format_edit is None:
            return
        if self.extract_filename_time_checkbox is not None and not self.extract_filename_time_checkbox.isChecked():
            self.extract_filename_time_checkbox.setChecked(True)
        target = self._current_target()
        output_id = (self._output_scope.currentData() or None) if target == "output" and self._output_scope is not None else None
        index = self._preview_frame_index() if self._preview_index is not None else 0
        _, parsed = self._detected_filename_timestamp(target, index, output_id)
        token = "{date}" if parsed and "time" not in parsed and "date" in parsed else "{time}"
        current = self.format_edit.text()
        if current.strip() in ("", "{value}"):
            self.format_edit.setText(token)
        elif not any(tok in current for tok in ("{time}", "{time_ms}", "{datetime}")):
            pos = self.format_edit.cursorPosition()
            prefix = " " if (pos > 0 and current[pos - 1] not in (" ", "\t", "-", "|", "/", "(", "[")) else ""
            self.format_edit.insert(prefix + token)
        else:
            self._refresh_preview()
        self.format_edit.setFocus()

    def _move_preview_label(self, x: float, y: float) -> None:
        if not self._editing_id or self._loading_editor:
            return
        with QSignalBlocker(self.x_location_spin), QSignalBlocker(self.y_location_spin):
            self.x_location_spin.setValue(x)
            self.y_location_spin.setValue(y)
        self._refresh_preview()

    def _set_preview_zoom(self, mode: str) -> None:
        self.preview.set_zoom_mode(mode)
        self._update_preview_hint()

    def _update_preview_hint(self) -> None:
        self._preview_hint.setText(trans.t("label_preview_pan" if self._zoom_buttons.checkedId() == 1 else "label_preview_drag"))
        self._preview_hint.setVisible(bool(self._dialog_frames.get("images")))

    def _update_native_preview_status(self) -> None:
        self._set_preview_caption(self._native_preview_status, self.preview.native_status())

    @staticmethod
    def _set_preview_caption(widget, text: str) -> None:
        widget.setText(text)
        widget.setToolTip(text)
        widget.setVisible(bool(text))

    def _set_dialog_error(self, error: str) -> None:
        self._dialog_error.setText(error)
        self._dialog_error.setVisible(bool(error))

    def _load_selected_label(self, row: int) -> None:
        if row < 0 or self._dialog_list is None:
            return
        item = self._dialog_list.item(row)
        label = self._draft.get(item.data(Qt.ItemDataRole.UserRole)) if item is not None else None
        if label is None:
            return
        self.preview.cancel_drag()
        self._delete_button.setEnabled(True)
        self._editing_id, self._loading_editor = label.label_id, True
        self._form_host.setEnabled(True)
        config = label.config
        try:
            representable = all(
                math.isfinite(v) and abs(v) <= 9007199254740991 and int(v) == v
                for v in (config.x_location, config.y_location, config.font_size)
            )
        except (TypeError, ValueError, OverflowError):
            representable = False
        if not representable:
            self._editing_id, self._loading_editor = "", False
            self._show_no_label()
            error = "Label coordinates or font size cannot be represented." if label.enabled else ""
            self._set_dialog_error(error)
            self._update_apply_button(label, error)
            return

        widgets = (
            self.target_stack_combo, self.format_edit, self.range_edit,
            self.starting_value_spin, self.interval_spin, self.font_size_spin,
            self.x_location_spin, self.y_location_spin, self.transparent_bg_checkbox,
            self.extract_filename_time_checkbox, self.font_family_combo, self._range_mode, self._output_scope,
        )
        for widget in widgets:
            if widget is not None:
                widget.blockSignals(True)
        try:
            self.target_stack_combo.setCurrentIndex(max(0, self.target_stack_combo.findData(config.target)))
            self.format_edit.setText(config.format or config.text)
            stored_range = (config.range or "").strip()
            if config.frame_ids is not None:
                ids = self.frame_ids(config.target)
                stored_range = ",".join(str(i + 1) for i, ident in enumerate(ids) if ident in config.frame_ids)
            self.range_edit.setText("" if stored_range.lower() == "all" else stored_range)
            self._range_mode.setCurrentIndex(0 if config.frame_ids is None and parse_label_range(config.range).all_frames else 2)
            scope_index = self._output_scope.findData(config.output_id)
            if scope_index < 0:
                record = self._output_record(config.output_id)
                self._output_scope.addItem(record.label if record is not None else trans.t("label_target_missing"), config.output_id)
                scope_index = self._output_scope.count() - 1
            self._output_scope.setCurrentIndex(scope_index)
            self._range_binding = (config.target, self.range_edit.text(), config.frame_ids, config.range)
            for spin, val in (
                (self.starting_value_spin, config.starting_value), (self.interval_spin, config.interval),
                (self.font_size_spin, config.font_size), (self.x_location_spin, config.x_location),
                (self.y_location_spin, config.y_location),
            ):
                spin.setValue(val)
            self.transparent_bg_checkbox.setChecked(bool(config.transparent_bg))
            if self.extract_filename_time_checkbox is not None:
                self.extract_filename_time_checkbox.setChecked(bool(getattr(config, "extract_time_from_filename", True)))
            self.font_family_combo.setCurrentFont(QFont(config.font_family or "Arial"))
            self._font_family_binding = config.font_family
            self.bg_color_value, self.font_color_value = tuple(config.bg_color), tuple(config.font_color)
            self._set_color_button_style(self.bg_color_button, *self._rgb(self.bg_color_value))
            self._set_color_button_style(self.font_color_button, *self._rgb(self.font_color_value))
        finally:
            for widget in widgets:
                if widget is not None:
                    widget.blockSignals(False)
            self._loading_editor = False
        for combo in (self.target_stack_combo, self._output_scope, self._range_mode, self.font_family_combo):
            combo.setToolTip(combo.currentText())
        self._saved_editor_config = self._dialog_config()
        self._on_target_changed()
        self._sync_background_color_control()

    def _on_font_family_changed(self, *_args) -> None:
        self._font_family_binding = None
        self._refresh_preview()

    def _font_size_edited(self, *_args) -> None:
        self._new_label_anchors.pop(self._editing_id, None)
        self._refresh_preview()

    @staticmethod
    def _rgb(bgr) -> tuple:
        values = tuple(int(c) for c in bgr)[:3] + (0, 0, 0)
        return values[2], values[1], values[0]

    def _current_target(self) -> str:
        if self.target_stack_combo is None:
            return "registered"
        if (data := self.target_stack_combo.currentData()) is None:
            data = ("input", "registered", "output")[min(max(0, self.target_stack_combo.currentIndex()), 2)]
        return normalize_target(data)

    def _on_target_changed(self, *_args) -> None:
        if self._loading_editor:
            return
        self._preview_scrub_timer.stop()
        self._dialog_range_cache = self._preview_indices_cache = None
        previous_target = self._dialog_target
        self._dialog_target = self._current_target()
        self._dialog_frames = self._collect_frames(self._dialog_target)
        total = len(self._dialog_frames["images"])
        self._preview_total.setText(f"/ {total}")
        current = None
        if previous_target != self._dialog_target:
            current = (
                getattr(self.window, "current_display_index", 0) if self._dialog_target == "input"
                else getattr(self.window, "current_result_index", 0) if self._dialog_target == "registered" else 0
            )
            current = int(current or 0) + 1
        self._preview_slider.set_frame_count(total, current)
        for button in self._zoom_buttons.buttons():
            button.setEnabled(total > 0)
        context = self.target_stack_combo.currentText()
        if self._dialog_target == "output" and self._dialog_frames["names"]:
            context = f"{context}  ·  {self._dialog_frames['names'][0]}"
        self._set_preview_caption(self._preview_target, context)
        self._update_preview_hint()
        self._target_form.setRowVisible(self._output_scope, self._dialog_target == "output")
        custom_range = self._range_mode.currentData() == "custom"
        self._range_form.setRowVisible(self.range_edit, custom_range)
        self.range_edit.setEnabled(custom_range)
        self._refresh_preview()

    @staticmethod
    def _record_linear_metadata(record, window=None):
        if record is not None:
            if getattr(record, "annotations_baked", False):
                return None
            return getattr(record, "linear_dng_metadata", None) or getattr(getattr(record, "context", None), "linear_dng_metadata", None)
        return getattr(window, "linear_dng_metadata", None) if window is not None else None

    def _collect_frames(self, target: str, output_id=None) -> dict:
        """Frames the preview may show for a target, with honest labels."""
        window = self.window
        names = list(getattr(window, "image_filenames", None) or [])
        if target == "input":
            images = list(getattr(window, "raw_images", None) or [])
            metadata = getattr(window, "linear_dng_metadata", None)
            return {"images": images, "names": names, "metadata": [getattr(img, "linear_metadata", None) or metadata for img in images]}
        if target == "registered":
            images = list(getattr(window, "registration_results", None) or [])
            names = list(getattr(window, "registration_filenames", None) or names)
            record = self._selected_output()
            metadata = (
                self._record_linear_metadata(record)
                if record is not None and getattr(record, "kind", None) == "aligned"
                else getattr(window, "linear_dng_metadata", None)
            )
            return {"images": images, "names": names, "metadata": [metadata] * len(images) if images else []}
        wanted = (self._output_scope.currentData() if self._output_scope is not None else "") if output_id is None else output_id
        record = self._output_record(wanted)
        if record is not None and record.image is not None:
            return {"images": [record.image], "names": [record.label], "metadata": [self._record_linear_metadata(record)]}
        return {"images": [], "names": [], "metadata": []}

    def _preview_frame_index(self) -> int:
        return self._preview_index.value() - 1

    def _step_preview(self, delta: int) -> None:
        self._preview_index.stepBy(delta)

    def _target_frame_count(self, target: str, output_id: str = "") -> int:
        wanted = normalize_target(target)
        if (
            self._dialog_frames and wanted == self._dialog_target
            and (wanted != "output" or not output_id or (self._output_scope is not None and (self._output_scope.currentData() or "") == output_id))
        ):
            return len(self._dialog_frames.get("images", ()))
        if wanted == "input":
            return len(getattr(self.window, "raw_images", None) or ())
        if wanted == "registered":
            return len(getattr(self.window, "registration_results", None) or ())
        record = self._output_record(output_id or (self._output_scope.currentData() or "" if self._output_scope is not None else ""))
        return 1 if (record is not None and record.image is not None) else 0

    def _dialog_config(self) -> dict:
        target = self._current_target()
        range_text = "" if (self._range_mode is not None and self._range_mode.currentData() == "all") else self.range_edit.text()
        bound_ids = None
        if self._range_binding and self._range_binding[:2] == (target, range_text):
            bound_ids, range_text = self._range_binding[2], self._range_binding[3]
        elif target != "output":
            total = self._target_frame_count(target)
            key = (target, range_text, total)
            if self._dialog_range_cache is None or self._dialog_range_cache[0] != key:
                parsed = parse_label_range(range_text, total)
                if parsed.valid and not parsed.all_frames:
                    ids = self.frame_ids(target)
                    bound_ids = [ids[i - 1] for i in parsed.frames if i <= len(ids)]
                self._dialog_range_cache = (key, bound_ids)
            bound_ids = self._dialog_range_cache[1]
        return {
            "target": target, "format": self.format_edit.text(), "text": "",
            "starting_value": int(round(self.starting_value_spin.value())),
            "interval": int(round(self.interval_spin.value())),
            "x_location": int(round(self.x_location_spin.value())),
            "y_location": int(round(self.y_location_spin.value())),
            "font_size": int(round(self.font_size_spin.value())),
            "font_family": self._font_family_binding if self._font_family_binding is not None else self.font_family_combo.currentFont().family(),
            "range": range_text,
            "transparent_bg": self.transparent_bg_checkbox.isChecked(),
            "extract_time_from_filename": (
                bool(self.extract_filename_time_checkbox.isChecked())
                if getattr(self, "extract_filename_time_checkbox", None) is not None else True
            ),
            "bg_color": self.bg_color_value, "font_color": self.font_color_value, "frame_ids": bound_ids,
            "output_id": (self._output_scope.currentData() or "") if target == "output" and self._output_scope is not None else "",
        }

    def _range_error(self, config: dict) -> str:
        total = self._target_frame_count(config["target"], config.get("output_id", ""))
        parsed = parse_label_range(config["range"], None if config.get("frame_ids") is not None else total)
        if parsed.valid:
            return ""
        return trans.t({
            "range_empty_part": "label_range_err_empty", "range_not_a_number": "label_range_err_number",
            "range_must_be_positive": "label_range_err_positive", "range_out_of_bounds": "label_range_err_bounds",
        }.get(parsed.error, "label_range_err_number"))

    def _on_range_mode_changed(self, *_args) -> None:
        mode = self._range_mode.currentData()
        self._range_binding = None
        self.range_edit.setEnabled(mode == "custom")
        self._range_form.setRowVisible(self.range_edit, mode == "custom")
        if mode == "all":
            self.range_edit.setText("")
        elif mode == "current":
            self.range_edit.setText(str(self._preview_frame_index() + 1))
        self._refresh_preview()

    def _on_label_enabled(self, item) -> None:
        label = self._draft.get(item.data(Qt.ItemDataRole.UserRole))
        checked = item.checkState() == Qt.CheckState.Checked
        if label is None or checked == label.enabled:
            return
        label.enabled = checked
        (self._labels_to_remove.discard if checked else self._labels_to_remove.add)(label.label_id)
        if self._editing_id:
            self._refresh_preview()
        elif item is self._dialog_list.currentItem():
            self._load_selected_label(self._dialog_list.currentRow())

    def _save_editor_to_draft(self) -> None:
        if self._draft is None or self._loading_editor or not self._editing_id:
            return
        if (label := self._draft.get(self._editing_id)) is None:
            return
        config = self._dialog_config()
        if config == self._saved_editor_config:
            return
        self._saved_editor_config = config
        label.config.update_config(config)
        label.config.target_stack = 0 if label.target == "input" else 1
        item = self._dialog_list.currentItem()
        if item is not None and item.data(Qt.ItemDataRole.UserRole) == label.label_id:
            with QSignalBlocker(self._dialog_list):
                summary = self._label_summary(label)
                item.setText(summary)
                item.setToolTip(summary)

    def _applicable_indices(self, config, total):
        if (ids := config.get("frame_ids")) is not None and config["target"] != "output":
            id_set = set(ids)
            return [i for i, ident in enumerate(self.frame_ids(config["target"])[:total]) if ident in id_set]
        parsed = parse_label_range(config["range"], total)
        if not parsed.valid:
            return []
        return range(total) if parsed.all_frames else [i for i in range(total) if parsed.matches(i)]

    def _preview_applicability(self, config, total: int, index: int):
        key = (config["target"], config["range"], total)
        ids = config.get("frame_ids")
        cache = self._preview_indices_cache
        if cache is None or cache[0] != key or cache[1] is not ids:
            cache = self._preview_indices_cache = (key, ids, self._applicable_indices(config, total))
        indices = cache[2]
        if isinstance(indices, range):
            return indices, index in indices
        pos = bisect_left(indices, index)
        return indices, pos < len(indices) and indices[pos] == index

    @staticmethod
    def _draw_error_message(error):
        if error in ("font_unavailable", "font_missing_glyphs"):
            return trans.t("label_font_failed")
        return trans.t("label_outside_image" if error == "label_outside_image" else "msg_label_draw_failed_title")

    def _configuration_error(self, config, enabled=True) -> str:
        if not enabled:
            return ""
        if error := self._range_error(config):
            return error
        fmt, fallback = (config.get("format") or "").strip(), (config.get("text") or "").strip()
        if not fmt and not fallback:
            return trans.t("label_preview_empty")
        frames = self._collect_frames(config["target"], config.get("output_id", ""))["images"]
        if not frames:
            return trans.t("label_preview_no_target")
        indices = self._applicable_indices(config, len(frames))
        if not indices:
            return trans.t("label_target_missing")
        from core.exif_macros import has_exif_macros
        needs_meta = has_exif_macros(fmt) or has_exif_macros(fallback)
        extract_fn = bool(config.get("extract_time_from_filename", True))
        adder = LabelAdder()
        adder.config.update_config(config)
        adder.config.range = ""
        any_text = False
        for index in indices:
            meta = (
                self._exif_meta_for(config["target"], index, config.get("output_id") or None, extract_time_from_filename=extract_fn)
                if needs_meta else None
            )
            val = int(round(float(config.get("starting_value", 1)))) + index * int(round(float(config.get("interval", 1))))
            if build_label_text(fmt, fallback, val, exif_meta=meta):
                any_text = True
            adder.add_label_to_image(frames[index], index, validate_only=True, exif_meta=meta)
            if adder.last_error:
                return self._draw_error_message(adder.last_error)
        return "" if any_text else trans.t("label_preview_empty")

    def _show_first_applicable(self) -> None:
        indices, _ = self._preview_applicability(self._dialog_config(), len(self._dialog_frames["images"]), 0)
        if indices:
            self._preview_index.setValue(indices[0] + 1)

    def _size_new_label(self, shape) -> None:
        if (anchors := self._new_label_anchors.get(self._editing_id)) is None:
            return
        height, width = shape[:2]
        size = default_annotation_font_size(width, height)
        if self.font_size_spin.value() != size:
            with QSignalBlocker(self.font_size_spin):
                self.font_size_spin.setValue(size)
        suggested = (min(20, width // 6), min(height, max(80, size + 8)))
        positions = []
        for spin, previous, value in zip((self.x_location_spin, self.y_location_spin), anchors, suggested):
            if spin.value() != previous:
                positions.append(None)
                continue
            if value != previous:
                with QSignalBlocker(spin):
                    spin.setValue(value)
            positions.append(value)
        self._new_label_anchors[self._editing_id] = tuple(positions)

    def _dialog_macro_tokens_available(self, target: str, output_id, extract_fn: bool, total: int) -> frozenset[str]:
        """Memoized set of non-empty macro token names across all frames of ``target``."""
        wanted = normalize_target(target)
        key = (wanted, output_id or "", bool(extract_fn), int(total))
        cache = self.__dict__.setdefault("_dialog_macro_cache", {})
        if key in cache:
            return cache[key]

        from core.exif_macros import _TIMESTAMP_DISPLAYS, _basename, extract_exif_metadata, parse_filename_timestamp
        present: set[str] = set()
        if total <= 0:
            cache[key] = frozenset()
            return cache[key]

        def remember(meta):
            present.update(k for k, v in meta.items() if v)
            for name, (base, formatter) in _TIMESTAMP_DISPLAYS.items():
                if name not in present and (value := meta.get(base)) and formatter(value):
                    present.add(name)

        first_meta = self._exif_meta_for(wanted, 0, output_id, extract_time_from_filename=extract_fn)
        remember(first_meta)
        if first_meta.get("source_basename"):
            present.add("filename")

        if wanted != "output" and total > 1:
            from utils.watermark import resolve_frame_exif_bytes
            window = self.window
            wm_target, record = self._record_for_target(wanted)
            ctx = getattr(record, "context", None) if record is not None else None
            has_any_exif_source = bool(
                getattr(window, "image_source_exifs", None)
                or getattr(getattr(window, "image_loader", None), "source_exif", b"")
                or (getattr(ctx, "frame_exif", None) if ctx is not None else None)
                or (getattr(record, "frame_exif", None) if record is not None else None)
                or (getattr(record, "source_exif", b"") if record is not None else b"")
            )
            filename_keys = {"filename"} | ({"date", "date_compact", "time", "time_short", "time_ms", "datetime"} if extract_fn else set())
            exif_dates: dict[bytes, str] = {}
            for i in range(1, total):
                exif_date = ""
                if has_any_exif_source and (raw := resolve_frame_exif_bytes(window, target=wm_target, record=record, frame_index=i)):
                    if raw not in exif_dates:
                        meta = extract_exif_metadata(raw, extract_time_from_filename=False)
                        remember(meta)
                        exif_dates[raw] = meta.get("date", "")
                    exif_date = exif_dates[raw]
                if filename_keys.issubset(present):
                    if not has_any_exif_source:
                        break
                    continue
                if filename := self._frame_filename_at(wanted, i, output_id):
                    if "filename" not in present and _basename(filename):
                        present.add("filename")
                    if extract_fn and (parsed := parse_filename_timestamp(filename)):
                        if exif_date:
                            parsed["date"] = exif_date
                        remember(parsed)

        cache[key] = frozenset(present)
        return cache[key]

    def _schedule_preview_scrub(self) -> None:
        if not self._preview_scrub_timer.isActive():
            self._preview_scrub_timer.start()

    def _refresh_preview(self, *_args) -> None:
        if self.preview is None or self._loading_editor or not self._editing_id:
            return
        self._preview_scrub_timer.stop()
        images, metadata = self._dialog_frames.get("images", []), self._dialog_frames.get("metadata") or []
        index = self._preview_frame_index()
        frame = images[index] if 0 <= index < len(images) else None
        if frame is not None:
            self._size_new_label(frame.shape)
        self._save_editor_to_draft()
        config = self._dialog_config()
        indices, in_range = self._preview_applicability(config, len(images), index)
        label = self._draft.get(self._editing_id)
        preview_config = {**config, "frame_ids": None, "range": "" if in_range else str(index + 2), "enabled": label.enabled}
        preview_labels = self._preview_snapshot(label, config["target"], index, config.get("output_id") or None, in_range=in_range)
        self.preview.set_preview(
            frame, preview_config, index,
            linear_dng_metadata=metadata[index] if 0 <= index < len(metadata) else None,
            labels=preview_labels, target=config["target"],
        )
        self._update_preview_feedback(config, label, index, indices, images, in_range=in_range)

    def _preview_fit_changed(self) -> None:
        if self.preview is None or self._loading_editor or not self._editing_id or self._preview_scrub_timer.isActive():
            return
        config = self._dialog_config()
        images = self._dialog_frames.get("images", [])
        index = self._preview_frame_index()
        indices, in_range = self._preview_applicability(config, len(images), index)
        self._update_preview_feedback(config, self._draft.get(self._editing_id), index, indices, images, in_range=in_range)

    def _update_preview_feedback(self, config, label, index, indices, images, *, in_range: bool) -> None:
        from core.exif_macros import _TOKEN_PATTERN, has_exif_macros
        extract_fn = bool(config.get("extract_time_from_filename", True))
        output_id = config.get("output_id") or None
        exif_meta = self._exif_meta_for(config["target"], index, output_id, extract_time_from_filename=extract_fn)
        if getattr(self, "macro_bar", None) is not None:
            self.macro_bar.update_sample_meta(exif_meta)
        if getattr(self, "filename_time_status_label", None) is not None:
            detected_str, _ = self._detected_filename_timestamp(config["target"], index, output_id)
            self.filename_time_status_label.setText(
                trans.t("label_filename_time_detected").format(value=detected_str)
                if detected_str else trans.t("label_filename_time_not_found")
            )
        resolved_text = build_label_text(
            config["format"], "", config["starting_value"] + index * config["interval"], exif_meta=exif_meta
        )
        if getattr(self, "macro_preview_label", None) is not None:
            if has_exif_macros(config["format"]):
                self.macro_preview_label.setText(trans.t("exif_macro_preview_label").format(text=resolved_text or "—"))
                self.macro_preview_label.show()
            else:
                self.macro_preview_label.hide()

        has_any_text = bool(resolved_text)
        if not has_any_text and has_exif_macros(config["format"]) and indices:
            if isinstance(indices, range) and len(indices) == len(images):
                referenced = set(_TOKEN_PATTERN.findall(config["format"]))
                has_any_text = bool(referenced & self._dialog_macro_tokens_available(
                    config["target"], output_id, extract_fn, len(images)
                ))
            else:
                has_any_text = any(
                    build_label_text(
                        config["format"], "", config["starting_value"] + other * config["interval"],
                        exif_meta=self._exif_meta_for(config["target"], other, output_id, extract_time_from_filename=extract_fn),
                    )
                    for other in indices if other != index
                )

        error = self._range_error(config) if label.enabled else ""
        if error:
            self._details_toggle.setChecked(True)
        if not error and label.enabled:
            if not 0 <= index < len(images):
                error = trans.t("label_preview_no_target")
            elif not has_any_text:
                error = trans.t("label_preview_empty")
            elif in_range and self.preview.draw_error():
                error = self._draw_error_message(self.preview.draw_error())
        self._range_status.setText(trans.t("label_range_matches").format(n=len(indices), total=len(images)))
        self._set_dialog_error(error)
        self._update_apply_button(label, error)
        self._first_applicable.setVisible(bool(indices) and not in_range)
        status = (
            "" if error else
            trans.t("label_preview_remove_on_apply") if label.label_id in self._labels_to_remove else
            trans.t("label_preview_disabled") if not label.enabled else
            trans.t("label_preview_outside_range") if not in_range else
            trans.t("label_font_substituted").format(name=self.preview.substituted_font) if self.preview.substituted_font else
            trans.t("label_preview_hint").format(n=resolved_text)
        )
        self._set_preview_caption(self.preview_status, status)

    def _update_apply_button(self, label: Label, error: str) -> None:
        original = self._labels.get(label.label_id) if error else None
        self._ok_button.setEnabled(not error or (original is not None and original.to_dict() == label.to_dict()))

    def _replace_labels(self, draft, *, applying=False) -> bool:
        if draft.to_dict() == self._labels.to_dict():
            return True
        previous = self.export_state()
        window = self.window
        if hasattr(window, "push_label_undo"):
            window.push_label_undo(previous)
        self._labels = draft.copy()
        self._after_model_change()
        self._refresh_canvases()
        if applying:
            from utils.feature_telemetry import record_feature_event
            record_feature_event(feature="label", outcome="success", source="gui")
        window.statusBar().showMessage(trans.t("msg_config_saved_text"), 6000)
        return True

    def _commit_dialog(self) -> bool:
        """Validate retained draft labels before applying edits and removals."""
        for spin in (self.starting_value_spin, self.interval_spin, self.font_size_spin, self.x_location_spin, self.y_location_spin):
            if isinstance(spin, StepperSpinBox):
                spin.interpretText()
        self._save_editor_to_draft()
        retained = [label for label in self._draft if label.label_id not in self._labels_to_remove]
        for label in retained:
            original = self._labels.get(label.label_id)
            if original is not None and original.to_dict() == label.to_dict():
                continue
            if error := self._configuration_error(vars(label.config), label.enabled):
                self._reload_dialog_list(label.label_id)
                self._set_dialog_error(error)
                return False
        return self._replace_labels(LabelSet(retained), applying=True)

    def _refresh_canvases(self) -> None:
        if hasattr(self.window, "refresh_annotation_views"):
            self.window.refresh_annotation_views()
            return
        self._refresh_window_views(source=True, output=True, prefer_output_item=True)

    def _apply_label_configuration(self) -> None:
        config = self._dialog_config()
        if error := self._range_error(config):
            show_warning_box(self.window, trans.t("msg_label_draw_failed_title"), error)
            return
        label = Label(LabelConfig())
        label.config.update_config(config)
        label.config.target = config["target"]
        label.enabled = True
        draft = self._labels.copy()
        draft.add(label)
        self._replace_labels(draft, applying=True)

    def _sync_background_color_control(self) -> None:
        """Grey out the background swatch while the label is transparent."""
        button, checkbox = self.bg_color_button, self.transparent_bg_checkbox
        if button is None or checkbox is None:
            return
        transparent = bool(checkbox.isChecked())
        button.setEnabled(not transparent)
        if transparent:
            button.setToolTip(trans.t("label_transparent_bg"))
        else:
            r, g, b = self._rgb(self.bg_color_value)
            button.setToolTip(f"RGB ({r}, {g}, {b})")

    def _choose_color(self, value_attr: str, button_attr: str) -> None:
        color = QColorDialog.getColor(parent=self.window)
        if color.isValid() and (button := getattr(self, button_attr, None)) is not None:
            setattr(self, value_attr, (color.blue(), color.green(), color.red()))
            self._set_color_button_style(button, color.red(), color.green(), color.blue())
            self._refresh_preview()

    def choose_background_color(self) -> None:
        self._choose_color("bg_color_value", "bg_color_button")

    def choose_font_color(self) -> None:
        self._choose_color("font_color_value", "font_color_button")

    def _set_color_button_style(self, button: QPushButton, red: int, green: int, blue: int) -> None:
        text_color = "black" if (red * 299 + green * 587 + blue * 114) / 1000 > 150 else "white"
        button.setStyleSheet(f"QPushButton:enabled {{ background-color: rgb({red}, {green}, {blue}); color: {text_color}; }}")
        button.setToolTip(f"RGB ({red}, {green}, {blue})")

    def _clear_dialog_state(self) -> None:
        preview = getattr(self, "preview", None)
        if callable(release := getattr(preview, "release_developed_cache", None)):
            release()
        self._loading_editor, self._editing_id, self._dialog_target = False, "", ""
        self._labels_to_remove: set[str] = set()
        self._new_label_anchors, self._dialog_frames, self._dialog_macro_cache = {}, {}, {}
        self.bg_color_value, self.font_color_value = (0, 0, 0), (255, 255, 255)
        for attr in _DIALOG_CLEAR_NONE_ATTRS:
            setattr(self, attr, None)
