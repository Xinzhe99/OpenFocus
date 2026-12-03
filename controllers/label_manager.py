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

import os
from typing import Any, Optional

from PyQt6.QtCore import QSignalBlocker, Qt
from PyQt6.QtGui import QFont, QKeySequence, QShortcut
from PyQt6.QtWidgets import (
    QButtonGroup,
    QCheckBox,
    QColorDialog,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QFontComboBox,
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSpinBox,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from ui.styles import get_add_label_dialog_style
from utils import (
    LabelAdder,
    build_label_text,
    cv2_to_pixmap,
    pixmap_to_cv2,
    show_success_box,
    show_warning_box,
)
from utils.design_tokens import FONT, RADIUS, SPACE, palette
from utils.fonts import default_annotation_font_size
from utils.label_model import Label, LabelSet, normalize_target
from utils.logging_setup import get_logger
from utils.validators import LabelConfig, parse_label_range
from locales import trans
from widgets.stepper import StepperSpinBox, hide_spin_buttons
from widgets.workspace import WorkspaceSplitter

logger = get_logger(__name__)




class LabelManager:
    """Owns the label set, its dialog and every render/export call site."""

    def __init__(self, window: Any) -> None:
        self.window = window
        self._labels = LabelSet()
        # Bumped on every committed change. Caches (A/B pixmaps) key on it so
        # editing a caption cannot keep serving an old drawing.
        self._revision = 0
        self._draw_errors = {}
        self._clear_dialog_state()

    # ------------------------------------------------------------------
    # Model access
    # ------------------------------------------------------------------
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


    # ------------------------------------------------------------------
    # Removal / reset
    # ------------------------------------------------------------------
    def delete_registered_labels(self) -> None:
        if not any(label.target == "registered" for label in self._labels):
            return
        draft = self._labels.copy()
        draft.remove_target("registered")
        self._replace_labels(draft)

    def delete_output_labels(self) -> None:
        if not any(label.target == "output" for label in self._labels):
            return
        draft = self._labels.copy()
        draft.remove_target("output")
        self._replace_labels(draft)

    def delete_input_labels(self) -> None:
        window = self.window
        if not any(label.target == "input" for label in self._labels):
            return
        draft = self._labels.copy()
        draft.remove_target("input")
        self._replace_labels(draft)

    def delete_all_labels(self) -> None:
        window = self.window
        if len(self._labels):
            self._replace_labels(LabelSet())

    def reset_labels(self) -> None:
        """Drop captions before the stack change publishes its views and snapshot."""
        if len(self._labels):
            self._labels.clear()
            self._bump_revision()
        self._sync_delete_actions()

    def _after_model_change(self, refresh_source: bool = False,
                            refresh_output: bool = False) -> None:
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
        if refresh_source and getattr(window, "stack_images", None) \
                and getattr(window, "current_display_index", -1) >= 0:
            try:
                window.update_source_view(window.current_display_index)
            except Exception:
                pass
        if refresh_output:
            try:
                if getattr(window, "fusion_result", None) is not None:
                    window.display_fusion_result()
                elif getattr(window, "registration_results", None) \
                        and getattr(window, "current_result_index", -1) >= 0:
                    window.update_result_view(window.current_result_index)
            except Exception:
                pass

    def _sync_delete_actions(self) -> None:
        """Mirror stored labels, including disabled ones, into target actions."""
        window = self.window
        if hasattr(window, "del_input_label_action"):
            window.del_input_label_action.setEnabled(
                any(label.target == "input" for label in self._labels))
        if hasattr(window, "del_reg_label_action"):
            window.del_reg_label_action.setEnabled(
                any(label.target == "registered" for label in self._labels))
        if hasattr(window, "del_output_label_action"):
            window.del_output_label_action.setEnabled(
                any(label.target == "output" for label in self._labels))
        if hasattr(window, "del_all_labels_action"):
            window.del_all_labels_action.setEnabled(len(self._labels) > 0)

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------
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
        """Old projects: input slot -> source, registered -> registered+output.

        A legacy "registered" caption was drawn on both aligned frames and
        fused results, so it must keep that reach; splitting it into two
        copies preserves the previous visible behaviour.
        """
        labels = LabelSet()
        for key, target in (("input", "input"), ("registered", "registered")):
            block = state.get(key) or {}
            config = dict(block.get("config") or {})
            if not config:
                continue
            config.pop("target_stack", None)
            config["target"] = target
            config["enabled"] = bool(block.get("enabled", True))
            label = Label.from_dict(config)
            labels.add(label)
            if target == "registered":
                twin = Label.from_dict({**config, "target": "output"})
                labels.add(twin)
        return labels

    def scale_stack_labels(self, x_ratio: float, y_ratio: float) -> None:
        """Resize annotations inside the caller's existing stack undo step."""
        changed = False
        for label in self._labels:
            if label.target == "output":
                continue
            config = label.config
            config.x_location = int(round(config.x_location * x_ratio))
            config.y_location = int(round(config.y_location * y_ratio))
            config.font_size = max(1, int(round(config.font_size * min(x_ratio, y_ratio))))
            changed = True
        if changed:
            self._bump_revision()

    # ------------------------------------------------------------------
    # Rendering
    # ------------------------------------------------------------------
    def _selected_output(self):
        manager = getattr(self.window, "output_manager", None)
        widget = getattr(self.window, "output_list", None)
        if manager is not None and widget is not None:
            return manager.record_for_item(widget.currentItem())
        return None

    def _selected_registered_record(self):
        """Return the owning aligned OutputRecord for the active registration stack."""
        reg_frames = getattr(self.window, "registration_results", None) or ()

        def _matches_registration(record) -> bool:
            if record is None or getattr(record, "kind", None) != "aligned":
                return False
            aligned = getattr(record, "aligned_frames", None) or ()
            if not reg_frames:
                return True
            return (
                len(aligned) == len(reg_frames)
                and all(a is b for a, b in zip(aligned, reg_frames))
            )

        selected = self._selected_output()
        if _matches_registration(selected):
            return selected
        if not reg_frames:
            return None
        manager = getattr(self.window, "output_manager", None)
        widget = getattr(self.window, "output_list", None)
        if (
            manager is not None
            and widget is not None
            and callable(getattr(widget, "count", None))
            and callable(getattr(manager, "record_for_row", None))
        ):
            for row in range(widget.count() - 1, -1, -1):
                candidate = manager.record_for_row(row)
                if _matches_registration(candidate):
                    return candidate
        return None

    def _output_record(self, output_id):
        record = self._selected_output()
        if not output_id or (record is not None and record.output_id == output_id):
            return record
        manager = getattr(self.window, "output_manager", None)
        widget = getattr(self.window, "output_list", None)
        if (
            manager is not None
            and widget is not None
            and callable(getattr(widget, "count", None))
            and callable(getattr(manager, "record_for_row", None))
        ):
            for row in range(widget.count()):
                record = manager.record_for_row(row)
                if record is not None and record.output_id == output_id:
                    return record
        return None

    def frame_ids(self, target: str) -> list[str]:
        """Stable file/page identities; ordering follows the target stack."""
        if hasattr(self, "_snapshot_frame_ids"):
            return self._snapshot_frame_ids.get(target, [])
        window = self.window
        if target == "registered":
            identities = getattr(window, "registration_frame_ids", None)
            if identities is not None:
                return list(identities)
        names = getattr(window, "image_filenames", None) or ()
        return [self._source_frame_id(index, name) for index, name in enumerate(names)]

    def _source_frame_id(self, index, name):
        paths = getattr(self.window, "image_source_paths", None) or ()
        if index < len(paths) and paths[index]:
            path = paths[index]
        else:
            folder = getattr(self.window, "current_folder_path", "") or ""
            path = os.path.join(folder, name)
        return os.path.normcase(os.path.abspath(path)) + "::" + name

    def _frame_id_at(self, target, index):
        if hasattr(self, "_snapshot_frame_ids"):
            identities = self._snapshot_frame_ids.get(target, ())
        elif target == "registered":
            identities = getattr(self.window, "registration_frame_ids", None)
        else:
            identities = None
        if identities is not None:
            return identities[index] if 0 <= index < len(identities) else None
        names = getattr(self.window, "image_filenames", None) or ()
        if 0 <= index < len(names):
            return self._source_frame_id(index, names[index])
        return None

    def _frame_filenames(self, target: str) -> list[str]:
        """Per-frame filenames or paths aligned with the target stack."""
        wanted = normalize_target(target)
        if hasattr(self, "_snapshot_filenames"):
            return list(self._snapshot_filenames.get(wanted, ()))
        window = self.window
        if wanted == "input":
            names = list(getattr(window, "image_filenames", None) or ())
            paths = list(getattr(window, "image_source_paths", None) or ())
            raw = list(getattr(window, "raw_images", None) or ())
            count = max(len(names), len(paths), len(raw))
            result = []
            for i in range(count):
                name = names[i] if i < len(names) and names[i] else ""
                if not name and i < len(paths) and paths[i]:
                    name = paths[i]
                if not name and i < len(raw):
                    name = getattr(raw[i], "path", "") or ""
                result.append(str(name))
            return result
        if wanted == "registered":
            reg_names = list(getattr(window, "registration_filenames", None) or ())
            if reg_names:
                return [str(n or "") for n in reg_names]
            reg_indices = list(getattr(window, "registered_source_indices", None) or ())
            input_names = self._frame_filenames("input")
            if reg_indices:
                return [
                    input_names[idx] if 0 <= int(idx) < len(input_names) else ""
                    for idx in reg_indices
                ]
            record = self._selected_registered_record()
            if record is not None:
                aligned_names = getattr(record, "aligned_names", None) or ()
                if aligned_names:
                    return [str(n or "") for n in aligned_names]
                ctx = getattr(record, "context", None)
                if ctx is not None and getattr(ctx, "frames", None):
                    return [
                        str(getattr(f, "name", "") or getattr(getattr(f, "source", None), "path", "") or "")
                        for f in ctx.frames
                    ]
            return input_names
        # output target
        first = self._output_filename(self._selected_output())
        return [first] if first else []

    def _output_filename(self, record) -> str:
        if record is not None:
            aligned_names = getattr(record, "aligned_names", None) or ()
            if aligned_names and aligned_names[0]:
                return str(aligned_names[0])
            ctx = getattr(record, "context", None)
            if ctx is not None and getattr(ctx, "frames", None):
                first = ctx.frames[0]
                name = getattr(first, "name", "") or getattr(getattr(first, "source", None), "path", "")
                if name:
                    return str(name)
        return self._input_filename_at(0)

    def _input_filename_at(self, index: int) -> str:
        if index < 0:
            return ""
        window = self.window
        names = getattr(window, "image_filenames", None) or ()
        if index < len(names) and names[index]:
            return str(names[index])
        paths = getattr(window, "image_source_paths", None) or ()
        if index < len(paths) and paths[index]:
            return str(paths[index])
        raw = getattr(window, "raw_images", None) or ()
        if index < len(raw):
            path = getattr(raw[index], "path", "") or ""
            if path:
                return str(path)
        return ""

    def _frame_filename_at(self, target: str, index: int, output_id=None) -> str:
        wanted = normalize_target(target)
        single = getattr(self, "_snapshot_single_meta", None)
        if single is not None:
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
        window = self.window
        reg_names = getattr(window, "registration_filenames", None) or ()
        if index < len(reg_names) and reg_names[index]:
            return str(reg_names[index])
        reg_indices = getattr(window, "registered_source_indices", None) or ()
        if index < len(reg_indices):
            return self._input_filename_at(int(reg_indices[index]))
        record = self._selected_registered_record()
        if record is not None:
            aligned_names = getattr(record, "aligned_names", None) or ()
            if index < len(aligned_names) and aligned_names[index]:
                return str(aligned_names[index])
            ctx = getattr(record, "context", None)
            if ctx is not None and getattr(ctx, "frames", None):
                frames = ctx.frames
                if index < len(frames):
                    frame = frames[index]
                    name = getattr(frame, "name", "") or getattr(getattr(frame, "source", None), "path", "") or ""
                    if name:
                        return str(name)
        return self._input_filename_at(index)

    def _snapshot_method_name(self) -> str:
        window = self.window
        fn = getattr(window, "current_fusion_method", None)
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
        exif_bytes = (
            getattr(ctx, "source_exif", b"")
            or getattr(record, "source_exif", b"")
            or fallback_exif
            or b""
        )
        method = ""
        alg = getattr(ctx, "algorithm", "") or getattr(getattr(record, "fusion_details", None), "algorithm", "")
        if alg and alg != "unknown":
            try:
                from core.algorithms import get_fusion
                method = get_fusion(alg).display_name
            except Exception:
                method = str(alg)
        if not method:
            method = fallback_method
        frames_count = len(ctx.frames) if (ctx is not None and getattr(ctx, "frames", None)) else fallback_frames
        filename = ""
        if record is not None:
            aligned_names = getattr(record, "aligned_names", None) or ()
            if aligned_names and aligned_names[0]:
                filename = str(aligned_names[0])
            elif ctx is not None and getattr(ctx, "frames", None):
                first = ctx.frames[0]
                filename = str(getattr(first, "name", "") or getattr(getattr(first, "source", None), "path", "") or "")
        if not filename:
            filename = fallback_filename
        return {
            "exif": bytes(exif_bytes) if exif_bytes else b"",
            "method": method,
            "frames": frames_count,
            "filename": filename,
        }

    def snapshot(self, *, frame_ids_override=None):
        frozen = LabelManager(self.window)
        frozen._labels = self._labels.copy()
        frozen._snapshot_frame_ids = {
            target: tuple(self.frame_ids(target)) for target in ("input", "registered")}
        for target, identities in (frame_ids_override or {}).items():
            frozen._snapshot_frame_ids[normalize_target(target)] = tuple(identities or ())
        frozen._snapshot_output_id = (self._snapshot_output_id
            if hasattr(self, "_snapshot_output_id") else
            getattr(self._selected_output(), "output_id", None))
        if hasattr(self, "_snapshot_filenames"):
            frozen._snapshot_filenames = dict(self._snapshot_filenames)
            frozen._snapshot_exifs = dict(getattr(self, "_snapshot_exifs", {}))
            frozen._snapshot_output_meta = dict(getattr(self, "_snapshot_output_meta", {}))
            frozen._snapshot_method = getattr(self, "_snapshot_method", "")
            frozen._snapshot_frames_count = dict(getattr(self, "_snapshot_frames_count", {}))
            return frozen

        window = self.window
        input_names = tuple(self._frame_filenames("input"))
        reg_names = tuple(self._frame_filenames("registered"))
        selected_rec = self._selected_output()
        out_name = self._output_filename(selected_rec)
        frozen._snapshot_filenames = {
            "input": input_names,
            "registered": reg_names,
            "output": (out_name,) if out_name else (),
        }
        source_exifs = tuple(bytes(e) if e else b"" for e in (getattr(window, "image_source_exifs", None) or ()))
        loader = getattr(window, "image_loader", None)
        loader_exif = bytes(getattr(loader, "source_exif", b"") or b"")
        output_fallback_exif = next((e for e in source_exifs if e), loader_exif)

        reg_rec = self._selected_registered_record()
        reg_exifs = ()
        reg_fallback_exif = loader_exif
        if reg_rec is not None:
            ctx = getattr(reg_rec, "context", None)
            raw_reg_exifs = (getattr(ctx, "frame_exif", None) if ctx is not None else None) or getattr(reg_rec, "frame_exif", None)
            if raw_reg_exifs:
                reg_exifs = tuple(bytes(e) if e else b"" for e in raw_reg_exifs)
            elif getattr(reg_rec, "source_exif", b""):
                reg_fallback_exif = bytes(reg_rec.source_exif)
        if not reg_exifs:
            reg_indices = tuple(getattr(window, "registered_source_indices", None) or ())
            if reg_indices and source_exifs:
                reg_exifs = tuple(
                    source_exifs[int(i)] if 0 <= int(i) < len(source_exifs) else b""
                    for i in reg_indices
                )
            else:
                reg_exifs = source_exifs

        method = self._snapshot_method_name()
        raw_imgs = getattr(window, "raw_images", None) or ()
        raw_count = len(raw_imgs) if raw_imgs else None
        reg_count = (
            len(getattr(reg_rec, "aligned_frames", None) or ())
            if reg_rec is not None and getattr(reg_rec, "aligned_frames", None)
            else raw_count
        )
        frozen._snapshot_exifs = {
            "input": source_exifs,
            "registered": reg_exifs,
            "loader": loader_exif,
            "reg_fallback": reg_fallback_exif,
            "output_fallback": output_fallback_exif,
        }
        frozen._snapshot_method = method
        frozen._snapshot_frames_count = {
            "input": raw_count,
            "registered": reg_count,
            "output": raw_count,
        }
        output_meta = {}
        first_input = input_names[0] if input_names else ""
        if selected_rec is not None and getattr(selected_rec, "output_id", None):
            output_meta[selected_rec.output_id] = self._record_snapshot_entry(
                selected_rec, first_input, output_fallback_exif, method, raw_count
            )
        manager = getattr(window, "output_manager", None)
        widget = getattr(window, "output_list", None)
        if (
            manager is not None
            and widget is not None
            and callable(getattr(widget, "count", None))
            and callable(getattr(manager, "record_for_row", None))
        ):
            for row in range(widget.count()):
                rec = manager.record_for_row(row)
                oid = getattr(rec, "output_id", None) if rec is not None else None
                if oid and oid not in output_meta:
                    output_meta[oid] = self._record_snapshot_entry(
                        rec, first_input, output_fallback_exif, method, raw_count
                    )
        frozen._snapshot_output_meta = output_meta
        return frozen

    def _preview_snapshot(self, label: Label, target: str, index: int,
                          output_id=None, *, in_range: bool = True):
        """O(1) thread-safe single-frame snapshot for live dialog preview & native tiles."""
        wanted = normalize_target(target)
        frozen = LabelManager(self.window)
        cloned = label.copy()
        cloned.config.frame_ids = None
        cloned.config.range = "" if in_range else str(index + 2)
        frozen._labels = LabelSet([cloned])
        frozen._snapshot_frame_ids = {"input": (), "registered": ()}
        frozen._snapshot_output_id = output_id if wanted == "output" else None
        filename = self._frame_filename_at(wanted, index, output_id)
        wm_target = "source" if wanted == "input" else wanted
        record = (
            self._output_record(output_id)
            if wanted == "output"
            else (self._selected_registered_record() if wanted == "registered" else None)
        )
        from utils import watermark
        base_meta = watermark.context_exif_meta(
            self.window,
            target=wm_target,
            record=record,
            frame_index=index,
            filename="",
            extract_time_from_filename=False,
        )
        frozen._snapshot_single_meta = {
            "filename": filename,
            "base_meta": base_meta,
        }
        return frozen

    def applicable_labels(self, target: str, index: int, output_id=None):
        """Return enabled labels applicable to this exact output or frame."""
        wanted = normalize_target(target)
        index = 0 if wanted == "output" else index
        if wanted == "output" and output_id is None:
            output_id = (self._snapshot_output_id if hasattr(self, "_snapshot_output_id")
                         else getattr(self._selected_output(), "output_id", None))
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

    def _exif_meta_for(
        self,
        target: str,
        index: int,
        output_id=None,
        *,
        extract_time_from_filename: bool = True,
    ) -> dict:
        wanted = normalize_target(target)
        single = getattr(self, "_snapshot_single_meta", None)
        if single is not None:
            meta = dict(single["base_meta"])
            if extract_time_from_filename and single["filename"]:
                from core.exif_macros import parse_filename_timestamp
                fn_ts = parse_filename_timestamp(single["filename"])
                if fn_ts:
                    if "time" in fn_ts:
                        meta["time"] = fn_ts["time"]
                    if "time_ms" in fn_ts:
                        meta["time_ms"] = fn_ts["time_ms"]
                    if "datetime" in fn_ts:
                        meta["datetime"] = fn_ts["datetime"]
                    if "date" in fn_ts and "date" not in meta:
                        meta["date"] = fn_ts["date"]
            return meta

        if hasattr(self, "_snapshot_filenames"):
            from core.exif_macros import extract_exif_metadata
            filename = self._frame_filename_at(wanted, index, output_id)
            exifs_map = getattr(self, "_snapshot_exifs", {})
            output_fallback = exifs_map.get("output_fallback", exifs_map.get("fallback", b""))
            method = getattr(self, "_snapshot_method", "")
            frames_map = getattr(self, "_snapshot_frames_count", {})
            frames_count = frames_map.get(wanted)
            exif_bytes = b""
            if wanted == "output":
                oid = output_id if output_id is not None else getattr(self, "_snapshot_output_id", None)
                entry = (getattr(self, "_snapshot_output_meta", None) or {}).get(oid) if oid else None
                if entry is not None:
                    exif_bytes = entry.get("exif", b"") or output_fallback
                    method = entry.get("method", "") or method
                    if entry.get("frames") is not None:
                        frames_count = entry["frames"]
                    if entry.get("filename"):
                        filename = entry["filename"]
                else:
                    exif_bytes = output_fallback
            else:
                seq = exifs_map.get(wanted, ())
                if 0 <= index < len(seq):
                    # Preserve per-frame EXIF absence faithfully: never steal another frame's EXIF.
                    exif_bytes = seq[index]
                else:
                    exif_bytes = exifs_map.get(
                        "reg_fallback" if wanted == "registered" else "loader", b""
                    )
            return extract_exif_metadata(
                exif_bytes,
                method=method,
                frames=frames_count,
                filename=filename,
                extract_time_from_filename=extract_time_from_filename,
            )

        from utils import watermark
        wm_target = "source" if wanted == "input" else wanted
        record = (
            self._output_record(output_id)
            if wanted == "output"
            else (self._selected_registered_record() if wanted == "registered" else None)
        )
        filename = self._frame_filename_at(wanted, index, output_id)
        return watermark.context_exif_meta(
            self.window,
            target=wm_target,
            record=record,
            frame_index=index,
            filename=filename,
            extract_time_from_filename=extract_time_from_filename,
        )

    def _draw_for(self, image, target: str, index: int, output_id=None, source_shape=None,
                  source_rect=None):
        """Resolve identity and numbering once for every display/export path."""
        wanted = normalize_target(target)
        index = 0 if wanted == "output" else index
        drawn, error = image, ""
        exif_meta_by_mode: dict[bool, dict] = {}
        for label in self.applicable_labels(wanted, index, output_id):
            config = label.config
            adder = LabelAdder()
            if config.frame_ids is not None and wanted != "output":
                import copy
                adder.config = copy.copy(config)
                adder.config.range = ""
            else:
                adder.config = config
            if source_rect is not None:
                from copy import copy
                from utils.frame_pixels import preview_label_config
                x, y, width, height = source_rect
                adder.config = copy(adder.config)
                adder.config.x_location -= x
                adder.config.y_location -= y
                adder.config = preview_label_config(adder.config, (height, width), image.shape)
            elif source_shape is not None and source_shape[:2] != image.shape[:2]:
                from utils.frame_pixels import preview_label_config
                adder.config = preview_label_config(adder.config, source_shape, image.shape)
            extract_fn = bool(getattr(adder.config, "extract_time_from_filename", True))
            exif_meta = exif_meta_by_mode.get(extract_fn)
            if exif_meta is None:
                from core.exif_macros import has_exif_macros
                if has_exif_macros(adder.config.format) or has_exif_macros(adder.config.text):
                    exif_meta = self._exif_meta_for(
                        wanted,
                        index,
                        output_id,
                        extract_time_from_filename=extract_fn,
                    )
                    exif_meta_by_mode[extract_fn] = exif_meta
            adder.exif_meta = exif_meta
            drawn = adder.add_label_to_image(drawn, index)
            error = error or adder.last_error
        self._draw_errors[wanted] = error
        return drawn, error

    def apply_labels_to_source_pixmap(self, pixmap, index: int,
                                      scale_cfg=None, watermark_cfg=None,
                                      source_shape=None):
        """Annotated pixmap for the source canvas (labels + scale bar + mark)."""
        labels_enabled = self._labels.any_enabled("input")
        if (not (labels_enabled or scale_cfg or watermark_cfg) and pixmap is not None
                and not pixmap.hasAlphaChannel() and pixmap.devicePixelRatio() == 1.0):
            return pixmap
        image = pixmap_to_cv2(pixmap)
        if image is None:
            return pixmap
        source = (getattr(self.window, "raw_images", ()) or ())
        source_shape = (source_shape if source_shape is not None else
                        source[index].shape if 0 <= index < len(source)
                        else image.shape)
        if labels_enabled:
            image = image.copy()
            image, _err = self._draw_for(image, "input", index, source_shape=source_shape)
        if scale_cfg:
            from utils.frame_pixels import preview_scale_config
            scale_cfg = preview_scale_config(scale_cfg, source_shape, image.shape)
            from utils import scalebar
            image = scalebar.burn(image, scale_cfg)
        if watermark_cfg:
            from utils import watermark
            wm_meta = watermark.context_exif_meta(self.window, target="source", frame_index=index)
            image = watermark.burn(image, watermark_cfg,
                                   canvas_size=(source_shape[1], source_shape[0]),
                                   exif_meta=wm_meta, value=index + 1)
        return cv2_to_pixmap(image)

    def apply_labels_to_registered_image(self, image, index: int):
        """BGR image with registered-stack captions applied."""
        return self.display_bgr_image("registered", image, index)

    def prepare_bgr_image(self, target: str, image, index: int, output_id=None):
        """Return annotated pixels without modifying the borrowed input.

        `index` is the frame number within the target. For a single output
        result the frame number is always 1, regardless of the row it happens
        to occupy in the output history; that keeps {value} stable across
        "save", "save as", "drag out" and "export all".
        """
        from core.source_frames import resolve_frame
        image = resolve_frame(image)
        wanted = normalize_target(target)
        if not self.applicable_labels(wanted, index, output_id):
            self._draw_errors[wanted] = ""
            return image
        if image.ndim == 3 and image.shape[2] == 4:
            raise ValueError(trans.t('transparent_desktop_unsupported').format(path=''))
        drawn, error = self._draw_for(image, wanted, index, output_id)
        if error:
            raise ValueError(trans.t('msg_label_draw_failed_title') + ": " + error)
        return drawn

    def display_bgr_image(self, target: str, image, index: int,
                          scale_cfg=None, output_id=None, source_shape=None,
                          watermark_cfg=None, watermark_canvas=None,
                          annotations_baked: bool = False):
        """BGR image ready to be shown, copying only when something draws.

        ``annotations_baked`` keeps labels and the scale bar off pixels that
        already contain them while still allowing an independent watermark to
        be previewed on top.
        """
        from utils.frame_pixels import preview_pixels as display_image
        from utils.frame_pixels import preview_scale_config
        source_shape = image.shape if source_shape is None else source_shape
        image = display_image(image)
        if annotations_baked:
            scale_cfg = None
        else:
            scale_cfg = preview_scale_config(scale_cfg, source_shape, image.shape)
        wanted = normalize_target(target)
        labels_enabled = (not annotations_baked
                          and self._labels.any_enabled(wanted))
        transparent = image.ndim == 3 and image.shape[2] == 4
        alpha_image = image if transparent and (labels_enabled or scale_cfg) else None
        if alpha_image is not None:
            image = image[..., :3].copy()
        drawn = None
        if labels_enabled:
            drawn, _err = self._draw_for(image.copy(), wanted, index, output_id,
                                        source_shape=source_shape)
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
            canvas = (watermark_canvas if watermark_canvas is not None
                      else source_shape)
            wm_meta = self._exif_meta_for(wanted, index, output_id)
            result = watermark.burn(
                result, watermark_cfg,
                canvas_size=(canvas[1], canvas[0]),
                exif_meta=wm_meta, value=index + 1)
        if transparent and (labels_enabled or scale_cfg or watermark_cfg):
            from utils.image_utils import composite_transparent_for_display
            result = composite_transparent_for_display(result)
        return result

    def is_enabled_for_target(self, target: str) -> bool:
        return self._labels.any_enabled(normalize_target(target))

    def draw_error_for(self, target: str) -> str:
        """Failure of the most recent draw, cleared by a successful attempt."""
        return self._draw_errors.get(normalize_target(target), "")

    # ------------------------------------------------------------------
    # Dialog
    # ------------------------------------------------------------------
    def show_add_label_dialog(self) -> None:
        """Open the label manager; edits commit only on Apply."""
        window = self.window
        dialog = QDialog(window)
        dialog.setWindowTitle(trans.t('label_manage_title'))

        from ui.styles import CURRENT_THEME
        from widgets.exif_macro_bar import macro_chip_bar_stylesheet
        theme = palette(CURRENT_THEME)
        dialog.setStyleSheet(get_add_label_dialog_style(CURRENT_THEME) + macro_chip_bar_stylesheet(CURRENT_THEME) + f"""
            QFrame#labelPreviewCanvas {{
                background: {theme['canvas']};
                border: 1px solid {theme['border']};
                border-radius: {RADIUS['sm']}px;
            }}
            QLabel#mutedLabel {{ color: {theme['textMuted']}; }}
            QLabel#labelError {{ color: {theme['danger']}; }}
            QPushButton:checked {{
                background: {theme['accentSoft']}; color: {theme['accentSoftText']};
            }}
            QPushButton#primaryButton:enabled {{
                background: {theme['accent']}; color: {theme['textOnAccent']};
            }}
            QPushButton#primaryButton:enabled:hover {{ background: {theme['accentHover']}; }}
            QPushButton:focus {{ border-color: {theme['borderFocus']}; }}
            QPushButton:disabled {{
                background: {theme['controlDisabled']}; color: {theme['textFaint']};
            }}
        """)

        root = QVBoxLayout(dialog)
        root.setContentsMargins(SPACE['md'], SPACE['md'], SPACE['md'], SPACE['sm'])
        root.setSpacing(SPACE['sm'])
        workspace = WorkspaceSplitter()
        root.addWidget(workspace, 1)

        def _heading(key):
            label = QLabel(trans.t(key))
            font = label.font()
            font.setPointSize(FONT['subtitle'])
            font.setBold(True)
            label.setFont(font)
            label.setWordWrap(True)
            return label

        def _preview_caption(muted=True):
            label = QLabel()
            if muted:
                label.setObjectName("mutedLabel")
            label.setTextFormat(Qt.TextFormat.PlainText)
            label.setWordWrap(True)
            label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
            label.setMaximumHeight(2 * label.fontMetrics().lineSpacing())
            return label

        # On short displays the panes scroll independently of the actions.
        editor = QScrollArea()
        editor.setWidgetResizable(True)
        editor.setFrameShape(QScrollArea.Shape.NoFrame)
        editor.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        editor.setMinimumSize(200, 96)
        content = QWidget()
        editor_col = QVBoxLayout(content)
        editor_col.setContentsMargins(0, 0, SPACE['xs'], 0)
        editor_col.setSpacing(SPACE['sm'])
        editor.setWidget(content)
        workspace.addWidget(editor)

        list_title = _heading('label_list')
        editor_col.addWidget(list_title)
        self._dialog_list = QListWidget()
        self._dialog_list.setAccessibleName(list_title.text())
        self._dialog_list.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self._dialog_list.setFixedHeight(4 * self._dialog_list.fontMetrics().lineSpacing() + SPACE['sm'])
        self._dialog_list.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        editor_col.addWidget(self._dialog_list)

        list_buttons = QHBoxLayout()
        add_button = QPushButton(trans.t('label_add'))
        add_button.clicked.connect(self._dialog_add_label)
        self._delete_button = QPushButton(trans.t('label_delete'))
        self._delete_button.clicked.connect(self._dialog_delete_label)
        self._delete_button.setEnabled(False)
        delete_shortcut = QShortcut(QKeySequence(Qt.Key.Key_Delete), self._dialog_list)
        delete_shortcut.setContext(Qt.ShortcutContext.WidgetShortcut)
        delete_shortcut.activated.connect(self._dialog_delete_label)
        list_buttons.addWidget(add_button)
        list_buttons.addWidget(self._delete_button)
        list_buttons.addStretch()
        editor_col.addLayout(list_buttons)

        self._form_host = QWidget()
        form_col = QVBoxLayout(self._form_host)
        form_col.setContentsMargins(0, 0, 0, 0)
        form_col.setSpacing(SPACE['sm'])
        editor_col.addWidget(self._form_host)

        def _group(title_key, column=form_col):
            box = QGroupBox(trans.t(title_key))
            lay = QFormLayout(box)
            lay.setHorizontalSpacing(SPACE['md'])
            lay.setVerticalSpacing(SPACE['sm'])
            lay.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
            lay.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
            column.addWidget(box)
            return lay

        def _compact_combo(combo):
            combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
            combo.setMinimumContentsLength(10)
            combo.currentTextChanged.connect(combo.setToolTip)
            return combo

        target_form = _group('label_group_target')
        self.target_stack_combo = _compact_combo(QComboBox())
        self.target_stack_combo.addItem(trans.t('label_target_input'), "input")
        self.target_stack_combo.addItem(trans.t('label_target_registered'),
                                        "registered")
        self.target_stack_combo.addItem(trans.t('label_target_output'),
                                        "output")
        if not getattr(window, "registration_results", None):
            item = self.target_stack_combo.model().item(1)
            item.setEnabled(False)
            item.setToolTip(trans.t('label_preview_no_target'))
        target_form.addRow(trans.t('label_target_stack'),
                           self.target_stack_combo)
        self._output_scope = _compact_combo(QComboBox())
        self._output_scope.addItem(trans.t('label_outputs_all'), "")
        selected = self._selected_output()
        if selected is not None:
            self._output_scope.addItem(selected.label, selected.output_id)
        target_form.addRow(trans.t('label_target_output'), self._output_scope)
        self._range_status = QLabel("")
        self._range_status.setObjectName("mutedLabel")
        self._range_status.setWordWrap(True)
        target_form.addRow(self._range_status)
        self._target_form = target_form

        text_form = _group('label_group_text')
        self.format_edit = QLineEdit("{value}")
        self.format_edit.setProperty("controlId", "label_format_edit")
        self.format_edit.setToolTip(trans.t('label_format_hint'))
        self.format_edit.setPlaceholderText(trans.t('label_editor_text'))
        text_form.addRow(trans.t('label_editor_text'), self.format_edit)
        from widgets.exif_macro_bar import ExifMacroChipBar, create_macro_preview_label
        self.macro_bar = ExifMacroChipBar(self.format_edit, theme=CURRENT_THEME, parent=dialog)
        text_form.addRow(self.macro_bar)
        self.macro_preview_label = create_macro_preview_label(dialog)
        text_form.addRow(self.macro_preview_label)

        self.extract_filename_time_checkbox = QCheckBox(
            trans.t('label_extract_filename_time'))
        self.extract_filename_time_checkbox.setProperty(
            "controlId", "label_extract_filename_time_checkbox")
        self.extract_filename_time_checkbox.setToolTip(
            trans.t('label_extract_filename_time_hint'))
        self.extract_filename_time_checkbox.setChecked(True)
        text_form.addRow(self.extract_filename_time_checkbox)

        self.filename_time_status_label = QLabel("")
        self.filename_time_status_label.setObjectName("mutedLabel")
        self.filename_time_status_label.setProperty(
            "controlId", "label_filename_time_status")
        self.filename_time_status_label.setTextFormat(Qt.TextFormat.PlainText)
        self.filename_time_status_label.setWordWrap(True)
        text_form.addRow(self.filename_time_status_label)

        quick_actions = QHBoxLayout()
        quick_actions.setSpacing(SPACE['xs'])
        insert_button = QPushButton(trans.t('label_insert_value'))
        insert_button.setToolTip(trans.t('label_format_hint'))
        insert_button.clicked.connect(self._insert_frame_number)
        self.use_filename_time_button = QPushButton(trans.t('label_use_filename_time'))
        self.use_filename_time_button.setProperty(
            "controlId", "label_use_filename_time_button")
        self.use_filename_time_button.setToolTip(trans.t('label_use_filename_time_hint'))
        self.use_filename_time_button.clicked.connect(self._apply_filename_time_quick_action)
        quick_actions.addWidget(insert_button)
        quick_actions.addWidget(self.use_filename_time_button)
        quick_actions.addStretch()
        text_form.addRow(quick_actions)

        look_form = _group('label_group_look')
        self.font_size_spin = StepperSpinBox(
            minimum=-9007199254740991, maximum=9007199254740991, decimals=0, step=1)
        look_form.addRow(trans.t('label_font_size'), self.font_size_spin)

        self.font_family_combo = _compact_combo(QFontComboBox())
        self.font_family_combo.setEditable(True)
        self.font_family_combo.setCurrentFont(QFont("Arial"))
        look_form.addRow(trans.t('label_font_family'),
                         self.font_family_combo)

        self.transparent_bg_checkbox = QCheckBox(
            trans.t('label_transparent_bg'))
        self.transparent_bg_checkbox.setChecked(True)
        look_form.addRow(self.transparent_bg_checkbox)

        self.bg_color_button = QPushButton(trans.t('label_choose_bg'))
        self.bg_color_value = (0, 0, 0)
        self._set_color_button_style(self.bg_color_button, 0, 0, 0)
        self.bg_color_button.clicked.connect(self.choose_background_color)
        self.font_color_button = QPushButton(
            trans.t('label_choose_font_color'))
        self.font_color_value = (255, 255, 255)
        self._set_color_button_style(self.font_color_button, 255, 255, 255)
        self.font_color_button.clicked.connect(self.choose_font_color)
        look_form.insertRow(2, self.font_color_button)
        look_form.addRow(self.bg_color_button)
        self.transparent_bg_checkbox.toggled.connect(
            self._sync_background_color_control)

        more = QToolButton()
        more.setText(trans.t('label_more_options'))
        more.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        more.setCheckable(True)
        more.setArrowType(Qt.ArrowType.RightArrow)
        form_col.addWidget(more, alignment=Qt.AlignmentFlag.AlignLeading)

        self._details = QWidget()
        detail_col = QVBoxLayout(self._details)
        detail_col.setContentsMargins(0, 0, 0, 0)
        detail_col.setSpacing(SPACE['sm'])
        form_col.addWidget(self._details)
        self._details.hide()
        self._details_toggle = more
        more.toggled.connect(self._details.setVisible)
        more.toggled.connect(lambda opened: more.setArrowType(
            Qt.ArrowType.DownArrow if opened else Qt.ArrowType.RightArrow))

        self._range_form = _group('label_range', detail_col)
        self._range_mode = _compact_combo(QComboBox())
        self._range_mode.addItem(trans.t('label_all_frames'), "all")
        self._range_mode.addItem(trans.t('label_range_current'), "current")
        self._range_mode.addItem(trans.t('label_range_custom'), "custom")
        self._range_mode.setAccessibleName(trans.t('label_range'))
        self._range_form.addRow(self._range_mode)
        self.range_edit = QLineEdit()
        self.range_edit.setPlaceholderText(trans.t('label_range_all_placeholder'))
        self.range_edit.setToolTip(trans.t('label_range_hint'))
        self._range_form.addRow(trans.t('label_range_custom'), self.range_edit)

        numbering_form = QFormLayout()
        numbering_form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
        detail_col.insertLayout(0, numbering_form)
        self.starting_value_spin = StepperSpinBox(minimum=0, maximum=9999, value=1)
        numbering_form.addRow(trans.t('label_start_val'), self.starting_value_spin)
        self.interval_spin = StepperSpinBox(minimum=1, maximum=9999, value=1)
        numbering_form.addRow(trans.t('label_interval'), self.interval_spin)

        position_form = _group('label_position', detail_col)
        self.x_location_spin = StepperSpinBox(
            minimum=-9007199254740991, maximum=9007199254740991, value=20)
        self.y_location_spin = StepperSpinBox(
            minimum=-9007199254740991, maximum=9007199254740991, value=80)
        position_form.addRow(trans.t('label_x'), self.x_location_spin)
        position_form.addRow(trans.t('label_y'), self.y_location_spin)
        for spin in (self.x_location_spin, self.y_location_spin):
            spin.setToolTip(trans.t('label_position_hint'))

        header = QLabel(self._header_text())
        header.setObjectName("mutedLabel")
        header.setWordWrap(True)
        editor_col.addWidget(header)
        editor_col.addStretch()

        preview_scroll = QScrollArea()
        preview_scroll.setWidgetResizable(True)
        preview_scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        preview_host = QWidget()
        preview_col = QVBoxLayout(preview_host)
        preview_col.setContentsMargins(0, 0, SPACE['xs'], 0)
        preview_col.setSpacing(SPACE['xs'])
        preview_scroll.setWidget(preview_host)
        workspace.addWidget(preview_scroll)
        preview_col.addWidget(_heading('label_preview'))
        self._preview_target = _preview_caption(muted=False)
        preview_col.addWidget(self._preview_target)

        self._preview_hint = QLabel(trans.t('label_preview_drag'))
        self._preview_hint.setObjectName("mutedLabel")
        self._preview_hint.setWordWrap(True)
        preview_col.addWidget(self._preview_hint)

        from widgets.label_preview import LabelPreview
        canvas = QFrame()
        canvas.setObjectName("labelPreviewCanvas")
        canvas_layout = QVBoxLayout(canvas)
        canvas_layout.setContentsMargins(0, 0, 0, 0)
        self.preview = LabelPreview()
        self.preview.setMinimumSize(164, 116)
        self.preview.setAccessibleName(trans.t('label_preview'))
        self.preview.position_changed.connect(self._move_preview_label)
        canvas_layout.addWidget(self.preview)
        preview_col.addWidget(canvas, 1)

        nav = QHBoxLayout()
        self._preview_prev = QPushButton("<")
        self._preview_prev.setObjectName("previewNavButton")
        self._preview_prev.setToolTip(trans.t('label_preview_prev'))
        self._preview_prev.setAccessibleName(trans.t('label_preview_prev'))
        self._preview_prev.clicked.connect(lambda: self._step_preview(-1))
        self._preview_next = QPushButton(">")
        self._preview_next.setObjectName("previewNavButton")
        self._preview_next.setToolTip(trans.t('label_preview_next'))
        self._preview_next.setAccessibleName(trans.t('label_preview_next'))
        self._preview_next.clicked.connect(lambda: self._step_preview(1))
        self._preview_index = QSpinBox()
        self._preview_index.setRange(1, 9999)
        hide_spin_buttons(self._preview_index)
        self._preview_index.setKeyboardTracking(False)
        self._preview_index.setAccessibleName(trans.t('label_preview_frame'))
        self._preview_index.setValue(1)
        self._preview_index.valueChanged.connect(
            lambda _v: self._refresh_preview())
        self._preview_total = QLabel("/ 0")
        nav.addWidget(self._preview_prev)
        nav.addWidget(self._preview_index)
        nav.addWidget(self._preview_total)
        nav.addWidget(self._preview_next)
        nav.addStretch()
        preview_col.addLayout(nav)

        preview_tools = QHBoxLayout()
        fit = QPushButton(trans.t('label_fit'))
        actual = QPushButton(trans.t('retouch_zoom_100'))
        actual.setToolTip(trans.t('label_preview_100_hint'))
        self._zoom_buttons = QButtonGroup(dialog)
        for mode_id, button in enumerate((fit, actual)):
            button.setCheckable(True)
            self._zoom_buttons.addButton(button, mode_id)
            preview_tools.addWidget(button)
        fit.setChecked(True)
        fit.clicked.connect(lambda: self._set_preview_zoom('fit'))
        actual.clicked.connect(lambda: self._set_preview_zoom('actual'))
        preview_tools.addStretch()
        preview_col.addLayout(preview_tools)
        self._first_applicable = QPushButton(trans.t('label_first_applicable'))
        self._first_applicable.clicked.connect(self._show_first_applicable)
        self._first_applicable.hide()
        preview_col.addWidget(self._first_applicable, alignment=Qt.AlignmentFlag.AlignLeading)

        self.preview_status = _preview_caption()
        preview_col.addWidget(self.preview_status)

        self._native_preview_status = _preview_caption()
        self._native_preview_status.hide()
        self.preview.status_changed.connect(self._update_native_preview_status)
        self.preview.fit_changed.connect(self._preview_fit_changed)
        preview_col.addWidget(self._native_preview_status)

        # ---- bottom: fixed actions --------------------------------------
        self._dialog_error = QLabel()
        self._dialog_error.setWordWrap(True)
        self._dialog_error.setObjectName("errorLabel")
        self._dialog_error.hide()
        root.addWidget(self._dialog_error)

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok
            | QDialogButtonBox.StandardButton.Cancel)
        self._ok_button = buttons.button(
            QDialogButtonBox.StandardButton.Ok)
        self._ok_button.setText(trans.t('label_apply_close'))
        buttons.button(QDialogButtonBox.StandardButton.Cancel).setText(
            trans.t('btn_cancel'))
        self._ok_button.setObjectName("primaryButton")
        self._ok_button.setDefault(True)
        for button in dialog.findChildren(QPushButton):
            button.setAutoDefault(button is self._ok_button)
        buttons.accepted.connect(lambda: dialog.accept() if self._commit_dialog() else None)
        buttons.rejected.connect(dialog.reject)
        root.addWidget(buttons)

        # ---- working copy and wiring ------------------------------------
        self._draft = self._labels.copy()

        for widget in (self.format_edit, self.range_edit):
            widget.textChanged.connect(self._refresh_preview)
        self.font_size_spin.valueChanged.connect(self._font_size_edited)
        for spin in (self.starting_value_spin,
                     self.interval_spin, self.x_location_spin,
                     self.y_location_spin):
            spin.valueChanged.connect(self._refresh_preview)
        self.font_family_combo.currentFontChanged.connect(self._on_font_family_changed)
        self.transparent_bg_checkbox.toggled.connect(self._refresh_preview)
        self.extract_filename_time_checkbox.toggled.connect(self._refresh_preview)
        self.target_stack_combo.currentIndexChanged.connect(
            self._on_target_changed)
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
        self.preview.close_preview()
        self._clear_dialog_state()
        dialog.deleteLater()

    # ---- dialog helpers ---------------------------------------------------
    def _header_text(self) -> str:
        window = self.window
        frames = len(getattr(window, "raw_images", None) or [])
        registered = len(getattr(window, "registration_results", None) or [])
        width = height = 0
        depth = ""
        images = getattr(window, "raw_images", None) or []
        if images:
            height, width = images[0].shape[:2]
            depth = f"{images[0].dtype.itemsize * 8} bit"
        return trans.t('label_manage_header').format(
            frames=frames, registered=registered,
            width=width, height=height, depth=depth)

    def _reload_dialog_list(self, select_id: str = "") -> None:
        widget = self._dialog_list
        if widget is None:
            return
        widget.blockSignals(True)
        widget.clear()
        for label in self._draft:
            summary = self._label_summary(label)
            item = QListWidgetItem(summary)
            # Keep the entire summary available when the list elides it.
            item.setToolTip(summary)
            item.setData(Qt.ItemDataRole.UserRole, label.label_id)
            item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            item.setCheckState(Qt.CheckState.Checked if label.enabled else Qt.CheckState.Unchecked)
            widget.addItem(item)
            if select_id and label.label_id == select_id:
                widget.setCurrentItem(item)
        widget.blockSignals(False)
        if select_id:
            self._load_selected_label(widget.currentRow())

    def _label_summary(self, label: Label) -> str:
        from core.exif_macros import has_exif_macros
        fmt = (label.config.format or label.config.text or "").strip()
        exif_meta = None
        if has_exif_macros(fmt):
            exif_meta = self._exif_meta_for(
                label.target,
                0,
                label.config.output_id or None,
                extract_time_from_filename=bool(
                    getattr(label.config, "extract_time_from_filename", True)
                ),
            )
        text = build_label_text(label.config.format, label.config.text, 1, exif_meta=exif_meta)
        text = text or (fmt if has_exif_macros(fmt) else "") or trans.t('label_preview_empty')
        target = {
            "input": trans.t('label_target_input'),
            "registered": trans.t('label_target_registered'),
            "output": trans.t('label_target_output'),
        }.get(label.target, label.target)
        scope = label.config.range or trans.t('label_all_frames')
        return f"{text}  ·  {target}  ·  {scope}"

    def _dialog_add_label(self) -> None:
        self._save_editor_to_draft()
        label = Label(LabelConfig())
        target = self._current_target()
        if not self._collect_frames(target)["images"]:
            target = next((candidate for candidate in ("input", "registered", "output")
                           if self._collect_frames(candidate)["images"]), "input")
        label.config.target = target
        label.config.target_stack = 0 if label.target == "input" else 1
        self._new_label_anchors[label.label_id] = (label.config.x_location, label.config.y_location)
        self._draft.add(label)
        self._reload_dialog_list(select_id=label.label_id)
        self.format_edit.setFocus()
        self.format_edit.selectAll()

    def _dialog_delete_label(self) -> None:
        item = self._dialog_list.currentItem()
        if item is None:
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
        self._form_host.setEnabled(False)
        self._delete_button.setEnabled(self._dialog_list.currentItem() is not None)
        self.preview.set_preview(None, {"enabled": False}, 0)
        self._set_preview_caption(self._preview_target, "")
        self._set_preview_caption(self.preview_status, "")
        self._preview_total.setText("/ 0")
        self._preview_index.setEnabled(False)
        self._preview_prev.setEnabled(False)
        self._preview_next.setEnabled(False)
        for button in self._zoom_buttons.buttons():
            button.setEnabled(False)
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
        filename = self._frame_filename_at(target, index, output_id)
        parsed = parse_filename_timestamp(filename)
        if not parsed:
            return "", {}
        date_s = parsed.get("date", "")
        time_s = parsed.get("time", "")
        time_ms_s = parsed.get("time_ms", "")
        if date_s and time_ms_s and time_ms_s != time_s:
            display = f"{date_s} {time_ms_s}"
        elif parsed.get("datetime"):
            display = parsed["datetime"]
        elif time_ms_s:
            display = time_ms_s
        elif time_s:
            display = time_s
        else:
            display = date_s
        return display, parsed

    def _apply_filename_time_quick_action(self) -> None:
        if self.format_edit is None:
            return
        if self.extract_filename_time_checkbox is not None and not self.extract_filename_time_checkbox.isChecked():
            self.extract_filename_time_checkbox.setChecked(True)
        target = self._current_target()
        output_id = (
            (self._output_scope.currentData() or None)
            if target == "output" and self._output_scope is not None
            else None
        )
        index = self._preview_frame_index() if self._preview_index is not None else 0
        _display, parsed = self._detected_filename_timestamp(target, index, output_id)
        token = "{time}"
        if parsed and "time" not in parsed and "date" in parsed:
            token = "{date}"
        current = self.format_edit.text()
        stripped = current.strip()
        if stripped in ("", "{value}"):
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
        key = 'label_preview_pan' if self._zoom_buttons.checkedId() == 1 else 'label_preview_drag'
        self._preview_hint.setText(trans.t(key))
        self._preview_hint.setVisible(self._preview_index.isEnabled())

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
        if item is None:
            return
        label = self._draft.get(item.data(Qt.ItemDataRole.UserRole))
        if label is None:
            return
        self.preview.cancel_drag()
        self._delete_button.setEnabled(True)
        self._editing_id = label.label_id
        self._loading_editor = True
        self._form_host.setEnabled(True)
        config = label.config
        import math
        try:
            numeric_values = (config.x_location, config.y_location, config.font_size)
            representable = all(math.isfinite(value) and abs(value) <= 9007199254740991
                                and int(value) == value for value in numeric_values)
        except (TypeError, ValueError, OverflowError):
            representable = False
        if not representable:
            self._editing_id = ''
            self._loading_editor = False
            self._show_no_label()
            error = 'Label coordinates or font size cannot be represented.' if label.enabled else ''
            self._set_dialog_error(error)
            self._update_apply_button(label, error)
            return
        widgets = (self.target_stack_combo, self.format_edit,
                   self.range_edit, self.starting_value_spin,
                   self.interval_spin, self.font_size_spin,
                   self.x_location_spin, self.y_location_spin,
                   self.transparent_bg_checkbox, self.extract_filename_time_checkbox,
                   self.font_family_combo,
                   self._range_mode, self._output_scope)
        for widget in widgets:
            if widget is not None:
                widget.blockSignals(True)
        try:
            index = self.target_stack_combo.findData(config.target)
            self.target_stack_combo.setCurrentIndex(max(0, index))
            self.format_edit.setText(config.format or config.text)
            stored_range = (config.range or "").strip()
            if config.frame_ids is not None:
                ids = self.frame_ids(config.target)
                stored_range = ",".join(str(i + 1) for i, identity in enumerate(ids)
                                        if identity in config.frame_ids)
            self.range_edit.setText("" if stored_range.lower() == "all" else stored_range)
            self._range_mode.setCurrentIndex(0 if config.frame_ids is None and
                                             parse_label_range(config.range).all_frames else 2)
            scope_index = self._output_scope.findData(config.output_id)
            if scope_index < 0:
                record = self._output_record(config.output_id)
                self._output_scope.addItem(
                    record.label if record is not None else trans.t('label_target_missing'),
                    config.output_id)
                scope_index = self._output_scope.count() - 1
            self._output_scope.setCurrentIndex(scope_index)
            self._range_binding = (config.target, self.range_edit.text(),
                                   config.frame_ids, config.range)
            self.starting_value_spin.setValue(config.starting_value)
            self.interval_spin.setValue(config.interval)
            self.font_size_spin.setValue(config.font_size)
            self.x_location_spin.setValue(config.x_location)
            self.y_location_spin.setValue(config.y_location)
            self.transparent_bg_checkbox.setChecked(
                bool(config.transparent_bg))
            if self.extract_filename_time_checkbox is not None:
                self.extract_filename_time_checkbox.setChecked(
                    bool(getattr(config, "extract_time_from_filename", True))
                )
            self.font_family_combo.setCurrentFont(
                QFont(config.font_family or "Arial"))
            self._font_family_binding = config.font_family
            self.bg_color_value = tuple(config.bg_color)
            self.font_color_value = tuple(config.font_color)
            self._set_color_button_style(self.bg_color_button,
                                         *self._rgb(self.bg_color_value))
            self._set_color_button_style(self.font_color_button,
                                         *self._rgb(self.font_color_value))
        finally:
            for widget in widgets:
                if widget is not None:
                    widget.blockSignals(False)
            self._loading_editor = False
        for combo in (self.target_stack_combo, self._output_scope, self._range_mode,
                      self.font_family_combo):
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
        values = tuple(int(c) for c in bgr)[:3]
        while len(values) < 3:
            values += (0,)
        return values[2], values[1], values[0]

    def _current_target(self) -> str:
        if self.target_stack_combo is None:
            return "registered"
        data = self.target_stack_combo.currentData()
        if data is None:
            # A combo built without userData (legacy callers/tests) still has
            # the documented order: source, registered, output.
            index = max(0, self.target_stack_combo.currentIndex())
            data = ("input", "registered", "output")[
                min(index, 2)]
        return normalize_target(data)

    def _on_target_changed(self, *_args) -> None:
        if self._loading_editor:
            return
        previous_target = self._dialog_target
        self._dialog_target = self._current_target()
        self._dialog_frames = self._collect_frames(self._dialog_target)
        total = len(self._dialog_frames["images"])
        self._preview_total.setText(f"/ {total}")
        with QSignalBlocker(self._preview_index):
            self._preview_index.setMaximum(max(1, total))
            if previous_target != self._dialog_target:
                current = (getattr(self.window, "current_display_index", 0)
                           if self._dialog_target == "input" else
                           getattr(self.window, "current_result_index", 0)
                           if self._dialog_target == "registered" else 0)
                self._preview_index.setValue(max(1, min(total, current + 1)))
        self._preview_index.setEnabled(total > 0)
        for button in self._zoom_buttons.buttons():
            button.setEnabled(total > 0)
        context = self.target_stack_combo.currentText()
        if self._dialog_target == "output" and self._dialog_frames["names"]:
            context = f"{context}  ·  {self._dialog_frames['names'][0]}"
        self._set_preview_caption(self._preview_target, context)
        self._update_preview_hint()
        self._target_form.setRowVisible(
            self._output_scope, self._dialog_target == "output")
        self._range_form.setRowVisible(
            self.range_edit, self._range_mode.currentData() == "custom")
        self.range_edit.setEnabled(self._range_mode.currentData() == "custom")
        self._refresh_preview()

    def _collect_frames(self, target: str, output_id=None) -> dict:
        """Frames the preview may show for a target, with honest labels."""
        window = self.window
        names = list(getattr(window, "image_filenames", None) or [])
        if target == "input":
            images = list(getattr(window, "raw_images", None) or [])
            metadata = getattr(window, "linear_dng_metadata", None)
            return {"images": images, "names": names,
                    "metadata": [getattr(image, "linear_metadata", None) or metadata
                                 for image in images]}
        if target == "registered":
            images = list(getattr(window, "registration_results", None) or [])
            names = list(getattr(window, "registration_filenames", None) or names)
            record = self._selected_output()
            if record is not None and getattr(record, "kind", None) == "aligned":
                metadata = getattr(record, "linear_dng_metadata", None)
                if metadata is None:
                    metadata = getattr(getattr(record, "context", None),
                                       "linear_dng_metadata", None)
                if getattr(record, "annotations_baked", False):
                    metadata = None
            else:
                metadata = getattr(window, "linear_dng_metadata", None)
            if images:
                return {"images": images, "names": names,
                        "metadata": [metadata] * len(images)}
            return {"images": [], "names": names, "metadata": []}
        wanted = output_id
        if wanted is None:
            wanted = self._output_scope.currentData() if self._output_scope is not None else ""
        record = self._output_record(wanted)
        if record is not None and record.image is not None:
            # The record owns its pixels. Never fall back to the current stack
            # metadata here: an older output may have different calibration or
            # may already have been developed when it was baked.
            metadata = getattr(record, "linear_dng_metadata", None)
            if metadata is None:
                context = getattr(record, "context", None)
                metadata = getattr(context, "linear_dng_metadata", None)
            if getattr(record, "annotations_baked", False):
                metadata = None
            return {"images": [record.image], "names": [record.label],
                    "metadata": [metadata]}
        return {"images": [], "names": [], "metadata": []}

    def _preview_frame_index(self) -> int:
        value = int(round(float(self._preview_index.value())))
        return max(0, value - 1)

    def _step_preview(self, delta: int) -> None:
        total = max(1, int(self._preview_index.maximum()))
        current = int(round(float(self._preview_index.value())))
        self._preview_index.setValue(max(1, min(total, current + delta)))

    def _target_frame_count(self, target: str, output_id: str = "") -> int:
        wanted = normalize_target(target)
        if (
            self._dialog_frames
            and wanted == self._dialog_target
            and (wanted != "output" or not output_id or (
                self._output_scope is not None
                and (self._output_scope.currentData() or "") == output_id
            ))
        ):
            return len(self._dialog_frames.get("images", ()))
        window = self.window
        if wanted == "input":
            return len(getattr(window, "raw_images", None) or ())
        if wanted == "registered":
            return len(getattr(window, "registration_results", None) or ())
        wanted_oid = output_id
        if not wanted_oid and self._output_scope is not None:
            wanted_oid = self._output_scope.currentData() or ""
        record = self._output_record(wanted_oid)
        return 1 if (record is not None and record.image is not None) else 0

    def _dialog_config(self) -> dict:
        target = self._current_target()
        range_text = self.range_edit.text()
        if self._range_mode is not None and self._range_mode.currentData() == "all":
            range_text = ""
        parsed = parse_label_range(range_text, self._target_frame_count(target))
        bound_ids = None
        if target != "output" and not parsed.all_frames and parsed.valid:
            ids = self.frame_ids(target)
            bound_ids = [ids[i - 1] for i in parsed.frames if i <= len(ids)]
        binding = self._range_binding
        if binding and binding[:2] == (target, range_text):
            bound_ids = binding[2]
            # The editor displays all-frame ranges as an empty field and may
            # display frame IDs using current indices. Neither is an edit to
            # the saved range spelling while the binding remains unchanged.
            range_text = binding[3]
        return {
            "target": self._current_target(),
            "format": self.format_edit.text(),
            "starting_value": int(round(self.starting_value_spin.value())),
            "interval": int(round(self.interval_spin.value())),
            "x_location": int(round(self.x_location_spin.value())),
            "y_location": int(round(self.y_location_spin.value())),
            "font_size": int(round(self.font_size_spin.value())),
            "font_family": (self._font_family_binding if self._font_family_binding is not None
                            else self.font_family_combo.currentFont().family()),
            "text": "",
            "range": range_text,
            "transparent_bg": self.transparent_bg_checkbox.isChecked(),
            "extract_time_from_filename": (
                bool(self.extract_filename_time_checkbox.isChecked())
                if getattr(self, "extract_filename_time_checkbox", None) is not None
                else True
            ),
            "bg_color": self.bg_color_value,
            "font_color": self.font_color_value,
            "frame_ids": bound_ids,
            "output_id": (self._output_scope.currentData() or "")
                         if target == "output" and self._output_scope is not None else "",
        }

    def _range_error(self, config: dict) -> str:
        total = self._target_frame_count(config["target"], config.get("output_id", ""))
        parsed = parse_label_range(config["range"],
                                   None if config.get("frame_ids") is not None else total)
        if parsed.valid:
            return ""
        key = {
            "range_empty_part": 'label_range_err_empty',
            "range_not_a_number": 'label_range_err_number',
            "range_must_be_positive": 'label_range_err_positive',
            "range_out_of_bounds": 'label_range_err_bounds',
        }.get(parsed.error, 'label_range_err_number')
        return trans.t(key)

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
        if checked:
            self._labels_to_remove.discard(label.label_id)
        else:
            self._labels_to_remove.add(label.label_id)
        if self._editing_id:
            self._refresh_preview()
        elif item is self._dialog_list.currentItem():
            self._load_selected_label(self._dialog_list.currentRow())

    def _save_editor_to_draft(self) -> None:
        if self._draft is None or self._loading_editor or not self._editing_id:
            return
        label = self._draft.get(self._editing_id)
        if label is None:
            return
        config = self._dialog_config()
        if config == self._saved_editor_config:
            return
        self._saved_editor_config = config
        label.config.update_config(config)
        label.config.target_stack = 0 if label.target == "input" else 1
        item = self._dialog_list.currentItem()
        if item is not None and item.data(Qt.ItemDataRole.UserRole) == label.label_id:
            self._dialog_list.blockSignals(True)
            summary = self._label_summary(label)
            item.setText(summary)
            item.setToolTip(summary)
            self._dialog_list.blockSignals(False)

    def _applicable_indices(self, config, total):
        ids = config.get("frame_ids")
        if ids is not None and config["target"] != "output":
            id_set = set(ids)
            return [i for i, identity in enumerate(self.frame_ids(config["target"])[:total])
                    if identity in id_set]
        parsed = parse_label_range(config["range"], total)
        if not parsed.valid:
            return []
        if parsed.all_frames:
            return range(total)
        return [i for i in range(total) if parsed.matches(i)]

    @staticmethod
    def _draw_error_message(error):
        if error in ("font_unavailable", "font_missing_glyphs"):
            return trans.t('label_font_failed')
        if error == "label_outside_image":
            return trans.t('label_outside_image')
        return trans.t('msg_label_draw_failed_title')

    def _configuration_error(self, config, enabled=True) -> str:
        if not enabled:
            return ""
        error = self._range_error(config)
        if error:
            return error
        fmt = (config.get("format") or "").strip()
        fallback = (config.get("text") or "").strip()
        if not fmt and not fallback:
            return trans.t('label_preview_empty')
        frames = self._collect_frames(config["target"], config.get("output_id", ""))["images"]
        if not frames:
            return trans.t('label_preview_no_target')
        indices = self._applicable_indices(config, len(frames))
        if not indices:
            return trans.t('label_target_missing')
        from core.exif_macros import has_exif_macros
        needs_meta = has_exif_macros(fmt) or has_exif_macros(fallback)
        extract_fn = bool(config.get("extract_time_from_filename", True))
        adder = LabelAdder()
        adder.config.update_config(config)
        adder.config.range = ""
        any_text = False
        for index in indices:
            meta = (
                self._exif_meta_for(
                    config["target"],
                    index,
                    config.get("output_id") or None,
                    extract_time_from_filename=extract_fn,
                )
                if needs_meta
                else None
            )
            current_value = (
                int(round(float(config.get("starting_value", 1))))
                + index * int(round(float(config.get("interval", 1))))
            )
            if build_label_text(fmt, fallback, current_value, exif_meta=meta):
                any_text = True
            adder.add_label_to_image(frames[index], index, validate_only=True, exif_meta=meta)
            if adder.last_error:
                return self._draw_error_message(adder.last_error)
        if not any_text:
            return trans.t('label_preview_empty')
        return ""

    def _show_first_applicable(self) -> None:
        config = self._dialog_config()
        indices = self._applicable_indices(config, len(self._dialog_frames["images"]))
        if indices:
            self._preview_index.setValue(indices[0] + 1)

    def _size_new_label(self, shape) -> None:
        anchors = self._new_label_anchors.get(self._editing_id)
        if anchors is None:
            return
        height, width = shape[:2]
        size = default_annotation_font_size(width, height)
        if self.font_size_spin.value() != size:
            with QSignalBlocker(self.font_size_spin):
                self.font_size_spin.setValue(size)
        # Follow the target size only for coordinates still at their defaults.
        suggested = (min(20, width // 6), min(height, max(80, size + 8)))
        positions = []
        for spin, previous, value in zip((self.x_location_spin, self.y_location_spin),
                                         anchors, suggested):
            if spin.value() != previous:
                positions.append(None)
                continue
            if value != previous:
                with QSignalBlocker(spin):
                    spin.setValue(value)
            positions.append(value)
        self._new_label_anchors[self._editing_id] = tuple(positions)

    def _dialog_macro_tokens_available(
        self, target: str, output_id, extract_fn: bool, total: int
    ) -> frozenset[str]:
        """Memoized set of non-empty macro token names across all frames of ``target``."""
        wanted = normalize_target(target)
        key = (wanted, output_id or "", bool(extract_fn), int(total))
        cache = getattr(self, "_dialog_macro_cache", None)
        if cache is None:
            cache = {}
            self._dialog_macro_cache = cache
        cached = cache.get(key)
        if cached is not None:
            return cached

        from core.exif_macros import extract_exif_metadata, parse_filename_timestamp
        present: set[str] = set()
        if total <= 0:
            result = frozenset(present)
            cache[key] = result
            return result

        # Always check frame 0 (captures stack-level method/frames and frame-0 EXIF/filename).
        first_meta = self._exif_meta_for(wanted, 0, output_id, extract_time_from_filename=extract_fn)
        present.update(k for k, v in first_meta.items() if v)

        if wanted != "output" and total > 1:
            # 1. Scan filenames once via O(1) indexing (fast prefilter skips untimestamped stems).
            if extract_fn:
                fn_keys = {"date", "time", "time_ms", "datetime"}
                if not fn_keys.issubset(present):
                    for i in range(1, total):
                        fn = self._frame_filename_at(wanted, i, output_id)
                        if fn:
                            parsed = parse_filename_timestamp(fn)
                            if parsed:
                                present.update(k for k, v in parsed.items() if v)
                                if fn_keys.issubset(present):
                                    break

            # 2. Only inspect per-frame EXIF when non-empty EXIF blobs actually exist,
            # using the exact same per-frame addressing as live metadata.
            window = self.window
            record = self._selected_registered_record() if wanted == "registered" else None
            ctx = getattr(record, "context", None) if record is not None else None
            has_any_exif_source = bool(
                getattr(window, "image_source_exifs", None)
                or getattr(getattr(window, "image_loader", None), "source_exif", b"")
                or (getattr(ctx, "frame_exif", None) if ctx is not None else None)
                or (getattr(record, "frame_exif", None) if record is not None else None)
                or (getattr(record, "source_exif", b"") if record is not None else b"")
            )
            if has_any_exif_source:
                from utils.watermark import resolve_frame_exif_bytes
                wm_target = "source" if wanted == "input" else wanted
                seen_blobs: set[bytes] = set()
                for i in range(1, total):
                    raw = resolve_frame_exif_bytes(
                        window, target=wm_target, record=record, frame_index=i
                    )
                    if raw and raw not in seen_blobs:
                        seen_blobs.add(raw)
                        meta = extract_exif_metadata(raw, extract_time_from_filename=False)
                        present.update(k for k, v in meta.items() if v)

        result = frozenset(present)
        cache[key] = result
        return result

    def _refresh_preview(self, *_args) -> None:
        if self.preview is None or self._loading_editor or not self._editing_id:
            return
        images = self._dialog_frames.get("images", [])
        metadata = self._dialog_frames.get("metadata") or []
        index = self._preview_frame_index()
        frame = images[index] if 0 <= index < len(images) else None
        frame_metadata = metadata[index] if 0 <= index < len(metadata) else None
        if frame is not None:
            self._size_new_label(frame.shape)
        self._save_editor_to_draft()
        config = self._dialog_config()
        indices = self._applicable_indices(config, len(images))
        in_range = index in indices
        preview_config = dict(config)
        preview_config["range"] = "" if in_range else str(index + 2)
        label = self._draft.get(self._editing_id)
        preview_config["enabled"] = label.enabled
        preview_labels = self._preview_snapshot(
            label,
            config['target'],
            index,
            config.get('output_id') or None,
            in_range=in_range,
        )
        self.preview.set_preview(frame, preview_config, index,
                                 linear_dng_metadata=frame_metadata,
                                 labels=preview_labels, target=config['target'])
        self._update_preview_feedback(config, label, index, indices, images)

    def _preview_fit_changed(self) -> None:
        if self.preview is None or self._loading_editor or not self._editing_id:
            return
        label = self._draft.get(self._editing_id)
        config = self._dialog_config()
        images = self._dialog_frames.get("images", [])
        self._update_preview_feedback(config, label, self._preview_frame_index(),
                                      self._applicable_indices(config, len(images)), images)

    def _update_preview_feedback(self, config, label, index, indices, images) -> None:
        from core.exif_macros import has_exif_macros
        extract_fn = bool(config.get("extract_time_from_filename", True))
        output_id = config.get("output_id") or None
        exif_meta = self._exif_meta_for(
            config["target"],
            index,
            output_id,
            extract_time_from_filename=extract_fn,
        )
        if getattr(self, "macro_bar", None) is not None:
            self.macro_bar.update_sample_meta(exif_meta)
        if getattr(self, "filename_time_status_label", None) is not None:
            detected_str, _parsed = self._detected_filename_timestamp(
                config["target"], index, output_id
            )
            if detected_str:
                self.filename_time_status_label.setText(
                    trans.t("label_filename_time_detected").format(value=detected_str)
                )
            else:
                self.filename_time_status_label.setText(
                    trans.t("label_filename_time_not_found")
                )
        resolved_text = build_label_text(
            config["format"], "",
            config["starting_value"] + index * config["interval"],
            exif_meta=exif_meta,
        )
        if getattr(self, "macro_preview_label", None) is not None:
            if has_exif_macros(config["format"]):
                self.macro_preview_label.setText(
                    trans.t("exif_macro_preview_label").format(text=resolved_text or "—")
                )
                self.macro_preview_label.show()
            else:
                self.macro_preview_label.hide()

        has_any_text = bool(resolved_text)
        if not has_any_text and has_exif_macros(config["format"]) and indices:
            from core.exif_macros import _TOKEN_PATTERN
            referenced = set(_TOKEN_PATTERN.findall(config["format"]))
            if isinstance(indices, range) and len(indices) == len(images):
                available = self._dialog_macro_tokens_available(
                    config["target"], output_id, extract_fn, len(images)
                )
                has_any_text = bool(referenced & available)
            else:
                for other in indices:
                    if other == index:
                        continue
                    other_meta = self._exif_meta_for(
                        config["target"],
                        other,
                        output_id,
                        extract_time_from_filename=extract_fn,
                    )
                    if build_label_text(
                        config["format"], "",
                        config["starting_value"] + other * config["interval"],
                        exif_meta=other_meta,
                    ):
                        has_any_text = True
                        break

        error = self._range_error(config) if label.enabled else ""
        if error:
            self._details_toggle.setChecked(True)
        if not error and label.enabled:
            if not 0 <= index < len(images):
                error = trans.t('label_preview_no_target')
            elif not has_any_text:
                error = trans.t('label_preview_empty')
            elif index in indices and self.preview.draw_error():
                error = self._draw_error_message(self.preview.draw_error())
        self._range_status.setText(trans.t('label_range_matches').format(
            n=len(indices), total=len(images)))
        self._set_dialog_error(error)
        self._update_apply_button(label, error)
        self._preview_prev.setEnabled(index > 0)
        self._preview_next.setEnabled(index + 1 < len(images))
        self._first_applicable.setVisible(bool(indices) and index not in indices)
        if error:
            status = ""
        elif label.label_id in self._labels_to_remove:
            status = trans.t('label_preview_remove_on_apply')
        elif not label.enabled:
            status = trans.t('label_preview_disabled')
        elif index not in indices:
            status = trans.t('label_preview_outside_range')
        elif self.preview.substituted_font:
            status = trans.t('label_font_substituted').format(name=self.preview.substituted_font)
        else:
            status = trans.t('label_preview_hint').format(n=resolved_text)
        self._set_preview_caption(self.preview_status, status)

    def _update_apply_button(self, label: Label, error: str) -> None:
        # Existing entries that were not edited do not need to pass validation.
        original = self._labels.get(label.label_id) if error else None
        unchanged = original is not None and original.to_dict() == label.to_dict()
        self._ok_button.setEnabled(not error or unchanged)

    def _replace_labels(self, draft) -> bool:
        if draft.to_dict() == self._labels.to_dict():
            return True
        previous = self.export_state()
        window = self.window
        if hasattr(window, "push_label_undo"):
            window.push_label_undo(previous)
        self._labels = draft.copy()
        self._after_model_change()
        self._refresh_canvases()
        window.statusBar().showMessage(trans.t('msg_config_saved_text'), 6000)
        return True

    def _commit_dialog(self) -> bool:
        """Validate retained draft labels before applying edits and removals."""
        for spin in (self.starting_value_spin, self.interval_spin, self.font_size_spin,
                     self.x_location_spin, self.y_location_spin):
            if isinstance(spin, StepperSpinBox):
                spin.interpretText()
        self._save_editor_to_draft()
        retained = [label for label in self._draft if label.label_id not in self._labels_to_remove]
        for label in retained:
            original = self._labels.get(label.label_id)
            if original is not None and original.to_dict() == label.to_dict():
                continue
            error = self._configuration_error(vars(label.config), label.enabled)
            if error:
                self._reload_dialog_list(label.label_id)
                self._set_dialog_error(error)
                return False
        return self._replace_labels(LabelSet(retained))

    def _refresh_canvases(self) -> None:
        window = self.window
        if hasattr(window, "refresh_annotation_views"):
            window.refresh_annotation_views()
            return
        try:
            if getattr(window, "stack_images", None) \
                    and getattr(window, "current_display_index", -1) >= 0:
                window.update_source_view(window.current_display_index)
        except Exception:
            pass
        try:
            item = getattr(window, "output_list", None)
            item = item.currentItem() if item is not None else None
            if item is not None:
                window.output_manager.display_output_image_in_result_view(
                    item)
            elif getattr(window, "fusion_result", None) is not None:
                window.display_fusion_result()
        except Exception:
            pass

    # Legacy entry point: some tests (and older call sites) fill the form
    # widgets directly and then call this. It now commits one caption.
    def _apply_label_configuration(self) -> None:
        config = self._dialog_config()
        error = self._range_error(config)
        if error:
            show_warning_box(self.window,
                             trans.t('msg_label_draw_failed_title'), error)
            return
        label = Label(LabelConfig())
        label.config.update_config(config)
        label.config.target = config["target"]
        label.enabled = True
        draft = self._labels.copy()
        draft.add(label)
        self._replace_labels(draft)

    # ---- colour pickers ---------------------------------------------------
    def _sync_background_color_control(self) -> None:
        """Grey out the background swatch while the label is transparent.

        `draw_label` only reads `bg_color` when transparency is off, so an
        active swatch promised an effect it did not have. The stored colour
        stays untouched and becomes editable again when transparency is
        unchecked.
        """
        button = self.bg_color_button
        checkbox = self.transparent_bg_checkbox
        if button is None or checkbox is None:
            return
        transparent = bool(checkbox.isChecked())
        button.setEnabled(not transparent)
        if transparent:
            button.setToolTip(trans.t('label_transparent_bg'))
        else:
            red, green, blue = self._rgb(self.bg_color_value)
            button.setToolTip(f"RGB ({red}, {green}, {blue})")

    def choose_background_color(self) -> None:
        color = QColorDialog.getColor(parent=self.window)
        if color.isValid() and self.bg_color_button is not None:
            self.bg_color_value = (color.blue(), color.green(), color.red())
            self._set_color_button_style(self.bg_color_button,
                                         color.red(), color.green(),
                                         color.blue())
            self._refresh_preview()

    def choose_font_color(self) -> None:
        color = QColorDialog.getColor(parent=self.window)
        if color.isValid() and self.font_color_button is not None:
            self.font_color_value = (color.blue(), color.green(), color.red())
            self._set_color_button_style(self.font_color_button,
                                         color.red(), color.green(),
                                         color.blue())
            self._refresh_preview()

    def _set_color_button_style(self, button: QPushButton, red: int,
                                green: int, blue: int) -> None:
        brightness = (red * 299 + green * 587 + blue * 114) / 1000
        text_color = "black" if brightness > 150 else "white"
        button.setStyleSheet(
            f"QPushButton:enabled {{ background-color: rgb({red}, {green}, {blue}); "
            f"color: {text_color}; }}")
        button.setToolTip(f"RGB ({red}, {green}, {blue})")

    def _clear_dialog_state(self) -> None:
        preview = getattr(self, "preview", None)
        release = getattr(preview, "release_developed_cache", None)
        if callable(release):
            # The dialog is going away; do not keep a full 24+ MP display
            # frame alive through the controller reference.
            release()
        self._loading_editor = False
        self._editing_id = ""
        self._labels_to_remove: set[str] = set()
        self._saved_editor_config = None
        self._new_label_anchors = {}
        self._dialog_frames = {}
        self._dialog_macro_cache = {}
        self._dialog_target = ""
        self._range_mode = None
        self._output_scope = None
        self._range_binding = None
        self._font_family_binding = None
        self.target_stack_combo: Optional[QComboBox] = None
        self.format_edit: Optional[QLineEdit] = None
        self.macro_bar = None
        self.macro_preview_label = None
        self.extract_filename_time_checkbox: Optional[QCheckBox] = None
        self.filename_time_status_label: Optional[QLabel] = None
        self.use_filename_time_button: Optional[QPushButton] = None
        self.starting_value_spin: Optional[QSpinBox] = None
        self.interval_spin: Optional[QSpinBox] = None
        self.x_location_spin: Optional[QSpinBox] = None
        self.y_location_spin: Optional[QSpinBox] = None
        self.font_size_spin: Optional[QSpinBox] = None
        self.font_family_combo: Optional[QFontComboBox] = None
        self.range_edit: Optional[QLineEdit] = None
        self.transparent_bg_checkbox: Optional[QCheckBox] = None
        self.bg_color_button: Optional[QPushButton] = None
        self.font_color_button: Optional[QPushButton] = None
        self.bg_color_value = (0, 0, 0)
        self.font_color_value = (255, 255, 255)
        self.preview: Optional["object"] = None
        self.preview_status: Optional[QLabel] = None
        self._preview_target = None
        self._preview_hint = None
        self._native_preview_status = None
        self._zoom_buttons = None
        self._first_applicable = None
        self._delete_button = None
        self._details_toggle = None
        self._details = None
        self._form_host = None
        self._target_form = None
        self._range_form = None
        self._dialog_list = None
        self._dialog_error = None
        self._range_status = None
        self._ok_button = None
        self._draft = None
        self._preview_prev = None
        self._preview_next = None
        self._preview_index = None
        self._preview_total = None
