"""App, stack, algorithm, render, output, and project control command handlers."""
import math
import os
import sys

from PyQt6.QtCore import Qt, QTimer

from constants import (
    RESOURCE_PREFERENCE_DEFAULT,
    TILE_BLOCK_SIZE,
    TILE_OVERLAP,
    TILE_THRESHOLD,
    app_display_version,
)
from core.algorithms import (
    ALIGN_CROP_ALIGNMENT,
    CROP_ONLY_ALIGNMENT,
    STACK_CROP_ALIGNMENTS,
    desktop_registration_parameters,
    fusion_algorithms,
    get_fusion,
    get_registration,
    registration_algorithms,
    resolve_fusion_parameters,
)
from core.control.protocol import COMMANDS as _COMMANDS, ControlError, SCHEMA
from locales import trans
from ui.control._helpers import (
    _ControlCancelled,
    _DeferredResponse,
    _root_context,
    _boolean,
    _integer,
    _number,
    _path_list,
    _render_state,
    _spec_dict,
    _stack_info,
    _string,
    _view_state,
)
from utils.logging_setup import get_logger
from utils.output_sharpen import DEFAULT_SHARPEN_STRENGTH

_log = get_logger(__name__)


class _WorkflowHandlersMixin:
    """Command handlers for app, stack, method, alignment, render, output, and project."""

    def _cmd_ping(self, args):
        return {"pong": True, "version": app_display_version(), "schema": SCHEMA}

    def _cmd_app_info(self, args):
        import platform
        from importlib.util import find_spec
        from ui.algorithm_combo import desktop_fusion_lock_reason, fusion_label

        methods = []
        for spec in fusion_algorithms():
            reason = desktop_fusion_lock_reason(self.window, spec.id)
            methods.append({
                "id": spec.id, "label": fusion_label(spec), "category": spec.category,
                "experimental": spec.experimental, "legacy": spec.legacy,
                "available": not reason, "unavailable_reason": reason or None,
                "neural": spec.neural, "order_sensitive": spec.order_sensitive,
                "depth_map": spec.depth is not None, "weights": spec.weights,
                "parameters": [_spec_dict(p) for p in spec.parameters],
            })
        capabilities = {
            name: find_spec(pkg) is not None
            for name, pkg in (("torch", "torch"), ("heic", "pillow_heif"), ("raw", "rawpy"), ("dtcwt", "dtcwt"))
        }
        capabilities["pyqt"] = True
        try:
            from utils.platform_utils import cached_compute_gpu
            capabilities["gpu"] = cached_compute_gpu()
        except Exception:
            capabilities["gpu"] = None
        return {
            "version": app_display_version(), "pid": os.getpid(),
            "platform": platform.platform(), "python": sys.version.split()[0],
            "methods": methods,
            "registrations": [spec.id for spec in registration_algorithms()] + list(STACK_CROP_ALIGNMENTS),
            "capabilities": capabilities,
            "control": {"schema": SCHEMA, "socket": self.socket_name,
                        "token_required": True, "commands": list(_COMMANDS)},
        }

    def _cmd_app_state(self, args):
        window = self.window
        from utils.logging_setup import debug_enabled
        from ui.algorithm_combo import desktop_fusion_lock_reason, fusion_label
        method = window.current_fusion_method()
        alignment = (ALIGN_CROP_ALIGNMENT if getattr(window, 'is_align_crop_selected', lambda: False)()
                     else CROP_ONLY_ALIGNMENT if getattr(window, 'is_crop_only_selected', lambda: False)()
                     else window.current_alignment_method())
        return {
            "stack": _stack_info(window),
            "method": {"id": method,
                       "label": fusion_label(get_fusion(method)) if method != "none" else "none",
                       "unavailable_reason": desktop_fusion_lock_reason(window, method) or None,
                       "parameters": window.fusion_parameters_for(method)},
            "alignment": {"id": alignment, "parameters": window.registration_parameters_for(alignment)},
            "options": {
                "base_correct": bool(window.chk_base_correct.isChecked()),
                "exposure_match": bool(window.chk_exposure_match.isChecked()),
                "reverse_order": bool(getattr(window, "stack_reverse_order", False)),
                "sharpen_output": bool(getattr(window, "sharpen_output", False)),
                "sharpen_strength": getattr(window, "sharpen_strength", DEFAULT_SHARPEN_STRENGTH),
                "preview": self._default_render_preview,
                "thread_count": int(getattr(window, "thread_count", 0)),
                "use_gpu": bool(getattr(window, "use_gpu", False)),
                "tile_enabled": bool(getattr(window, "tile_enabled", True)),
                "tile_block_size": int(getattr(window, "tile_block_size", TILE_BLOCK_SIZE)),
                "tile_overlap": int(getattr(window, "tile_overlap", TILE_OVERLAP)),
                "tile_threshold": int(getattr(window, "tile_threshold", TILE_THRESHOLD)),
                "ai_batch_size": int(getattr(window, "ai_batch_size", 2)),
                "resource_preference": getattr(window, "resource_preference", RESOURCE_PREFERENCE_DEFAULT),
                "reg_downscale_width": int(getattr(window, "reg_downscale_width", 1024)),
                "storage_directory": getattr(window, "storage_directory", "") or "",
                "profile_performance": bool(getattr(window, "profile_performance", False)),
                "debug_logging": debug_enabled(),
            },
            "render": _render_state(window),
            "outputs": {"count": window.output_list.count(), "selected": window.output_list.currentRow()},
            "dialogs": self._dialog_list(),
            "view": _view_state(window),
            "context": _root_context(window),
        }

    def _cmd_app_quit(self, args):
        force = _boolean(args, "force", default=False)
        if force:
            self.window._force_quit = True
        QTimer.singleShot(100, self.window.close)
        return {"quitting": True, "force": force}

    def _cmd_stack_load(self, args):
        folder = _string(args, "folder", required=False)
        video = _string(args, "video", required=False)
        files = _path_list(args, "files")
        if not folder and not video and not files:
            raise ControlError("invalid_argument", "Provide folder, video or files")
        scale = _number(args, "scale", default=1.0)
        if not math.isfinite(scale) or scale <= 0:
            raise ControlError("invalid_argument", "scale must be positive")
        append = _boolean(args, "append", default=False)
        linear_raw = _boolean(args, "linear_raw", default=False)
        if linear_raw and video:
            raise ControlError("invalid_argument", "linear_raw requires a folder or files")
        manager = self.window.source_manager
        self._assert_not_busy(manager)
        kwargs = dict(scale=scale, append=append, on_error=_log.warning, non_interactive=True)
        if folder:
            load_id = manager._start_load_worker(folder=folder, linear_raw=linear_raw, **kwargs)
            source = folder
        elif video:
            load_id = manager._start_load_worker(video=video, **kwargs)
            source = video
        else:
            source = list(files)
            load_id = manager._start_load_worker(filepaths=source, linear_raw=linear_raw, **kwargs)
        return {"loading": True, "source": source, "load_id": load_id, "baseline_count": self._load_baseline}

    def _cmd_stack_frames(self, args):
        return {**_stack_info(self.window), "load": self._load_info()}

    def _cmd_stack_clear(self, args):
        self.window.source_manager.clear_image_stack()
        return {"cleared": True}

    def _cmd_stack_include(self, args):
        indices = args.get("indices")
        if not isinstance(indices, list) or not all(isinstance(i, int) and not isinstance(i, bool) for i in indices):
            raise ControlError("invalid_argument", "indices must be integers")
        include = _boolean(args, "include", default=True)
        window = self.window
        items = []
        for index in indices:
            if not 0 <= index < len(window.raw_images):
                raise ControlError("invalid_argument", f"Frame index out of range: {index}")
            item = window.file_list.item(index)
            if item is None:
                raise ControlError("not_found", f"No frame row at index {index}")
            items.append(item)
        state = Qt.CheckState.Checked if include else Qt.CheckState.Unchecked
        for item in items:
            blocked = window.file_list.blockSignals(True)
            try:
                item.setCheckState(state)
            finally:
                window.file_list.blockSignals(blocked)
            window.source_manager.on_item_changed(item)
        return _stack_info(window)

    def _cmd_method_set(self, args):
        return self._set_algorithm(args, fusion=True)

    def _cmd_method_parameters(self, args):
        method = _string(args, "id", required=False) or self.window.current_fusion_method()
        if method == "none":
            return {"id": "none", "parameters": {}, "specs": [], "depth": False}
        spec = get_fusion(method)
        return {
            "id": method, "parameters": self.window.fusion_parameters_for(method),
            "specs": [_spec_dict(p) for p in spec.parameters], "depth": spec.depth is not None,
        }

    def _cmd_align_set(self, args):
        return self._set_algorithm(args, fusion=False)

    def _validate_method_selection(self, method, args, *, fusion):
        from ui.algorithm_combo import desktop_alignment_lock_reason, desktop_fusion_lock_reason
        window = self.window
        if fusion:
            reason = desktop_fusion_lock_reason(window, method)
            if reason:
                raise ValueError(reason)
        else:
            if not getattr(window, '_restore_depth', 0) and (reason := desktop_alignment_lock_reason(window, method)):
                raise ValueError(reason)
            if method not in ('none', *STACK_CROP_ALIGNMENTS):
                get_registration(method)
        combo = window.combo_fusion if fusion else window.combo_align
        if combo.findData(method) < 0:
            raise ValueError(f"{'Fusion' if fusion else 'Registration'} method is not in the selector: {method}")
        if "parameters" not in args:
            return
        values = args["parameters"]
        if not isinstance(values, dict):
            raise ControlError("invalid_argument", "parameters must be an object")
        if not fusion and method in STACK_CROP_ALIGNMENTS:
            if values:
                raise ValueError("Crop-only mode has no registration parameters" if method == CROP_ONLY_ALIGNMENT
                                 else "Align-and-crop mode has no registration parameters")
            return
        if method == "none":
            if values:
                raise ValueError("Alignment-only output has no fusion parameters" if fusion
                                 else "Disabled registration has no parameters")
            return
        current = (window.fusion_parameters_for(method) if fusion else window.registration_parameters_for(method))
        resolver = resolve_fusion_parameters if fusion else desktop_registration_parameters
        resolver(method, {**current, **values})

    def _cmd_option_set(self, args):
        name = _string(args, "name")
        window = self.window
        boolean_options = {"base_correct", "exposure_match", "reverse_order", "use_gpu",
                           "sharpen_output", "tile_enabled", "preview", "profile_performance", "debug_logging"}
        integer_options = {"thread_count": 0, "tile_block_size": 64, "tile_overlap": 0,
                           "tile_threshold": 1, "ai_batch_size": 1, "reg_downscale_width": 64}
        if "value" not in args:
            raise ControlError("invalid_argument", "value is required")
        if name in boolean_options:
            value = _boolean(args, "value", required=True)
        elif name in integer_options:
            value = _integer(args, "value", required=True, minimum=integer_options[name])
        elif name == "sharpen_strength":
            window.set_sharpen_strength(args["value"])
            return {"name": name, "value": window.sharpen_strength}
        elif name == "resource_preference":
            value = _string(args, "value", choices=("balanced", "responsive", "maximum"))
        elif name == "storage_directory":
            value = "" if args["value"] is None else _string(args, "value", required=False)
            value = os.path.abspath(value) if value else ""
        else:
            raise ControlError("invalid_argument", f"Unknown option: {name}")

        if name in ("tile_block_size", "tile_overlap"):
            block = value if name == "tile_block_size" else window.tile_block_size
            overlap = value if name == "tile_overlap" else window.tile_overlap
            if overlap >= block:
                raise ControlError("invalid_argument", "tile_overlap must be less than tile_block_size")

        if name in ("base_correct", "exposure_match"):
            window.set_brightness_option(name, window.current_fusion_method(), value)
            window._sync_brightness_checkboxes()
            value = getattr(window, "chk_" + name).isChecked()
        elif name == "reverse_order":
            window.set_reverse_order(value)
            checkbox = getattr(window, "chk_reverse_order", None)
            if checkbox is not None:
                blocked = checkbox.blockSignals(True)
                checkbox.setChecked(value)
                checkbox.blockSignals(blocked)
            value = window.stack_reverse_order
        elif name == "sharpen_output":
            window.chk_sharpen_output.setChecked(value)
            return {"name": name, "value": window.sharpen_output}
        elif name == "use_gpu":
            window.set_use_gpu(value)
            value = window.use_gpu
        elif name == "preview":
            self._default_render_preview = value
            return {"name": name, "value": value}
        elif name == "storage_directory":
            from core.frame_storage import configure_storage_directory
            try:
                configure_storage_directory(value)
            except OSError as error:
                raise ControlError("invalid_argument", f"Temporary directory is not writable: {error}") from error
            window.storage_directory = value
        elif name == "debug_logging":
            from utils.logging_setup import set_log_level
            set_log_level("DEBUG" if value else "INFO")
        else:
            setattr(window, name, value)
            value = getattr(window, name)
        window.persist_settings()
        return {"name": name, "value": value}

    def _cmd_render_start(self, args):
        manager = self.window.render_manager
        worker = getattr(manager, "worker", None)
        if (worker is not None and worker.isRunning()) or getattr(manager, '_pending_storage', None) is not None:
            raise ControlError("busy", *self._RENDER_ERRORS["busy"][1:])
        align_crop = getattr(self.window, 'is_align_crop_selected', lambda: False)()
        crop_only = getattr(self.window, 'is_crop_only_selected', lambda: False)()
        stack_crop = crop_only or align_crop
        preview = _boolean(args, "preview", default=self._default_render_preview and not stack_crop)
        if stack_crop:
            if preview:
                raise ControlError("invalid_argument",
                                   "Align-and-crop mode requires a full render." if align_crop
                                   else "Crop-only mode requires a full render.")
            method, alignment = "none", (ALIGN_CROP_ALIGNMENT if align_crop else CROP_ONLY_ALIGNMENT)
        else:
            method, alignment = self.window.current_fusion_method(), self.window.current_alignment_method()
        if method == "none" and alignment == "none":
            raise ControlError("invalid_argument", "Select a fusion method or an alignment method first",
                               "method.set id=none renders the aligned stack only; with alignment 'none' there is nothing to do.")
        confirm = _boolean(args, "confirm", default=False)
        roi_mode = _string(args, "roi_mode", required=False)
        roi_choice = None
        if roi_mode is not None:
            if roi_mode not in ("crop", "paste"):
                raise ControlError("invalid_argument", "roi_mode must be 'crop' or 'paste'")
            roi_choice = {"mode": roi_mode, "base_index": _integer(args, "roi_base_index", default=0, minimum=0)}
        before = self._render_id
        try:
            status = manager.start_render(interactive=False, confirmed=confirm, preview=preview, roi_choice=roi_choice)
        except ValueError as error:
            raise ControlError("invalid_argument", str(error)) from error
        if status == 'preflight':
            def start(complete):
                def finished(final_status):
                    try:
                        complete(True, self._render_start_response(final_status, before, method, alignment, preview))
                    except ControlError as error:
                        complete(False, error)
                return manager.set_storage_completion(finished)
            return _DeferredResponse(start)
        return self._render_start_response(status, before, method, alignment, preview)

    def _render_start_response(self, status, before, method, alignment, preview):
        manager = self.window.render_manager
        storage = getattr(manager, "last_storage_assessment", None)
        if status == "started":
            if self._render_id == before:
                self._render_id += 1
            reply = {"started": True, "render_id": self._render_id,
                     "method": method, "alignment": alignment, "preview": preview}
            if storage is not None:
                reply["storage"] = storage
            return reply
        if status == "no_frames":
            if alignment in STACK_CROP_ALIGNMENTS:
                raise ControlError("invalid_argument", trans.t('center_crop_stack_empty'))
            raise ControlError("invalid_argument", "At least two usable frames are required",
                               "Load a stack or include more frames first.")
        if status in ("sensor_history_unsupported", "sensor_roi_unsupported", "roi_outside_image"):
            raise ControlError("invalid_argument", manager.last_error)
        if status == "cancelled":
            raise _ControlCancelled("The render was cancelled before it started", "Retry render.start.")
        if status in self._RENDER_ERRORS:
            code, message, hint = self._RENDER_ERRORS[status]
            details = {"storage": storage} if status in ("confirm_storage", "insufficient_storage") else None
            raise ControlError(code, message, hint, details=details)
        raise ControlError("internal", f"Render did not start ({status})")

    def _cmd_render_cancel(self, args):
        manager = self.window.render_manager
        cancel = getattr(manager, 'cancel_storage_preflight', None)
        if callable(cancel) and cancel():
            return {"cancelling": True, "render_id": self._render_id}
        context_worker = getattr(manager, 'context_worker', None)
        if context_worker is not None:
            context_worker.cancel()
            return {"cancelling": True, "render_id": self._render_id}
        worker = getattr(manager, "worker", None)
        if worker is None:
            return {"cancelling": False}
        cancel = getattr(worker, "cancel", None)
        if callable(cancel):
            cancel()
        else:
            interrupt = getattr(worker, "requestInterruption", None)
            if callable(interrupt):
                interrupt()
        worker.is_cancelled = True
        return {"cancelling": True, "render_id": self._render_id}

    def _cmd_render_state(self, args):
        return {**_render_state(self.window), "render_id": self._render_id}

    def _cmd_render_result(self, args):
        state = _render_state(self.window)
        result = dict(state.get("result") or {})
        image = getattr(self.window, "fusion_result", None)
        if image is not None:
            result.setdefault("shape", list(image.shape))
            result.setdefault("dtype", str(image.dtype))
        outputs = self._cmd_output_list({})
        row = self.window.output_list.currentRow()
        result["output"] = next((r for r in outputs["records"] if r["index"] == row), None)
        report = getattr(self.window.render_manager, "performance_report", None)
        if report:
            result["performance"] = report
        return result

    def _cmd_output_list(self, args):
        window = self.window
        manager = window.output_manager
        records = []
        for row in range(window.output_list.count()):
            item = window.output_list.item(row)
            record = manager.record_for_item(item)
            image = record.image if record is not None else None
            records.append({
                "index": row, "label": item.text() if item is not None else "",
                "kind": getattr(record, "kind", None),
                "exported": bool(getattr(record, "exported", False)),
                "retouchable": bool(getattr(record, "retouchable", False)),
                "export_path": getattr(record, "export_path", None),
                "shape": list(image.shape) if image is not None else None,
                "dtype": str(image.dtype) if image is not None else None,
            })
        return {"count": len(records), "selected": window.output_list.currentRow(), "records": records}

    def _cmd_output_select(self, args):
        index = _integer(args, "index", required=True, minimum=0)
        item = self._output_item(index)
        self.window.output_list.setCurrentItem(item)
        return {"selected": index, "label": item.text()}

    def _cmd_output_display(self, args):
        index = _integer(args, "index", required=True, minimum=0)
        self.window.output_list.setCurrentItem(self._output_item(index))
        self.window.output_manager.display_current_output_row(index)
        return {"displayed": True}

    def _cmd_output_export(self, args):
        from copy import deepcopy
        from dataclasses import replace
        path = _string(args, "path")
        window = self.window
        index = _integer(args, "index", required=False, default=window.output_list.currentRow(), minimum=0)
        item = self._output_item(index)
        manager = window.output_manager
        original = manager.record_for_item(item)
        if original is None:
            raise ControlError("not_found", "Output record is unavailable")
        record = replace(original, scale_bar_config=deepcopy(original.scale_bar_config))
        target = window.export_manager.normalize_export_path(path)
        labels = window.label_manager.snapshot()
        if getattr(original, "kind", None) == "aligned":
            written = manager._export_aligned_record(record, destination=os.path.dirname(target) or None,
                                                     labels_snapshot=labels)
            if not written:
                raise ControlError("internal", "The aligned stack was not written")
            manager._mark_record_exported(original, record.image, written, manager._annotation_state(record, labels))
            return {"path": written, "written": True, "index": index, "kind": "aligned"}
        if os.path.splitext(target)[1].lower() == '.dng':
            deferred = _DeferredResponse(lambda complete: manager.start_linear_dng_export(
                record, original, target, labels, completion=complete, show_progress=False))
            deferred.result = {"path": target, "written": True, "index": index}
            return deferred
        manager._write_record(record, target, labels)
        manager._mark_record_exported(original, record.image, target, manager._annotation_state(record, labels))
        return {"path": target, "written": True, "index": index}

    def _cmd_output_delete(self, args):
        index = _integer(args, "index", required=True, minimum=0)
        force = _boolean(args, "force", default=False)
        window = self.window
        item = self._output_item(index)
        manager = window.output_manager
        record = manager.record_for_item(item)
        if record is not None and record.protected and not force:
            raise ControlError("confirm_required", "The output is an unexported retouch/compare result",
                               "Export it first, or retry with force=true to discard it.")
        manager._remove_row(index)
        count = window.output_list.count()
        if count:
            current = window.output_list.currentRow()
            new_index = max(0, min(current - 1 if current > index else current, count - 1))
            window.output_list.setCurrentRow(new_index)
            manager.display_output_image_in_result_view(window.output_list.item(new_index))
        else:
            manager._sync_output_selection_after_removal(0)
        return {"deleted": True, "index": index}

    def _cmd_project_save(self, args):
        from utils.project_file import save_project
        window = self.window
        path = _string(args, "path") if "path" in args else getattr(window, "project_path", None)
        if not path:
            raise ControlError("invalid_argument", "No path given and no project open",
                               "Pass path=... or open a project first.")
        ok, error = save_project(window, path)
        if not ok:
            raise ControlError("invalid_argument", error or "Project was not saved")
        window.project_path = path
        window._clear_project_dirty()
        return {"saved": True, "path": path}

    def _cmd_project_open(self, args):
        from utils.project_file import apply_project, validate_project
        path = _string(args, "path")
        force = _boolean(args, "force", default=False)
        window = self.window
        if getattr(window, "_project_dirty", False) and not force:
            raise ControlError("confirm_required", "The open project has unsaved changes",
                               "Save it with project.save, or retry with force=true to discard the changes.")
        ok, error, state = validate_project(path)
        if not ok:
            raise ControlError("invalid_argument", error or "Project is invalid")
        if "retouch_session" in state:
            raise ControlError("unsupported", "Resumable retouch projects cannot be opened via the control channel",
                               "Open the retouch project interactively in the desktop UI.")
        self._assert_not_busy(window.source_manager)

        def loaded():
            window.project_path = path
            window._clear_project_dirty()
            window.add_recent_project(path)

        try:
            apply_project(window, state, on_loaded=loaded, on_error=_log.warning)
        except Exception as error:
            raise ControlError("invalid_argument", str(error)) from error
        return {"loading": True, "path": path, "load_id": self._load_id, "discarded_unsaved": bool(force)}
