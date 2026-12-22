"""Shared argument validation and state snapshot helpers for the desktop control server."""


from core.control.protocol import ControlError
from utils.logging_setup import get_logger

_log = get_logger(__name__)
MAX_MOUSE_STEPS = 1024
# Observe action dispatch without generating events for status polling or discovery.
_TELEMETRY_ACTIONS = frozenset({
    "stack.load", "stack.clear", "stack.include", "method.set", "align.set",
    "option.set", "render.start", "render.cancel", "output.select", "output.display",
    "output.export", "output.delete", "project.save", "project.open", "dialog.open",
    "dialog.close", "dialog.accept", "dialog.reject", "dialog.file", "dialog.color",
    "batch.cancel", "ui.trigger", "ui.click", "ui.set", "ui.mouse", "ui.key", "ui.type",
    "ui.menu",
})


class _DeferredResponse:
    def __init__(self, start):
        self.start = start
        self.request_id = '0'
        self.started = 0.0
        self.result = None
        self.record_telemetry = False


class _ControlCancelled(ControlError):
    def __init__(self, message, hint=None):
        super().__init__("internal", message, hint)


def _record_control_response(response, *, cancelled=False):
    from utils.feature_telemetry import classify_error_code, record_feature_event

    if response["ok"]:
        outcome, error_code = "success", None
    else:
        code = response["error"]["code"]
        error_code = "cancelled" if cancelled else classify_error_code(
            "io_error" if code == "insufficient_storage" else code)
        outcome = "cancelled" if error_code == "cancelled" else "failed"
    record_feature_event(feature="other", outcome=outcome, source="control",
                         error_code=error_code)


def _arg(args, key, required=False, default=None):
    value = args.get(key, default)
    if value is None and required:
        raise ControlError("invalid_argument", f"{key} is required")
    return value


def _string(args, key, required=True, default=None, choices=None):
    value = _arg(args, key, required, default)
    if value is None:
        return None
    if not isinstance(value, str) or (required and not value.strip()):
        raise ControlError("invalid_argument", f"{key} must be a non-empty string")
    if choices is not None and value not in choices:
        raise ControlError("invalid_argument", f"{key} must be one of {list(choices)}")
    return value


def _integer(args, key, required=False, default=None, minimum=None):
    value = _arg(args, key, required, default)
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)) or (isinstance(value, float) and not value.is_integer()):
        raise ControlError("invalid_argument", f"{key} must be an integer")
    value = int(value)
    if minimum is not None and value < minimum:
        raise ControlError("invalid_argument", f"{key} must be >= {minimum}")
    return value


def _number(args, key, required=False, default=None):
    value = _arg(args, key, required, default)
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ControlError("invalid_argument", f"{key} must be a number")
    return float(value)


def _boolean(args, key, required=False, default=None):
    value = _arg(args, key, required, default)
    if value is None:
        return None
    if not isinstance(value, bool):
        raise ControlError("invalid_argument", f"{key} must be a boolean")
    return value


def _path_list(args, key):
    value = args.get(key)
    if value is not None and (not isinstance(value, list) or not all(isinstance(item, str) and item for item in value)):
        raise ControlError("invalid_argument", f"{key} must be a list of paths")
    return value


def _dialog_candidate(widget):
    """A picker is answerable when it is visible or exec'ing modally."""
    return bool(widget.isVisible() or widget.isModal())


def _invoke(widget, method, *values):
    """Call a dialog slot without touching a SIP-restricted Python member."""
    from PyQt6.QtCore import Q_ARG, QMetaObject, Qt
    try:
        getattr(widget, method)(*values)
        return True
    except RuntimeError:
        pass
    if values:
        return QMetaObject.invokeMethod(widget, method, Qt.ConnectionType.DirectConnection, Q_ARG(str, values[0]))
    return QMetaObject.invokeMethod(widget, method, Qt.ConnectionType.DirectConnection)


def _spec_dict(spec):
    return {
        "key": spec.key, "label": spec.label_key, "default": spec.default,
        "minimum": spec.minimum, "maximum": spec.maximum, "step": spec.step,
        "decimals": spec.decimals, "choices": list(spec.choices),
    }


def _stack_info(window):
    images = list(getattr(window, "raw_images", None) or [])
    first = images[0] if images else None
    excluded = set(getattr(window, "excluded_frames", set()) or set())
    return {
        "count": len(images),
        "names": list(getattr(window, "image_filenames", None) or []),
        "included": [index for index in range(len(images)) if index not in excluded],
        "folder": getattr(window, "current_folder_path", "") or "",
        "scale": float(getattr(window, "current_scale_factor", 1.0) or 1.0),
        "shape": list(first.shape) if first is not None else None,
        "dtype": str(first.dtype) if first is not None else None,
    }


def _render_state(window):
    manager = getattr(window, "render_manager", None)
    worker = getattr(manager, "worker", None)
    worker_running = worker is not None and worker.isRunning()
    publishing = getattr(manager, 'context_worker', None) is not None
    error = getattr(manager, "last_error", None)
    last_state = getattr(manager, "last_state", None)
    active_render = worker_running or publishing or (worker is not None and last_state == 'running')
    busy = bool(active_render or getattr(manager, '_pending_storage', None) is not None)
    if busy or last_state == "running":
        state = "rendering"
    elif last_state in ("done", "cancelled", "discarded", "error"):
        state = last_state
    elif error:
        state = "error"
    elif getattr(manager, "last_result", None) is not None:
        state = "done"
    else:
        state = "idle"
    progress = getattr(manager, "_control_progress", None)
    ctx = getattr(manager, "_render_context", None) or {}
    return {
        "state": state, "busy": busy,
        "stage": getattr(manager, "_render_progress_stage", None) if active_render else None,
        "progress": {"done": int(progress[0]), "total": int(progress[1])} if progress else None,
        "method": ctx.get("algorithm") or window.current_fusion_method(),
        "preview": bool(ctx.get("preview")),
        "result": getattr(manager, "last_result", None),
        "error": error,
    }


def _view_state(window):
    source = getattr(window, "lbl_source_img", None)
    result = getattr(window, "lbl_result_img", None)
    slider = getattr(window, "stack_slider", None)
    source_index = getattr(window, "current_display_index", None)
    if source_index is None and slider is not None:
        source_index = slider.value()
    result_slider = getattr(window, "result_slider", None)
    view_stack = getattr(window, "view_stack", None)

    def zoom(widget):
        return float(getattr(widget, "_zoom_factor", 1.0) or 1.0)

    def roi(widget):
        getter = getattr(widget, "get_roi_rect", None)
        rect = getter() if callable(getter) else None
        return list(rect.getRect()) if rect is not None else None

    return {
        "source_index": int(source_index) if source_index is not None and source_index >= 0 else None,
        "result_index": int(result_slider.value()) if result_slider is not None else None,
        "source_zoom": zoom(source), "result_zoom": zoom(result),
        "result_page": int(view_stack.currentIndex()) if view_stack is not None else None,
        "wipe_active": bool(getattr(window, "wipe_active", False)),
        "roi_source": bool(getattr(source, "roi_mode", False)),
        "roi_result": bool(getattr(result, "roi_mode", False)),
        "roi_source_rect": roi(source), "roi_result_rect": roi(result),
    }


def _root_context(window):
    from ui.control_surface import root_context
    return root_context(window)
