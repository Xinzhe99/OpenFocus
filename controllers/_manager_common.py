"""Shared helpers for render and output controllers."""
from __future__ import annotations

import inspect
import os
from time import monotonic

import PyQt6.QtWidgets as QtWidgets

from ui.ui_utils import style_message_box


def refresh_wipe(window) -> None:
    """Refresh wipe comparison controls when wipe mode is active."""
    if getattr(window, "wipe_active", False) and hasattr(window, "refresh_wipe_controls"):
        window.refresh_wipe_controls()


def slice_by_indices(values, indices, expected_len: int) -> tuple:
    """Return elements at *indices* when *values* aligns with *expected_len*."""
    if len(values) != expected_len:
        return ()
    return tuple(values[i] for i in indices)


def merge_row_bands(bands, height: int) -> list[tuple[int, int]]:
    if not bands:
        return []
    clipped = sorted((max(0, int(y0)), min(height, int(y1))) for y0, y1 in bands if int(y1) > 0 and int(y0) < height and int(y1) > int(y0))
    if not clipped:
        return []
    merged = [clipped[0]]
    for y0, y1 in clipped[1:]:
        prev_y0, prev_y1 = merged[-1]
        if y0 <= prev_y1:
            merged[-1] = (prev_y0, max(prev_y1, y1))
        else:
            merged.append((y0, y1))
    return merged


def accepts_kwarg(fn, name: str) -> bool:
    return any(p.name == name or p.kind == inspect.Parameter.VAR_KEYWORD for p in inspect.signature(fn).parameters.values())


def exec_message_box(
    parent,
    icon,
    title: str,
    text: str,
    buttons: tuple[tuple[str, str, QtWidgets.QMessageBox.ButtonRole, str | None], ...],
    *,
    default_key: str | None = None,
    informative_text: str | None = None,
    checkbox_text: str | None = None,
) -> tuple[str | None, bool]:
    """Show a styled QMessageBox with tagged buttons and optional checkbox."""
    box = QtWidgets.QMessageBox(parent if isinstance(parent, QtWidgets.QWidget) else None)
    box.setIcon(icon)
    box.setWindowTitle(title)
    box.setText(text)
    if informative_text is not None:
        box.setInformativeText(informative_text)
    checkbox = None
    if checkbox_text is not None:
        checkbox = QtWidgets.QCheckBox(checkbox_text)
        box.setCheckBox(checkbox)
    button_map: dict[str, object] = {}
    for key, label, role, control_id in buttons:
        btn = box.addButton(label, role)
        if control_id is not None:
            btn.setProperty("controlId", control_id)
        button_map[key] = btn
    if default_key is not None and default_key in button_map:
        box.setDefaultButton(button_map[default_key])
    style_message_box(box)
    box.exec()
    clicked = box.clickedButton()
    clicked_key = next((key for key, btn in button_map.items() if btn is clicked), None)
    return clicked_key, bool(checkbox.isChecked()) if checkbox is not None else False


def develop_linear_fast(pixels, metadata, *, should_cancel=None):
    """Develop camera-linear pixels using up to 8 workers when supported."""
    from utils.linear_dng import develop_linear

    kwargs = {}
    try:
        sig_params = inspect.signature(develop_linear).parameters
    except (TypeError, ValueError):
        sig_params = {}
    if "workers" in sig_params:
        kwargs["workers"] = min(8, os.cpu_count() or 1)
    if should_cancel is not None and "should_cancel" in sig_params:
        kwargs["should_cancel"] = should_cancel
    return develop_linear(pixels, metadata, **kwargs)


def build_display_pixmap(window, image, *, icc_profile: bytes = b"", apply_icc: bool | None = None):
    """Convert a display image to QPixmap honoring UI ICC preview settings."""
    from ui.display_profiles import display_profile_for
    from ui.qt_image_utils import cv2_to_pixmap

    managed = bool(getattr(window, "enable_ui_icc_preview", True)) if apply_icc is None else bool(apply_icc)
    display_profile = display_profile_for(window) if managed else b""
    return cv2_to_pixmap(
        image,
        icc_profile=icc_profile,
        apply_icc=managed,
        display_profile=display_profile,
    )


def retire_qthread(worker, retiring_set: set) -> None:
    """Defer QThread deletion until finished so a running thread is never destroyed."""
    if worker is None:
        return
    dispose = getattr(worker, "deleteLater", None)
    if dispose is None:
        return
    if worker.isRunning():
        retiring_set.add(worker)

        def release():
            if worker in retiring_set:
                retiring_set.remove(worker)
                worker.deleteLater()

        worker.finished.connect(release)
        if not worker.isRunning():
            release()
    else:
        dispose()


def track_worker_completion(worker, active_set: set, on_finish) -> None:
    """Track *worker* in *active_set* and run *on_finish* before deleteLater()."""
    active_set.add(worker)

    def _done():
        active_set.discard(worker)
        try:
            on_finish()
        finally:
            worker.deleteLater()

    worker.finished.connect(_done)


def record_feature(
    feature: str,
    outcome: str,
    *,
    started_at: float | None = None,
    duration_ms: int | None = None,
    error_code=None,
    **kwargs,
) -> None:
    """Emit a GUI feature telemetry event with optional elapsed duration."""
    from utils.feature_telemetry import record_feature_event

    if duration_ms is None and started_at is not None:
        duration_ms = int(round((monotonic() - started_at) * 1000))
    record_feature_event(
        feature=feature,
        outcome=outcome,
        source="gui",
        duration_ms=duration_ms,
        error_code=error_code,
        **kwargs,
    )
