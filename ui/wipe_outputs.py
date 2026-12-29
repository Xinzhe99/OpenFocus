"""Wipe A/B output choices: either side can show any output, picked by name.

Each side has a dropdown whose first entry keeps the old behaviour (side A: a
source frame; side B: the output selected in the Output list), followed by
every output by name. A picked output is kept by its id, so it stays put when
renders are inserted or rows move. Functions take the main window.
"""
from __future__ import annotations

import os

from PyQt6.QtCore import QSignalBlocker, Qt

from locales import trans
from utils.logging_setup import get_logger

logger = get_logger(__name__)


def right_follows(window) -> bool:
    return window.combo_wipe_right.currentIndex() <= 0


def left_is_output(window) -> bool:
    return window.combo_wipe_left.currentIndex() > 0


def output_count(window) -> int:
    # A registration-only render fills registration_results, not fusion_results.
    return len(window.fusion_results) or len(window.registration_results)


def output_key(window, row: int):
    """Stable identity of an Output-list row, so a side keeps its output when rows move."""
    record = window.output_manager.record_for_row(row) if window.fusion_results else None
    output_id = getattr(record, "output_id", None)
    return output_id if output_id is not None else f"row:{row}"


def output_row(window, key) -> int:
    return next((row for row in range(output_count(window)) if output_key(window, row) == key), -1)


def right_row(window) -> int:
    return output_row(window, window.combo_wipe_right.currentData())


def left_row(window) -> int:
    return output_row(window, window.combo_wipe_left.currentData())


def right_shown_row(window) -> int:
    """Output-list row B shows. While B follows an aligned stack, _wipe_right_index() is a frame number instead."""
    if right_follows(window) and window.fusion_results:
        return window.output_list.currentRow()
    return window._wipe_right_index()


def output_name(window, row: int) -> str:
    item = window.output_list.item(row)
    return (item.text().strip() if item is not None else "") or trans.t("wipe_result_fmt").format(row + 1)


def sync_choices(window) -> None:
    """List every output by name after each dropdown's first entry; a side whose output is gone falls back."""
    entries = [(output_key(window, row), output_name(window, row)) for row in range(output_count(window))]
    _sync_choice(window.combo_wipe_right, entries, lambda combo: 0)
    right = output_key(window, right_shown_row(window))
    if _sync_choice(window.combo_wipe_left, entries,
                    lambda combo: next((i for i in range(1, combo.count()) if combo.itemData(i) != right), 0)):
        show_left_mode(window)


def _sync_choice(combo, entries, fallback) -> bool:
    if entries == [(combo.itemData(i), combo.itemText(i)) for i in range(1, combo.count())]:
        return False
    selected = combo.currentData() if combo.currentIndex() > 0 else None
    with QSignalBlocker(combo):
        while combo.count() > 1:
            combo.removeItem(1)
        for key, name in entries:
            combo.addItem(name, key)
            combo.setItemData(combo.count() - 1, name, Qt.ItemDataRole.ToolTipRole)
        index = combo.findData(selected) if selected is not None else 0
        combo.setCurrentIndex(index if index >= 0 else fallback(combo))
    return True


def show_left_mode(window) -> None:
    """Side A's follow box, frame slider and index label only apply to a source frame."""
    output = left_is_output(window)
    for widget in (window.chk_wipe_follow_left, window.slider_wipe_left, window.lbl_wipe_left_index):
        widget.setVisible(not output)


def on_left_changed(window, _index: int = 0) -> None:
    show_left_mode(window)
    window._setup_wipe_left_slider()
    if window.wipe_active:
        window._update_wipe_images()


def on_right_changed(window, _index: int = 0) -> None:
    if window.wipe_active:
        window._update_wipe_images()


def loaded_stack_frame(window, record):
    """The frame already read for a stack that is only stored as files, if any."""
    return getattr(window, "_wipe_stack_frames", {}).get(record.output_id, ("", None))[1]


def _stack_frame(window, record):
    """An aligned stack's current frame.

    A batch stack keeps file names instead of frames. Only the header is read here; the Wipe
    view decodes the pixels in its worker, as it does for other frames without a preview.
    """
    count = len(record.aligned_frames or record.aligned_names)
    if not count:
        return None
    index = max(0, min(window.current_result_index, count - 1))
    if record.aligned_frames:
        return record.aligned_frames[index]
    path = os.path.join(record.export_path, record.aligned_names[index])
    frames = getattr(window, "_wipe_stack_frames", None)
    if frames is None:
        frames = window._wipe_stack_frames = {}
    if frames.get(record.output_id, ("", None))[0] != path:
        from core.source_frames import scan_source
        try:
            frame = scan_source(path, header_only=True, page_index=0)[0]
        except Exception as exc:
            # Kept as unreadable until Wipe is reopened, so a refresh does not retry it every time.
            logger.warning("Wipe cannot read aligned frame %s: %s", path, exc)
            frame = None
        frames[record.output_id] = (path, frame)
    return loaded_stack_frame(window, record)


def right_unreadable(window, image) -> bool:
    return image is None and not right_follows(window)


def output_image(window, index: int):
    if window.fusion_results:
        record = window.output_manager.record_for_row(index)
        if record is not None and record.kind == "aligned":
            return _stack_frame(window, record)
        return window.fusion_results[index] if 0 <= index < len(window.fusion_results) else None
    return window.registration_results[index] if 0 <= index < len(window.registration_results) else None


def output_target(window, index: int) -> str:
    record = window.output_manager.record_for_row(index) if window.fusion_results else None
    return "registered" if not window.fusion_results or (record is not None and record.kind == "aligned") else "output"


def output_title(window, index: int) -> str:
    title, name = trans.t("wipe_result_fmt").format(index + 1), output_name(window, index)
    if not name or name == title:
        return title
    return f"{title}: {name if len(name) <= 40 else f'{name[:17]}…{name[-22:]}'}"


def right_title(window) -> str:
    if right_follows(window):
        if window._wipe_right_shows_registration():
            return trans.t("wipe_opt_registered")
        row = window._wipe_right_index()
        # A result that is not in the Output list (a preview) has no name to show.
        if not (0 <= row < len(window.fusion_results) and window.fusion_results[row] is window.fusion_result):
            return trans.t("wipe_opt_result")
    return output_title(window, window._wipe_right_index())


def update_output_images(window) -> None:
    """Side A shows an output: same-size outputs share B's geometry, so the divider and peek compare like pixels."""
    window._wipe_source_cache = None
    right_image = window._wipe_right_image()
    right_pix = window._wipe_pixmap("right", window._wipe_right_index(), right_image)
    right_entry = getattr(window, "_wipe_pix_cache", {}).get("right")
    right_native = right_entry[3] if right_pix is not None and right_entry is not None else None
    right_pyramid = right_entry[4] if right_pix is not None and right_entry is not None and len(right_entry) > 4 else None
    row = left_row(window)
    left_image = output_image(window, row)
    left_pix = window._wipe_pixmap("left", row, left_image, target=output_target(window, row))
    left_entry = getattr(window, "_wipe_pix_cache", {}).get("left")
    left_native = left_entry[3] if left_pix is not None and left_entry is not None else None
    left_pyramid = left_entry[4] if left_pix is not None and left_entry is not None and len(left_entry) > 4 else None
    independent = bool(left_image is not None and right_image is not None
                       and left_image.shape[:2] != right_image.shape[:2])
    unreadable = left_image is None or right_unreadable(window, right_image)
    notice = (trans.t("msg_display_registration_failed_text") if unreadable
              else trans.t("wipe_sizes_differ") if independent else "")
    window.wipe_widget.set_images(
        left_pix, right_pix, f"A: {output_title(window, row)}", f"B: {right_title(window)}",
        left_size=(left_image.shape[1], left_image.shape[0]) if left_image is not None else None,
        right_size=(right_image.shape[1], right_image.shape[0]) if right_image is not None else None,
        independent=independent, notice=notice,
        left_native=left_native, right_native=right_native,
        left_pyramid=left_pyramid, right_pyramid=right_pyramid,
    )
