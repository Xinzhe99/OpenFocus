"""Pure helper utilities shared by ExportManager without altering its public seams."""
from __future__ import annotations

import os


def _read_layered_exif(exif: bytes | str) -> bytes:
    if isinstance(exif, str):
        from core.image_loader import _read_exif_bytes

        return _read_exif_bytes(exif)
    return exif


class _SelectedFrameLabels:
    """Keep annotation lookups in the original stack order after filtering pixels."""

    def __init__(self, labels, source_indices):
        self.labels, self.source_indices = labels, source_indices

    def prepare_bgr_image(self, target, image, index):
        return self.labels.prepare_bgr_image(target, image, self.source_indices[index])


def _stack_checked_indices(window, frames, target, record=None):
    """Return frame positions in export order, or None for the entire stack."""
    excluded = getattr(window, "excluded_frames", ())
    if not excluded:
        return None
    if target != "registered":
        included = tuple(i for i in range(len(frames)) if i not in excluded)
        return included if len(included) != len(frames) else None

    frame_ids = getattr(window.label_manager, "frame_ids", None)
    if not callable(frame_ids):
        return None
    input_ids = frame_ids("input")
    registered_ids = getattr(record, "aligned_frame_ids", ())
    if len(registered_ids) != len(frames):
        registered_ids = frame_ids("registered")
    if len(input_ids) != len(window.raw_images) or len(registered_ids) != len(frames):
        return None
    excluded_ids = {input_ids[i] for i in excluded if 0 <= i < len(input_ids) and input_ids[i]}
    included = tuple(i for i, identity in enumerate(registered_ids) if identity not in excluded_ids)
    return included if len(included) != len(frames) else None


def _stack_frame_metadata(window, record, target, count):
    """Capture provenance in the same order as export pixels."""
    if record is not None:
        context = getattr(record, "context", None)
        exifs = getattr(context, "frame_exif", ()) or getattr(record, "frame_exif", ()) or ()
        profiles = getattr(record, "frame_icc_profiles", ()) or getattr(context, "frame_icc_profiles", ()) or ()
        source_exif = getattr(context, "source_exif", b"") or getattr(record, "source_exif", b"") or b""
        return tuple(exifs), tuple(profiles), source_exif

    indices = tuple(getattr(window, "registered_source_indices", ()) or ()) if target == "registered" else ()
    raw_count = len(getattr(window, "raw_images", ()) or ())

    def ordered(values):
        values = tuple(values or ())
        if len(indices) == count and len(values) == raw_count:
            return tuple(values[i] if 0 <= i < len(values) else b"" for i in indices)
        return values if len(values) == count else ()

    exifs = ordered(getattr(window, "image_source_exifs", ()))
    profiles = ordered(getattr(window, "image_icc_profiles", ()))
    return exifs, profiles, exifs[0] if exifs else b""


def _read_image_any(path: str):
    """Read an image from a Unicode path (cv2.imread cannot on Windows)."""
    import cv2
    import numpy as _np

    try:
        data = _np.fromfile(path, dtype=_np.uint8)
    except OSError:
        return None
    return cv2.imdecode(data, cv2.IMREAD_UNCHANGED) if data.size > 0 else None


def _finished_stack_frames(window, record, target, frames, metadata=None):
    """Frames that arrive with the RAW look, for files that hold plain sRGB pixels."""
    from core.raw_look import finish_frame, pixel_look
    if metadata is not None or getattr(record, "annotations_baked", False):
        return tuple(frames)
    profiles = _stack_frame_metadata(window, record, target, len(frames))[1]
    common = getattr(record, "icc_profile", b"") or b""
    return tuple(
        finish_frame(frame, pixel_look(frame, (profiles[i] if i < len(profiles) else b"") or common))
        for i, frame in enumerate(frames))


def _match_registered_record(window, current_record):
    """Resolve the aligned OutputRecord backing ``window.registration_results``."""
    reg_frames = getattr(window, "registration_results", None) or ()

    def _matches(rec) -> bool:
        if rec is None or getattr(rec, "kind", None) != "aligned":
            return False
        if not reg_frames:
            return True
        aligned = getattr(rec, "aligned_frames", None) or ()
        if aligned:
            return len(aligned) == len(reg_frames) and all(a is b for a, b in zip(aligned, reg_frames))
        export_dir = getattr(rec, "export_path", "") or ""
        aligned_names = getattr(rec, "aligned_names", None) or ()
        if export_dir and len(aligned_names) == len(reg_frames):
            norm_dir = os.path.normcase(os.path.abspath(export_dir))
            return all(
                (p := getattr(f, "path", "")) and os.path.normcase(os.path.abspath(os.path.dirname(p))) == norm_dir
                for f in reg_frames
            )
        image = getattr(rec, "image", None)
        return image is not None and not export_dir and len(reg_frames) == 1 and reg_frames[0] is image

    if _matches(current_record):
        return current_record
    if not reg_frames:
        return None
    om, ol = getattr(window, "output_manager", None), getattr(window, "output_list", None)
    if om is None or ol is None or not callable(getattr(ol, "count", None)) or not callable(getattr(om, "record_for_row", None)):
        return None
    for row in range(ol.count() - 1, -1, -1):
        if _matches(rec := om.record_for_row(row)):
            return rec
    return None
