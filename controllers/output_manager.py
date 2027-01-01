from collections import OrderedDict
from copy import copy as _copy_cfg, deepcopy
from dataclasses import dataclass, replace
import math
from math import isfinite
import os
import re
import threading
from time import monotonic
from typing import Any, Optional
import weakref

from PyQt6 import sip
from PyQt6.QtCore import QItemSelectionModel, QPoint, QSignalBlocker, Qt, QThread, pyqtSignal
from PyQt6.QtGui import QAction, QActionGroup, QIcon
from PyQt6.QtWidgets import QListWidgetItem, QMenu, QMessageBox, QProgressDialog

from controllers._manager_common import (
    accepts_kwarg, build_display_pixmap, develop_linear_fast as _develop_linear_fast, exec_message_box,
    merge_row_bands, record_feature, refresh_wipe, slice_by_indices, track_worker_completion,
)
from controllers.export_manager import _elapsed_ms, _window_unavailable, get_imwrite_params, image_write_error_text
from core.algorithms import ALIGN_CROP_ALIGNMENT, CROP_ONLY_ALIGNMENT, STACK_CROP_ALIGNMENTS, get_fusion, get_registration
from ui.display_profiles import display_profile_for
from core.raw_look import current_profiles, finish, preview_profile, shown_profile
from locales import trans
from ui.progress import show_waiting
from utils import settings_store
from ui.ui_utils import show_error_box, show_message_box, show_warning_box
from utils.export_paths import unique_path
from ui.file_dialogs import FileDialog
from ui.file_manager import select_in_file_manager
from ui.frame_pixels import PixelProgress, is_qobject_alive, preview_pixels as source_display_image, run_pixel_worker, safe_disconnect
from utils.image_utils import _Deferred, ImageWriteError, composite_transparent_for_display, imwrite_auto, srgb_icc_profile, thumbnail_bgr, to_display_uint8
from ui.qt_image_utils import cv2_to_pixmap
from utils.logging_setup import get_logger
from ui.output_share import (
    encode_jpeg_preview, file_urls_mime_data, jpeg_mime_data, notify_saved_path,
    report_export_cancelled, report_export_saved, set_clipboard_payload,
)
from utils.settings_store import (
    get_drag_export_format, get_last_dialog_dir, image_save_default, image_save_filter,
    remember_image_save, set_drag_export_format, set_last_dialog_dir,
)
from ui.ui_utils import style_message_box
from ui.unsaved_work import confirm_quit_without_export, note_exported, stack_edit_state

# Heavy stacks (numpy, cv2, PIL, rawpy) resolve on first attribute use so `import main` stays light.
cv2, np = _Deferred("cv2"), _Deferred("numpy")
_image_loader, _source_frames = _Deferred("core.image_loader"), _Deferred("core.source_frames")
_export_guards, scalebar, watermark = _Deferred("utils._export_guards"), _Deferred("utils.scalebar"), _Deferred("utils.watermark")

logger = get_logger(__name__)

ALIGNED_DIR_ROLE = int(Qt.ItemDataRole.UserRole) + 1
OUTPUT_RECORD_ROLE = int(Qt.ItemDataRole.UserRole) + 2
_OUTPUT_INSERTION_ROLE = int(Qt.ItemDataRole.UserRole) + 4

_ACTIVE_LINEAR_DNG_WORKERS = set()
_ACTIVE_STACK_THUMBNAIL_WORKERS = set()
_ACTIVE_REGISTRATION_PREVIEW_WORKERS = set()
_ACTIVE_REGISTRATION_REGION_WORKERS = set()
_REGISTRATION_PREVIEW_BYTES = 128 * 1024 * 1024


def _prepare_label_adder(label, labels, output_id, exif_meta_by_mode, *, y_offset: int = 0):
    from core.exif_macros import has_exif_macros
    from utils.validators import LabelAdder

    adder = LabelAdder()
    adder.config = _copy_cfg(label.config) if y_offset else label.config
    if y_offset:
        adder.config.y_location -= y_offset
    extract_fn = bool(getattr(adder.config, "extract_time_from_filename", True))
    exif_meta = exif_meta_by_mode.get(extract_fn) if isinstance(exif_meta_by_mode, dict) else exif_meta_by_mode
    if exif_meta is None and (has_exif_macros(adder.config.format) or has_exif_macros(adder.config.text)):
        exif_meta = labels._exif_meta_for("output", 0, output_id, extract_time_from_filename=extract_fn)
        if isinstance(exif_meta_by_mode, dict):
            exif_meta_by_mode[extract_fn] = exif_meta
    adder.exif_meta = exif_meta
    return adder, exif_meta_by_mode


def _annotation_row_bands(image_shape, record, labels, state, *, watermark_exif=None):
    height, width = int(image_shape[0]), int(image_shape[1])
    bands, label_entries = [], []
    shape_view = np.broadcast_to(np.zeros((1, 1, 3), dtype=np.uint8), (height, width, 3))

    if state.get("labels"):
        if not (hasattr(labels, "applicable_labels") and hasattr(labels, "_draw_for") and hasattr(labels, "_exif_meta_for")):
            return None, ()
        applicable = labels.applicable_labels("output", 0, output_id=record.output_id)
        if applicable:
            exif_meta_by_mode: dict[bool, dict] = {}
            for label in applicable:
                adder, exif_meta_by_mode = _prepare_label_adder(label, labels, record.output_id, exif_meta_by_mode)
                adder.add_label_to_image(shape_view, 0, validate_only=True)
                if adder.last_error:
                    raise ValueError(trans.t("msg_label_draw_failed_title") + ": " + adder.last_error)
                if adder.last_bounds is not None:
                    _dx, dy, _tw, th = adder.last_bounds
                    pad = 0 if adder.config.transparent_bg else max(3, max(1, int(round(float(adder.config.font_size)))) // 10)
                    by0, by1 = max(0, int(dy - pad - 2)), min(height, int(dy + th + pad + 2))
                    bands.append((by0, by1))
                    label_entries.append((by0, by1, label))

    if state.get("scale"):
        if not accepts_kwarg(scalebar.burn, "canvas_size"):
            return None, ()
        cfg = state["scale"]
        px_um = cfg.get("px_um")
        if not (px_um and np.isfinite(px_um) and px_um > 0):
            return None, ()
        info = {}
        layout = scalebar._scale_bar_layout(
            shape_view, px_um, cfg.get("position", "bottom-right"), cfg.get("font_family"),
            cfg.get("font_size", 0.0), cfg.get("font_bold", False), cfg.get("text_align", "auto"),
            cfg.get("custom_x"), cfg.get("custom_y"), info, None,
        )
        if layout is None:
            if info.get("too_small"):
                raise ValueError(trans.t("scalebar_too_small"))
            return None, ()
        (_f, _l, _fs, _lf, _tp, text_h, stroke_w, stroke, margin, _tk, _bp, _bx1, _bx2, bar_y1, bar_y2, _tx, text_y) = layout
        bands.append((min(bar_y1 - margin, bar_y1 - stroke, text_y - stroke_w - 4) - 4, max(bar_y2 + margin, bar_y2 + stroke, text_y + text_h + stroke_w + 4) + 4))

    if state.get("watermark"):
        if not accepts_kwarg(watermark.burn, "canvas_size"):
            return None, ()
        wm_cfg = watermark._resolve_config_with_macros(state["watermark"], watermark_exif, 1)
        base = watermark.plan(wm_cfg, width, height)
        fill, _ring, _actual, _sub = watermark._stamp(
            watermark.effective_text(wm_cfg), base.font_px, wm_cfg.font_family, wm_cfg.angle, max(1, int(round(base.font_px * 0.035)))
        )
        stamp_h = int(fill.shape[0])
        for _cx, cell_y in base.cells:
            top = int(math.floor(cell_y - stamp_h / 2.0 + 0.5))
            if top < height and top + stamp_h > 0:
                bands.append((top - 2, top + stamp_h + 2))

    return merge_row_bands(bands, height), label_entries


def _linear_dng_annotated_image(record, labels, state, should_cancel=None, *, watermark_exif=None):
    from core.registration import RegistrationCancelled
    from core.resource_policy import require_memory
    from utils.linear_dng import _RGB_TO_XYZ

    def check_cancel():
        if should_cancel is not None and should_cancel():
            raise RegistrationCancelled()

    image = _source_frames.resolve_frame(record.image)
    metadata = record.linear_dng_metadata
    if getattr(metadata, "profile_tags", None):
        raise ValueError(trans.t("linear_dng_complex_annotations"))
    check_cancel()

    if state.get("watermark") and watermark_exif is None:
        watermark_exif = watermark.context_exif_meta(None, target="output", record=record)
    height, width = image.shape[:2]
    bands, label_entries = _annotation_row_bands(image.shape, record, labels, state, watermark_exif=watermark_exif)
    matrix = np.asarray(metadata.color_matrix, dtype=np.float64) @ _RGB_TO_XYZ
    matrix /= matrix.sum(axis=1)[:, None]
    wb = 1.0 / np.asarray(metadata.as_shot_neutral, dtype=np.float64)
    wb /= wb.min()

    def apply_band_diff(result_buf, y0: int, y1: int, original_band: np.ndarray, painted_band: np.ndarray) -> None:
        for start in range(0, y1 - y0, 128):
            check_cancel()
            stop = min(start + 128, y1 - y0)
            changed = np.any(painted_band[start:stop] != original_band[start:stop], axis=2)
            if not np.any(changed):
                continue
            rgb = painted_band[start:stop][changed, ::-1].astype(np.float64) / 65535.0
            rgb = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
            camera = (rgb @ matrix.T) / wb
            if np.any(camera < -1e-7) or np.any(camera > 1.0 + 1e-7):
                raise ValueError(trans.t("linear_dng_gamut_error"))
            result_buf[y0 + start : y0 + stop][changed] = np.rint(np.clip(camera[:, ::-1], 0, 1) * 65535).astype(np.uint16)

    if bands is not None:
        if not bands:
            return image.copy()
        require_memory(image.nbytes * 2 + max(y1 - y0 for y0, y1 in bands) * width * 80)
        result, exif_meta_by_mode = image.copy(), {}
        for y0, y1 in bands:
            check_cancel()
            original = _develop_linear_fast(image[y0:y1], metadata, should_cancel=check_cancel)
            check_cancel()
            painted = original
            if state.get("labels") and label_entries:
                for lbl in (lbl for by0, by1, lbl in label_entries if by1 > y0 and by0 < y1):
                    adder, exif_meta_by_mode = _prepare_label_adder(lbl, labels, record.output_id, exif_meta_by_mode, y_offset=y0)
                    painted = adder.add_label_to_image(painted, 0)
                    if adder.last_error:
                        raise ValueError(trans.t("msg_label_draw_failed_title") + ": " + adder.last_error)
            if state.get("scale"):
                painted = scalebar.burn(painted, state["scale"], strict=True, canvas_size=(width, height), origin=(0, y0))
            if state.get("watermark"):
                painted = watermark.burn(
                    painted, state["watermark"], canvas_size=(width, height), origin=(0, y0),
                    exif_meta=watermark_exif, value=1, should_cancel=check_cancel,
                )
            apply_band_diff(result, y0, y1, original, painted)
        return result

    require_memory(image.nbytes * 4 + min(128, height) * width * 100)
    display = _develop_linear_fast(image, metadata, should_cancel=check_cancel)
    check_cancel()
    annotated = scalebar.burn(labels.prepare_bgr_image("output", display, 0, output_id=record.output_id), state["scale"], strict=True)
    if state.get("watermark"):
        annotated = watermark.burn(annotated, state["watermark"], exif_meta=watermark_exif, value=1, should_cancel=check_cancel)
    check_cancel()
    result = image.copy()
    apply_band_diff(result, 0, height, display, annotated)
    return result


class LinearDngExportWorker(QThread):
    completed = pyqtSignal(bool, str)

    def __init__(self, path, record, labels, annotation_state, *, px_size_um=None, exif=b"", watermark_exif=None):
        super().__init__()
        self.path, self.record, self.labels = path, record, labels
        self.annotation_state, self.px_size_um, self._cancelled = annotation_state, px_size_um, threading.Event()
        self.exif, self.watermark_exif = exif, watermark_exif

    def cancel(self):
        self._cancelled.set()

    def run(self):
        try:
            image = _source_frames.resolve_frame(self.record.image)
            if self.annotation_state.get("labels") or self.annotation_state.get("scale") or self.annotation_state.get("watermark"):
                try:
                    image = _linear_dng_annotated_image(
                        self.record, self.labels, self.annotation_state, self._cancelled.is_set, watermark_exif=self.watermark_exif,
                    )
                except Exception as exc:
                    raise ValueError(f"{trans.t('linear_dng_annotations')}: {exc}") from exc
            from utils.linear_dng import write_linear_dng

            write_linear_dng(self.path, image, self.record.linear_dng_metadata, should_cancel=self._cancelled.is_set, px_size_um=self.px_size_um, exif=self.exif)
        except Exception as exc:
            self.completed.emit(False, "" if self._cancelled.is_set() else str(exc))
        else:
            self.completed.emit(True, self.path)


def workspace_fusions(window):
    get_record = getattr(getattr(window, "output_manager", None), "record_for_row", None)
    output_list = getattr(window, "output_list", None)
    if not callable(get_record) or output_list is None:
        return
    for row in sorted(range(output_list.count()), reverse=True, key=lambda r: output_list.item(r).data(_OUTPUT_INSERTION_ROLE) or 0):
        record = get_record(row)
        if record is not None and record.kind in ("fusion", "compare") and record.context is not None and record.image is not None:
            yield record


def registration_tooltip_lines(details):
    if details is None:
        return []
    lines = []
    if details.reuse is not None:
        reuse = trans.t(f"output_registration_reuse_{details.reuse}")
        lines.append(reuse.format(device=details.applied_warp or "CPU") if details.reuse == "disk_plan" else reuse)
    device_key = "output_registration_original_device" if details.reuse else "output_registration_device"
    if not details.dispatch:
        return [*lines, trans.t(device_key).format(trans.t("output_registration_device_unknown"))]
    devices = {(s.estimation, s.warp) for s in details.dispatch}
    if len(devices) == 1:
        est, warp = next(iter(devices))
        lines.append(trans.t(device_key).format(est if est == warp else trans.t("output_registration_device_stages").format(estimation=est, warp=warp)))
    else:
        for stage in details.dispatch:
            lines.append(trans.t(device_key).format(f"{stage.method.upper()} — {trans.t('output_registration_device_stages').format(estimation=stage.estimation, warp=stage.warp)}"))
    for stage in details.dispatch:
        if stage.resize_accelerator:
            lines.append(trans.t("output_registration_resize_device").format(stage.resize_accelerator))
        if stage.resize_fallback:
            lines.append(trans.t("output_registration_resize_fallback"))
    return lines


def fusion_device_lines(details):
    if details is None or details.device is None:
        return []
    try:
        neural = get_fusion(details.algorithm).neural
    except ValueError:
        neural = False
    lines = [trans.t("info_inference_backend" if neural else "info_fusion_device").format(details.device)]
    if details.cpu_fallback:
        lines.append(trans.t("render_gpu_cpu_fallback"))
    lines.extend(details.fallback_reasons)
    return lines


def _fusion_tooltip_lines(record):
    context = record.context
    details = record.fusion_details or getattr(context, "fusion_details", None)
    lines = []
    if details is not None:
        width, height = details.input_size
        if details.tile_grid is None:
            lines.append(trans.t("output_fusion_whole").format(width=width, height=height))
        else:
            block, overlap, count = details.tile_grid
            lines.append(trans.t("output_fusion_tiled").format(width=width, height=height))
            lines.append(trans.t("output_fusion_grid").format(block=block, overlap=overlap, count=count))
            if details.tile_request is not None and details.tile_request != (block, overlap):
                lines.append(trans.t("output_fusion_tile_request").format(block=details.tile_request[0], overlap=details.tile_request[1]))
        method, params, options = details.algorithm, dict(details.parameters), dict(details.options)
    else:
        method = getattr(context, "algorithm", "unknown")
        options = getattr(context, "parameters", None) or {}
        params = options.get("fusion_parameters", options) or {}
    try:
        spec = get_fusion(method)
    except ValueError:
        spec = None
    if spec is not None and record.kind == "fusion":
        lines.insert(0, trans.t("info_fusion_method").format(trans.t(spec.label_key)))
    lines.extend(fusion_device_lines(details))
    parameters = []
    for parameter in spec.parameters if spec is not None else ():
        if parameter.key not in params:
            continue
        value = params[parameter.key]
        if parameter.choices:
            if value not in parameter.choices:
                continue
            if parameter.choice_labels:
                value = trans.t(parameter.choice_labels[parameter.choices.index(value)])
        elif not isinstance(value, (int, float)):
            continue
        parameters.append(f'{trans.t(parameter.label_key).rstrip(":： ")} {value}')
    if parameters:
        lines.append(trans.t("output_fusion_parameters").format(" · ".join(parameters)))

    flags = []
    for key, label in (
        ("exposure_match", "output_fusion_exposure"), ("base_frame", "output_fusion_base"),
        ("reverse_order", "output_fusion_reverse"), ("sharpen_output", "output_fusion_sharpen"),
        ("sensor_denoise", "sensor_denoise"), ("defect_mask", "sensor_mask"),
    ):
        value, text = options.get(key), None
        if key == "base_frame":
            if value in ("first", "last"):
                text = trans.t(f"output_fusion_base_{value}")
            else:
                value = False if value == "none" else options.get("base_correct")
        elif key == "reverse_order" and details is None and spec is not None and spec.sort_frames:
            order = options.get("sort_mode")
            value = order == "desc" if order in ("asc", "desc", "off") else options.get("stack_reverse_order")
        elif key == "defect_mask" and details is None and "defect_mask_path" in options:
            value = bool(options["defect_mask_path"])
        elif key == "sharpen_output" and value is True and isinstance(options.get("sharpen_strength"), int):
            text = f"{options['sharpen_strength']}%"
        if text is None and isinstance(value, bool):
            if key in ("sensor_denoise", "defect_mask") and not value:
                continue
            text = trans.t("output_fusion_on" if value else "output_fusion_off")
        if text is not None:
            flags.append(f"{trans.t(label)} {text}")
    if flags:
        lines.append(" · ".join(flags))
    if options.get("fusion_mask_frames", 0):
        lines.append(trans.t("fusion_mask_result_count").format(count=options["fusion_mask_frames"]))
    return lines


@dataclass
class OutputRecord:
    """Stable identity for one entry in the output history."""

    output_id: str
    image: Any
    label: str
    context: Any = None
    kind: str = "fusion"
    parent_id: Optional[str] = None
    stack_lineage: int = 0
    exported: bool = False
    exported_image: Any = None
    export_path: str = ""
    scale_bar_config: Optional[dict] = None
    scale_bar_initialized: bool = False
    annotations_baked: bool = False
    watermark_config: Optional[dict] = None
    watermark_initialized: bool = False
    watermark_baked: bool = False
    aligned_frames: tuple = ()
    aligned_names: tuple = ()
    aligned_frame_ids: tuple = ()
    aligned_shape: tuple = ()
    aligned_methods: tuple = ()
    tooltip_details: tuple = ()
    aligned_source_frames: tuple = ()
    aligned_source_indices: tuple = ()
    aligned_source_revision: int = 0
    exported_annotations: Optional[dict] = None
    annotations_changed: bool = False
    icc_profile: bytes = b""
    source_exif: bytes = b""
    frame_exif: tuple = ()
    frame_icc_profiles: tuple = ()
    linear_dng_metadata: Any = None
    source_paths: tuple = ()
    fusion_details: Any = None
    registration_details: Any = None
    source_output_names: tuple = ()
    source_output_ids: tuple = ()
    display_name: str = ""
    stack_edits: Optional[tuple] = None  # see ui.unsaved_work.stack_edit_state
    elapsed_seconds: Optional[float] = None

    @property
    def display_label(self) -> str:
        return self.display_name or self.label

    @property
    def defect_repair_report(self):
        return getattr(self.fusion_details or getattr(self.context, "fusion_details", None), "defect_repair", None)

    @classmethod
    def create(cls, image, label: str, *, context=None, kind: str = "fusion", parent_id: Optional[str] = None, exported: bool = False, fusion_details=None, registration_details=None):
        import uuid
        return cls(
            output_id=uuid.uuid4().hex, image=image, label=label, context=context, kind=kind,
            parent_id=parent_id, exported=exported,
            icc_profile=bytes(getattr(context, "icc_profile", b"") or b""),
            source_exif=bytes(getattr(context, "source_exif", b"") or b""),
            frame_exif=tuple(getattr(context, "frame_exif", ()) or ()),
            frame_icc_profiles=tuple(getattr(context, "frame_icc_profiles", ()) or ()),
            linear_dng_metadata=deepcopy(getattr(context, "linear_dng_metadata", None)),
            source_paths=tuple(getattr(context, "source_paths", ()) or ()),
            fusion_details=fusion_details, registration_details=registration_details,
        )

    @property
    def retouchable(self) -> bool:
        return self.context is not None and int(getattr(self.context, "source_count", 0)) > 0 and self.image is not None and not (self.image.ndim == 3 and self.image.shape[2] == 4)

    PROTECTED_KINDS = ("retouch", "compare")

    @property
    def protected(self) -> bool:
        return self.kind in self.PROTECTED_KINDS and (not self.exported or self.changed_since_export)

    @property
    def changed_since_export(self) -> bool:
        return bool(self.exported and (self.annotations_changed or (self.exported_image is not None and self.exported_image is not self.image)))

    def snapshot_for_export(self) -> "OutputRecord":
        return replace(self, scale_bar_config=deepcopy(self.scale_bar_config), watermark_config=deepcopy(self.watermark_config))


def _is_batch_record(record: Optional[OutputRecord]) -> bool:
    kind = getattr(record, "kind", None) if record is not None else None
    return kind == "batch" or bool(kind == "aligned" and getattr(record, "exported", False) and not getattr(record, "aligned_frames", ()) and getattr(record, "export_path", ""))


def _thumbnail_bgr(image, size: int):
    return thumbnail_bgr(source_display_image(image), size)


class OutputManager:
    """Encapsulates output panel interactions and state updates."""

    MAX_HISTORY = 20
    _RESULT_PREVIEW_MAX_EDGE = 1024

    def __init__(self, window: Any):
        self.window = window
        self.exported_stacks: set = set()
        self._output_insertions = self._registration_preview_generation = self._registration_preview_bytes = 0
        self.linear_dng_worker = self.linear_dng_progress = None
        self._stack_thumbnail_worker = self._registration_preview_worker = self._registration_preview_pending = None
        self._stack_thumbnail_queue, self._registration_previews, self._registration_prefetched = [], OrderedDict(), set()
        self._registration_region_worker = self._registration_region_key = self._result_region_target = None
        self._registration_region_pending, self._registration_region_connected = {}, False
        self._result_preview_cache = OrderedDict()
        self._share_preview_active, self._share_temp_dir, self._share_temp_cache = False, None, {}

    def _iter_rows(self):
        output_list = self.window.output_list
        for row in range(output_list.count()):
            item = output_list.item(row)
            yield row, item, self.record_for_item(item)

    def _connect_region_signals(self, view) -> None:
        if not getattr(self, "_registration_region_connected", False):
            view.sourceRegionRequested.connect(self._request_registration_region)
            view.sourceRegionsReleased.connect(self._release_registration_regions)
            if (slider := getattr(self.window, "result_slider", None)) is not None and hasattr(slider, "sliderReleased"):
                slider.sliderReleased.connect(self._finish_result_slider_drag)
            self._registration_region_connected = True

    @staticmethod
    def _record_icc_for_frame(record, index: int) -> bytes:
        if record is None:
            return b""
        frame_iccs = getattr(record, "frame_icc_profiles", ()) or ()
        return (frame_iccs[index] if 0 <= index < len(frame_iccs) else b"") or getattr(record, "icc_profile", b"") or b""

    def refresh_raw_profiles(self, settings) -> None:
        """Cropped RAW stacks read their photos anew, so they follow a change of the RAW settings."""
        window = self.window
        for _, item, record in self._iter_rows():
            if record is not None and record.aligned_frames and record.frame_icc_profiles:
                profiles = tuple(current_profiles(record.aligned_frames, record.frame_icc_profiles, settings))
                if profiles != tuple(record.frame_icc_profiles):
                    record.frame_icc_profiles, record.icc_profile = profiles, _image_loader.common_profile_values(profiles)
                    self._forget_registration_previews(record)
                    if window.fusion_result is None and item is window.output_list.currentItem():
                        self.show_registration_result(window.current_result_index)

    @staticmethod
    def _clear_result_panel(window) -> None:
        window.fusion_result = None
        if (lbl := getattr(window, "lbl_result_info", None)) is not None:
            lbl.setText("")
        if (bar := getattr(window, "result_control_bar", None)) is not None:
            bar.setVisible(False)

    def _bounded_result_preview(self, fusion_image, image, *, max_edge: int = _RESULT_PREVIEW_MAX_EDGE, preserve_depth: bool = False):
        h, w = image.shape[:2]
        if max(h, w) <= max_edge:
            return image
        cache = self.__dict__.setdefault("_result_preview_cache", OrderedDict())
        key = (id(fusion_image), image.shape, str(image.dtype), max_edge, preserve_depth)
        cached = cache.get(key)
        if cached is not None and cached[0] is fusion_image and cached[1] is image:
            cache.move_to_end(key)
            return cached[2]
        raw_ref = image
        if image.dtype not in (np.uint8, np.uint16, np.float32):
            image = to_display_uint8(image)
        step = max(1, max(h, w) // (max_edge * 2))
        if step > 1 and h >= step * 2 and w >= step * 2:
            sub_w, sub_h = w // step, h // step
            image = cv2.resize(image[: sub_h * step, : sub_w * step], (sub_w, sub_h), interpolation=cv2.INTER_AREA)
            h, w = image.shape[:2]
        factor = max_edge / float(max(h, w))
        preview = cv2.resize(image, (max(1, round(w * factor)), max(1, round(h * factor))), interpolation=cv2.INTER_AREA) if factor < 1.0 else image
        if not preserve_depth:
            if preview.dtype == np.uint16:
                preview = cv2.convertScaleAbs(preview, alpha=1.0 / 257.0).reshape(preview.shape)
            elif preview.dtype.kind == "f":
                preview = to_display_uint8(preview)
        cache[key] = (fusion_image, raw_ref, preview)
        cache.move_to_end(key)
        while len(cache) > self.MAX_HISTORY:
            cache.popitem(last=False)
        return preview

    def _evict_result_preview(self, image) -> None:
        cache = getattr(self, "_result_preview_cache", None)
        if not cache or image is None:
            return
        target_id = id(image)
        for key in [k for k in cache if k[0] == target_id]:
            cache.pop(key, None)

    def _queue_stack_thumbnail(self, record, source) -> None:
        cap = max(self.MAX_HISTORY, self.window.output_list.count())
        self._stack_thumbnail_queue = (self._stack_thumbnail_queue + [(record.output_id, source, record.linear_dng_metadata)])[-cap:]
        if self._stack_thumbnail_worker is None:
            self._start_stack_thumbnail()

    def _start_stack_thumbnail(self) -> None:
        if _window_unavailable(self.window):
            self._stack_thumbnail_queue.clear()
            return
        while self._stack_thumbnail_queue:
            output_id, source, metadata = self._stack_thumbnail_queue.pop(0)
            if not any(rec is not None and rec.output_id == output_id for _r, _it, rec in self._iter_rows()):
                continue
            from ui.source_preview_workers import StackThumbnailWorker

            worker = self._stack_thumbnail_worker = StackThumbnailWorker(source, metadata)

            def complete():
                self._stack_thumbnail_worker = None
                if not _window_unavailable(self.window):
                    for row, item, record in self._iter_rows():
                        if record is not None and record.output_id == output_id:
                            if not record.aligned_shape and worker.shape:
                                record.aligned_shape = worker.shape
                                self._refresh_output_tooltip(row)
                            self.window.output_list.set_aligned_stack_icon(item, worker.thumbnail)
                            break
                self._start_stack_thumbnail()

            track_worker_completion(worker, _ACTIVE_STACK_THUMBNAIL_WORKERS, complete)
            worker.start()
            return

    def cancel_stack_thumbnails(self) -> bool:
        self._stack_thumbnail_queue.clear()
        worker = self._stack_thumbnail_worker
        if worker is None:
            return False
        worker.cancel()
        return worker.isRunning()

    def update_output_count(self) -> None:
        self.window.output_label.setText(trans.t("label_output").format(self.window.output_list.count()))

    def record_for_item(self, item) -> Optional[OutputRecord]:
        record = item.data(OUTPUT_RECORD_ROLE) if item is not None else None
        return record if isinstance(record, OutputRecord) else None

    def record_for_row(self, row: int) -> Optional[OutputRecord]:
        return None if row < 0 else self.record_for_item(self.window.output_list.item(row))

    def record_for_image(self, image) -> Optional[OutputRecord]:
        return next((rec for _r, _it, rec in self._iter_rows() if rec is not None and rec.image is image), None)

    def apply_output_name(self, item) -> None:
        record = self.record_for_item(item)
        if record is None:
            return
        name = "" if item.text().strip() == record.label else item.text().strip()
        if name == record.display_name and item.text() == record.display_label:
            return
        record.display_name = name
        with QSignalBlocker(self.window.output_list):
            item.setText(record.display_label)
            self._refresh_output_tooltip(self.window.output_list.row(item))
        refresh_wipe(self.window)  # its lists and titles show output names

    def move_output_rows(self, first: int, last: int, destination: int) -> None:
        results, count = self.window.fusion_results, last - first + 1
        start = destination if destination < first else destination - count
        moved = results[first : last + 1]
        del results[first : last + 1]
        results[start:start] = moved

    def refresh_reordered_output_comparison(self) -> None:
        refresh_wipe(self.window)

    def mark_exported(self, row: Optional[int] = None, path: str = "") -> None:
        record = self.record_for_row(self.window.output_list.currentRow() if row is None else row)
        if record is not None:
            self._mark_record_exported(record, record.image, path or record.export_path)

    def mark_selected_exported(self, path: str = "") -> None:
        row = self.window.output_list.currentRow()
        self.mark_exported(row if row >= 0 else 0, path=path)

    def _refresh_output_tooltip(self, row: int) -> None:
        item, record = (self.window.output_list.item(row), self.record_for_row(row)) if row >= 0 else (None, None)
        if item is None or record is None:
            return
        lines = [item.text()]
        if record.kind == "aligned":
            stack_info = trans.t("output_aligned_stack").format(n=len(record.aligned_frames) or len(record.aligned_names))
            if stack_info not in lines:
                lines.append(stack_info)
            if record.aligned_shape:
                lines.append(trans.t("status_res_fmt").format(record.aligned_shape[1], record.aligned_shape[0]))
            if record.aligned_methods:
                names = []
                for m in record.aligned_methods:
                    if m == CROP_ONLY_ALIGNMENT:
                        names.append(trans.t("action_center_crop_stack"))
                    elif m == ALIGN_CROP_ALIGNMENT:
                        names.append(trans.t("action_align_crop_stack"))
                    else:
                        try:
                            names.append(trans.t(get_registration(m).label_key))
                        except ValueError:
                            names.append(str(m))
                lines.append(trans.t("info_align_method").format(" → ".join(names)))
        elif record.image is not None:
            lines.append(trans.t("status_res_fmt").format(record.image.shape[1], record.image.shape[0]))
        lines.extend(line for line in record.tooltip_details if line not in lines)
        if record.source_output_names:
            lineage = trans.t("stack_outputs_lineage").format(sources=", ".join(record.source_output_names))
            if lineage not in lines:
                lines.append(lineage)
        details = record.registration_details or getattr(record.context, "registration_details", None)
        lines.extend(line for line in registration_tooltip_lines(details) if line not in lines)
        if record.kind in ("fusion", "compare"):
            lines.extend(line for line in _fusion_tooltip_lines(record) if line not in lines)
        report = record.defect_repair_report
        fusion = record.fusion_details or getattr(record.context, "fusion_details", None)
        options = dict(fusion.options) if fusion is not None else {}
        enabled = options.get("auto_defect_repair", (getattr(record.context, "parameters", None) or {}).get("auto_defect_repair"))
        if report is not None or isinstance(enabled, bool):
            state = trans.t("output_fusion_on" if report is not None or enabled else "output_fusion_off")
            if report is not None:
                state = trans.t("output_defect_repair_count").format(state=state, count=report.count)
            lines.append(f"{trans.t('chk_auto_defect_repair')} {state}")
        if record.export_path:
            lines.append(record.export_path)
        if not record.exported:
            lines.append(trans.t("retouch_unexported"))
        elif record.changed_since_export:
            lines.append(trans.t("msg_export_after_change"))
        if getattr(record, "watermark_baked", False):
            lines.append(trans.t("watermark_baked_notice"))
        if lines:
            item.setToolTip("\n".join(lines))

    def _annotation_state(self, record, labels=None):
        target = "registered" if record.kind == "aligned" else "output"
        if record.annotations_baked:
            applicable, scale_cfg = [], None
        else:
            labels, applicable = labels or getattr(self.window, "label_manager", None), []
            if labels is not None:
                if target == "registered":
                    frames, frame_ids = record.aligned_frames or record.aligned_names, tuple(record.aligned_frame_ids or ())
                    if len(frame_ids) != len(frames) and any(lbl.enabled and lbl.target == "registered" and lbl.config.frame_ids is not None for lbl in labels.labels):
                        raise ValueError("Aligned output is missing frame identities")
                    labels = labels.snapshot(frame_ids_override={"registered": frame_ids})
                    selected = {id(lbl) for idx in range(len(frames)) for lbl in labels.applicable_labels("registered", idx)}
                    selected_labels = [lbl for lbl in labels.labels if id(lbl) in selected]
                else:
                    selected_labels = labels.applicable_labels("output", 0, output_id=record.output_id)
                for label in selected_labels:
                    data = label.to_dict()
                    for key in ("label_id", "target_stack", "output_id"):
                        data.pop(key, None)
                    applicable.append(data)
            scale_cfg = scalebar.export_cfg(self.window, target=target, record=record)
        return deepcopy({"labels": applicable, "scale": scale_cfg, "watermark": watermark.export_cfg(self.window, target=target, record=record)})

    def refresh_annotation_export_state(self):
        for row, _item, record in self._iter_rows():
            if record is not None:
                if record.exported_annotations is not None:
                    try:
                        record.annotations_changed = record.exported_annotations != self._annotation_state(record)
                    except ValueError:
                        record.annotations_changed = True
                else:
                    record.annotations_changed = False
                self._refresh_output_tooltip(row)

    def protected_records(self) -> list[OutputRecord]:
        return [rec for _r, _it, rec in self._iter_rows() if rec is not None and rec.protected]

    def _insert_output(self, image, label: str, record: Optional[OutputRecord], tooltip: str = "", trim: bool = True, select: bool = True) -> QListWidgetItem:
        window = self.window
        window.fusion_results.insert(0, image)
        if record is not None:
            if record.kind in ("fusion", "aligned") and record.stack_lineage:
                record.stack_edits = stack_edit_state(window)
            record.label, target = label, "registered" if record.kind == "aligned" else "output"
            if not record.scale_bar_initialized:
                cfg = scalebar.export_cfg(window, target=target, record=record)
                record.scale_bar_config, record.scale_bar_initialized = (dict(cfg) if cfg else None), True
            if not record.watermark_initialized:
                current = record.context is None or record.kind == "aligned" or watermark.record_belongs_to_current_stack(window, record)
                cfg = None if record.watermark_baked or record.kind == "batch" or not current else watermark.export_cfg(window, target=target)
                record.watermark_config, record.watermark_initialized = (dict(cfg) if cfg else None), True
        item = QListWidgetItem(record.display_label if record is not None else label)
        self._output_insertions += 1
        item.setData(_OUTPUT_INSERTION_ROLE, self._output_insertions)
        if record is not None:
            item.setData(OUTPUT_RECORD_ROLE, record)
            item.setFlags(item.flags() | Qt.ItemFlag.ItemIsEditable)
        if tooltip:
            item.setToolTip(tooltip)
        if image is not None:
            try:
                preserve_depth = bool(record is not None and record.linear_dng_metadata is not None and not getattr(image, "preview_is_display", False))
                raw_thumb = source_display_image(image)
                thumbnail = raw_thumb if (not preserve_depth and record is not None and record.kind == "batch") else self._bounded_result_preview(image, raw_thumb, preserve_depth=preserve_depth)
                if preserve_depth and record is not None and record.linear_dng_metadata is not None:
                    from utils.linear_dng import develop_linear

                    h, w = thumbnail.shape[:2]
                    factor = min(1.0, 40 / max(h, w))
                    if factor < 1:
                        thumbnail = cv2.resize(thumbnail, (max(1, int(w * factor)), max(1, int(h * factor))), interpolation=cv2.INTER_AREA)
                    thumbnail = develop_linear(thumbnail, record.linear_dng_metadata)
                elif record is not None and record.kind != "batch":
                    thumbnail, _ = finish(thumbnail, preview_profile(image, self._record_icc_for_frame(record, 0)))
                item.setIcon(QIcon(cv2_to_pixmap(_thumbnail_bgr(thumbnail, 40))))
            except Exception as exc:
                logger.debug("Skipping linear thumbnail develop: %s", exc)
        window.output_list.insertItem(0, item)
        self._refresh_output_tooltip(0)
        if select:
            window.output_list.clearSelection()
            window.output_list.setCurrentRow(0)
        if trim:
            self._trim_history()
        if select:
            self.update_output_count()
            if callable(sync := getattr(window, "_sync_watermark_actions", None)):
                sync()
        return item

    def _finish_bulk_output_insert(self, display_first: bool = False) -> None:
        window = self.window
        with QSignalBlocker(window.output_list):
            window.output_list.clearSelection()
            window.output_list.setCurrentRow(0)
        self.update_output_count()
        if callable(sync := getattr(window, "_sync_watermark_actions", None)):
            sync()
        if display_first and window.fusion_results:
            self.display_specific_fusion_result(window.fusion_results[0])

    def _remove_row(self, row: int) -> None:
        window = self.window
        if not 0 <= row < window.output_list.count():
            return
        record = self.record_for_row(row)
        if record is not None:
            self._forget_registration_previews(record)
            self._evict_result_preview(record.image)
        window.output_list.takeItem(row)
        if 0 <= row < len(window.fusion_results):
            self._evict_result_preview(window.fusion_results.pop(row))
        self.update_output_count()

    def _trim_history(self) -> None:
        window = self.window
        while True:
            history_rows = [row for row in range(window.output_list.count()) if not _is_batch_record(self.record_for_row(row))]
            over_count = len(history_rows) > self.MAX_HISTORY
            over_ram = len(history_rows) > 1 and _export_guards.output_history_over_budget(window.fusion_results)
            if not over_count and not over_ram:
                break
            eligible = history_rows if over_count else history_rows[1:]
            candidates = (row for row in reversed(eligible) if (rec := self.record_for_row(row)) is None or not rec.protected)
            row = min(candidates, default=-1, key=lambda i: window.output_list.item(i).data(_OUTPUT_INSERTION_ROLE) or 0)
            if row == -1:
                break
            self._remove_row(row)

    def update_output_list_for_fusion(
        self, label: str, *, context=None, linear_dng_metadata=None, source_paths=(),
        fusion_details=None, registration_details=None, source_output_names=(), source_output_ids=(), detached_source=False,
    ) -> Optional[OutputRecord]:
        window, image, record = self.window, None, None
        if window.fusion_result is not None:
            image = window.fusion_result
            record = OutputRecord.create(image, label, context=context, kind="fusion", fusion_details=fusion_details, registration_details=registration_details)
            if not detached_source:
                record.stack_lineage = watermark.stack_lineage(window)
            if linear_dng_metadata is not None:
                record.linear_dng_metadata = deepcopy(linear_dng_metadata)
            if source_paths:
                record.source_paths = tuple(source_paths)
            if source_output_names:
                record.source_output_names = tuple(str(name) for name in source_output_names)
            if source_output_ids:
                record.source_output_ids = tuple(str(oid) for oid in source_output_ids)
        self._insert_output(image, label, record)
        return record

    def add_batch_outputs(self, paths, watermark_baked: bool = False) -> int:
        window, valid_paths = self.window, []
        for path in paths:
            try:
                if os.path.isfile(path):
                    valid_paths.append(path)
            except OSError: continue
        if not valid_paths: return 0
        from ui.frame_pixels import scan_sources_cancellable

        scanned, cancelled = scan_sources_cancellable(
            window, trans.t("msg_loading_stack"), valid_paths, worker_fn=run_pixel_worker,
            linear_dng=True, on_error=lambda p, e: logger.warning("Failed to scan batch output %s: %s", p, e),
        )
        if cancelled or _window_unavailable(window):
            return 0
        added = 0
        with QSignalBlocker(window.output_list):
            for path, image in scanned:
                try:
                    record = OutputRecord.create(image, os.path.basename(path), kind="batch", exported=True)
                    if (linear_meta := getattr(image, "linear_metadata", None)) is not None:
                        record.linear_dng_metadata = deepcopy(linear_meta)
                    record.annotations_baked = record.watermark_initialized = True
                    record.watermark_baked, record.watermark_config = bool(watermark_baked), None
                    record.export_path, record.exported_image = path, image
                    self._insert_output(image, record.label, record, tooltip=path, trim=False, select=False)
                    added += 1
                except Exception as exc:
                    logger.warning("Failed to add batch output %s: %s", path, exc)
        if added:
            self._finish_bulk_output_insert(display_first=True)
        return added

    def add_batch_aligned_stacks(self, stacks) -> int:
        added = 0
        with QSignalBlocker(self.window.output_list):
            for stack in stacks:
                folder = stack["path"]
                if not os.path.isdir(folder):
                    continue
                names = tuple(os.path.basename(p) for p in stack.get("files", ()))
                label = os.path.basename(os.path.normpath(folder)) or stack.get("name") or folder
                record = OutputRecord.create(None, label, kind="aligned", exported=True)
                record.aligned_names = names
                record.annotations_baked = record.watermark_initialized = True
                record.watermark_baked, record.watermark_config, record.export_path = bool(stack.get("watermark_baked", False)), None, folder
                item = self._insert_output(None, label, record, tooltip=folder, trim=False, select=False)
                item.setData(ALIGNED_DIR_ROLE, folder)
                self.window.output_list.set_aligned_stack_icon(item)
                if names:
                    self._queue_stack_thumbnail(record, os.path.join(folder, names[0]))
                added += 1
        if added:
            self._finish_bulk_output_insert(display_first=False)
        return added

    def _retouch_label_parts(self):
        suffix = trans.t("retouch_output_suffix")
        prefix, sep, _rest = suffix.partition("{n}")
        if not sep:
            return suffix, None, None
        prefix = prefix.strip()
        return suffix, prefix, re.compile(r"^(.*) · " + re.escape(prefix) + r" (\d+)$")

    def next_retouch_label(self, base_label: str) -> str:
        suffix, _prefix, pattern = self._retouch_label_parts()
        root = (base_label or trans.t("retouch_current")).strip()
        if pattern is not None and (match := pattern.match(root)):
            root = match.group(1)
        used = {
            int(match.group(2))
            for _r, item, rec in self._iter_rows()
            if pattern is not None and (match := pattern.match(rec.label if rec is not None else item.text())) and match.group(1) == root
        }
        n = 1
        while n in used:
            n += 1
        try:
            return f"{root} · {suffix.format(n=n)}"
        except (KeyError, ValueError, IndexError):
            return f"{root} {n}"

    def _capture_result_view(self):
        window = self.window
        view = getattr(window, "lbl_result_img", None)
        return getattr(view, "_base_pixmap", None), list(window.output_list.selectedItems()), window.output_list.currentItem()

    def _restore_result_view(self, state):
        pixmap, selected, current = state
        window = self.window
        window.output_list.clearSelection()
        if current is not None:
            window.output_list.setCurrentItem(current)
        for item in selected:
            item.setSelected(True)
        view = getattr(window, "lbl_result_img", None)
        if view is not None and hasattr(view, "set_display_pixmap"):
            view.set_display_pixmap(pixmap)
        self.refresh_result_info()

    def stacked_source(self, record: OutputRecord) -> Optional[OutputRecord]:
        if record is None or record.kind != "retouch":
            return None
        by_id = {other.output_id: other for _r, _it, other in self._iter_rows() if other is not None}
        current, seen = record, set()
        while current is not None and current.kind == "retouch":
            parent = current.parent_id
            if not parent or parent in seen:
                return None
            seen.add(parent)
            current = by_id.get(parent)
        if current is None or current.image is None or record.image is None or current.image.shape != record.image.shape or current.image.dtype != record.image.dtype:
            return None
        frames, mine = getattr(current.context, "frames", None), getattr(record.context, "frames", None)
        return None if not frames or not mine or len(frames) != len(mine) or any(a.image is not b.image for a, b in zip(frames, mine)) else current

    def _publish_output_transaction(self, record: OutputRecord) -> OutputRecord:
        window = self.window
        previous, previous_row, previous_view, item = getattr(window, "fusion_result", None), window.output_list.currentRow(), self._capture_result_view(), None
        try:
            window.fusion_result = record.image
            item = self._insert_output(record.image, record.label, record, tooltip=trans.t("retouch_unexported"), trim=False)
            if self.display_specific_fusion_result(record.image) is False:
                raise RuntimeError(trans.t("msg_display_fusion_failed_text"))
        except Exception:
            if item is not None and (row := window.output_list.row(item)) >= 0:
                self._remove_row(row)
            window.fusion_result = previous
            if previous_row >= 0:
                window.output_list.setCurrentRow(previous_row)
            self._restore_result_view(previous_view)
            self.update_output_count()
            raise
        self._trim_history()
        self.update_output_count()
        return record

    def add_retouched_output(self, base_record: OutputRecord, image) -> OutputRecord:
        if base_record is None or image is None:
            raise ValueError("a base output and an edited image are required")

        def snapshot():
            from core.frame_storage import scratch_directory, select_scratch, store_frame

            with scratch_directory():
                select_scratch(image.nbytes)
                return store_frame(image)

        image = run_pixel_worker(self.window, trans.t("retouch_title"), snapshot)
        record = OutputRecord.create(
            image, self.next_retouch_label(base_record.label), context=base_record.context,
            kind="retouch", parent_id=base_record.output_id, exported=False,
        )
        record.stack_lineage, record.stack_edits = getattr(base_record, "stack_lineage", 0), getattr(base_record, "stack_edits", None)
        record.scale_bar_config = dict(base_record.scale_bar_config) if base_record.scale_bar_config else None
        record.watermark_config = dict(base_record.watermark_config) if base_record.watermark_config else None
        record.scale_bar_initialized = record.watermark_initialized = True
        record.watermark_baked, record.annotations_baked = bool(base_record.watermark_baked), base_record.annotations_baked
        record.linear_dng_metadata, record.source_paths = deepcopy(base_record.linear_dng_metadata), base_record.source_paths
        return self._publish_output_transaction(record)

    def publish_compare_output(self, record: OutputRecord) -> OutputRecord:
        if record is None or record.image is None:
            raise ValueError("a result image is required")
        if not getattr(record, "stack_lineage", 0):
            record.stack_lineage = watermark.stack_lineage(self.window)
        return self._publish_output_transaction(record)

    def _validate_export_path(self, path: str, record: Optional[OutputRecord] = None) -> None:
        source_paths = record.source_paths if record is not None else ()
        if source_paths:
            self.window.export_manager._safe_export_path(path, source_paths)
        else:
            self.window.export_manager._safe_export_path(path)

    @staticmethod
    def _format_failure_details(failures) -> str:
        return "\n".join(
            f"{path}: {image_write_error_text(err) if isinstance(err, ImageWriteError) else (err or trans.t('msg_save_failed_info_write'))}"
            for path, err in failures
        )

    def export_records(self, records, *, extension=None) -> bool:
        records = [record for record in records if record is not None]
        if not records:
            return True
        window = self.window
        snapshots, labels = [(record, record.snapshot_for_export()) for record in records], window.label_manager.snapshot()
        folder = FileDialog.getExistingDirectory(window, trans.t("action_save"), get_last_dialog_dir(), FileDialog.Option.ShowDirsOnly)
        if not folder or _window_unavailable(window):
            return False
        from ui.frame_pixels import PixelProgress, invoke_pixel_worker

        set_last_dialog_dir(folder)
        started, written, failed, prepared_images, aligned_entries = monotonic(), [], [], [], []
        for original, record in snapshots:
            name = window.export_manager.filename_from_label(record.label)
            path = os.path.join(folder, os.path.splitext(name)[0] + (extension or ".png"))
            try:
                state = self._annotation_state(record, labels)
                if record.kind == "aligned":
                    aligned_entries.append((original, record, path, state))
                    continue
                self._validate_export_path(path, record)
                wm_exif = watermark.context_exif_meta(window, target="output", record=record) if state.get("watermark") else None
                prepared_images.append((original, record, path, scalebar.export_cfg(window, record=record), scalebar.calibration_px_um(window, record), state, wm_exif))
            except Exception as exc:
                failed.append((path or record.label, image_write_error_text(exc)))

        if prepared_images:
            from utils.export_paths import publish_unique

            progress, cancellable = PixelProgress(), len(prepared_images) > 1
            should_cancel = (lambda: progress.cancelled) if cancellable else None

            def write_all_images():
                outcomes, total = [], len(prepared_images)
                for idx, (original, record, path, cfg, calibration, state, wm_exif) in enumerate(prepared_images):
                    if progress.cancelled:
                        break
                    try:
                        saved = publish_unique(
                            path, lambda staged, r=record, c=cfg, cal=calibration, s=state, we=wm_exif: self._write_record_pixels(r, staged, labels, c, cal, s, should_cancel=should_cancel, wm_exif=we),
                            should_cancel=should_cancel,
                        )
                        outcomes.append((original, record, saved, state, None))
                    except Exception as exc:
                        outcomes.append((original, record, path, state, exc))
                    progress.update(idx + 1, total)
                return outcomes

            outcomes = invoke_pixel_worker(run_pixel_worker, window, trans.t("action_save"), write_all_images, progress=progress, cancellable=cancellable)
            if _window_unavailable(window):
                return False
            for original, record, saved_path, state, error in outcomes:
                if error is not None:
                    failed.append((saved_path or record.label, image_write_error_text(error)))
                else:
                    self._mark_record_exported(original, record.image, saved_path, state)
                    written.append(saved_path)
            if progress.cancelled:
                if failed:
                    self._report_export_result(written, failed, folder, elapsed_ms=_elapsed_ms(started))
                    report_export_cancelled(window, (), folder, _elapsed_ms(started))
                else:
                    report_export_cancelled(window, written, folder, _elapsed_ms(started))
                return False

        for original, record, path, annotation_state in aligned_entries:
            progress, previous_failures = PixelProgress(), len(failed)
            try:
                exported_path = self._export_aligned_record(
                    record, destination=folder, extension=extension, labels_snapshot=labels, progress=progress, outcomes=(written, failed),
                )
                if _window_unavailable(window):
                    return False
                if exported_path:
                    self._mark_record_exported(original, record.image, exported_path, annotation_state)
                elif not progress.cancelled and len(failed) == previous_failures:
                    raise OSError(trans.t("msg_save_failed_info_write"))
            except Exception as exc:
                failed.append((path or record.label, image_write_error_text(exc)))
            if progress.cancelled:
                if failed:
                    self._report_export_result(written, failed, folder, elapsed_ms=_elapsed_ms(started))
                    report_export_cancelled(window, (), folder, _elapsed_ms(started))
                else:
                    report_export_cancelled(window, written, folder, _elapsed_ms(started))
                return False
        self._report_export_result(written, failed, folder, elapsed_ms=_elapsed_ms(started))
        return not failed

    def _write_record(self, record, path, labels, *, float32_tiff: bool = False):
        self._validate_export_path(path, record)
        progress = PixelProgress()
        cfg, calibration, state = scalebar.export_cfg(self.window, record=record), scalebar.calibration_px_um(self.window, record), self._annotation_state(record, labels)
        wm_exif = watermark.context_exif_meta(self.window, target="output", record=record) if state.get("watermark") else None
        return run_pixel_worker(self.window, trans.t("action_save"),
            lambda: self._write_record_pixels(record, path, labels, cfg, calibration, state, should_cancel=lambda: progress.cancelled, float32_tiff=float32_tiff, wm_exif=wm_exif),
            progress=progress, cancellable=True)

    def _record_export_exif(self, record):
        if getattr(self.window, "strip_exif_on_export", False):
            return b""
        context = getattr(record, "context", None)
        return getattr(context, "source_exif", b"") or getattr(record, "source_exif", b"") or b""

    def _write_record_pixels(self, record, path, labels, cfg, calibration, state, *, should_cancel=None, float32_tiff: bool = False, wm_exif=None):
        image = _source_frames.resolve_frame(record.image, should_cancel=should_cancel)
        if image is None: raise ValueError(trans.t("msg_no_valid_image_text"))
        metadata, ext = record.linear_dng_metadata, os.path.splitext(path)[1].lower()
        _export_guards.admit_export_pipeline(image, has_scalebar=bool(state["scale"]), has_labels=bool(state["labels"]), has_linear_meta=metadata is not None)
        if ext == ".dng":
            if metadata is None or record.annotations_baked or record.watermark_baked:
                raise ValueError(trans.t("linear_dng_export_failed"))
            if state["labels"] or state["scale"] or state.get("watermark"):
                try:
                    image = _linear_dng_annotated_image(record, labels, state, should_cancel=should_cancel, watermark_exif=wm_exif)
                except Exception as exc:
                    raise ValueError(f"{trans.t('linear_dng_annotations')}: {exc}") from exc
            try:
                from utils.linear_dng import write_linear_dng

                write_linear_dng(path, image, metadata, should_cancel=should_cancel, px_size_um=calibration, exif=self._record_export_exif(record))
            except Exception as exc:
                raise OSError(f"{trans.t('linear_dng_export_failed')}: {exc}") from exc
            return
        if metadata is not None:
            image = _develop_linear_fast(image, metadata, should_cancel=should_cancel)
        if image.ndim == 3 and image.shape[2] == 4 and ext != ".png":
            raise ValueError(trans.t("transparent_desktop_unsupported").format(path=path))
        record_context = getattr(record, "context", None)
        profile = getattr(record_context, "icc_profile", b"") or getattr(record, "icc_profile", b"")
        if metadata is None and not record.annotations_baked:
            image, profile = finish(image, profile, should_cancel)
        if not record.annotations_baked:
            image = scalebar.burn(labels.prepare_bgr_image("output", image, 0, output_id=record.output_id), cfg, strict=True)
        if (wm_cfg := state.get("watermark")):
            exif_meta = wm_exif if wm_exif is not None else watermark.context_exif_meta(self.window, target="output", record=record)
            try:
                image = watermark.burn(image, wm_cfg, exif_meta=exif_meta, value=1, should_cancel=should_cancel)
            except watermark.WatermarkCancelled as exc:
                from core.registration import RegistrationCancelled
                raise RegistrationCancelled() from exc
        strip_exif = bool(getattr(self.window, "strip_exif_on_export", False))
        baked_path = record.export_path if record.annotations_baked else ""
        if baked_path:
            exif, profile = (b"" if strip_exif else _image_loader._read_exif_bytes(baked_path)), _image_loader._read_icc_profile(baked_path)
        else:
            exif = b"" if strip_exif else (getattr(record_context, "source_exif", b"") or getattr(record, "source_exif", b"") or b"")
        if metadata is not None:
            profile = srgb_icc_profile()
        if not imwrite_auto(path, image, get_imwrite_params(ext), exif=exif, icc_profile=profile, strip_exif=strip_exif, should_cancel=should_cancel, float32_output=bool(float32_tiff and ext in (".tif", ".tiff"))):
            raise OSError(trans.t("msg_save_failed_info_write"))

    def _mark_record_exported(self, record, image, path, annotations=None):
        record.exported, record.exported_image, record.export_path = True, image, path
        record.exported_annotations = deepcopy(annotations if annotations is not None else self._annotation_state(record))
        record.annotations_changed = record.exported_annotations != self._annotation_state(record)
        note_exported(self, record)
        for row, _item, row_record in self._iter_rows():
            if row_record is record:
                self._refresh_output_tooltip(row)
                break

    def _export_aligned_record(self, record, *, destination=None, extension=None, labels_snapshot=None, progress=None, outcomes=None):
        exporter, feedback = self.window.export_manager, ({} if outcomes is None else {"show_status": False, "outcomes": outcomes})
        if record.aligned_frames:
            return exporter.save_aligned_frames_as(
                record.aligned_frames, record.aligned_names, record.label, destination=destination,
                extension=extension, record=record, labels_snapshot=labels_snapshot, progress=progress, **feedback,
            )
        if not record.export_path or not os.path.isdir(record.export_path):
            raise OSError(record.export_path or record.label)
        return exporter.save_aligned_stack_as(record.export_path, record.label, destination=destination, extension=extension, record=record, progress=progress, **feedback)

    def _report_export_result(self, written, failed, folder, *, elapsed_ms) -> None:
        window = self.window
        if not failed:
            report_export_saved(window, written, elapsed_ms=elapsed_ms, reveal_path=written[0] if len(written) == 1 else folder, text=trans.t("msg_success"))
            return
        title, text, detail = trans.t("msg_save_failed_title"), trans.t("msg_export_partial_text").format(ok=len(written), failed=len(failed)), self._format_failure_details(failed)
        if written:
            report_export_saved(window, written, reveal_path=folder, elapsed_ms=elapsed_ms, title=title, text=text, detail=detail, icon=QMessageBox.Icon.Warning)
        else:
            show_error_box(window, title, text, detail)

    def _confirm_protected_removal(self, records) -> bool:
        protected = [r for r in records if r is not None and r.protected]
        if not protected:
            return True
        clicked, _ = exec_message_box(
            self.window, QMessageBox.Icon.Warning, trans.t("msg_warning"), trans.t("retouch_unexported_text").format(count=len(protected)),
            (("export", trans.t("action_save"), QMessageBox.ButtonRole.AcceptRole, None),
             ("discard", trans.t("btn_discard_changes"), QMessageBox.ButtonRole.DestructiveRole, None),
             ("cancel", trans.t("btn_cancel"), QMessageBox.ButtonRole.RejectRole, None)),
            default_key="cancel",
        )
        return self.export_records(protected) if clicked == "export" else clicked == "discard"

    def confirm_unexported_on_exit(self) -> bool:
        return confirm_quit_without_export(self.window)

    def sync_output_slider_from_list(self, row: int) -> None:
        if row >= 0:
            self.window.result_slider.setValue(row)

    def display_current_output_row(self, row: int) -> None:
        if row < 0:
            self.refresh_result_info()
            return
        if (item := self.window.output_list.item(row)) is not None:
            self.display_output_image_in_result_view(item)

    @staticmethod
    def _share_record_supported(record) -> bool:
        return record is not None and record.kind != "aligned" and record.image is not None

    def _share_record_for_item(self, item, *, attach: bool = False, allow_none_image: bool = False):
        if (record := self.record_for_item(item)) is not None:
            return record
        row = self.window.output_list.row(item) if item is not None else -1
        image = self.window.fusion_results[row] if 0 <= row < len(self.window.fusion_results) else None
        if image is not None or (allow_none_image and item is not None):
            record = OutputRecord.create(image, item.text())
            if attach:
                item.setData(OUTPUT_RECORD_ROLE, record)
            return record
        return None

    def _share_item_supported(self, item) -> bool:
        if item is None:
            return False
        if (record := self.record_for_item(item)) is not None:
            return self._share_record_supported(record)
        row = self.window.output_list.row(item)
        return 0 <= row < len(self.window.fusion_results) and self.window.fusion_results[row] is not None

    def _share_persistent_path(self, record) -> str:
        if not self._share_record_supported(record):
            return ""
        path = record.export_path
        try:
            if not path or not os.path.isfile(path) or os.path.getsize(path) <= 0:
                return ""
        except OSError:
            return ""
        if (
            not record.exported or record.exported_image is not record.image or record.annotations_changed
            or (record.exported_annotations != self._annotation_state(record) if record.exported_annotations is not None else not record.annotations_baked)
        ):
            return ""
        if isinstance(record.image, _source_frames.SourceFrame):
            from utils.path_identity import same_path

            if same_path(path, record.image.path):
                try:
                    record.image.validate_source()
                except OSError:
                    return ""
        return path

    def _share_preview_pixels(self, record, labels, *, wm_exif=None):
        image = _source_frames.resolve_frame(record.image)
        if image is None:
            raise ValueError(trans.t("msg_no_valid_image_text"))
        if record.linear_dng_metadata is not None:
            image = _develop_linear_fast(image, record.linear_dng_metadata)
        elif not record.annotations_baked:
            image, _ = finish(image, getattr(record, "icc_profile", b""))
        wm_cfg, alpha = watermark.export_cfg(self.window, target="output", record=record), None
        if image.ndim == 3 and image.shape[2] == 4:
            if wm_cfg is not None:
                alpha, image = image[..., 3], image[..., :3]
            else:
                image = composite_transparent_for_display(image)
        if not record.annotations_baked:
            image = scalebar.burn(labels.prepare_bgr_image("output", image, 0, output_id=record.output_id), scalebar.export_cfg(self.window, record=record), strict=True)
        if wm_cfg is not None:
            exif_meta = wm_exif if wm_exif is not None else watermark.context_exif_meta(self.window, target="output", record=record)
            image = watermark.burn(image, wm_cfg, exif_meta=exif_meta, value=1)
        if alpha is not None:
            image = composite_transparent_for_display(image, alpha=alpha)
        display = to_display_uint8(image)
        if display.ndim == 2:
            display = cv2.cvtColor(display, cv2.COLOR_GRAY2BGR)
        return composite_transparent_for_display(display) if display.ndim == 3 and display.shape[2] == 4 else display

    def _share_files_for_records(self, records):
        labels, resolved, failures = self.window.label_manager.snapshot(), {}, []
        if len(self._share_temp_cache) > self.MAX_HISTORY:
            self._share_temp_cache = {k: v for k, v in self._share_temp_cache.items() if v[0]() is not None}
        for original in records:
            if (path := self._share_persistent_path(original)):
                resolved[id(original)] = path
                continue
            state, cached = self._annotation_state(original, labels), self._share_temp_cache.get(original.output_id)
            if cached:
                image_ref, old_state, baked, cpath = cached
                try:
                    if image_ref() is original.image and old_state == state and baked == (original.annotations_baked, original.watermark_baked) and os.path.isfile(cpath) and os.path.getsize(cpath) > 0:
                        resolved[id(original)] = cpath
                        continue
                except OSError:
                    pass
            path = original.label
            try:
                if not self._share_temp_dir or not os.path.isdir(self._share_temp_dir):
                    import tempfile
                    from core.frame_storage import storage_directory

                    parent = storage_directory()
                    os.makedirs(parent, exist_ok=True)
                    self._share_temp_dir = tempfile.mkdtemp(prefix="openfocus-share-", dir=parent)
                record = original.snapshot_for_export()
                path = unique_path(os.path.join(self._share_temp_dir, os.path.splitext(self.window.export_manager.filename_from_label(record.label))[0] + ".png"))
                self._write_record(record, path, labels)
                resolved[id(original)] = path
                try:
                    image_ref = weakref.ref(original.image)
                except TypeError:
                    self._share_temp_cache.pop(original.output_id, None)
                else:
                    self._share_temp_cache[original.output_id] = (image_ref, state, (original.annotations_baked, original.watermark_baked), path)
            except Exception as exc:
                failures.append((path, image_write_error_text(exc)))
        return [resolved.get(id(record)) for record in records], failures

    def _report_share_failure(self, paths, failures) -> None:
        ok = sum(1 for p in paths or () if p)
        show_error_box(self.window, trans.t("msg_share_failed_title"), trans.t("msg_export_partial_text").format(ok=ok, failed=len(failures)), self._format_failure_details(failures))

    def share_copy_preview(self, target_item) -> None:
        if self._share_preview_active:
            return
        record = self._share_record_for_item(target_item, attach=True)
        if not self._share_record_supported(record):
            return
        self._share_preview_active, window = True, self.window
        try:
            labels, snapshot = window.label_manager.snapshot(), record.snapshot_for_export()
            wm_exif = watermark.context_exif_meta(window, target="output", record=snapshot) if watermark.export_cfg(window, target="output", record=snapshot) else None
            jpeg = run_pixel_worker(window, trans.t("share_copy_preview"), lambda: encode_jpeg_preview(self._share_preview_pixels(snapshot, labels, wm_exif=wm_exif)), show_progress=True)
            if not set_clipboard_payload(jpeg_mime_data(jpeg)):
                show_error_box(window, trans.t("msg_share_failed_title"), trans.t("msg_share_clipboard_failed"))
                return
        except Exception as exc:
            show_error_box(window, trans.t("msg_share_failed_title"), trans.t("msg_share_preview_failed"), str(exc))
            return
        finally:
            self._share_preview_active = False
        window.statusBar().showMessage(trans.t("msg_share_preview_copied").replace("\n", " "), 5000)

    def share_copy_paths(self, target_item) -> None:
        if target_item is None:
            return
        selected = list(self.window.output_list.selectedItems())
        if target_item not in selected:
            selected = [target_item]
        records = []
        for item in selected:
            record = self._share_record_for_item(item, attach=True)
            if not self._share_record_supported(record):
                return
            records.append(record)
        if not records:
            return
        paths = []
        for record in records:
            if not record.exported or not record.export_path or not os.path.isfile(record.export_path):
                self.window.statusBar().showMessage(trans.t("msg_share_save_first"), 8000)
                return
            paths.append(record.export_path)
        if not set_clipboard_payload(file_urls_mime_data(paths)):
            show_error_box(self.window, trans.t("msg_share_failed_title"), trans.t("msg_share_clipboard_failed"))
            return
        self.window.statusBar().showMessage(trans.t("msg_share_files_copied").format(n=len(paths)).replace("\n", " "), 5000)

    @staticmethod
    def _aligned_reveal_path(record) -> str:
        path = getattr(record, "export_path", "") or "" if record is not None and record.kind == "aligned" else ""
        return path if path and record.exported and os.path.isdir(path) else ""

    def _share_reveal_item_supported(self, item) -> bool:
        return self._share_item_supported(item) or bool(self._aligned_reveal_path(self.record_for_item(item) if item is not None else None))

    def share_reveal(self, target_item) -> None:
        record = self._share_record_for_item(target_item, attach=True)
        if (aligned_path := self._aligned_reveal_path(record)):
            path = aligned_path
        elif self._share_record_supported(record):
            paths, failures = self._share_files_for_records([record])
            if failures:
                self._report_share_failure(paths, failures)
                return
            path = str(paths[0])
        else:
            return

        def finished(opened, error=None):
            if not opened:
                show_error_box(self.window, trans.t("msg_share_failed_title"), trans.t("msg_share_reveal_failed"), error or path)

        try:
            select_in_file_manager(path, parent=self.window, on_finished=finished)
        except Exception as exc:
            finished(False, str(exc))

    def _ensure_output_context_selection(self, target_item) -> None:
        if target_item is not None:
            if not target_item.isSelected():
                self.window.output_list.clearSelection()
                target_item.setSelected(True)
            self.window.output_list.setCurrentItem(target_item, QItemSelectionModel.SelectionFlag.NoUpdate)

    def _prepare_output_context_selection(self, position: QPoint):
        target_item = self.window.output_list.itemAt(position)
        self._ensure_output_context_selection(target_item)
        return target_item

    def _displayed_output_item(self):
        window = self.window
        lbl_result = getattr(window, "lbl_result_img", None)
        if lbl_result is None or getattr(lbl_result, "roi_mode", False) or getattr(lbl_result, "align_roi_mode", False):
            return None
        if hasattr(lbl_result, "_base_pixmap"):
            if lbl_result._base_pixmap is None or lbl_result._base_pixmap.isNull():
                return None
        elif (pixmap := lbl_result.pixmap() if hasattr(lbl_result, "pixmap") else None) is None or pixmap.isNull():
            return None
        output_list = getattr(window, "output_list", None)
        if output_list is None or output_list.count() == 0:
            return None
        current_item, fusion_result = output_list.currentItem(), getattr(window, "fusion_result", None)
        if fusion_result is not None:
            current_record = self.record_for_item(current_item) if current_item is not None else None
            if current_record is not None and current_record.image is fusion_result:
                return current_item
            fusion_results = getattr(window, "fusion_results", ())
            for row, item, record in self._iter_rows():
                if (record is not None and record.image is fusion_result) or (0 <= row < len(fusion_results) and fusion_results[row] is fusion_result):
                    return item
            return current_item
        if current_item is not None and (rec := self.record_for_item(current_item)) is not None and rec.kind == "aligned" and getattr(window, "registration_results", None):
            return current_item
        return None

    def stackable_selected_records(self, target_item=None) -> list[OutputRecord]:
        window = self.window
        selected = list(window.output_list.selectedItems())
        if target_item is not None and target_item not in selected:
            selected = [target_item]
        records = []
        for row, item in sorted(((window.output_list.row(item), item) for item in selected), key=lambda pair: pair[0], reverse=True):
            if row >= 0 and (rec := self._share_record_for_item(item, attach=True)) is not None and rec.kind != "aligned" and rec.image is not None:
                records.append(rec)
        return records

    def stack_selected_outputs(self, records=None, *, composite_label: str | None = None, interactive: bool = True):
        records = self.stackable_selected_records() if records is None else records
        return self.window.render_manager.start_stack_outputs(list(records), composite_label=composite_label, interactive=interactive)

    @staticmethod
    def _add_menu_action(menu: QMenu, text: str, slot, *, tooltip: str | None = None, enabled: bool = True, checkable: bool = False, checked: bool = False) -> QAction:
        action = QAction(text, menu)
        if tooltip is not None:
            action.setToolTip(tooltip)
        action.setEnabled(bool(enabled))
        if checkable:
            action.setCheckable(True)
            action.setChecked(bool(checked))
        action.triggered.connect(slot)
        menu.addAction(action)
        return action

    def _build_output_context_menu(self, target_item, *, parent=None, include_gallery: bool = False) -> QMenu:
        window = self.window
        menu = QMenu(parent if parent is not None else window.output_list)
        menu.setToolTipsVisible(True)
        action_target = target_item if target_item is not None else window.output_list.currentItem()
        record = self.record_for_item(action_target)
        has_image = record is not None and record.image is not None

        self._add_menu_action(menu, trans.t("action_retouch"), lambda: window.show_retouch_dialog(action_target), enabled=record is not None and record.retouchable)
        stackable, render_mgr = self.stackable_selected_records(target_item), getattr(window, "render_manager", None)
        render_busy = bool(render_mgr is not None and (getattr(render_mgr, "_render_worker_active", lambda: False)() or getattr(render_mgr, "_compare_mode", False) or getattr(render_mgr, "_substack_mode", False)))
        self._add_menu_action(
            menu, trans.t("action_stack_selected_outputs"), lambda _checked=False, recs=tuple(stackable): self.stack_selected_outputs(list(recs)),
            tooltip=trans.t("action_stack_selected_outputs_hint"), enabled=len(stackable) >= 2 and not render_busy,
        )
        menu.addSeparator()

        exports = menu.addMenu(trans.t("output_export_menu"))
        exports.setToolTipsVisible(True)
        exports.setEnabled(action_target is not None)
        self._add_menu_action(exports, trans.t("action_save_as"), lambda: self.save_output_image_as(action_target), enabled=action_target is not None)
        self._add_menu_action(exports, trans.t("action_export_layered_psd"), lambda: window.export_manager.export_layered_psd_dialog(action_target), enabled=has_image)
        exports.addSeparator()
        unwatermarked = trans.t("export_without_watermark")
        self._add_menu_action(exports, trans.t("action_export_contrast_map"), lambda: window.export_manager.export_contrast_map_dialog(action_target), tooltip=unwatermarked, enabled=has_image)
        clicked_record = self.record_for_item(target_item) if target_item is not None else None
        if clicked_record is not None and clicked_record.defect_repair_report is not None:
            self._add_menu_action(exports, trans.t("action_export_defect_map"), lambda: window.export_manager.export_defect_map_dialog(clicked_record), tooltip=trans.t("action_export_defect_map_hint") + "\n" + unwatermarked)
        if clicked_record is not None and getattr(clicked_record.context, "rendered_depth", None) is not None:
            for colorized, key in ((True, "output_depth_color"), (False, "output_depth_values")):
                self._add_menu_action(
                    exports, trans.t(key), lambda _checked=False, c=colorized: window.export_manager.export_rendered_depth_dialog(clicked_record, colorized=c),
                    tooltip=trans.t(key + "_hint") + "\n" + unwatermarked,
                )

        share_menu = menu.addMenu(trans.t("menu_share"))
        self._add_menu_action(share_menu, trans.t("share_copy_preview"), lambda: self.share_copy_preview(target_item), enabled=self._share_item_supported(target_item))
        selected = list(window.output_list.selectedItems())
        if target_item is not None and target_item not in selected:
            selected = [target_item]
        self._add_menu_action(share_menu, trans.t("share_copy_paths"), lambda: self.share_copy_paths(target_item), enabled=target_item is not None and bool(selected) and all(self._share_item_supported(item) for item in selected))
        share_menu.addSeparator()
        self._add_menu_action(share_menu, trans.t("share_reveal"), lambda: self.share_reveal(target_item), enabled=self._share_reveal_item_supported(target_item))
        menu.addSeparator()

        drag_menu = menu.addMenu(trans.t("menu_drag_format"))
        current_fmt, group = get_drag_export_format(window), QActionGroup(drag_menu)
        group.setExclusive(True)
        for fmt, label in ((".jpg", "JPG"), (".png", "PNG"), (".webp", "WebP"), (".tif", "TIFF")):
            group.addAction(self._add_menu_action(drag_menu, label, lambda _checked, f=fmt: set_drag_export_format(window, f), checkable=True, checked=fmt == current_fmt))
        menu.addSeparator()
        self._add_menu_action(menu, trans.t("action_delete"), self.delete_selected_output_images)
        if include_gallery and (gallery := getattr(window, "gallery_controller", None)) is not None and hasattr(gallery, "append_result_context_menu_actions"):
            gallery.append_result_context_menu_actions(menu)
        return menu

    def show_output_context_menu(self, position: QPoint) -> None:
        target_item = self._prepare_output_context_selection(position)
        menu = self._build_output_context_menu(target_item)
        rename_action = None
        if self.record_for_item(target_item) is not None:
            rename_action = QAction(trans.t("action_rename_output"), menu)
            menu.insertAction(menu.actions()[0], rename_action)
        try:
            action = menu.exec(self.window.output_list.mapToGlobal(position))
        finally:
            menu.deleteLater()
        if rename_action is not None and action is rename_action:
            self.window.output_list.editItem(target_item)

    def build_result_canvas_context_menu(self) -> QMenu | None:
        target_item = self._displayed_output_item()
        if target_item is None:
            return None
        self._ensure_output_context_selection(target_item)
        menu = self._build_output_context_menu(target_item, parent=getattr(self.window, "lbl_result_img", None), include_gallery=True)
        menu.setObjectName("result_canvas_context_menu")
        menu.setProperty("controlId", "result_canvas_context_menu")
        return menu

    def show_result_canvas_context_menu(self, position: QPoint) -> QMenu | None:
        lbl_result = getattr(self.window, "lbl_result_img", None)
        if lbl_result is None or (menu := self.build_result_canvas_context_menu()) is None:
            return None
        try:
            menu.exec(lbl_result.mapToGlobal(position))
        finally:
            menu.deleteLater()
        return menu

    def _sync_output_selection_after_removal(self, min_row: int) -> None:
        window = self.window
        if window.fusion_results:
            new_index = min(max(0, min_row), len(window.fusion_results) - 1)
            window.output_list.setCurrentRow(new_index)
            self.display_output_image_in_result_view(window.output_list.item(new_index))
        else:
            self._clear_result_panel(window)
            window.lbl_result_img.clear()
            window.lbl_result_img.setText(trans.t("result_hint"))
        refresh_wipe(window)

    def delete_output_image(self, item: QListWidgetItem) -> None:
        row = self.window.output_list.row(item)
        if row < 0:
            return
        record = self.record_for_item(item)
        if record is not None and not self._confirm_protected_removal([record]):
            return
        self._remove_row(row)
        self._sync_output_selection_after_removal(row)

    def export_all_results(self) -> None:
        records = [rec for _r, _it, rec in self._iter_rows()]
        if not any(records):
            show_warning_box(self.window, trans.t("msg_warning"), trans.t("msg_export_all_none"))
            return
        self.export_records(records, extension=get_drag_export_format(self.window) if settings_store.get_settings().contains(settings_store.DRAG_FORMAT_KEY) else None)

    def start_linear_dng_export(self, record, original, path, labels, *, completion=None, show_progress=True, px_size_um=None):
        if self.linear_dng_worker is not None or record.image is None or record.linear_dng_metadata is None or record.annotations_baked or record.watermark_baked:
            raise ValueError(trans.t("linear_dng_export_failed"))
        self._validate_export_path(path, record)
        px_size_um = scalebar.calibration_px_um(self.window, record) if px_size_um is None else px_size_um
        state = self._annotation_state(record, labels)
        wm_exif = watermark.context_exif_meta(self.window, target="output", record=record) if state.get("watermark") else None
        worker, progress = LinearDngExportWorker(path, record, labels, state, px_size_um=px_size_um, exif=self._record_export_exif(record), watermark_exif=wm_exif), None
        if show_progress:
            progress = QProgressDialog(trans.t("action_save"), trans.t("btn_cancel"), 0, 0, self.window)
            show_waiting(progress)
            progress.setWindowTitle(trans.t("linear_dng_filter"))
            progress.setWindowModality(Qt.WindowModality.WindowModal)
            progress.setMinimumDuration(0)
            progress.canceled.connect(worker.cancel)
        self.linear_dng_worker, self.linear_dng_progress = worker, progress
        destroyed_signal = getattr(self.window, "destroyed", None)
        if destroyed_signal is not None:
            destroyed_signal.connect(worker.cancel)

        def completed(success, message):
            if _window_unavailable(self.window):
                return
            outcome = "success" if success else "failed" if message else "cancelled"
            record_feature("export_image", outcome, error_code="io_error" if outcome == "failed" else None)
            if success:
                if original is not None:
                    self._mark_record_exported(original, record.image, path, state)
                if show_progress:
                    notify_saved_path(self.window, path, elapsed_ms=_elapsed_ms(started))
            elif message and show_progress:
                show_error_box(self.window, trans.t("msg_save_failed_title"), trans.t("linear_dng_export_failed"), message)
            if completion is not None:
                completion(success, message)

        def finished():
            if is_qobject_alive(self.window) and destroyed_signal is not None:
                safe_disconnect(destroyed_signal, worker.cancel)
            if is_qobject_alive(progress):
                progress.close()
            self.linear_dng_worker = self.linear_dng_progress = None

        worker.completed.connect(completed)
        track_worker_completion(worker, _ACTIVE_LINEAR_DNG_WORKERS, finished)
        if progress is not None:
            progress.show()
        started = monotonic()
        worker.start()
        return worker

    def save_output_image_as(self, item: QListWidgetItem | None) -> None:
        window = self.window
        if item is None:
            return
        original = self._share_record_for_item(item, attach=True, allow_none_image=True)
        record = original.snapshot_for_export()
        try:
            labels = window.label_manager.snapshot()
            if record.kind == "aligned":
                path = self._export_aligned_record(record, labels_snapshot=labels)
                if path and not _window_unavailable(window) and not sip.isdeleted(item):
                    self._mark_record_exported(original, record.image, path, self._annotation_state(record, labels))
                    item.setData(ALIGNED_DIR_ROLE, path)
                return
            layered_filter, tiff32_filter, psd_filter = trans.t("layered_tiff_filter"), trans.t("export_filter_tiff32"), trans.t("layered_psd_filter")
            filters = (
                f"PNG 8/16-bit (*.png);;TIFF 8/16-bit (*.tif *.tiff);;{tiff32_filter};;JPG 8-bit (*.jpg);;"
                f"{trans.t('export_filter_jp2')};;WebP 8-bit (*.webp);;BMP 8-bit (*.bmp);;"
                f"{trans.t('linear_dng_filter')};;{layered_filter};;{psd_filter}"
            )
            file_path, selected_filter = FileDialog.getSaveFileName(
                window, trans.t("action_save"), image_save_default(window.export_manager.filename_from_label(record.label), filters),
                filters, image_save_filter(filters),
            )
            if not file_path:
                return
            remember_image_save(file_path, "TIFF 8/16-bit (*.tif *.tiff)" if selected_filter == layered_filter else selected_filter)
            if selected_filter == layered_filter:
                window.export_manager.export_layered_tiff(record, original, file_path)
                return
            if selected_filter == psd_filter or os.path.splitext(file_path)[1].lower() in (".psd", ".psb"):
                window.export_manager.export_layered_psd(record, original, file_path)
                return
            file_path = window.export_manager.normalize_export_path(file_path, selected_filter=selected_filter)
            if os.path.splitext(file_path)[1].lower() == ".dng":
                if record.linear_dng_metadata is None or record.annotations_baked or record.watermark_baked:
                    show_warning_box(window, trans.t("linear_dng_filter"), trans.t("linear_dng_requires_raw"))
                    return
                self.start_linear_dng_export(record, original, file_path, labels)
                return
            started = monotonic()
            from core.registration import RegistrationCancelled
            try:
                self._write_record(record, file_path, labels, float32_tiff=(selected_filter == tiff32_filter))
            except (RegistrationCancelled, watermark.WatermarkCancelled):
                record_feature("export_image", "cancelled")
                if not _window_unavailable(window):
                    window.statusBar().showMessage(trans.t("compare_cancelled"), 8000)
                return
            except Exception as exc:
                record_feature("export_image", "failed", error_code=exc)
                raise
            record_feature("export_image", "success")
            self._mark_record_exported(original, record.image, file_path, self._annotation_state(record, labels))
            notify_saved_path(window, file_path, elapsed_ms=_elapsed_ms(started))
        except Exception as exc:
            show_error_box(window, trans.t("msg_save_failed_title"), trans.t("msg_save_failed_text"), image_write_error_text(exc))

    def delete_selected_output_images(self) -> None:
        window = self.window
        selected_items = window.output_list.selectedItems()
        if not selected_items:
            return
        confirm = QMessageBox(window)
        confirm.setIcon(QMessageBox.Icon.Warning)
        confirm.setWindowTitle(trans.t("msg_confirm_delete_title"))
        confirm.setText(trans.t("msg_confirm_delete_output_text").format(count=len(selected_items)))
        confirm.setStandardButtons(QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel)
        style_message_box(confirm)
        if confirm.exec() != QMessageBox.StandardButton.Yes:
            return
        if not self._confirm_protected_removal([self.record_for_item(item) for item in selected_items]):
            return
        rows = sorted((window.output_list.row(item) for item in selected_items), reverse=True)
        for row in rows:
            self._remove_row(row)
        self._sync_output_selection_after_removal(min(rows) if rows else 0)

    def refresh_result_info(self, image=None) -> None:
        window = self.window
        if image is None:
            if getattr(window, "roi_mode_active", False):
                return
            image = window.fusion_result
        if image is None:
            return
        record = self.record_for_item(window.output_list.currentItem())
        matches = (record.image is image) if record is not None else (
            0 <= (row := window.output_list.currentRow()) < len(window.fusion_results) and window.fusion_results[row] is image
        )
        parts = []
        if matches:
            context = getattr(record, "context", None)
            details = getattr(record, "fusion_details", None) or getattr(context, "fusion_details", None)
            method = getattr(details, "algorithm", None) or getattr(context, "algorithm", None)
            if method and method not in ("none", "unknown"):
                try:
                    parts.append(trans.t("info_fusion_method").format(trans.t(get_fusion(method).label_key)))
                except ValueError:
                    pass
            parts.append(trans.t("status_res_fmt").format(image.shape[1], image.shape[0]))
            elapsed = getattr(record, "elapsed_seconds", None)
            if elapsed is not None and isfinite(elapsed) and elapsed >= 0:
                parts.append(trans.t("info_total_time").format(elapsed))
        window.lbl_result_info.setText(" · ".join(parts))
        window.result_slider.setVisible(False)
        window.result_control_bar.setVisible(bool(parts))

    def display_specific_fusion_result(self, fusion_image, linear_dng_metadata=None) -> bool:
        if fusion_image is None:
            return False
        window = self.window
        try:
            self._release_registration_regions(getattr(self, "_registration_region_key", None))
            self._result_region_target = None
            record = self.record_for_item(window.output_list.currentItem())
            if record is None or record.image is not fusion_image:
                record = self.record_for_image(fusion_image)
            source_shape, raw_display, view = fusion_image.shape, source_display_image(fusion_image), window.lbl_result_img
            use_region_worker = max(source_shape[:2]) > self._RESULT_PREVIEW_MAX_EDGE and hasattr(view, "sourceRegionRequested") and hasattr(view, "sourceRegionsReleased")
            color_record = record
            if color_record is None and (preview_record := getattr(window, "_wipe_preview_record", None)) is not None and preview_record.image is fusion_image:
                color_record = preview_record
            active_context = {}
            if color_record is None and fusion_image is window.fusion_result:
                draft = getattr(window, "preview_result", None) or {}
                active_context = draft if draft.get("image") is fusion_image else (getattr(getattr(window, "render_manager", None), "_render_context", None) or {})
            metadata = (
                color_record.linear_dng_metadata if color_record is not None
                else linear_dng_metadata or active_context.get("linear_dng_metadata") or getattr(fusion_image, "linear_metadata", None)
            )
            need_linear = bool(metadata is not None and not getattr(fusion_image, "preview_is_display", False))
            profile = b""
            if metadata is None:
                profile = (
                    (color_record.icc_profile or getattr(color_record.context, "icc_profile", b"")) if color_record is not None
                    else active_context.get("icc_profile", b"") if active_context
                    else getattr(getattr(window, "last_render_context", None), "icc_profile", b"")
                )
            apply_icc = bool(getattr(window, "enable_ui_icc_preview", True))
            dsp = display_profile_for(window) if apply_icc else b""
            baked = bool(record is not None and record.annotations_baked)
            sc_cfg, wm_cfg = scalebar.export_cfg(window, record=record), watermark.export_cfg(window, target="output", record=record)
            has_decorations = bool((not baked and window.label_manager._labels.any_enabled("output")) or (sc_cfg and not baked) or wm_cfg)
            preserve_depth = bool(need_linear or (raw_display.dtype != np.uint8 and (has_decorations or (apply_icc and (profile or dsp)))))
            image = self._bounded_result_preview(fusion_image, raw_display, preserve_depth=preserve_depth) if use_region_worker else raw_display
            shown = profile  # Regions read the original pixels, which keep their own profile.
            if need_linear:
                image = _develop_linear_fast(image, metadata)
            elif has_decorations:
                image, shown = finish(image, profile)
            if image.ndim == 3 and image.shape[2] == 4 and has_decorations and apply_icc and (profile or dsp):
                bgra = np.array(image, copy=True)
                bgra[..., :3] = window.label_manager.display_bgr_image(
                    "output", bgra[..., :3], 0, output_id=record.output_id if record else None,
                    scale_cfg=sc_cfg, source_shape=source_shape, watermark_cfg=None, annotations_baked=baked,
                )
                if wm_cfg:
                    bgra = watermark.burn(bgra, wm_cfg, canvas_size=(source_shape[1], source_shape[0]), exif_meta=watermark.context_exif_meta(window, target="output", record=record, frame_index=0), value=1)
                image = bgra
            else:
                image = window.label_manager.display_bgr_image(
                    "output", image, 0, output_id=record.output_id if record else None,
                    scale_cfg=sc_cfg, source_shape=source_shape, watermark_cfg=wm_cfg, watermark_canvas=source_shape, annotations_baked=baked,
                )
            pixmap = cv2_to_pixmap(image, icc_profile=shown, apply_icc=apply_icc, display_profile=dsp)
            if use_region_worker:
                self._connect_region_signals(view)
                self._registration_preview_generation = getattr(self, "_registration_preview_generation", 0) + 1
                key = ("output", getattr(record, "output_id", None), id(fusion_image), self._registration_preview_generation)
                self._registration_region_key, self._result_region_target = key, (fusion_image, record, metadata, profile, apply_icc)
                view.set_display_pixmap(pixmap, source_size=(source_shape[1], source_shape[0]), source_key=key)
            else:
                view.set_display_pixmap(pixmap)
            self.refresh_result_info(fusion_image)
            if getattr(window, "wipe_active", False):
                window._update_wipe_images()
            if record is not None:
                window.preview_result = None
            return True
        except Exception as exc:
            show_message_box(window, trans.t("msg_display_error_title"), trans.t("msg_display_fusion_failed_text"), f"Error: {str(exc)}", QMessageBox.Icon.Critical)
            return False

    def display_output_image_in_result_view(self, item: QListWidgetItem) -> None:
        window = self.window
        row = window.output_list.row(item)
        if row < 0:
            return
        self.cancel_registration_preview()
        self._release_registration_regions(self._registration_region_key)
        record = self.record_for_item(item)
        if record is not None and record.kind == "aligned":
            generation = self._registration_preview_generation

            def is_current():
                return not _window_unavailable(window) and generation == self._registration_preview_generation and window.output_list.currentItem() is item

            self._clear_result_panel(window)
            window.registration_results = []
            try:
                if record.aligned_frames:
                    images = record.aligned_frames
                else:
                    from ui.frame_pixels import scan_sources_cancellable

                    paths = [os.path.join(record.export_path, name) for name in record.aligned_names]
                    scanned, cancelled = scan_sources_cancellable(
                        window, trans.t("msg_loading_stack"), paths, worker_fn=run_pixel_worker,
                    )
                    if cancelled:
                        return
                    images = [img for _, img in scanned]
                if not is_current():
                    return
                window.registration_results, window.registration_filenames = list(images), list(record.aligned_names)
                window.registration_frame_ids, window.registered_source_indices = list(record.aligned_frame_ids), list(record.aligned_source_indices)
                with QSignalBlocker(window.result_slider):
                    window.result_slider.setRange(0, max(0, len(images) - 1))
                    window.result_slider.setValue(0)
                window.result_slider.setEnabled(bool(images))
                window.result_control_bar.setVisible(bool(images))
                self.show_registration_result(0)
            except Exception as exc:
                if is_current():
                    show_error_box(window, trans.t("msg_display_error_title"), trans.t("msg_display_registration_failed_text"), str(exc))
            return
        if record is not None or row < len(window.fusion_results):
            window.fusion_result = record.image if record is not None else window.fusion_results[row]
            if window.fusion_result is not None:
                self.display_specific_fusion_result(window.fusion_result)
            else:
                self._clear_result_panel(window)
        elif window.fusion_result is not None:
            self.show_fusion_result()

    def show_fusion_result(self) -> None:
        if self.window.fusion_result is not None:
            self.display_specific_fusion_result(self.window.fusion_result)

    def _registration_cache_key(self, index, frame, record):
        return (record.output_id if record is not None else None, index, id(frame))

    def _forget_registration_previews(self, record):
        for key in list(self._registration_previews):
            if key[0] == record.output_id:
                self._registration_preview_bytes -= self._registration_previews.pop(key)[1].nbytes
        self._registration_prefetched = {key for key in self._registration_prefetched if key[0] != record.output_id}
        if self._registration_preview_worker is not None and self._registration_preview_worker.record is record:
            self.cancel_registration_preview()

    def _remember_registration_preview(self, key, frame, pixels, is_display):
        if (old := self._registration_previews.pop(key, None)) is not None:
            self._registration_preview_bytes -= old[1].nbytes
        if pixels.nbytes > _REGISTRATION_PREVIEW_BYTES:
            return
        while self._registration_previews and self._registration_preview_bytes + pixels.nbytes > _REGISTRATION_PREVIEW_BYTES:
            self._registration_preview_bytes -= self._registration_previews.popitem(last=False)[1][1].nbytes
        self._registration_previews[key] = (frame, pixels, is_display)
        self._registration_preview_bytes += pixels.nbytes

    def cancel_registration_preview(self) -> bool:
        self._registration_preview_generation += 1
        self._registration_preview_pending = None
        region, worker = self._registration_region_worker, self._registration_preview_worker
        self._release_registration_regions(self._registration_region_key)
        if worker is not None:
            worker.requestInterruption()
        return bool((worker is not None and worker.isRunning()) or (region is not None and region.isRunning()))

    def clear_registration_previews(self):
        self.cancel_registration_preview()
        self._registration_previews.clear()
        self._registration_preview_bytes = 0
        self._registration_prefetched.clear()
        if (cache := getattr(self, "_result_preview_cache", None)) is not None:
            cache.clear()
        self._result_region_target = None

    def _is_result_slider_down(self) -> bool:
        slider = getattr(self.window, "result_slider", None)
        return bool(slider is not None and hasattr(slider, "isSliderDown") and slider.isSliderDown())

    def _finish_result_slider_drag(self) -> None:
        if not _window_unavailable(self.window):
            self._flush_registration_regions()
            self._start_registration_preview()

    def _flush_registration_regions(self) -> None:
        pending_map = getattr(self, "_registration_region_pending", None) or {}
        pending = list(pending_map.values())
        pending_map.clear()
        for pending_key, pending_request in pending:
            self._request_registration_region(pending_key, pending_request)

    def _prefetch_registration_preview(self):
        from core.aligned_previews import can_preview, prefetch_order

        window = self.window
        if self._registration_preview_pending is not None or window.fusion_result is not None or getattr(window, "roi_mode_active", False) or self._is_result_slider_down():
            return
        record = self.record_for_item(window.output_list.currentItem())
        if record is None or record.kind != "aligned" or not (frames := window.registration_results):
            return
        center = max(0, min(len(frames) - 1, window.current_result_index))
        radius = 1 if (len(record.aligned_methods) == 1 and record.aligned_methods[0] in STACK_CROP_ALIGNMENTS and not can_preview(frames[center])) else None
        for index in prefetch_order(len(frames), center, radius=radius):
            frame = frames[index]
            key = self._registration_cache_key(index, frame, record)
            if key not in self._registration_prefetched and key not in self._registration_previews:
                self._registration_prefetched.add(key)
                self._registration_preview_pending = (self._registration_preview_generation, index, frame, record, True)
                break

    def _start_registration_preview(self):
        if self._registration_preview_worker is not None:
            return
        if self._registration_preview_pending is None:
            self._prefetch_registration_preview()
        if (request := self._registration_preview_pending) is None:
            return
        self._registration_preview_pending = None
        generation, index, frame, record, prefetch = request
        from ui.source_preview_workers import RegistrationPreviewWorker

        worker = RegistrationPreviewWorker(frame, prefetch=prefetch)
        worker.record = record
        self._registration_preview_worker = worker

        def complete():
            self._registration_preview_worker = None
            if prefetch and worker.isInterruptionRequested():
                self._registration_prefetched.discard(self._registration_cache_key(index, frame, record))
            window = self.window
            if not _window_unavailable(window):
                frames = window.registration_results
                valid = (
                    generation == self._registration_preview_generation and not worker.isInterruptionRequested()
                    and window.fusion_result is None and not getattr(window, "roi_mode_active", False)
                    and 0 <= index < len(frames) and frames[index] is frame and self.record_for_item(window.output_list.currentItem()) is record
                )
                if valid and worker.image is not None:
                    self._remember_registration_preview(self._registration_cache_key(index, frame, record), frame, worker.image, worker.is_display)
                if valid and not prefetch and window.current_result_index == index:
                    if worker.error is not None:
                        self._registration_display_error(worker.error)
                    elif worker.image is not None:
                        self._show_registration_pixels(index, frame, record, worker.image, worker.is_display)
                self._start_registration_preview()

        track_worker_completion(worker, _ACTIVE_REGISTRATION_PREVIEW_WORKERS, complete)
        worker.start()

    def show_registration_result(self, index: int) -> None:
        from core.aligned_previews import instant_registered_preview
        from core.source_frames import validate_frame_source

        window = self.window
        self.cancel_registration_preview()
        self._release_registration_regions(self._registration_region_key)
        if window.fusion_result is not None or not window.registration_results or not 0 <= index < len(window.registration_results):
            return
        window.current_result_index = index
        window.lbl_result_info.setText(f"{index + 1} / {len(window.registration_results)}")
        window.result_slider.setVisible(True)
        window.result_control_bar.setVisible(True)
        frame, record = window.registration_results[index], self.record_for_item(window.output_list.currentItem())
        key = self._registration_cache_key(index, frame, record)
        cached, preview = self._registration_previews.get(key), None
        try:
            if cached is not None and cached[0] is frame:
                validate_frame_source(frame)
                self._registration_previews.move_to_end(key)
                preview = (cached[1], cached[2])
            elif (preview := instant_registered_preview(frame)) is not None:
                self._remember_registration_preview(key, frame, preview[0], preview[1])
                self._registration_prefetched.add(key)
        except Exception as exc:
            if cached is not None and cached[0] is frame and key in self._registration_previews:
                self._registration_preview_bytes -= self._registration_previews.pop(key)[1].nbytes
            window.lbl_result_img.set_display_pixmap(None)
            self._registration_display_error(exc)
            return
        if preview is not None:
            self._show_registration_pixels(index, frame, record, preview[0], preview[1])
            if not self._is_result_slider_down():
                self._start_registration_preview()
            return
        src_key = getattr(window.lbl_result_img, "_source_key", None)
        if not (isinstance(src_key, tuple) and len(src_key) >= 2 and src_key[0] == "registered" and src_key[1] == getattr(record, "output_id", None) and getattr(window.lbl_result_img, "_has_pixmap", lambda: False)()):
            window.lbl_result_img.set_display_pixmap(None)
            window.lbl_result_img.setText(trans.t("msg_loading_stack"))
        self._registration_preview_pending = (self._registration_preview_generation, index, frame, record, False)
        self._start_registration_preview()

    def _show_registration_pixels(self, index, frame, record, image, is_display=False):
        window = self.window
        try:
            source_shape = frame.shape
            metadata = record.linear_dng_metadata if record is not None and record.kind == "aligned" else getattr(window, "linear_dng_metadata", None)
            if metadata is not None and not is_display:
                from utils.linear_dng import develop_linear

                image = develop_linear(image, metadata)
            profile = self._record_icc_for_frame(record, index) if metadata is None else b""
            image, profile = finish(image, preview_profile(frame, profile, is_display))
            image = window.label_manager.display_bgr_image(
                "registered", image, index, scale_cfg=scalebar.export_cfg(window, target="registered", record=record),
                source_shape=source_shape, watermark_cfg=watermark.export_cfg(window, target="registered", record=record),
                watermark_canvas=source_shape, annotations_baked=bool(record is not None and record.annotations_baked),
            )
            view = window.lbl_result_img
            self._connect_region_signals(view)
            key = ("registered", getattr(record, "output_id", None), id(frame), self._registration_preview_generation)
            self._registration_region_key = key
            pixmap = build_display_pixmap(window, image, icc_profile=profile)
            native = pixmap if isinstance(frame, np.ndarray) and image.shape[:2] == source_shape[:2] else None
            view.set_display_pixmap(pixmap, source_size=(source_shape[1], source_shape[0]), source_key=key, source_pixmap=native)
            window.lbl_result_info.setText(f"{index + 1} / {len(window.registration_results)}")
            if getattr(window, "wipe_active", False):
                window._update_wipe_images()
            if record is not None and record.kind == "aligned":
                window.preview_result = None
            return True
        except Exception as exc:
            window.lbl_result_img.set_display_pixmap(None)
            self._registration_display_error(exc)
            return False

    def _release_registration_regions(self, key):
        if key is None or key != getattr(self, "_registration_region_key", None):
            return
        self._registration_region_key = self._result_region_target = None
        if (pending := getattr(self, "_registration_region_pending", None)) is not None:
            pending.clear()
        if (worker := getattr(self, "_registration_region_worker", None)) is not None and worker.key == key:
            worker.request_cancel()

    def _request_registration_region(self, key, request):
        window = self.window
        if key != getattr(self, "_registration_region_key", None) or getattr(window, "_shutting_down", False):
            return
        if (worker := getattr(self, "_registration_region_worker", None)) is not None:
            if worker.key == key and not worker.cancelled:
                worker.submit(request)
            else:
                self.__dict__.setdefault("_registration_region_pending", {})[request[0]] = (key, request)
            return
        if key[0] == "registered" and request[0] == "view" and self._is_result_slider_down():
            self.__dict__.setdefault("_registration_region_pending", {})[request[0]] = (key, request)
            return
        from ui.source_preview_workers import SourceRegionWorker

        if key[0] == "output":
            if (target_info := getattr(self, "_result_region_target", None)) is None:
                return
            frame, record, metadata, reg_profile, apply_icc = target_info
            target, index = "output", 0
        else:
            index = window.current_result_index
            if not 0 <= index < len(window.registration_results):
                return
            frame, record, target = window.registration_results[index], self.record_for_item(window.output_list.currentItem()), "registered"
            metadata = record.linear_dng_metadata if record is not None and record.kind == "aligned" else getattr(window, "linear_dng_metadata", None)
            apply_icc = bool(getattr(window, "enable_ui_icc_preview", True))
            reg_profile = self._record_icc_for_frame(record, index) if metadata is None else b""
        if id(frame) != key[2] or getattr(record, "output_id", None) != key[1]:
            return
        baked = bool(record is not None and record.annotations_baked)
        labels = None if baked else window.label_manager.snapshot()
        if target == "output" and labels is not None and record is not None:
            labels._snapshot_output_id = record.output_id
        wm_cfg = watermark.export_cfg(window, target=target, record=record)
        wm_meta = watermark.context_exif_meta(window, target=target, record=record, frame_index=index) if wm_cfg else None
        worker = self._registration_region_worker = SourceRegionWorker(
            frame, key, target=target, index=index, labels=labels,
            scale_cfg=None if baked else scalebar.export_cfg(window, target=target, record=record),
            watermark_cfg=wm_cfg, watermark_meta=wm_meta, metadata=metadata,
            icc_profile=shown_profile(reg_profile, apply_icc), display_profile=display_profile_for(window) if apply_icc else b"",
        )

        def ready(decoded_key, completed_request, pixels, rect):
            if not _window_unavailable(window) and decoded_key == self._registration_region_key:
                window.lbl_result_img.set_source_region(cv2_to_pixmap(pixels, apply_icc=False), rect, source_key=decoded_key, request=completed_request)

        def failed(decoded_key, message):
            if not _window_unavailable(window) and decoded_key == self._registration_region_key:
                if hasattr(window.lbl_result_img, "set_source_region_failed"):
                    window.lbl_result_img.set_source_region_failed(decoded_key)
                window.statusBar().showMessage(message)

        def finished():
            if self._registration_region_worker is worker:
                self._registration_region_worker = None
            if not _window_unavailable(window):
                self._flush_registration_regions()

        worker.ready.connect(ready)
        worker.failed.connect(failed)
        track_worker_completion(worker, _ACTIVE_REGISTRATION_REGION_WORKERS, finished)
        worker.submit(request)
        worker.start()

    def center_crop_stack(self, stack=None, *, restored=None, aligned_frames=None, alignment_code=CROP_ONLY_ALIGNMENT) -> Optional[OutputRecord]:
        window, is_align = self.window, alignment_code == ALIGN_CROP_ALIGNMENT
        frames, names, indices = window.effective_stack() if stack is None else stack
        if not frames:
            show_warning_box(window, trans.t("action_align_crop_stack" if is_align else "action_center_crop_stack"), trans.t("center_crop_stack_empty"))
            return None
        from core.stack_align_crop import center_crop_frames
        cropped = center_crop_frames(frames) if aligned_frames is None else list(aligned_frames)
        height, width = cropped[0].shape[:2]
        n_raw, label_key = len(window.raw_images), ("output_align_crop_stack" if is_align else "output_center_crop_stack")
        exifs = restored.exifs if restored is not None else slice_by_indices(window.image_source_exifs, indices, n_raw)
        profiles = current_profiles(frames, restored.profiles if restored is not None else slice_by_indices(window.image_icc_profiles, indices, n_raw))
        record = publish_aligned_stack(
            window, cropped, filenames=names, label=trans.t(label_key).format(n=len(cropped), width=width, height=height),
            frame_ids=() if restored is not None else slice_by_indices(window.label_manager.frame_ids("input"), indices, n_raw),
            icc_profile=_image_loader.common_profile_values(profiles),
            linear_dng_metadata=restored.linear_metadata if restored is not None else window.linear_dng_metadata,
            alignment_options=(alignment_code,), source_frames=frames, source_indices=indices,
            source_revision=-1 if restored is not None else window.source_revision,
            source_paths=restored.paths if restored is not None else slice_by_indices(window.image_source_paths, indices, n_raw),
            source_exif=(exifs[0] or b"") if exifs else b"", frame_exif=exifs, frame_icc_profiles=profiles, detached_source=restored is not None,
        )
        refresh_wipe(window)
        return record

    def _registration_display_error(self, exc):
        show_message_box(self.window, trans.t("msg_display_error_title"), trans.t("msg_display_registration_failed_text"), f"Error: {str(exc)}", QMessageBox.Icon.Critical)


def publish_aligned_stack(
    window, frames, *, filenames=None, icc_profile=None, source_frames=None, source_indices=None,
    source_revision=0, linear_dng_metadata=None, alignment_options=None, source_exif=b"",
    frame_exif=(), frame_icc_profiles=(), registration_details=None, label=None, frame_ids=None,
    source_paths=(), detached_source=False,
) -> Optional[OutputRecord]:
    if not frames:
        return None
    indices = source_indices or getattr(window, "registered_source_indices", ()) or range(len(frames))
    if filenames is None:
        source_names = list(getattr(window, "image_filenames", ()) or ())
        filenames = [source_names[i] if i < len(source_names) else f"frame_{i + 1:04d}.png" for i in indices]
    label = label or trans.t("output_aligned_stack").format(n=len(frames))
    record = OutputRecord.create(None, label, kind="aligned", exported=False, registration_details=registration_details)
    if not detached_source:
        record.stack_lineage = watermark.stack_lineage(window)
    record.aligned_frames, record.aligned_names = tuple(frames), tuple(filenames)
    record.aligned_frame_ids = tuple((getattr(window, "registration_frame_ids", ()) or ()) if frame_ids is None else frame_ids)
    record.aligned_shape, record.aligned_methods = tuple(frames[0].shape), tuple(alignment_options or ())
    record.linear_dng_metadata = deepcopy(linear_dng_metadata)
    record.frame_icc_profiles, record.source_paths = tuple(frame_icc_profiles or ()), tuple(source_paths)
    if source_frames is not None and len(source_frames) == len(frames):
        record.aligned_source_frames, record.aligned_source_indices = tuple(source_frames), tuple(source_indices or range(len(frames)))
        record.aligned_source_revision, record.source_exif, record.frame_exif = source_revision, bytes(source_exif or b""), tuple(frame_exif or ())
    record.icc_profile = _image_loader.stack_icc_profile(window, indices) if icc_profile is None else icc_profile
    item = window.output_manager._insert_output(None, label, record)
    window.output_list.set_aligned_stack_icon(item)
    window.output_manager._queue_stack_thumbnail(record, frames[0])
    window.aligned_stack_dir = None
    return record
