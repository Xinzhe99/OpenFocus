"""Project files reference source frames and reproducible processing settings.

Ordinary projects store processing settings. Retouch projects store verified
history and lossless assets. File-backed flat-field corrections are restored
only while their reference remains unchanged.

Lazy frames record container path, zero-based page, working scale and ordered
transforms. Legacy pathless arrays are persisted as TIFF files in the adjacent
``<project>.sources`` directory and reopened lazily without a second resize.
"""
import hashlib
import json
import os
import math
import re
import tempfile
import shutil
import stat
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from utils.file_modes import apply_default_directory_mode, apply_destination_mode

from core.algorithms import (CROP_ONLY_ALIGNMENT, fusion_algorithms, registration_algorithms,
                             get_fusion, get_registration,
                             migrate_openfocus_parameters, resolve_fusion_parameters,
                             desktop_registration_parameters)
from utils.output_sharpen import DEFAULT_SHARPEN_STRENGTH, validate_sharpen_strength
from constants import TILE_BLOCK_MIN, TILE_BLOCK_SIZE, TILE_OVERLAP, TILE_THRESHOLD

PROJECT_SUFFIX = ".ofproj"
FORMAT_VERSION = 4

_PROJECT_JSON_LIMIT = 64 * 1024 * 1024
_PROJECT_MASK_LIMIT = 256 * 1024 * 1024
_PROJECT_READ_CHUNK = 1024 * 1024


# Microsoft winnt.h non-surrogate cloud placeholder reparse tags:
# IO_REPARSE_TAG_CLOUD..IO_REPARSE_TAG_CLOUD_F (0x9000001A..0x9000F01A)
# and legacy IO_REPARSE_TAG_ONEDRIVE (0x80000021).
# Any tag with the Name Surrogate bit (0x20000000) — including symlinks,
# junctions, WSL symlinks (0xA000001D), and WCI links (0xA0000027) — as
# well as unknown or missing tags remain rejected (fail-closed).
_REPARSE_TAG_NAME_SURROGATE = 0x20000000
_IO_REPARSE_TAG_CLOUD = 0x9000001A
_IO_REPARSE_TAG_CLOUD_MASK = 0x0000F000
_IO_REPARSE_TAG_ONEDRIVE = 0x80000021


def _is_cloud_placeholder_reparse_tag(tag: int) -> bool:
    if not tag or (tag & _REPARSE_TAG_NAME_SURROGATE):
        return False
    return (
        tag == _IO_REPARSE_TAG_ONEDRIVE
        or (tag & ~_IO_REPARSE_TAG_CLOUD_MASK) == _IO_REPARSE_TAG_CLOUD
    )


def _is_reparse_point(info):
    attrs = getattr(info, "st_file_attributes", 0)
    if not (attrs & stat.FILE_ATTRIBUTE_REPARSE_POINT):
        return False
    tag = getattr(info, "st_reparse_tag", 0)
    return not _is_cloud_placeholder_reparse_tag(tag)


def _require_local_reference(path):
    if os.name != "nt":
        return
    from ctypes import windll

    # Reject network shares, mapped network drives and device namespaces
    # before asking the filesystem for metadata on an indirect reference.
    raw = os.fspath(path)
    if not os.path.isabs(raw) and not raw.startswith("\\\\"):
        raw = os.path.abspath(raw)
    path = Path(raw)
    drive = path.drive.removeprefix("\\\\?\\")
    if (not re.fullmatch(r"[a-zA-Z]:", drive) or any(":" in part for part in path.parts[1:])
            or windll.kernel32.GetDriveTypeW(drive + "\\") not in (2, 3, 5, 6)):
        raise ValueError(f"Project reference is not on a local drive: {path}")
    for parent in reversed(path.parents):
        if _is_reparse_point(parent.lstat()):
            raise ValueError(f"Project reference has a redirected parent directory: {path}")


def _project_file_chunks(path, *, max_bytes, memory_factor, should_cancel=None, reference=False):
    from core.resource_policy import require_memory

    _check_project_cancel(should_cancel)
    if reference:
        _require_local_reference(path)
    entry = os.lstat(path)
    if not stat.S_ISREG(entry.st_mode) or _is_reparse_point(entry):
        raise ValueError(f"Project input must be a regular file: {path}")
    flags = os.O_RDONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_NONBLOCK", 0)
    flags |= getattr(os, "O_NOFOLLOW", 0)
    _check_project_cancel(should_cancel)
    with os.fdopen(os.open(path, flags), "rb") as stream:
        info = os.fstat(stream.fileno())
        if not stat.S_ISREG(info.st_mode) or not os.path.samestat(entry, info):
            raise ValueError(f"Project input changed before opening: {path}")
        size = info.st_size
        if not 0 <= size <= max_bytes:
            raise ValueError(f"Project input exceeds the {max_bytes}-byte limit: {path}")
        require_memory(max(size * memory_factor, min(size, _PROJECT_READ_CHUNK) * 2))
        remaining = size
        while remaining:
            _check_project_cancel(should_cancel)
            chunk = stream.read(min(remaining, _PROJECT_READ_CHUNK))
            if not chunk:
                break
            remaining -= len(chunk)
            yield chunk
        _check_project_cancel(should_cancel)
        if remaining or stream.read(1):
            raise ValueError(f"Project input changed size while reading: {path}")


def _read_project_json(path, *, should_cancel=None, reference=False, object_pairs_hook=None):
    # Parsed containers and strings can take much more room than their JSON.
    chunks = _project_file_chunks(path, max_bytes=_PROJECT_JSON_LIMIT, memory_factor=32,
                                 should_cancel=should_cancel, reference=reference)
    return json.loads(b"".join(chunks).decode("utf-8"), object_pairs_hook=object_pairs_hook)


def _project_sensor_mask(path, *, expected_digest=None, should_cancel=None):
    digest = hashlib.sha256()
    encoded = bytearray() if expected_digest is not None else None
    for chunk in _project_file_chunks(path, max_bytes=_PROJECT_MASK_LIMIT,
                                      memory_factor=3 if encoded is not None else 0,
                                      should_cancel=should_cancel, reference=True):
        digest.update(chunk)
        if encoded is not None:
            encoded.extend(chunk)
    actual = digest.hexdigest()
    if encoded is not None:
        if actual != expected_digest:
            raise ValueError("sensor defect mask has changed: " + path)
        from utils.sensor_cleanup import load_sensor_defect_mask
        load_sensor_defect_mask(path, should_cancel, encoded=encoded)
    return actual

TEMPLATE_SUFFIX = ".oftemplate"
TEMPLATE_VERSION = 2
TEMPLATE_SETTINGS = (
    "fusion_method", "alignment_method", "stack_reverse_order",
    "base_frame_correct", "exposure_match", "exposure_match_rgb", "thread_count", "tile_enabled",
    "tile_block_size", "tile_overlap", "tile_threshold", "reg_downscale_width",
    "ai_batch_size", "method_parameters", "registration_parameters",
    "brightness_by_method", "sharpen_output", "sharpen_strength", "sensor_denoise",
    "auto_defect_repair",
)


def validate_template_settings(settings, *, old_parameters=False):
    """Validate processing settings without retaining source-specific state."""
    if not isinstance(settings, dict) or set(settings) - set(TEMPLATE_SETTINGS):
        raise ValueError("invalid template settings")
    settings = json.loads(json.dumps(settings, allow_nan=False))
    settings.setdefault("exposure_match_rgb", False)
    settings.setdefault("auto_defect_repair", False)
    for key in ("stack_reverse_order", "base_frame_correct", "exposure_match", "exposure_match_rgb",
                "tile_enabled", "sharpen_output", "sensor_denoise", "auto_defect_repair"):
        if key in settings and type(settings[key]) is not bool:
            raise ValueError(f"{key} must be boolean")
    settings["sharpen_strength"] = validate_sharpen_strength(
        settings.get("sharpen_strength", DEFAULT_SHARPEN_STRENGTH))
    for key in ("thread_count", "tile_block_size", "tile_overlap", "tile_threshold",
                "reg_downscale_width", "ai_batch_size"):
        value = settings.get(key)
        if value is None and key == "reg_downscale_width":
            continue
        minimum = (0 if key in ("thread_count", "tile_overlap")
                   else TILE_BLOCK_MIN if key == "tile_block_size" else 1)
        if key in settings and (type(value) is not int or value < minimum):
            raise ValueError(f"invalid {key}")
    if settings.get("tile_overlap", 0) >= settings.get("tile_block_size", TILE_BLOCK_SIZE):
        raise ValueError("tile overlap must be smaller than the tile size")
    _normalize_algorithm_settings(settings, legacy=False, old_parameters=old_parameters)
    return settings


def template_from_state(state):
    """Extract settings from a validated project or a window snapshot."""
    settings = state.get("settings", {})
    return validate_template_settings({key: settings[key] for key in TEMPLATE_SETTINGS if key in settings})


def atomic_json_write(path, data, *, should_cancel=None, indent=2):
    """Write JSON beside its destination and replace it only after success."""
    _check_project_cancel(should_cancel)
    fd, temporary = tempfile.mkstemp(dir=os.path.dirname(os.path.abspath(path)), suffix='.tmp')
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as stream:
            json.dump(data, stream, ensure_ascii=False, indent=indent, allow_nan=False)
            stream.write('\n')
            stream.flush()
            os.fsync(stream.fileno())
        apply_destination_mode(temporary, path)
        _check_project_cancel(should_cancel)
        os.replace(temporary, path)
    except BaseException:
        try:
            os.unlink(temporary)
        except OSError:
            pass
        raise


def save_template(window, path):
    settings = template_from_state(_collect_state(window))
    atomic_json_write(path, {"openfocus_template": TEMPLATE_VERSION, "settings": settings})


def load_template(path):
    def unique_pairs(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"duplicate field: {key}")
            result[key] = value
        return result
    data = _read_project_json(os.path.realpath(path), object_pairs_hook=unique_pairs)
    if isinstance(data, dict) and "openfocus_project" in data:
        ok, error, state = validate_project(path, require_sources=False)
        if not ok:
            raise ValueError(error)
        return template_from_state(state)
    if isinstance(data, dict) and "version" in data:
        from core.recipes import load_recipe
        recipe = load_recipe(path)
        if "project_settings" not in recipe:
            raise ValueError("recipe has no project settings")
        return validate_template_settings(recipe["project_settings"])
    if (not isinstance(data, dict) or set(data) != {"openfocus_template", "settings"}
            or type(data["openfocus_template"]) is not int
            or data["openfocus_template"] not in (1, TEMPLATE_VERSION)):
        raise ValueError("unsupported or invalid template")
    return validate_template_settings(data["settings"], old_parameters=data["openfocus_template"] == 1)


def apply_template(window, settings):
    """Apply processing settings to the currently loaded sources, untouched."""
    settings = validate_template_settings(settings)
    registrations = settings.setdefault("registration_parameters", {})
    alignment = settings.get("alignment_method", "none")
    if alignment != CROP_ONLY_ALIGNMENT:
        registrations.setdefault(alignment, {})
    settings["registration_parameters"] = {
        name: desktop_registration_parameters(name, values)
        for name, values in registrations.items()}
    before = template_from_state(_collect_state(window))
    state = _collect_state(window)
    state["settings"].update(settings)
    if settings.get("thread_count") is not None:
        # Applying a template is an explicit choice of processing settings.
        window.thread_count = int(settings["thread_count"])
    _apply_after_load(window, state)
    after = template_from_state(_collect_state(window))
    mark = getattr(window, "_mark_project_dirty", None)
    if after != before and callable(mark):
        mark()


def _finite_scalar(value, field):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"invalid {field}")
    try:
        number = float(value)
    except (OverflowError, TypeError, ValueError):
        raise ValueError(f"invalid {field}") from None
    if not math.isfinite(number):
        raise ValueError(f"invalid {field}")
    return number


def _check_project_cancel(should_cancel):
    if should_cancel is not None and should_cancel():
        from core.registration import RegistrationCancelled
        raise RegistrationCancelled()


def _validate_source_transforms(transforms, scale, *, require_sources=True, should_cancel=None):
    from utils.dust_map import load_flat_field_reference
    if not isinstance(transforms, list):
        raise ValueError("invalid source transformations")
    for item in transforms:
        _check_project_cancel(should_cancel)
        if not isinstance(item, dict):
            raise ValueError("invalid source transformations")
        operation = item.get("operation")
        if operation in ("rotate", "flip"):
            if item.get("code") not in ((0, 1, 2) if operation == "rotate" else (-1, 0, 1)):
                raise ValueError("invalid source transformations")
        elif operation == "flat_field":
            path, digest = item.get("path"), item.get("sha256")
            sigma, reference_scale = item.get("sigma"), item.get("scale")
            sigma = _finite_scalar(sigma, "source_transforms sigma")
            reference_scale = _finite_scalar(reference_scale, "source_transforms scale")
            if (not isinstance(path, str) or not os.path.isabs(path)
                    or not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest)
                    or not 1 <= sigma <= 40 or abs(reference_scale - scale) > 1e-9):
                raise ValueError("Invalid flat-field reference or working scale; export the source stack first")
            if require_sources:
                load_flat_field_reference(path, expected_hash=digest)
        else:
            raise ValueError("invalid source transformations")


def _validated_roi_selection(selection):
    """Return optional ROI metadata safe to apply after loading the stack."""
    if not isinstance(selection, dict) or type(selection.get("active")) is not bool:
        return None
    if not selection["active"]:
        return {"active": False}
    size = selection.get("size")
    rect = selection.get("rect")
    if (not isinstance(size, list) or len(size) != 2
            or any(type(side) is not int or side <= 0 for side in size)):
        return None
    if rect is not None:
        if (not isinstance(rect, list) or len(rect) != 4
                or any(type(value) is not int for value in rect)):
            return None
        x, y, w, h = rect
        if min(x, y) < 0 or min(w, h) <= 0 or x + w > size[0] or y + h > size[1]:
            return None
    return {"active": True, "size": size, "rect": rect}


def _collect_state(window, *, should_cancel=None) -> Dict[str, Any]:
    """Snapshot everything restorable from the main window."""
    from constants import app_display_version
    method = window.current_fusion_method()
    brightness = getattr(window, "brightness_option_for", None)
    crop_only = getattr(window, 'is_crop_only_selected', lambda: False)()
    alignment = CROP_ONLY_ALIGNMENT if crop_only else window.current_alignment_method()
    if method != "none":
        get_fusion(method)
    if not crop_only:
        get_registration(alignment)
    settings = {
        "fusion_method": method,
        "alignment_method": alignment,
        "stack_reverse_order": bool(getattr(window, "stack_reverse_order", False)),
        "sharpen_output": bool(getattr(window, "sharpen_output", False)),
        "sharpen_strength": getattr(window, "sharpen_strength", DEFAULT_SHARPEN_STRENGTH),
        "defect_mask_path": os.path.abspath(window.defect_mask_path) if getattr(window, "defect_mask_path", "") else "",
        "sensor_denoise": bool(getattr(window, "sensor_denoise", False)),
        # The top-level flags describe *this* method; the per-method memory
        # below is what a reopen actually restores.
        "base_frame_correct": bool(brightness("base_correct", method))
        if callable(brightness) else bool(getattr(window, "base_frame_correct", False)),
        "exposure_match": bool(brightness("exposure_match", method))
        if callable(brightness) else bool(getattr(window, "exposure_match", False)),
        "exposure_match_rgb": bool(getattr(window, "exposure_match_rgb", False)),
        "exposure_reference_index": getattr(window, "exposure_reference_index", None),
        "auto_defect_repair": bool(getattr(window, "auto_defect_repair", False)),
        "thread_count": getattr(window, "thread_count", 4),
        "tile_enabled": getattr(window, "tile_enabled", True),
        "tile_block_size": getattr(window, "tile_block_size", TILE_BLOCK_SIZE),
        "tile_overlap": getattr(window, "tile_overlap", TILE_OVERLAP),
        "tile_threshold": getattr(window, "tile_threshold", TILE_THRESHOLD),
        "reg_downscale_width": getattr(window, "reg_downscale_width", None),
        "ai_batch_size": getattr(window, "ai_batch_size", 2),
        "current_index": getattr(window, "current_display_index", -1),
        # Frames the user excluded from processing: without this a reopened
        # project silently renders a different set than the one on screen.
        "excluded_frames": sorted(
            int(i) for i in (getattr(window, "excluded_frames", set()) or set())),
        # Scale-bar calibration & style (manual value only; metadata is
        # re-detected per stack on load)
        "scale_bar_enabled": bool(getattr(window, "scale_bar_enabled", False)),
        "scale_um_per_px_manual": float(getattr(window, "scale_um_per_px_manual", 0.0) or 0.0),
        "scale_bar_position": getattr(window, "scale_bar_position", "bottom-right"),
        "scale_bar_color": getattr(window, "scale_bar_color", "auto"),
        # Full style and scope: reopening a project must reproduce the bar
        # the user committed, not fall back to defaults for the rest.
        "scale_bar_target": getattr(window, "scale_bar_target", "all"),
        "scale_bar_font_family": getattr(window, "scale_bar_font_family", ""),
        "scale_bar_font_size": float(getattr(window, "scale_bar_font_size", 0.0) or 0.0),
        "scale_bar_font_bold": bool(getattr(window, "scale_bar_font_bold", False)),
        "scale_bar_text_align": getattr(window, "scale_bar_text_align", "auto"),
        "scale_bar_custom_x": float(getattr(window, "scale_bar_custom_x", 0.95)),
        "scale_bar_custom_y": float(getattr(window, "scale_bar_custom_y", 0.95)),
        "scale_bar_calibration_mode": (
            "manual" if float(getattr(window, "scale_um_per_px_manual", 0.0) or 0.0) > 0
            else "metadata"),
    }
    from utils import watermark
    settings["watermark"] = watermark.settings_from_window(window)
    settings["watermark"]["outputs"] = watermark.record_configs(window)
    if settings["defect_mask_path"]:
        settings["defect_mask_sha256"] = _project_sensor_mask(
            settings["defect_mask_path"], should_cancel=should_cancel)
    settings["method_parameters"] = {
        spec.id: resolve_fusion_parameters(spec.id, window.fusion_parameters_for(spec.id))
        for spec in fusion_algorithms()}
    registration_for = getattr(window, "registration_parameters_for", None)
    memory = getattr(window, "_registration_parameters_by_method", {})
    settings["registration_parameters"] = {
        spec.id: (registration_for(spec.id) if callable(registration_for)
                  else desktop_registration_parameters(spec.id, memory.get(spec.id)))
        for spec in registration_algorithms()}
    from utils.settings_store import brightness_memory_to_json
    settings["brightness_by_method"] = json.loads(brightness_memory_to_json(
        getattr(window, "_brightness_by_method", {})))
    labels = {}
    lm = getattr(window, "label_manager", None)
    if lm is not None and hasattr(lm, "export_state"):
        labels = lm.export_state()
    # Absolute paths: image_filenames are base names relative to the source
    # folder, and appended frames may come from several folders. The loader
    # keeps the real path of every frame; fall back to joining the current
    # folder (and finally to the bare name) when that record is unavailable.
    folder = getattr(window, "current_folder_path", "") or ""
    recorded = list(getattr(window, "image_source_paths", None) or [])
    names = list(getattr(window, "image_filenames", []))
    images = list(getattr(window, "raw_images", ()) or ())
    if not names:
        names = [f"frame_{index + 1:04d}.tif" for index in range(len(images))]
    paths = []
    for i, name in enumerate(names):
        image = images[i] if i < len(images) else None
        descriptor_path = getattr(image, "path", None)
        if descriptor_path:
            paths.append(descriptor_path)
            continue
        if i < len(recorded) and recorded[i] and os.path.isfile(recorded[i]):
            paths.append(recorded[i])
            continue
        cand = os.path.join(folder, name)
        if os.path.isfile(cand):
            paths.append(cand)
            continue
        # 多页 TIFF 的每帧是合成名（X_page_NNN.tif），磁盘上只有容器
        # X.tif——不映射回容器的话工程永远校验失败，快照也无法恢复
        mapped = _multipage_container_for(name, folder)
        paths.append(mapped if mapped else name)
    # Decode each container once; a separate ordered frame list preserves
    # deleted, repeated and reordered TIFF pages without expanding N pages N times.
    source_indices = {}
    sources = []
    frame_order = []
    baseline = getattr(getattr(window, "source_manager", None), "_stack_baseline", None)
    snapshot_scales = {}
    if baseline:
        for image in baseline["images"]:
            if getattr(image, "path", None) and image.scale != baseline["scale"]:
                key = (os.path.normcase(os.path.abspath(image.path)), image.page)
                snapshot_scales[key] = baseline["scale"] / image.scale
    fusion_masks = getattr(window, 'fusion_masks', {})
    for index, (path, name) in enumerate(zip(paths, names)):
        path = os.path.abspath(path)
        key = os.path.normcase(path)
        if key not in source_indices:
            source_indices[key] = len(sources)
            sources.append(path)
        frame = {"source": source_indices[key], "name": name}
        if index in fusion_masks:
            frame['fusion_mask'] = fusion_masks[index]
        image = images[index] if index < len(images) else None
        if getattr(image, "path", None):
            frame["page"] = getattr(image, "page", None)
            frame["scale"] = float(image.scale)
            frame["transforms"] = list(image.transforms)
            snapshot_scale = snapshot_scales.get((key, image.page))
            if snapshot_scale is not None:
                frame.update(snapshot=True, snapshot_scale=snapshot_scale)
        frame_order.append(frame)
    capture_roi = getattr(window, "capture_roi_selection", None)
    roi = _validated_roi_selection(capture_roi()) if capture_roi is not None else None
    return {
        "openfocus_project": FORMAT_VERSION,
        "app_version": app_display_version(),
        "sources": sources,
        "source_folders": [os.path.dirname(path) for path in sources],
        "scale_factor": getattr(window, "current_scale_factor", 1.0),
        "source_px_um": getattr(window, "source_px_um", None),
        "linear_raw": getattr(window, "linear_dng_metadata", None) is not None,
        "settings": settings,
        "labels": labels,
        "frame_order": frame_order,
        "source_transforms": list(getattr(window, "source_transforms", [])),
        "unrecoverable_source_changes": list(getattr(window, "unrecoverable_source_changes", [])),
        **({"roi_selection": roi} if roi is not None else {}),
    }


def _multipage_container_for(name: str, folder: str) -> str:
    """Map a synthetic multi-page frame name (X_page_NNN.tif, emitted by
    core.image_loader for each TIFF page) back to its container file."""
    m = re.match(r"^(.*)_page_\d{3,}\.(tif|tiff)$", name, re.IGNORECASE)
    if not m:
        return ""
    for ext in dict.fromkeys((m.group(2), m.group(2).lower(), m.group(2).upper(), "tif", "tiff", "TIF", "TIFF")):
        cand = os.path.join(folder, f"{m.group(1)}.{ext}")
        if os.path.isfile(cand):
            return cand
    return ""


def _owned_sidecars(project_path, *, should_cancel=None, reference=False):
    """Read only explicitly recorded, safe sidecars belonging to this project."""
    root = os.path.abspath(str(project_path) + ".sources")
    try:
        document = _read_project_json(project_path, should_cancel=should_cancel, reference=reference)
        manifest = document.get("owned_sidecars", [])
    except (OSError, ValueError, AttributeError, MemoryError, RecursionError):
        return set()
    if not isinstance(manifest, list):
        return set()
    owned = set()
    for relative in manifest:
        _check_project_cancel(should_cancel)
        if not isinstance(relative, str) or os.path.isabs(relative):
            continue
        parts = relative.replace("\\", "/").split("/")
        if len(parts) != 2 or any(part in ("", ".", "..") for part in parts):
            continue
        directory = os.path.join(root, parts[0])
        filename = os.path.join(directory, parts[1])
        if os.path.islink(root) or os.path.islink(directory) or os.path.islink(filename):
            continue
        if os.path.commonpath((root, os.path.abspath(filename))) == root and os.path.isfile(filename):
            owned.add(os.path.abspath(filename))
    return owned


def _foreign_sidecar(source, project_path, owned_by_project, *, should_cancel=None):
    source = os.path.abspath(source)
    root = os.path.dirname(os.path.dirname(source))
    if not root.endswith(".sources"):
        return False
    owner = root[:-len(".sources")]
    if os.path.normcase(os.path.abspath(owner)) == os.path.normcase(os.path.abspath(project_path)):
        return False
    if owner not in owned_by_project:
        owned_by_project[owner] = _owned_sidecars(owner, should_cancel=should_cancel, reference=True)
    return source in owned_by_project[owner]


def _remove_owned_files(files):
    for path in files:
        directory = os.path.dirname(path)
        root = os.path.dirname(directory)
        if os.path.islink(root) or os.path.islink(directory) or os.path.islink(path):
            continue
        try:
            os.unlink(path)
        except FileNotFoundError:
            pass
        try:
            os.rmdir(directory)
        except OSError:
            pass

def _retire_owned_files(files):
    from core.source_frames import retire_owned_files
    for path in files:
        retire_owned_files((path,), lambda path=path: _remove_owned_files((path,)))


def remove_project_snapshot(path):
    """Remove a recovery snapshot, then retire only its recorded sidecars."""
    owned = _owned_sidecars(path)
    try:
        os.remove(path)
    except FileNotFoundError:
        return
    _retire_owned_files(owned)


def _persist_pathless_sources(window, state, project_path, created, directories, *,
                              private=False, should_cancel=None):
    """Create a private generation for in-memory and foreign-owned sources."""
    import numpy as np
    from utils.frame_pixels import run_pixel_worker
    from utils.image_utils import imwrite_auto
    pending = []
    owned_by_project = {}
    recorded = list(getattr(window, "image_source_paths", ()) or ())
    for index, frame in enumerate(state["frame_order"]):
        _check_project_cancel(should_cancel)
        source = state["sources"][frame["source"]]
        image = window.raw_images[index]
        pathless = (not os.path.isfile(source) and isinstance(image, np.ndarray)
                    and not (index < len(recorded) and recorded[index]))
        if pathless or _foreign_sidecar(source, project_path, owned_by_project,
                                        should_cancel=should_cancel):
            pending.append((index, image, source, pathless))
    if not pending:
        return
    root = os.path.abspath(str(project_path) + ".sources")
    directory_mode = 0o700 if private else 0o777
    if not private and os.name != 'nt':
        try:
            previous_mode = os.stat(project_path).st_mode
        except FileNotFoundError:
            previous_mode = 0
        if stat.S_ISREG(previous_mode):
            # Keep new source snapshots within the existing project's access.
            file_mode = 0o600 | (previous_mode & 0o066)
            directory_mode = file_mode | ((file_mode & 0o444) >> 2) | ((file_mode & 0o222) >> 1)

    def persist():
        os.makedirs(root, mode=directory_mode, exist_ok=True)
        if os.path.islink(root):
            raise OSError("Project sidecar directory is a symbolic link")
        directory = tempfile.mkdtemp(prefix="generation-", dir=root)
        directories.add(directory)
        paths = {}
        for index, image, source, pathless in pending:
            _check_project_cancel(should_cancel)
            fd, destination = tempfile.mkstemp(suffix=".tif", dir=directory)
            created.add(destination)
            os.close(fd)
            if pathless:
                if not imwrite_auto(destination, image, exif=b""):
                    raise OSError("Cannot preserve project source: " + destination)
            else:
                shutil.copyfile(source, destination)
            paths[index] = (destination, pathless)
        return paths
    paths = run_pixel_worker(window, "OpenFocus project", persist)
    sources, folders, order = [], [], []
    for index, frame in enumerate(state["frame_order"]):
        source, pathless = paths.get(index, (state["sources"][frame["source"]], False))
        updated = dict(frame, source=len(sources))
        if pathless:
            updated.update(page=0, snapshot=True, snapshot_scale=state["scale_factor"])
        sources.append(source)
        folders.append(os.path.dirname(source))
        order.append(updated)
    state.update(sources=sources, source_folders=folders, frame_order=order)
    return directory_mode


def save_project(window, path: str, *, recovery_document=None,
                 private=False, should_cancel=None) -> Tuple[bool, str]:
    """Write the current session state to an .ofproj file.

    ``private`` keeps the file and its sidecars readable by the owner only
    (the crash-recovery snapshot) and skips the disk sync, which would
    otherwise run on the GUI thread after every load and render. A project
    the user saves gets the mode a plain ``open()`` would give it.
    """
    if not getattr(window, "raw_images", []):
        return False, "no images loaded"
    limitations = getattr(window, "unrecoverable_source_changes", [])
    if limitations:
        return False, "Export the processed source stack before saving a project: " + "; ".join(limitations)
    from utils.path_identity import same_path
    created, directories = set(), set()
    committed = False
    try:
        state = _collect_state(window, should_cancel=should_cancel)
        if any(same_path(path, source) for source in state["sources"]):
            return False, "Cannot overwrite a source image"
        old_owned = _owned_sidecars(path, should_cancel=should_cancel)
        if recovery_document is not None:
            _validate_recovery_document(recovery_document)
            state["recovery_document"] = dict(recovery_document)
        directory_mode = _persist_pathless_sources(window, state, path, created, directories,
                                                  private=private, should_cancel=should_cancel)
        _validate_source_transforms(state.get("source_transforms", []), state["scale_factor"],
                                    should_cancel=should_cancel)
        missing = [source for source in state["sources"] if not os.path.isfile(source)]
        if missing:
            return False, "Source file is unavailable: " + missing[0]
        from core.image_loader import ImageStackLoader
        videos = [source for source in state["sources"]
                  if os.path.splitext(source)[1].lower() in ImageStackLoader.SUPPORTED_VIDEO_FORMATS]
        if videos and len(state["sources"]) != 1:
            return False, "Export the mixed video/image source stack before saving a project"
        referenced = {os.path.abspath(source) for source in state["sources"]}
        retained = (old_owned & referenced) | created
        root = os.path.abspath(str(path) + ".sources")
        state["owned_sidecars"] = sorted(os.path.relpath(source, root) for source in old_owned | created)
        # 原子写：快照写入中途断电/被杀留下的截断文件会让
        # validate_project 拒绝它——恰好废掉崩溃恢复存在的意义
        fd, tmp = tempfile.mkstemp(
            suffix=".ofproj.tmp", dir=os.path.dirname(os.path.abspath(path)) or ".")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(state, f, ensure_ascii=False, indent=2)
                if not private:
                    f.flush()
                    os.fsync(f.fileno())
            if not private:
                apply_destination_mode(tmp, path)
                # Match the manifest's individual ACL entries before making
                # the generation accessible under its directory policy.
                for sidecar in created:
                    apply_destination_mode(sidecar, tmp)
                for directory in directories:
                    apply_default_directory_mode(directory, limit=directory_mode)
            _check_project_cancel(should_cancel)
            os.replace(tmp, path)
        except BaseException:
            try:
                os.unlink(tmp)
            except OSError:
                pass
            raise
        committed = True
        try:
            _retire_owned_files(old_owned - retained)
        except OSError:
            from utils.logging_setup import get_logger
            get_logger(__name__).warning("Could not retire old project sidecars", exc_info=True)
        return True, path
    except (OSError, TypeError, ValueError, MemoryError) as exc:
        return False, str(exc)
    finally:
        if not committed:
            _remove_owned_files(created)
            for directory in directories:
                try:
                    os.rmdir(directory)
                except OSError:
                    pass


def _resolve_sources(state: Dict[str, Any], project_dir: str, *, should_cancel=None) -> Optional[List[str]]:
    """Locate every recorded frame. Returns the aligned path list, or None.
    Legacy generated video paths are relative to the working directory.
    Other relative paths resolve from the project or its recorded folders.
    Missing absolute references require explicit relocation.
    """
    recorded_folders = state.get("source_folders") or []
    sources = state["sources"]
    if len(sources) == 1 and not os.path.isabs(sources[0]):
        from core.image_loader import ImageStackLoader

        recorded = sources[0]
        if os.path.splitext(recorded)[1].lower() in ImageStackLoader.SUPPORTED_VIDEO_FORMATS:
            app_version = state.get("app_version")
            # Older saves copied the video import argument and its dirname
            # verbatim, including an empty folder for a bare filename.
            if (isinstance(app_version, str) and app_version
                    and recorded_folders == [os.path.dirname(recorded)]):
                source = recorded
            elif recorded_folders and recorded_folders[0]:
                source = os.path.join(project_dir, str(recorded_folders[0]), os.path.basename(recorded))
            else:
                source = os.path.join(project_dir, recorded)
            # A video must use the selected location even if another file
            # with the same name exists next to the project.
            source = os.path.abspath(source)
            return [source] if _project_source_exists(source, should_cancel) else None

    resolved: List[str] = []
    for i, recorded in enumerate(sources):
        name = os.path.basename(recorded)
        candidates = [recorded] if os.path.isabs(recorded) else []
        if not os.path.isabs(recorded):
            if i < len(recorded_folders) and recorded_folders[i]:
                # A relative folder is relative to the project, not the CWD.
                candidates.append(os.path.join(project_dir, str(recorded_folders[i]), name))
            candidates.append(os.path.join(project_dir, recorded))
        hit = next((c for c in candidates if c and _project_source_exists(c, should_cancel)), None)
        if hit is None:
            return None
        resolved.append(os.path.abspath(hit))
    return resolved


def _project_source_exists(path, should_cancel):
    _check_project_cancel(should_cancel)
    return os.path.isfile(path)


def _validate_recovery_document(document):
    if (not isinstance(document, dict) or set(document) != {"version", "project_path", "dirty"}
            or type(document["version"]) is not int or document["version"] != 1
            or not isinstance(document["project_path"], str) or type(document["dirty"]) is not bool):
        raise ValueError("invalid recovery_document")


def validate_project(path: str, source_root: Optional[str] = None, *, require_sources=True,
                     should_cancel=None, allow_retouch=False) -> Tuple[bool, str, Dict[str, Any]]:
    """Read and validate a project file. Returns (ok, error, state).

    The resolved paths are stored back into the state as `resolved_sources`,
    so apply_project() opens exactly the frames that were found here."""
    _check_project_cancel(should_cancel)
    try:
        state = _read_project_json(os.path.realpath(path), should_cancel=should_cancel)
    except (OSError, ValueError, MemoryError, RecursionError) as exc:
        return False, f"cannot read project: {exc}", {}
    if not isinstance(state, dict) or "openfocus_project" not in state:
        return False, "not an OpenFocus project file", {}
    version = state.get("openfocus_project")
    if not isinstance(version, int) or not 1 <= version <= FORMAT_VERSION:
        return False, "unsupported project format version", {}
    if "retouch_session" in state:
        if not allow_retouch:
            return False, "Open a resumable retouch project in the desktop retouch workspace", {}
        from utils.retouch_project import validate_retouch_project_state
        try:
            validate_retouch_project_state(path, state)
        except (OSError, ValueError) as exc:
            return False, str(exc), {}
        _check_project_cancel(should_cancel)
        return True, "", state
    try:
        if "recovery_document" in state:
            _validate_recovery_document(state["recovery_document"])
    except ValueError as exc:
        return False, str(exc), {}
    sources = state.get("sources", [])
    if not isinstance(sources, list) or not sources or not all(
            isinstance(p, str) and p for p in sources):
        return False, "project contains no valid sources", {}
    if not isinstance(state.get("source_folders", []), list):
        return False, "invalid source folders", {}
    if not isinstance(state.get("settings", {}), dict) or not isinstance(state.get("labels", {}), dict):
        return False, "invalid project settings or labels", {}
    if type(state.get("linear_raw", False)) is not bool:
        return False, "invalid linear RAW setting", {}
    source_px_um = state.get("source_px_um")
    try:
        if source_px_um is not None and _finite_scalar(source_px_um, "source_px_um") <= 0:
            raise ValueError("invalid source_px_um")
    except ValueError as exc:
        return False, str(exc), {}
    roi = _validated_roi_selection(state.pop("roi_selection", None))
    if roi is not None:
        state["roi_selection"] = roi
    settings = state.setdefault("settings", {})
    settings.setdefault("exposure_match_rgb", False)
    if type(settings["exposure_match_rgb"]) is not bool:
        return False, "invalid inter-frame RGB balancing setting", {}
    settings.setdefault("auto_defect_repair", False)
    if type(settings["auto_defect_repair"]) is not bool:
        return False, "invalid automatic defect repair setting", {}
    if type(settings.get("sharpen_output", False)) is not bool:
        return False, "invalid output sharpening setting", {}
    try:
        settings["sharpen_strength"] = validate_sharpen_strength(
            settings.get("sharpen_strength", DEFAULT_SHARPEN_STRENGTH))
    except ValueError as exc:
        return False, str(exc), {}
    mask_path = settings.get("defect_mask_path", "")
    digest = settings.get("defect_mask_sha256", "")
    if (not isinstance(mask_path, str) or type(settings.get("sensor_denoise", False)) is not bool
            or (mask_path and (not os.path.isabs(mask_path) or not isinstance(digest, str)
                               or not re.fullmatch(r"[0-9a-f]{64}", digest)))
            or (not mask_path and digest)):
        return False, "invalid sensor cleanup settings", {}
    if mask_path and require_sources:
        try:
            _project_sensor_mask(mask_path, expected_digest=digest, should_cancel=should_cancel)
        except (OSError, ValueError, MemoryError) as exc:
            return False, str(exc), {}
    frames = state.get("frame_order")
    if frames is not None and (not isinstance(frames, list) or not frames or any(
            not isinstance(frame, dict)
            or not isinstance(frame.get("source"), int)
            or not 0 <= frame["source"] < len(sources)
            or not isinstance(frame.get("name"), str)
            or (frame.get("page") is not None and
                (type(frame["page"]) is not int or frame["page"] < 0)) for frame in frames)):
        return False, "invalid project frame order", {}
    reference = settings.setdefault("exposure_reference_index", None)
    if reference is not None and (type(reference) is not int or reference < 0
                                  or (frames is not None and reference >= len(frames))):
        return False, "invalid exposure matching reference frame", {}
    try:
        for frame in frames or ():
            _check_project_cancel(should_cancel)
            if type(frame.get("snapshot", False)) is not bool:
                raise ValueError("invalid source snapshot")
            for key in ("scale", "snapshot_scale"):
                if key in frame:
                    if _finite_scalar(frame[key], f"frame {key}") <= 0:
                        raise ValueError(f"invalid frame {key}")
            if "transforms" in frame:
                if not isinstance(frame["transforms"], list):
                    raise ValueError("invalid frame transformations")
                for operation in frame["transforms"]:
                    if not isinstance(operation, dict):
                        raise ValueError("invalid frame transformations")
                    if operation.get("operation") == "resize":
                        if any(type(operation.get(key)) is not int or operation[key] <= 0 for key in ("width", "height")):
                            raise ValueError("invalid frame dimensions")
                    elif operation.get("operation") in ("rotate", "flip"):
                        _validate_source_transforms([operation], frame.get("scale", 1.0), require_sources=False)
                    else:
                        raise ValueError("invalid frame transformations")
            if 'fusion_mask' in frame:
                from core.fusion_masks import validate_mask_strokes

                frame['fusion_mask'] = validate_mask_strokes(frame['fusion_mask'])
    except (ValueError, TypeError) as exc:
        return False, str(exc), {}
    project_dir = os.path.dirname(os.path.abspath(path))
    if require_sources:
        resolved = (_relocated_sources(state, source_root, project_dir, should_cancel=should_cancel)
                    if source_root is not None else
                    _resolve_sources(state, project_dir, should_cancel=should_cancel))
        if resolved is None:
            missing = [p for p in sources if not _project_source_exists(p, should_cancel)] or sources
            return False, f"{len(missing)} source file(s) missing:\n" + "\n".join(missing), {}
        state["resolved_sources"] = resolved

    # Numeric settings reach int()/float() casts inside Qt slots; a
    # hand-edited .ofproj must not crash the app there. Coerce here so
    # apply_project only ever sees clean types.
    def _num(key, cast, default):
        try:
            settings[key] = cast(settings.get(key, default))
        except (TypeError, ValueError, OverflowError):
            settings[key] = default

    try:
        _normalize_algorithm_settings(settings, legacy=version < 3, old_parameters=version < 4)
        registrations = settings["registration_parameters"]
        settings["registration_parameters"] = {
            spec.id: desktop_registration_parameters(spec.id, registrations.get(spec.id))
            for spec in registration_algorithms()}
        state['openfocus_project'] = FORMAT_VERSION
    except (TypeError, ValueError) as exc:
        return False, str(exc), {}
    _num("thread_count", int, 4)
    _num("tile_block_size", int, TILE_BLOCK_SIZE)
    if settings["tile_block_size"] < TILE_BLOCK_MIN:
        # Smaller tiles than Advanced Settings allows split a frame into
        # millions of tiles, and apply_project saves the value for later sessions.
        settings["tile_block_size"] = TILE_BLOCK_SIZE
    _num("tile_overlap", int, TILE_OVERLAP)
    _num("tile_threshold", int, TILE_THRESHOLD)
    _num("reg_downscale_width", int, 1024)
    _num("ai_batch_size", int, 2)
    for key, default in (("scale_um_per_px_manual", 0.0), ("scale_bar_font_size", 0.0),
                         ("scale_bar_custom_x", 0.95), ("scale_bar_custom_y", 0.95)):
        _num(key, float, default)
        if not math.isfinite(settings[key]):
            settings[key] = default
    if not isinstance(settings.get("excluded_frames", []), list):
        return False, "invalid excluded frame list", {}
    _num("current_index", int, -1)
    try:
        state["scale_factor"] = float(state.get("scale_factor", 1.0))
    except OverflowError:
        return False, "invalid scale_factor", {}
    except (TypeError, ValueError):
        state["scale_factor"] = 1.0
    if not math.isfinite(state["scale_factor"]) or not 0 < state["scale_factor"] <= 1:
        return False, "invalid scale_factor", {}
    try:
        _validate_source_transforms(state.get("source_transforms", []), state["scale_factor"],
                                    require_sources=require_sources, should_cancel=should_cancel)
    except (OSError, ValueError) as exc:
        return False, str(exc), {}
    _check_project_cancel(should_cancel)
    return True, "", state


def _normalize_algorithm_settings(settings, *, legacy=True, old_parameters=False):
    """Strict canonical validation with legacy fields translated only on read."""
    method = settings.get("fusion_method", "none")
    if method != "none":
        get_fusion(method)
    alignment = settings.get("alignment_method")
    if alignment is None:
        alignment = ("both" if settings.get("align_homography") and settings.get("align_ecc")
                     else "ecc" if settings.get("align_ecc")
                     else "homography" if settings.get("align_homography") else "none")
    if alignment != CROP_ONLY_ALIGNMENT:
        get_registration(alignment)
    settings["alignment_method"] = alignment
    parameters = settings.get("method_parameters", {})
    registrations = settings.get("registration_parameters", {})
    brightness = settings.get("brightness_by_method", {})
    if not all(isinstance(value, dict) for value in (parameters, registrations, brightness)):
        raise ValueError("invalid method, registration or brightness parameters")
    canonical = {}
    brightness = {option: dict(values) if isinstance(values, dict) else values
                  for option, values in brightness.items()}
    for name, values in parameters.items():
        get_fusion(name)
        if not isinstance(values, dict):
            raise ValueError(f"invalid method parameters: {name}")
        values = dict(values)
        if legacy:
            if "kernel_size" in values:
                kernel = values["kernel_size"]
                if isinstance(kernel, bool) or not isinstance(kernel, int) or kernel < 1:
                    raise ValueError("invalid legacy method kernel")
            if "smoothing" in values:
                smoothing = values["smoothing"]
                if isinstance(smoothing, bool) or not isinstance(smoothing, (int, float)) \
                        or not math.isfinite(smoothing) or not 0 <= smoothing <= 8:
                    raise ValueError("invalid legacy method smoothing")
            declared = {parameter.key for parameter in get_fusion(name).parameters}
            if name in ('openfocus_a', 'openfocus_b'):
                declared.add('kernel_size')
            # Historical snapshots emitted unused kernel/smoothing copies.
            if "kernel_size" not in declared:
                values.pop("kernel_size", None)
            if name not in ("openfocus_a", "openfocus_b", "openfocus_c"):
                values.pop("smoothing", None)
            for option in ("exposure_match", "base_correct"):
                if option in values:
                    brightness.setdefault(option, {})[name] = values.pop(option)
            if "smoothing" in values:
                smoothing = values.pop("smoothing")
                key = "depth_smoothing" if name == "openfocus_b" else "blend_smoothing"
                values.setdefault(key, smoothing)
        if old_parameters and not legacy and name in ('openfocus_a', 'openfocus_b', 'openfocus_c'):
            unknown = set(values) & {'radius', 'smoothing', 'feather'}
            if unknown:
                raise ValueError(f"invalid legacy method parameters: {sorted(unknown)}")
        canonical[name] = values
    if legacy:
        for old, owner, key in (("ai_mode", "stackmffv3", "mode"),
                                ("dtcwt_levels", "dtcwt", "N")):
            if old in settings:
                canonical.setdefault(owner, {}).setdefault(key, settings[old])
    # The selected legacy scalar describes only the selected method.
    if method != "none":
        spec = get_fusion(method)
        values = canonical.setdefault(method, {})
        declared = {parameter.key for parameter in spec.parameters}
        if legacy and method in ('openfocus_a', 'openfocus_b', 'openfocus_c'):
            declared.add('depth_smoothing' if method == 'openfocus_b' else 'blend_smoothing')
            if method != 'openfocus_c':
                declared.add('kernel_size')
        if legacy and "kernel_size" in settings and "kernel_size" in declared:
            kernel = settings["kernel_size"]
            if isinstance(kernel, bool) or not isinstance(kernel, int) or kernel < 1:
                raise ValueError("invalid legacy method kernel")
            values.setdefault("kernel_size", kernel - 1 if kernel % 2 == 0 else kernel)
        for old, key in (("ofb_depth_smoothing", "depth_smoothing"),
                         ("of_blend_smoothing", "blend_smoothing")):
            if legacy and old in settings and key in declared:
                values.setdefault(key, settings[old])
        for old, option in (("base_frame_correct", "base_correct"),
                            ("exposure_match", "exposure_match")):
            if old in settings:
                brightness.setdefault(option, {}).setdefault(method, settings[old])
    for option, values in brightness.items():
        if option not in ("exposure_match", "base_correct") or not isinstance(values, dict):
            raise ValueError("invalid method brightness")
        for name, value in values.items():
            if name != "none":
                get_fusion(name)
            if not isinstance(value, bool):
                raise ValueError("invalid method brightness")
    settings["method_parameters"] = {}
    for name, values in canonical.items():
        if old_parameters:
            values = migrate_openfocus_parameters(name, values)
        resolved = resolve_fusion_parameters(name, values)
        if name == "stackmffv3":
            # Legacy processing settings omitted the scale. Apply the default
            # even when the destination already remembers a different scale.
            values.setdefault("inference_scale", resolved["inference_scale"])
        settings["method_parameters"][name] = {key: resolved[key] for key in values}
    for name, values in registrations.items():
        if not isinstance(values, dict):
            raise ValueError(f"invalid registration parameters: {name}")
    settings["registration_parameters"] = {}
    for name, values in registrations.items():
        resolved = desktop_registration_parameters(name, values)
        settings["registration_parameters"][name] = {key: resolved[key] for key in values}
    settings["brightness_by_method"] = brightness


def _relocated_sources(state, root, project_dir, *, should_cancel=None):
    """Map one selected replacement root without guessing among basenames."""
    sources = state.get("sources", [])
    if not sources:
        return None
    absolute = [os.path.abspath(path if os.path.isabs(path)
                                else os.path.join(project_dir, path)) for path in sources]
    try:
        old_root = os.path.commonpath([os.path.dirname(path) for path in absolute])
    except ValueError:
        return None
    mapped = [os.path.abspath(os.path.join(root, os.path.relpath(path, old_root)))
              for path in absolute]
    return mapped if all(_project_source_exists(path, should_cancel) for path in mapped) else None


def validate_project_for_open(window, path):
    """Offer a relocation map for explicit confirmation before loading pixels."""
    ok, error, state = validate_project(path, allow_retouch=True)
    if ok or "source file(s) missing:" not in error:
        return ok, error, state
    from PyQt6.QtWidgets import QMessageBox
    from utils.file_dialogs import FileDialog
    from locales import trans
    from utils.ui_utils import style_message_box
    root = FileDialog.getExistingDirectory(window, trans.t("project_relocate_title"),
                                             os.path.dirname(os.path.abspath(path)))
    if not root:
        return False, "", {}
    ok, error, state = validate_project(path, source_root=root)
    if not ok:
        return ok, error, state
    mapping = list(zip(state["sources"], state["resolved_sources"]))
    box = QMessageBox(window)
    style_message_box(box)
    box.setWindowTitle(trans.t("project_relocate_title"))
    box.setText(trans.t("project_relocate_confirm").format(count=len(mapping)))
    descriptions = [f"{before}\n→ {after}" for before, after in mapping]
    box.setInformativeText("\n\n".join(descriptions[:5]))
    box.setDetailedText("\n\n".join(descriptions))
    accept = box.addButton(trans.t("btn_continue"), QMessageBox.ButtonRole.AcceptRole)
    cancel = box.addButton(trans.t("btn_cancel_generic"), QMessageBox.ButtonRole.RejectRole)
    box.setDefaultButton(cancel)
    box.exec()
    if box.clickedButton() is not accept:
        return False, "", {}
    replacements = {os.path.normcase(os.path.abspath(before)): os.path.normcase(os.path.abspath(after))
                    for before, after in mapping}
    for label in state.get("labels", {}).get("labels_v2", []):
        if not isinstance(label, dict) or not isinstance(label.get("frame_ids"), list):
            continue
        identities = []
        for identity in label["frame_ids"]:
            origin, separator, name = identity.rpartition("::")
            identities.append(replacements.get(origin, origin) + separator + name)
        label["frame_ids"] = identities
    state["sources_relocated"] = True
    return True, "", state


def apply_project(window, state: Dict[str, Any],
                  on_loaded=None, on_error=None, *, crash_restore=False) -> None:
    """Load the project's sources and restore settings/labels/index.

    `on_loaded` runs only after lazy frames and their settings are installed;
    asynchronous failures reach `on_error` before replacing the current stack.
    """
    sources: List[str] = state.get("resolved_sources") or state["sources"]

    from core.image_loader import ImageStackLoader
    videos = [p for p in sources if os.path.splitext(p)[1].lower() in ImageStackLoader.SUPPORTED_VIDEO_FORMATS]
    if videos and len(sources) != 1:
        raise ValueError("Mixed video/image projects require exporting the source stack first")
    if crash_restore:
        loader = window.image_loader

        def prepare(options, should_cancel):
            return _prepare_project_frames(loader, state, options, should_cancel=should_cancel)
    else:
        def prepare(options):
            return _prepare_project_load(window, state, options)

    def installed():
        _apply_after_load(window, state)
        roi = _validated_roi_selection(state.get("roi_selection"))
        if roi and roi["active"]:
            window.restore_roi_selection(roi)
        if on_loaded is not None:
            on_loaded()

    window.source_manager._start_load_worker(
        **({"video": sources[0]} if videos else {"filepaths": list(sources)}),
        scale=float(state.get("scale_factor", 1.0) or 1.0),
        append=False,
        linear_raw=state.get("linear_raw", False),
        crash_restore=crash_restore,
        prepare_options=prepare,
        on_error=on_error,
        on_success=installed,
    )


def _prepare_project_load(window, state, options):
    from utils.frame_pixels import run_pixel_worker
    return run_pixel_worker(window, "OpenFocus project",
                            lambda: _prepare_project_frames(window.image_loader, state, options))


def _prepare_project_frames(loader, state, options, *, should_cancel=None):
    """Order lazy frames and replay descriptors before publishing the stack."""
    from core.source_frames import transform_frame, materialize_frames, scan_source
    sources = state.get("resolved_sources") or state["sources"]
    paths = list(getattr(loader, "image_paths", []))
    frames = state.get("frame_order")
    decoded = {os.path.normcase(os.path.abspath(path)) for path in paths}
    for source in sources:
        _check_project_cancel(should_cancel)
        if os.path.normcase(os.path.abspath(source)) not in decoded:
            raise ValueError("Project source could not be decoded: " + source)
    if frames is not None:
        lookup = {(os.path.normcase(os.path.abspath(path)), name): i
                  for i, (path, name) in enumerate(zip(paths, options.filenames))}
        order = []
        page_lookup = {(os.path.normcase(os.path.abspath(path)), getattr(image, "page", None)): i
                       for i, (path, image) in enumerate(zip(paths, options.base_images))}
        for frame in frames:
            _check_project_cancel(should_cancel)
            source = os.path.normcase(os.path.abspath(sources[frame["source"]]))
            key = (source, frame["name"])
            match = (page_lookup.get((source, frame.get("page")))
                     if "page" in frame else lookup.get(key))
            if match is None:
                raise ValueError("Project frame could not be decoded: " + frame["name"])
            order.append(match)
        profiles = tuple(getattr(loader, "source_icc_profiles", ()) or ())
        options.source_icc_profiles = tuple(
            profiles[i] if i < len(profiles) else b"" for i in order)
        exifs = tuple(getattr(options, "source_exifs", ()) or ())
        if exifs:
            options.source_exifs = tuple(exifs[i] if i < len(exifs) else b"" for i in order)
        options.filenames = [frame["name"] for frame in frames]
        options.base_images = [options.base_images[i] for i in order]
        paths = [paths[i] for i in order]
        if any(frame.get("snapshot") or ("scale" in frame and frame["scale"] != getattr(image, "scale", None))
               for frame, image in zip(frames, options.base_images)):
            restored = []
            for index, (frame, image) in enumerate(zip(frames, options.base_images)):
                _check_project_cancel(should_cancel)
                scale = frame.get("scale", 1.0 if frame.get("snapshot") else getattr(image, "scale", 1.0))
                if frame.get("snapshot") or scale != getattr(image, "scale", None):
                    image = scan_source(paths[index], scale=scale, linear=state.get("linear_raw", False),
                                        header_only=True, page_index=frame.get("page", 0),
                                        should_cancel=should_cancel)[0]
                restored.append(image)
            options.base_images = restored
    # A descriptor's scale precedes its replayed resize operations. Snapshot
    # files already contain working pixels, even though their file scale is 1.
    working_scale = getattr(options, "scale_factor", state.get("scale_factor", 1.0))
    reset_scales = [(frames[index].get("snapshot_scale", working_scale) * image.scale)
                    if frames and frames[index].get("snapshot") else
                    getattr(image, "scale", working_scale)
                    for index, image in enumerate(options.base_images)]
    reset_scale = (reset_scales[0] if reset_scales and
                   all(scale == reset_scales[0] for scale in reset_scales) else working_scale)
    options.reset_scale_factor = reset_scale
    if "source_px_um" in state:
        options.source_px_um = state["source_px_um"]
    # Mixed origins must still reset to one common pixel scale. Read headers
    # only; reset retains lazy, untransformed sources rather than their pixels.
    options.reset_images = [
        image if scale == reset_scale else scan_source(
            paths[index], scale=image.scale * reset_scale / scale, linear=state.get("linear_raw", False),
            header_only=True, page_index=getattr(image, "page", 0), should_cancel=should_cancel)[0]
        for index, (image, scale) in enumerate(zip(options.base_images, reset_scales))]
    if frames:
        for index, frame in enumerate(frames):
            _check_project_cancel(should_cancel)
            for operation in frame.get("transforms", []):
                options.base_images[index] = transform_frame(
                    options.base_images[index], operation["operation"],
                    **{key: value for key, value in operation.items() if key != "operation"})
    for item in state.get("source_transforms", []):
        _check_project_cancel(should_cancel)
        if item["operation"] == "flat_field":
            from utils.dust_map import load_flat_field_reference, compute_flat_field, apply_flat_field
            white, _ = load_flat_field_reference(item["path"], expected_hash=item["sha256"])
            _check_project_cancel(should_cancel)
            gain = compute_flat_field(white, sigma=item["sigma"])
            originals = materialize_frames(options.base_images, should_cancel=should_cancel)
            options.base_images = materialize_frames(
                (image if frames and frames[index].get("snapshot") else apply_flat_field(image, gain)
                 for index, image in enumerate(originals)), should_cancel=should_cancel)
        else:
            for index, image in enumerate(options.base_images):
                _check_project_cancel(should_cancel)
                if not frames or not (frames[index].get("snapshot") or "transforms" in frames[index]):
                    options.base_images[index] = transform_frame(image, item["operation"], code=item["code"])
    options.working_images = list(options.base_images)
    settings = state.get("settings", {})
    options.excluded_frames = _excluded_frame_indices(
        settings.get("excluded_frames"), len(options.working_images))
    options.initial_index = int(settings.get("current_index", -1))
    options.reset_paths = list(paths)
    _check_project_cancel(should_cancel)
    loader.image_paths = paths
    return options


def _excluded_frame_indices(indices, frame_count):
    return {i for i in indices or () if type(i) is int and 0 <= i < frame_count}


def _apply_after_load(window, state: Dict[str, Any]) -> None:
    """Apply saved settings; persist once, after the whole restore."""
    scope = getattr(window, "_restore_scope", None)
    if callable(scope):
        with scope():
            _apply_settings(window, state)
    else:
        _apply_settings(window, state)
    persist = getattr(window, "persist_settings", None)
    if callable(persist):
        persist()


def _apply_settings(window, state: Dict[str, Any]) -> None:
    settings = state.get("settings", {})
    window.source_transforms = list(state.get("source_transforms", []))
    window.unrecoverable_source_changes = list(state.get("unrecoverable_source_changes", []))
    window.defect_mask_path = settings.get("defect_mask_path", "")
    window.sensor_denoise = settings.get("sensor_denoise", False)
    version = state.get("openfocus_project", 2)
    _normalize_algorithm_settings(settings, legacy=version < 3, old_parameters=version < 4)
    state["openfocus_project"] = FORMAT_VERSION
    method = settings.get("fusion_method")
    for name, values in settings["method_parameters"].items():
        window.set_fusion_parameters(name, {**window.fusion_parameters_for(name), **values})
    for name, values in settings["registration_parameters"].items():
        window.set_registration_parameters(name, {**window.registration_parameters_for(name), **values})
    memory = dict(getattr(window, "_brightness_by_method", {}) or {})
    for option, values in settings["brightness_by_method"].items():
        memory.update({(option, name): enabled for name, enabled in values.items()})
    window._brightness_by_method = memory
    if method:
        window.set_fusion_method(method)
    window.set_alignment_method(settings["alignment_method"])
    for hook in ("refresh_algorithm_parameters", "refresh_registration_parameters"):
        refresh = getattr(window, hook, None)
        if callable(refresh):
            refresh()


    # 反转帧序开关（v1.42）：属性 + 复选框同步
    reverse = bool(settings.get("stack_reverse_order", False))
    window.stack_reverse_order = reverse
    chk = getattr(window, "chk_reverse_order", None)
    if chk is not None:
        chk.setChecked(reverse)
    window.sharpen_output = bool(settings.get("sharpen_output", False))
    window.sharpen_strength = settings.get("sharpen_strength", DEFAULT_SHARPEN_STRENGTH)
    sharpen_chk = getattr(window, "chk_sharpen_output", None)
    if sharpen_chk is not None:
        sharpen_chk.setChecked(window.sharpen_output)

    # Old projects carry only these two scalars, and they describe the method
    # the project was saved on. They must not be broadcast to other methods,
    # and a structured value for the current method wins.
    base_correct = window._brightness_by_method.get(
        ("base_correct", method), settings.get("base_frame_correct", False))
    if method:
        window._brightness_by_method[("base_correct", method)] = base_correct
    window.base_frame_correct = base_correct
    base_chk = getattr(window, "chk_base_correct", None)
    if base_chk is not None:
        base_chk.setChecked(base_correct)

    from core.algorithms import get_fusion
    default_exposure = (get_fusion(method).default_exposure_match
                        if method and method != "none" else False)
    exposure_match = window._brightness_by_method.get(
        ("exposure_match", method), settings.get("exposure_match", default_exposure))
    if method:
        window._brightness_by_method[("exposure_match", method)] = exposure_match
    window.exposure_match = exposure_match
    exp_chk = getattr(window, "chk_exposure_match", None)
    if exp_chk is not None:
        exp_chk.setChecked(exposure_match)
    window.exposure_match_rgb = settings.get("exposure_match_rgb", False)
    exp_rgb_chk = getattr(window, "chk_exposure_match_rgb", None)
    if exp_rgb_chk is not None:
        exp_rgb_chk.setChecked(window.exposure_match_rgb)
    repair = settings.get("auto_defect_repair", False)
    repair_chk = getattr(window, "chk_auto_defect_repair", None)
    if repair_chk is not None:
        repair_chk.setChecked(repair)
    window.auto_defect_repair = repair

    # thread_count is still saved for provenance, but it describes the computer
    # that saved the file. Applying it on open, crash recovery or the
    # after-update restore overrode this machine's Advanced Settings value, and
    # persist_settings() then wrote it back. Templates apply it explicitly.
    window.tile_enabled = bool(settings.get("tile_enabled", True))
    window.tile_block_size = int(settings.get("tile_block_size", TILE_BLOCK_SIZE))
    window.tile_overlap = int(settings.get("tile_overlap", TILE_OVERLAP))
    window.tile_threshold = int(settings.get("tile_threshold", TILE_THRESHOLD))
    if settings.get("reg_downscale_width"):
        window.reg_downscale_width = int(settings["reg_downscale_width"])
    if settings.get("ai_batch_size"):
        window.ai_batch_size = int(settings["ai_batch_size"])

    window.scale_bar_enabled = bool(settings.get("scale_bar_enabled", False))
    window.scale_um_per_px_manual = float(settings.get("scale_um_per_px_manual", 0.0) or 0.0)
    window.scale_bar_position = settings.get("scale_bar_position", "bottom-right")
    window.scale_bar_color = settings.get("scale_bar_color", "auto")
    window.scale_bar_target = settings.get("scale_bar_target", "all")
    window.scale_bar_font_family = settings.get("scale_bar_font_family", "")
    window.scale_bar_font_size = float(settings.get("scale_bar_font_size", 0.0) or 0.0)
    window.scale_bar_font_bold = bool(settings.get("scale_bar_font_bold", False))
    window.scale_bar_text_align = settings.get("scale_bar_text_align", "auto")
    window.scale_bar_custom_x = float(settings.get("scale_bar_custom_x", 0.95))
    window.scale_bar_custom_y = float(settings.get("scale_bar_custom_y", 0.95))

    from utils import watermark
    watermark.apply_settings(window, settings.get("watermark") or {})

    labels = state.get("labels", {})
    lm = getattr(window, "label_manager", None)
    if lm is not None and hasattr(lm, "import_state"):
        lm.import_state(labels)

    frame_count = len(getattr(window, "raw_images", None) or [])
    window.fusion_masks = {i: frame['fusion_mask']
                           for i, frame in enumerate(state.get('frame_order') or ())
                           if i < frame_count and frame.get('fusion_mask')}
    reference = settings.get("exposure_reference_index")
    window.exposure_reference_index = (
        reference if type(reference) is int and 0 <= reference < frame_count else None)
    excluded = settings.get("excluded_frames")
    if excluded is not None:
        window.excluded_frames = _excluded_frame_indices(excluded, frame_count)
        # Refresh the checkbox column so the list matches the restored set.
        if hasattr(window, "source_manager") and hasattr(
                window.source_manager, "decorate_source_items"):
            window.source_manager.decorate_source_items()

    if hasattr(window, "_sync_brightness_checkboxes"):
        window._sync_brightness_checkboxes()
    idx = int(settings.get("current_index", -1))
    if idx in getattr(window, "excluded_frames", ()) or idx < 0:
        idx = getattr(window, "current_display_index", -1)
    if 0 <= idx < frame_count and hasattr(window, "update_source_view"):
        window.update_source_view(idx)


def suggest_project_path(window) -> Optional[str]:
    """Default save location: next to the source stack."""
    folder = getattr(window, "current_folder_path", "") or ""
    name = os.path.basename(folder.rstrip("/\\")) or "OpenFocus"
    return os.path.join(folder, name + PROJECT_SUFFIX) if folder else None
