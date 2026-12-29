"""Project files reference source frames and reproducible processing settings."""
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import stat
import tempfile
from typing import Any, Dict, List, Optional, Tuple

from constants import DEFAULT_THREAD_COUNT, TILE_BLOCK_MIN, TILE_BLOCK_SIZE, TILE_OVERLAP, TILE_THRESHOLD
from core.algorithms import (ALIGN_CROP_ALIGNMENT, CROP_ONLY_ALIGNMENT, STACK_CROP_ALIGNMENTS,
                             desktop_registration_parameters, fusion_algorithms,
                             get_fusion, get_registration, migrate_openfocus_parameters,
                             registration_algorithms, resolve_fusion_parameters)
from utils.file_modes import apply_default_directory_mode, apply_destination_mode
from utils.output_sharpen import DEFAULT_SHARPEN_STRENGTH, validate_sharpen_strength
from utils.scalebar import _STATE_FIELDS as _SCALEBAR_FIELDS

PROJECT_SUFFIX = ".ofproj"
FORMAT_VERSION = 4
TEMPLATE_SUFFIX = ".oftemplate"
TEMPLATE_VERSION = 2
TEMPLATE_SETTINGS = (
    "fusion_method", "alignment_method", "stack_reverse_order", "base_frame_correct",
    "exposure_match", "exposure_match_rgb", "thread_count", "tile_enabled",
    "tile_block_size", "tile_overlap", "tile_threshold", "reg_downscale_width",
    "ai_batch_size", "method_parameters", "registration_parameters", "brightness_by_method",
    "sharpen_output", "sharpen_strength", "sensor_denoise", "auto_defect_repair",
)

_PROJECT_JSON_LIMIT = 64 * 1024 * 1024
_PROJECT_MASK_LIMIT = 256 * 1024 * 1024
_PROJECT_READ_CHUNK = 1024 * 1024
_SHA256_RE = re.compile(r"[0-9a-f]{64}")

# Non-surrogate cloud placeholder reparse tags (winnt.h).
_REPARSE_TAG_NAME_SURROGATE = 0x20000000
_IO_REPARSE_TAG_CLOUD = 0x9000001A
_IO_REPARSE_TAG_CLOUD_MASK = 0x0000F000
_IO_REPARSE_TAG_ONEDRIVE = 0x80000021

_SIMPLE_SETTINGS = (
    ("stack_reverse_order", False, bool), ("sharpen_output", False, bool),
    ("sharpen_strength", DEFAULT_SHARPEN_STRENGTH, None), ("sensor_denoise", False, bool),
    ("exposure_match_rgb", False, bool), ("exposure_reference_index", None, None),
    ("auto_defect_repair", False, bool), ("thread_count", DEFAULT_THREAD_COUNT, None),
    ("tile_enabled", True, None), ("tile_block_size", TILE_BLOCK_SIZE, None),
    ("tile_overlap", TILE_OVERLAP, None), ("tile_threshold", TILE_THRESHOLD, None),
    ("reg_downscale_width", None, None), ("ai_batch_size", 2, None),
)
_RESTORE_CASTS = {
    "stack_reverse_order": (False, bool), "sharpen_output": (False, bool),
    "exposure_match_rgb": (False, bool), "auto_defect_repair": (False, bool),
    "tile_enabled": (True, bool), "tile_block_size": (TILE_BLOCK_SIZE, int),
    "tile_overlap": (TILE_OVERLAP, int), "tile_threshold": (TILE_THRESHOLD, int),
}
_CHECKED_BOXES = (
    ("stack_reverse_order", "chk_reverse_order"), ("sharpen_output", "chk_sharpen_output"),
    ("base_frame_correct", "chk_base_correct"), ("exposure_match", "chk_exposure_match"),
    ("exposure_match_rgb", "chk_exposure_match_rgb"), ("auto_defect_repair", "chk_auto_defect_repair"),
)


def _check_project_cancel(should_cancel):
    if should_cancel is not None and should_cancel():
        from core.registration import RegistrationCancelled
        raise RegistrationCancelled()


def _is_reparse_point(info):
    attrs = getattr(info, "st_file_attributes", 0)
    if not (attrs & stat.FILE_ATTRIBUTE_REPARSE_POINT):
        return False
    tag = getattr(info, "st_reparse_tag", 0)
    return not (tag and not (tag & _REPARSE_TAG_NAME_SURROGATE) and (
        tag == _IO_REPARSE_TAG_ONEDRIVE or (tag & ~_IO_REPARSE_TAG_CLOUD_MASK) == _IO_REPARSE_TAG_CLOUD))


def _require_local_reference(path):
    if os.name != "nt":
        return
    from ctypes import windll
    raw = os.fspath(path)
    p = Path(raw if (os.path.isabs(raw) or raw.startswith("\\\\")) else os.path.abspath(raw))
    drive = p.drive.removeprefix("\\\\?\\")
    if (not re.fullmatch(r"[a-zA-Z]:", drive) or any(":" in part for part in p.parts[1:])
            or windll.kernel32.GetDriveTypeW(drive + "\\") not in (2, 3, 5, 6)):
        raise ValueError(f"Project reference is not on a local drive: {p}")
    for parent in reversed(p.parents):
        if _is_reparse_point(parent.lstat()):
            raise ValueError(f"Project reference has a redirected parent directory: {p}")


def _project_file_chunks(path, *, max_bytes, memory_factor, should_cancel=None, reference=False):
    from core.resource_policy import require_memory
    _check_project_cancel(should_cancel)
    if reference:
        _require_local_reference(path)
    entry = os.lstat(path)
    if not stat.S_ISREG(entry.st_mode) or _is_reparse_point(entry):
        raise ValueError(f"Project input must be a regular file: {path}")
    flags = os.O_RDONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_NOFOLLOW", 0)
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
            if not (chunk := stream.read(min(remaining, _PROJECT_READ_CHUNK))):
                break
            remaining -= len(chunk)
            yield chunk
        _check_project_cancel(should_cancel)
        if remaining or stream.read(1):
            raise ValueError(f"Project input changed size while reading: {path}")


def _read_project_json(path, *, should_cancel=None, reference=False, object_pairs_hook=None):
    chunks = _project_file_chunks(path, max_bytes=_PROJECT_JSON_LIMIT, memory_factor=32,
                                  should_cancel=should_cancel, reference=reference)
    return json.loads(b"".join(chunks).decode("utf-8"), object_pairs_hook=object_pairs_hook)


def _project_sensor_mask(path, *, expected_digest=None, should_cancel=None):
    digest, encoded = hashlib.sha256(), (bytearray() if expected_digest is not None else None)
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
        minimum = 0 if key in ("thread_count", "tile_overlap") else (TILE_BLOCK_MIN if key == "tile_block_size" else 1)
        if key in settings and (type(value) is not int or value < minimum):
            raise ValueError(f"invalid {key}")
    if settings.get("tile_overlap", 0) >= settings.get("tile_block_size", TILE_BLOCK_SIZE):
        raise ValueError("tile overlap must be smaller than the tile size")
    _normalize_algorithm_settings(settings, legacy=False, old_parameters=old_parameters)
    return settings


def template_from_state(state):
    """Extract settings from a validated project or a window snapshot."""
    settings = state.get("settings", {})
    return validate_template_settings({k: settings[k] for k in TEMPLATE_SETTINGS if k in settings})


def atomic_json_write(path, data, *, should_cancel=None, indent=2, suffix='.tmp', allow_nan=False,
                      trailing_newline=True, fsync=True, preserve_mode=True, on_staged=None):
    """Write JSON beside its destination and replace it only after success."""
    _check_project_cancel(should_cancel)
    fd, temporary = tempfile.mkstemp(dir=os.path.dirname(os.path.abspath(path)) or ".", suffix=suffix)
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as stream:
            json.dump(data, stream, ensure_ascii=False, indent=indent, allow_nan=allow_nan)
            if trailing_newline:
                stream.write('\n')
            if fsync:
                stream.flush()
                os.fsync(stream.fileno())
        if preserve_mode:
            apply_destination_mode(temporary, path)
        if on_staged is not None:
            on_staged(temporary)
        _check_project_cancel(should_cancel)
        os.replace(temporary, path)
    except BaseException:
        try:
            os.unlink(temporary)
        except OSError:
            pass
        raise


def _leave_out_unused(settings):
    """A version without the recover_detail setting refuses it, so it is written only when it is on."""
    values = settings["method_parameters"].get("openfocus_b", {})
    if not values.get("recover_detail"):
        values.pop("recover_detail", None)
    return settings


def save_template(window, path):
    settings = _leave_out_unused(template_from_state(_collect_state(window)))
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
    if (alignment := settings.get("alignment_method", "none")) not in STACK_CROP_ALIGNMENTS:
        registrations.setdefault(alignment, {})
    settings["registration_parameters"] = {
        name: desktop_registration_parameters(name, values) for name, values in registrations.items()
    }
    before = template_from_state(state := _collect_state(window))
    state["settings"].update(settings)
    if settings.get("thread_count") is not None:
        window.thread_count = int(settings["thread_count"])
    _apply_after_load(window, state)
    if template_from_state(_collect_state(window)) != before and callable(mark := getattr(window, "_mark_project_dirty", None)):
        mark()


def _validate_source_transforms(transforms, scale, *, require_sources=True, should_cancel=None):
    from utils.dust_map import load_flat_field_reference
    if not isinstance(transforms, list):
        raise ValueError("invalid source transformations")
    for item in transforms:
        _check_project_cancel(should_cancel)
        if not isinstance(item, dict):
            raise ValueError("invalid source transformations")
        op = item.get("operation")
        if op in ("rotate", "flip"):
            if item.get("code") not in ((0, 1, 2) if op == "rotate" else (-1, 0, 1)):
                raise ValueError("invalid source transformations")
        elif op == "flat_field":
            path, digest = item.get("path"), item.get("sha256")
            sigma = _finite_scalar(item.get("sigma"), "source_transforms sigma")
            ref_scale = _finite_scalar(item.get("scale"), "source_transforms scale")
            if (not isinstance(path, str) or not os.path.isabs(path) or not isinstance(digest, str)
                    or not _SHA256_RE.fullmatch(digest) or not 1 <= sigma <= 40 or abs(ref_scale - scale) > 1e-9):
                raise ValueError("Invalid flat-field reference or working scale; export the source stack first")
            if require_sources:
                load_flat_field_reference(path, expected_hash=digest)
        else:
            raise ValueError("invalid source transformations")


def _validated_roi_selection(selection):
    if not isinstance(selection, dict) or type(selection.get("active")) is not bool:
        return None
    if not selection["active"]:
        return {"active": False}
    size, rect = selection.get("size"), selection.get("rect")
    if not isinstance(size, list) or len(size) != 2 or any(type(s) is not int or s <= 0 for s in size):
        return None
    if rect is not None:
        if not isinstance(rect, list) or len(rect) != 4 or any(type(v) is not int for v in rect):
            return None
        x, y, w, h = rect
        if min(x, y) < 0 or min(w, h) <= 0 or x + w > size[0] or y + h > size[1]:
            return None
    return {"active": True, "size": size, "rect": rect}


def _validated_alignment_roi(rect):
    if not isinstance(rect, (list, tuple)) or len(rect) != 4 or any(type(v) is not int for v in rect):
        return None
    x, y, w, h = rect
    return [x, y, w, h] if x >= 0 and y >= 0 and w >= 8 and h >= 8 else None


def _scalebar_cast(val, default):
    if type(default) is bool:
        return bool(val)
    return float((val or 0.0) if default == 0.0 else val) if type(default) is float else val


def _collect_state(window, *, should_cancel=None) -> Dict[str, Any]:
    from constants import app_display_version
    from utils import watermark
    from utils.settings_store import brightness_memory_to_json

    method, brightness = window.current_fusion_method(), getattr(window, "brightness_option_for", None)
    if getattr(window, 'is_align_crop_selected', lambda: False)():
        alignment, stack_crop = ALIGN_CROP_ALIGNMENT, True
    elif getattr(window, 'is_crop_only_selected', lambda: False)():
        alignment, stack_crop = CROP_ONLY_ALIGNMENT, True
    else:
        alignment, stack_crop = window.current_alignment_method(), False
    if method != "none":
        get_fusion(method)
    if not stack_crop:
        get_registration(alignment)
    settings = {
        "fusion_method": method, "alignment_method": alignment,
        "defect_mask_path": os.path.abspath(window.defect_mask_path) if getattr(window, "defect_mask_path", "") else "",
        "base_frame_correct": bool(brightness("base_correct", method) if callable(brightness)
                                   else getattr(window, "base_frame_correct", False)),
        "exposure_match": bool(brightness("exposure_match", method) if callable(brightness)
                               else getattr(window, "exposure_match", False)),
        "current_index": getattr(window, "current_display_index", -1),
        "excluded_frames": sorted(int(i) for i in (getattr(window, "excluded_frames", set()) or set())),
        **{k: (cast(getattr(window, k, default)) if cast is not None else getattr(window, k, default))
           for k, default, cast in _SIMPLE_SETTINGS},
        **{attr: _scalebar_cast(getattr(window, attr, default), default)
           for attr, default in _SCALEBAR_FIELDS.values()},
    }
    settings["scale_bar_calibration_mode"] = "manual" if settings["scale_um_per_px_manual"] > 0 else "metadata"
    settings["watermark"] = {**watermark.settings_from_window(window), "outputs": watermark.record_configs(window)}
    if settings["defect_mask_path"]:
        settings["defect_mask_sha256"] = _project_sensor_mask(settings["defect_mask_path"], should_cancel=should_cancel)
    settings["method_parameters"] = {
        s.id: resolve_fusion_parameters(s.id, window.fusion_parameters_for(s.id)) for s in fusion_algorithms()
    }
    _leave_out_unused(settings)
    reg_for, reg_mem = getattr(window, "registration_parameters_for", None), getattr(window, "_registration_parameters_by_method", {})
    settings["registration_parameters"] = {
        s.id: (reg_for(s.id) if callable(reg_for) else desktop_registration_parameters(s.id, reg_mem.get(s.id)))
        for s in registration_algorithms()
    }
    settings["brightness_by_method"] = json.loads(brightness_memory_to_json(getattr(window, "_brightness_by_method", {})))
    lm = getattr(window, "label_manager", None)
    labels = lm.export_state() if lm is not None and hasattr(lm, "export_state") else {}

    folder = getattr(window, "current_folder_path", "") or ""
    recorded = list(getattr(window, "image_source_paths", None) or [])
    images = list(getattr(window, "raw_images", ()) or ())
    names = list(getattr(window, "image_filenames", [])) or [f"frame_{i + 1:04d}.tif" for i in range(len(images))]
    paths = []
    for i, name in enumerate(names):
        image = images[i] if i < len(images) else None
        if desc_path := getattr(image, "path", None):
            paths.append(desc_path)
        elif i < len(recorded) and recorded[i] and os.path.isfile(recorded[i]):
            paths.append(recorded[i])
        elif os.path.isfile(cand := os.path.join(folder, name)):
            paths.append(cand)
        else:
            paths.append(_multipage_container_for(name, folder) or name)

    source_indices, sources, frame_order, snapshot_scales = {}, [], [], {}
    if baseline := getattr(getattr(window, "source_manager", None), "_stack_baseline", None):
        for img in baseline["images"]:
            if getattr(img, "path", None) and img.scale != baseline["scale"]:
                snapshot_scales[(os.path.normcase(os.path.abspath(img.path)), img.page)] = baseline["scale"] / img.scale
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
            frame.update(page=getattr(image, "page", None), scale=float(image.scale), transforms=list(image.transforms))
            if (snap_scale := snapshot_scales.get((key, image.page))) is not None:
                frame.update(snapshot=True, snapshot_scale=snap_scale)
        frame_order.append(frame)
    capture_roi = getattr(window, "capture_roi_selection", None)
    roi = _validated_roi_selection(capture_roi()) if capture_roi is not None else None
    align_roi = _validated_alignment_roi(getattr(window, "alignment_roi", None))
    return {
        "openfocus_project": FORMAT_VERSION, "app_version": app_display_version(),
        "sources": sources, "source_folders": [os.path.dirname(p) for p in sources],
        "scale_factor": getattr(window, "current_scale_factor", 1.0),
        "source_px_um": getattr(window, "source_px_um", None),
        "linear_raw": getattr(window, "linear_dng_metadata", None) is not None,
        "settings": settings, "labels": labels, "frame_order": frame_order,
        "source_transforms": list(getattr(window, "source_transforms", [])),
        "unrecoverable_source_changes": list(getattr(window, "unrecoverable_source_changes", [])),
        **({"roi_selection": roi} if roi is not None else {}),
        **({"alignment_roi": align_roi} if align_roi is not None else {}),
    }


def _multipage_container_for(name: str, folder: str) -> str:
    if not (m := re.match(r"^(.*)_page_\d{3,}\.(tif|tiff)$", name, re.IGNORECASE)):
        return ""
    for ext in dict.fromkeys((m.group(2), m.group(2).lower(), m.group(2).upper(), "tif", "tiff", "TIF", "TIFF")):
        if os.path.isfile(cand := os.path.join(folder, f"{m.group(1)}.{ext}")):
            return cand
    return ""


def _owned_sidecars(project_path, *, should_cancel=None, reference=False):
    root = os.path.abspath(str(project_path) + ".sources")
    try:
        state = _read_project_json(project_path, should_cancel=should_cancel, reference=reference)
        manifests = state.get("owned_sidecars", []), state.get("optional_sidecars", [])
    except (OSError, ValueError, AttributeError, MemoryError, RecursionError):
        return set()
    if not all(isinstance(manifest, list) for manifest in manifests):
        return set()
    owned = set()
    for relative in (*manifests[0], *manifests[1]):
        _check_project_cancel(should_cancel)
        if not isinstance(relative, str) or os.path.isabs(relative):
            continue
        parts = relative.replace("\\", "/").split("/")
        if len(parts) != 2 or any(p in ("", ".", "..") for p in parts):
            continue
        directory, filename = os.path.join(root, parts[0]), os.path.join(root, parts[0], parts[1])
        if (not any(os.path.islink(p) for p in (root, directory, filename))
                and os.path.commonpath((root, os.path.abspath(filename))) == root and os.path.isfile(filename)):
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
        if any(os.path.islink(p) for p in (os.path.dirname(directory), directory, path)):
            continue
        for fn, arg in ((os.unlink, path), (os.rmdir, directory)):
            try:
                fn(arg)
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
    import numpy as np
    from utils.frame_pixels import run_pixel_worker
    from utils.image_utils import imwrite_auto

    pending, owned_by_project = [], {}
    recorded = list(getattr(window, "image_source_paths", ()) or ())
    for index, frame in enumerate(state["frame_order"]):
        _check_project_cancel(should_cancel)
        source, image = state["sources"][frame["source"]], window.raw_images[index]
        pathless = (not os.path.isfile(source) and isinstance(image, np.ndarray)
                    and not (index < len(recorded) and recorded[index]))
        if pathless or _foreign_sidecar(source, project_path, owned_by_project, should_cancel=should_cancel):
            pending.append((index, image, source, pathless))
    if not pending:
        return None
    root = os.path.abspath(str(project_path) + ".sources")
    directory_mode = 0o700 if private else 0o777
    if not private and os.name != 'nt':
        try:
            previous_mode = os.stat(project_path).st_mode
        except FileNotFoundError:
            previous_mode = 0
        if stat.S_ISREG(previous_mode):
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
    """Write the current session state to an .ofproj file."""
    if not getattr(window, "raw_images", []):
        return False, "no images loaded"
    if limitations := getattr(window, "unrecoverable_source_changes", []):
        return False, "Export the processed source stack before saving a project: " + "; ".join(limitations)
    from core.image_loader import ImageStackLoader
    from utils.path_identity import same_path

    created, directories, committed = set(), set(), False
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
        _validate_source_transforms(state.get("source_transforms", []), state["scale_factor"], should_cancel=should_cancel)
        if missing := [s for s in state["sources"] if not os.path.isfile(s)]:
            return False, "Source file is unavailable: " + missing[0]
        if (any(os.path.splitext(s)[1].lower() in ImageStackLoader.SUPPORTED_VIDEO_FORMATS for s in state["sources"])
                and len(state["sources"]) != 1):
            return False, "Export the mixed video/image source stack before saving a project"
        retained = (old_owned & {os.path.abspath(s) for s in state["sources"]}) | created
        root = os.path.abspath(str(path) + ".sources")
        state["owned_sidecars"] = sorted(os.path.relpath(s, root) for s in old_owned | created)

        def _apply_modes(tmp):
            for sidecar in created:
                apply_destination_mode(sidecar, tmp)
            for directory in directories:
                apply_default_directory_mode(directory, limit=directory_mode)

        atomic_json_write(path, state, should_cancel=should_cancel, suffix=".ofproj.tmp", allow_nan=True,
                          trailing_newline=False, fsync=not private, preserve_mode=not private,
                          on_staged=None if private else _apply_modes)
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


def _project_source_exists(path, should_cancel):
    _check_project_cancel(should_cancel)
    return os.path.isfile(path)


def _resolve_sources(state: Dict[str, Any], project_dir: str, *, should_cancel=None) -> Optional[List[str]]:
    recorded_folders, sources = state.get("source_folders") or [], state["sources"]
    if len(sources) == 1 and not os.path.isabs(sources[0]):
        from core.image_loader import ImageStackLoader
        recorded = sources[0]
        if os.path.splitext(recorded)[1].lower() in ImageStackLoader.SUPPORTED_VIDEO_FORMATS:
            app_version = state.get("app_version")
            if isinstance(app_version, str) and app_version and recorded_folders == [os.path.dirname(recorded)]:
                source = recorded
            elif recorded_folders and recorded_folders[0]:
                source = os.path.join(project_dir, str(recorded_folders[0]), os.path.basename(recorded))
            else:
                source = os.path.join(project_dir, recorded)
            source = os.path.abspath(source)
            return [source] if _project_source_exists(source, should_cancel) else None
    resolved: List[str] = []
    for i, recorded in enumerate(sources):
        candidates = [recorded] if os.path.isabs(recorded) else []
        if not os.path.isabs(recorded):
            if i < len(recorded_folders) and recorded_folders[i]:
                candidates.append(os.path.join(project_dir, str(recorded_folders[i]), os.path.basename(recorded)))
            candidates.append(os.path.join(project_dir, recorded))
        if (hit := next((c for c in candidates if c and _project_source_exists(c, should_cancel)), None)) is None:
            return None
        resolved.append(os.path.abspath(hit))
    return resolved


def _validate_recovery_document(document):
    if (not isinstance(document, dict) or set(document) != {"version", "project_path", "dirty"}
            or type(document["version"]) is not int or document["version"] != 1
            or not isinstance(document["project_path"], str) or type(document["dirty"]) is not bool):
        raise ValueError("invalid recovery_document")


def _validate_frames_meta(frames, source_count, should_cancel):
    if frames is not None and (not isinstance(frames, list) or not frames or any(
            not isinstance(f, dict) or not isinstance(f.get("source"), int)
            or not 0 <= f["source"] < source_count or not isinstance(f.get("name"), str)
            or (f.get("page") is not None and (type(f["page"]) is not int or f["page"] < 0))
            for f in frames)):
        raise ValueError("invalid project frame order")
    for frame in frames or ():
        _check_project_cancel(should_cancel)
        if type(frame.get("snapshot", False)) is not bool:
            raise ValueError("invalid source snapshot")
        for key in ("scale", "snapshot_scale"):
            if key in frame and _finite_scalar(frame[key], f"frame {key}") <= 0:
                raise ValueError(f"invalid frame {key}")
        if "transforms" in frame:
            if not isinstance(frame["transforms"], list):
                raise ValueError("invalid frame transformations")
            for op in frame["transforms"]:
                if not isinstance(op, dict):
                    raise ValueError("invalid frame transformations")
                if op.get("operation") == "resize":
                    if any(type(op.get(k)) is not int or op[k] <= 0 for k in ("width", "height")):
                        raise ValueError("invalid frame dimensions")
                elif op.get("operation") in ("rotate", "flip"):
                    _validate_source_transforms([op], frame.get("scale", 1.0), require_sources=False)
                else:
                    raise ValueError("invalid frame transformations")
        if 'fusion_mask' in frame:
            from core.fusion_masks import validate_mask_strokes
            frame['fusion_mask'] = validate_mask_strokes(frame['fusion_mask'])


def _validate_project_body(path: str, state: Any, source_root: Optional[str],
                           require_sources: bool, should_cancel) -> None:
    if not isinstance(state, dict) or "openfocus_project" not in state:
        raise ValueError("not an OpenFocus project file")
    version = state.get("openfocus_project")
    if not isinstance(version, int) or not 1 <= version <= FORMAT_VERSION:
        raise ValueError("unsupported project format version")
    if "recovery_document" in state:
        _validate_recovery_document(state["recovery_document"])
    sources = state.get("sources", [])
    if not isinstance(sources, list) or not sources or not all(isinstance(p, str) and p for p in sources):
        raise ValueError("project contains no valid sources")
    if not isinstance(state.get("source_folders", []), list):
        raise ValueError("invalid source folders")
    if not isinstance(state.get("settings", {}), dict) or not isinstance(state.get("labels", {}), dict):
        raise ValueError("invalid project settings or labels")
    if type(state.get("linear_raw", False)) is not bool:
        raise ValueError("invalid linear RAW setting")
    if (px := state.get("source_px_um")) is not None and _finite_scalar(px, "source_px_um") <= 0:
        raise ValueError("invalid source_px_um")
    if (roi := _validated_roi_selection(state.pop("roi_selection", None))) is not None:
        state["roi_selection"] = roi
    if (align_roi := _validated_alignment_roi(state.pop("alignment_roi", None))) is not None:
        state["alignment_roi"] = align_roi
    settings = state.setdefault("settings", {})
    for key, msg in (("exposure_match_rgb", "invalid inter-frame RGB balancing setting"),
                     ("auto_defect_repair", "invalid automatic defect repair setting"),
                     ("sharpen_output", "invalid output sharpening setting")):
        if key != "sharpen_output":
            settings.setdefault(key, False)
        if type(settings.get(key, False)) is not bool:
            raise ValueError(msg)
    settings["sharpen_strength"] = validate_sharpen_strength(
        settings.get("sharpen_strength", DEFAULT_SHARPEN_STRENGTH))
    mask_path, digest = settings.get("defect_mask_path", ""), settings.get("defect_mask_sha256", "")
    if (not isinstance(mask_path, str) or type(settings.get("sensor_denoise", False)) is not bool
            or (mask_path and (not os.path.isabs(mask_path) or not isinstance(digest, str)
                               or not _SHA256_RE.fullmatch(digest)))
            or (not mask_path and digest)):
        raise ValueError("invalid sensor cleanup settings")
    if mask_path and require_sources:
        _project_sensor_mask(mask_path, expected_digest=digest, should_cancel=should_cancel)
    frames = state.get("frame_order")
    _validate_frames_meta(frames, len(sources), should_cancel)
    reference = settings.setdefault("exposure_reference_index", None)
    if reference is not None and (type(reference) is not int or reference < 0
                                  or (frames is not None and reference >= len(frames))):
        raise ValueError("invalid exposure matching reference frame")
    project_dir = os.path.dirname(os.path.abspath(path))
    if require_sources:
        resolved = (_relocated_sources(state, source_root, project_dir, should_cancel=should_cancel)
                    if source_root is not None else _resolve_sources(state, project_dir, should_cancel=should_cancel))
        if resolved is None:
            missing = [p for p in sources if not _project_source_exists(p, should_cancel)] or sources
            raise ValueError(f"{len(missing)} source file(s) missing:\n" + "\n".join(missing))
        state["resolved_sources"] = resolved
    _normalize_algorithm_settings(settings, legacy=version < 3, old_parameters=version < 4)
    registrations = settings["registration_parameters"]
    settings["registration_parameters"] = {
        spec.id: desktop_registration_parameters(spec.id, registrations.get(spec.id))
        for spec in registration_algorithms()
    }
    state['openfocus_project'] = FORMAT_VERSION

    def _num(key, cast, default):
        try:
            settings[key] = cast(settings.get(key, default))
        except (TypeError, ValueError, OverflowError):
            settings[key] = default

    for key, default in (("thread_count", DEFAULT_THREAD_COUNT), ("tile_block_size", TILE_BLOCK_SIZE),
                         ("tile_overlap", TILE_OVERLAP), ("tile_threshold", TILE_THRESHOLD),
                         ("reg_downscale_width", 1024), ("ai_batch_size", 2), ("current_index", -1)):
        _num(key, int, default)
    if settings["tile_block_size"] < TILE_BLOCK_MIN:
        settings["tile_block_size"] = TILE_BLOCK_SIZE
    for key, default in (("scale_um_per_px_manual", 0.0), ("scale_bar_font_size", 0.0),
                         ("scale_bar_custom_x", 0.95), ("scale_bar_custom_y", 0.95)):
        _num(key, float, default)
        if not math.isfinite(settings[key]):
            settings[key] = default
    if not isinstance(settings.get("excluded_frames", []), list):
        raise ValueError("invalid excluded frame list")
    try:
        state["scale_factor"] = float(state.get("scale_factor", 1.0))
    except OverflowError:
        raise ValueError("invalid scale_factor") from None
    except (TypeError, ValueError):
        state["scale_factor"] = 1.0
    if not math.isfinite(state["scale_factor"]) or not 0 < state["scale_factor"] <= 1:
        raise ValueError("invalid scale_factor")
    _validate_source_transforms(state.get("source_transforms", []), state["scale_factor"],
                                require_sources=require_sources, should_cancel=should_cancel)


def validate_project(path: str, source_root: Optional[str] = None, *, require_sources=True,
                     should_cancel=None, allow_retouch=False) -> Tuple[bool, str, Dict[str, Any]]:
    """Read and validate a project file. Returns (ok, error, state)."""
    _check_project_cancel(should_cancel)
    try:
        state = _read_project_json(os.path.realpath(path), should_cancel=should_cancel)
    except (OSError, ValueError, MemoryError, RecursionError) as exc:
        return False, f"cannot read project: {exc}", {}
    if (isinstance(state, dict) and "retouch_session" in state
            and isinstance(state.get("openfocus_project"), int) and 1 <= state["openfocus_project"] <= FORMAT_VERSION):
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
        _validate_project_body(path, state, source_root, require_sources, should_cancel)
    except (OSError, ValueError, TypeError, MemoryError) as exc:
        return False, str(exc), {}
    _check_project_cancel(should_cancel)
    return True, "", state


def _check_legacy_kernel(kernel):
    if isinstance(kernel, bool) or not isinstance(kernel, int) or kernel < 1:
        raise ValueError("invalid legacy method kernel")
    return kernel


def _normalize_algorithm_settings(settings, *, legacy=True, old_parameters=False):
    method = settings.get("fusion_method", "none")
    if method != "none":
        get_fusion(method)
    alignment = settings.get("alignment_method")
    if alignment is None:
        alignment = ("both" if settings.get("align_homography") and settings.get("align_ecc")
                     else "ecc" if settings.get("align_ecc")
                     else "homography" if settings.get("align_homography") else "none")
    if alignment not in STACK_CROP_ALIGNMENTS:
        get_registration(alignment)
    settings["alignment_method"] = alignment
    parameters, registrations, brightness = (
        settings.get("method_parameters", {}), settings.get("registration_parameters", {}),
        settings.get("brightness_by_method", {}),
    )
    if not all(isinstance(v, dict) for v in (parameters, registrations, brightness)):
        raise ValueError("invalid method, registration or brightness parameters")
    brightness = {opt: dict(vals) if isinstance(vals, dict) else vals for opt, vals in brightness.items()}
    canonical = {}
    for name, values in parameters.items():
        get_fusion(name)
        if not isinstance(values, dict):
            raise ValueError(f"invalid method parameters: {name}")
        values = dict(values)
        if legacy:
            if "kernel_size" in values:
                _check_legacy_kernel(values["kernel_size"])
            if "smoothing" in values and (isinstance(values["smoothing"], bool)
                                         or not isinstance(values["smoothing"], (int, float))
                                         or not math.isfinite(values["smoothing"]) or not 0 <= values["smoothing"] <= 8):
                raise ValueError("invalid legacy method smoothing")
            declared = {p.key for p in get_fusion(name).parameters} | ({'kernel_size'} if name in ('openfocus_a', 'openfocus_b') else set())
            if "kernel_size" not in declared:
                values.pop("kernel_size", None)
            if name not in ("openfocus_a", "openfocus_b", "openfocus_c"):
                values.pop("smoothing", None)
            for option in ("exposure_match", "base_correct"):
                if option in values:
                    brightness.setdefault(option, {})[name] = values.pop(option)
            if "smoothing" in values:
                values.setdefault("depth_smoothing" if name == "openfocus_b" else "blend_smoothing", values.pop("smoothing"))
        if old_parameters and not legacy and name in ('openfocus_a', 'openfocus_b', 'openfocus_c'):
            if unknown := (set(values) & {'radius', 'smoothing', 'feather'}):
                raise ValueError(f"invalid legacy method parameters: {sorted(unknown)}")
        canonical[name] = values
    if legacy:
        for old, owner, key in (("ai_mode", "stackmffv3", "mode"), ("dtcwt_levels", "dtcwt", "N")):
            if old in settings:
                canonical.setdefault(owner, {}).setdefault(key, settings[old])
    if method != "none":
        values, declared = canonical.setdefault(method, {}), {p.key for p in get_fusion(method).parameters}
        if legacy and method in ('openfocus_a', 'openfocus_b', 'openfocus_c'):
            declared.add('depth_smoothing' if method == 'openfocus_b' else 'blend_smoothing')
            if method != 'openfocus_c':
                declared.add('kernel_size')
        if legacy and "kernel_size" in settings and "kernel_size" in declared:
            kernel = _check_legacy_kernel(settings["kernel_size"])
            values.setdefault("kernel_size", kernel - 1 if kernel % 2 == 0 else kernel)
        for old, key in (("ofb_depth_smoothing", "depth_smoothing"), ("of_blend_smoothing", "blend_smoothing")):
            if legacy and old in settings and key in declared:
                values.setdefault(key, settings[old])
        for old, option in (("base_frame_correct", "base_correct"), ("exposure_match", "exposure_match")):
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
            values.setdefault("inference_scale", resolved["inference_scale"])
        if name == "openfocus_b":       # a project from before this setting was rendered without it
            values.setdefault("recover_detail", False)
        if name in ("stackmffv2", "stackmffv3", "stackmffv4"):
            values.setdefault("smoothing", resolved["smoothing"])
        settings["method_parameters"][name] = {k: resolved[k] for k in values}
    for name, values in registrations.items():
        if not isinstance(values, dict):
            raise ValueError(f"invalid registration parameters: {name}")
    settings["registration_parameters"] = {
        name: {k: desktop_registration_parameters(name, values)[k] for k in values}
        for name, values in registrations.items()
    }
    settings["brightness_by_method"] = brightness


def _relocated_sources(state, root, project_dir, *, should_cancel=None):
    if not (sources := state.get("sources", [])):
        return None
    absolute = [os.path.abspath(p if os.path.isabs(p) else os.path.join(project_dir, p)) for p in sources]
    try:
        old_root = os.path.commonpath([os.path.dirname(p) for p in absolute])
    except ValueError:
        return None
    mapped = [os.path.abspath(os.path.join(root, os.path.relpath(p, old_root))) for p in absolute]
    return mapped if all(_project_source_exists(p, should_cancel) for p in mapped) else None


def apply_source_relocation(state: Dict[str, Any], mapping: List[tuple]) -> None:
    """Rewrite label frame identities after confirming a source-folder relocation."""
    replacements = {os.path.normcase(os.path.abspath(b)): os.path.normcase(os.path.abspath(a)) for b, a in mapping}
    for label in state.get("labels", {}).get("labels_v2", []):
        if isinstance(label, dict) and isinstance(label.get("frame_ids"), list):
            label["frame_ids"] = [
                replacements.get(origin, origin) + sep + name
                for identity in label["frame_ids"]
                for origin, sep, name in (identity.rpartition("::"),)
            ]
    state["sources_relocated"] = True



def apply_project(window, state: Dict[str, Any], on_loaded=None, on_error=None, *,
                  on_finished=None, crash_restore=False) -> None:
    """Load the project's sources and restore settings/labels/index."""
    from core.image_loader import ImageStackLoader
    sources: List[str] = state.get("resolved_sources") or state["sources"]
    videos = [p for p in sources if os.path.splitext(p)[1].lower() in ImageStackLoader.SUPPORTED_VIDEO_FORMATS]
    if videos and len(sources) != 1:
        raise ValueError("Mixed video/image projects require exporting the source stack first")
    if crash_restore:
        loader = window.image_loader
        prepare = lambda options, should_cancel: _prepare_project_frames(loader, state, options, should_cancel=should_cancel)
    else:
        prepare = lambda options: _prepare_project_load(window, state, options)

    def installed():
        _apply_after_load(window, state)
        if (roi := _validated_roi_selection(state.get("roi_selection"))) and roi["active"]:
            window.restore_roi_selection(roi)
        align_roi = _validated_alignment_roi(state.get("alignment_roi"))
        if align_roi is not None:
            if callable(set_align := getattr(window, "set_alignment_roi", None)):
                set_align(tuple(align_roi))
            else:
                window.alignment_roi = tuple(align_roi)
        elif callable(clear_align := getattr(window, "clear_alignment_roi", None)):
            clear_align(refresh=False)
        if on_loaded is not None:
            on_loaded()

    window.source_manager._start_load_worker(
        **({"video": sources[0]} if videos else {"filepaths": list(sources)}),
        scale=float(state.get("scale_factor", 1.0) or 1.0), append=False,
        linear_raw=state.get("linear_raw", False), crash_restore=crash_restore,
        prepare_options=prepare, on_error=on_error, on_success=installed, on_finished=on_finished,
    )


def _prepare_project_load(window, state, options):
    from utils.frame_pixels import run_pixel_worker
    return run_pixel_worker(window, "OpenFocus project", lambda: _prepare_project_frames(window.image_loader, state, options))


def _prepare_project_frames(loader, state, options, *, should_cancel=None):
    from core.source_frames import materialize_frames, scan_source, transform_frame

    sources, paths, frames = state.get("resolved_sources") or state["sources"], list(getattr(loader, "image_paths", [])), state.get("frame_order")
    decoded = {os.path.normcase(os.path.abspath(p)) for p in paths}
    for source in sources:
        _check_project_cancel(should_cancel)
        if os.path.normcase(os.path.abspath(source)) not in decoded:
            raise ValueError("Project source could not be decoded: " + source)
    scan_header = lambda p, s, page: scan_source(
        p, scale=s, linear=state.get("linear_raw", False), header_only=True, page_index=page, should_cancel=should_cancel)[0]
    if frames is not None:
        lookup = {(os.path.normcase(os.path.abspath(p)), n): i for i, (p, n) in enumerate(zip(paths, options.filenames))}
        page_lookup = {(os.path.normcase(os.path.abspath(p)), getattr(img, "page", None)): i
                       for i, (p, img) in enumerate(zip(paths, options.base_images))}
        order = []
        for frame in frames:
            _check_project_cancel(should_cancel)
            src = os.path.normcase(os.path.abspath(sources[frame["source"]]))
            if (match := page_lookup.get((src, frame.get("page"))) if "page" in frame else lookup.get((src, frame["name"]))) is None:
                raise ValueError("Project frame could not be decoded: " + frame["name"])
            order.append(match)
        profiles = tuple(getattr(loader, "source_icc_profiles", ()) or ())
        options.source_icc_profiles = tuple(profiles[i] if i < len(profiles) else b"" for i in order)
        if exifs := tuple(getattr(options, "source_exifs", ()) or ()):
            options.source_exifs = tuple(exifs[i] if i < len(exifs) else b"" for i in order)
        options.filenames = [f["name"] for f in frames]
        options.base_images = [options.base_images[i] for i in order]
        paths = [paths[i] for i in order]
        if any(f.get("snapshot") or ("scale" in f and f["scale"] != getattr(img, "scale", None))
               for f, img in zip(frames, options.base_images)):
            restored = []
            for index, (frame, image) in enumerate(zip(frames, options.base_images)):
                _check_project_cancel(should_cancel)
                scale = frame.get("scale", 1.0 if frame.get("snapshot") else getattr(image, "scale", 1.0))
                if frame.get("snapshot") or scale != getattr(image, "scale", None):
                    image = scan_header(paths[index], scale, frame.get("page", 0))
                restored.append(image)
            options.base_images = restored

    working_scale = getattr(options, "scale_factor", state.get("scale_factor", 1.0))
    reset_scales = [
        (frames[i].get("snapshot_scale", working_scale) * img.scale)
        if frames and frames[i].get("snapshot") else getattr(img, "scale", working_scale)
        for i, img in enumerate(options.base_images)
    ]
    reset_scale = reset_scales[0] if reset_scales and all(s == reset_scales[0] for s in reset_scales) else working_scale
    options.reset_scale_factor = reset_scale
    if "source_px_um" in state:
        options.source_px_um = state["source_px_um"]
    options.reset_images = [
        img if s == reset_scale else scan_header(paths[i], img.scale * reset_scale / s, getattr(img, "page", 0))
        for i, (img, s) in enumerate(zip(options.base_images, reset_scales))
    ]
    if frames:
        for index, frame in enumerate(frames):
            _check_project_cancel(should_cancel)
            for op in frame.get("transforms", []):
                options.base_images[index] = transform_frame(
                    options.base_images[index], op["operation"], **{k: v for k, v in op.items() if k != "operation"})
    for item in state.get("source_transforms", []):
        _check_project_cancel(should_cancel)
        if item["operation"] == "flat_field":
            from utils.dust_map import apply_flat_field, compute_flat_field, load_flat_field_reference
            white, _ = load_flat_field_reference(item["path"], expected_hash=item["sha256"])
            _check_project_cancel(should_cancel)
            gain = compute_flat_field(white, sigma=item["sigma"])
            originals = materialize_frames(options.base_images, should_cancel=should_cancel)
            options.base_images = materialize_frames(
                (img if frames and frames[i].get("snapshot") else apply_flat_field(img, gain)
                 for i, img in enumerate(originals)), should_cancel=should_cancel)
        else:
            for i, img in enumerate(options.base_images):
                _check_project_cancel(should_cancel)
                if not frames or not (frames[i].get("snapshot") or "transforms" in frames[i]):
                    options.base_images[i] = transform_frame(img, item["operation"], code=item["code"])
    options.working_images = list(options.base_images)
    settings = state.get("settings", {})
    options.excluded_frames = _excluded_frame_indices(settings.get("excluded_frames"), len(options.working_images))
    options.initial_index = int(settings.get("current_index", -1))
    options.reset_paths = list(paths)
    _check_project_cancel(should_cancel)
    loader.image_paths = paths
    return options


def _excluded_frame_indices(indices, frame_count):
    return {i for i in indices or () if type(i) is int and 0 <= i < frame_count}


def _apply_after_load(window, state: Dict[str, Any]) -> None:
    scope = getattr(window, "_restore_scope", None)
    if callable(scope):
        with scope():
            _apply_settings(window, state)
    else:
        _apply_settings(window, state)
    if callable(persist := getattr(window, "persist_settings", None)):
        persist()


def _apply_settings(window, state: Dict[str, Any]) -> None:
    from utils import watermark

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
        if callable(refresh := getattr(window, hook, None)):
            refresh()
    window.sharpen_strength = settings.get("sharpen_strength", DEFAULT_SHARPEN_STRENGTH)
    default_exposure = get_fusion(method).default_exposure_match if method and method != "none" else False
    for opt, attr, fallback in (("base_correct", "base_frame_correct", False), ("exposure_match", "exposure_match", default_exposure)):
        val = window._brightness_by_method.get((opt, method), settings.get(opt if opt == "exposure_match" else attr, fallback))
        if method:
            window._brightness_by_method[(opt, method)] = val
        setattr(window, attr, val)
    for attr, (default, cast) in _RESTORE_CASTS.items():
        setattr(window, attr, cast(settings.get(attr, default)))
    for attr, chk_attr in _CHECKED_BOXES:
        if (chk := getattr(window, chk_attr, None)) is not None:
            chk.setChecked(getattr(window, attr))
    for key in ("reg_downscale_width", "ai_batch_size"):
        if settings.get(key):
            setattr(window, key, int(settings[key]))
    for attr, default in _SCALEBAR_FIELDS.values():
        setattr(window, attr, _scalebar_cast(settings.get(attr, default), default))
    watermark.apply_settings(window, settings.get("watermark") or {})
    lm = getattr(window, "label_manager", None)
    if lm is not None and hasattr(lm, "import_state"):
        lm.import_state(state.get("labels", {}))
    frame_count = len(getattr(window, "raw_images", None) or [])
    window.fusion_masks = {i: frame['fusion_mask'] for i, frame in enumerate(state.get('frame_order') or ())
                           if i < frame_count and frame.get('fusion_mask')}
    reference = settings.get("exposure_reference_index")
    window.exposure_reference_index = reference if type(reference) is int and 0 <= reference < frame_count else None
    if (excluded := settings.get("excluded_frames")) is not None:
        window.excluded_frames = _excluded_frame_indices(excluded, frame_count)
        if hasattr(window, "source_manager") and hasattr(window.source_manager, "decorate_source_items"):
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
