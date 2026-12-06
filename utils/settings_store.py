"""QSettings-backed persistence for user preferences and recent files.

All user-tunable state on the main window (thread count, tile parameters,
registration downscale, AI batch size and output mode, GPU toggle, UI language,
recently opened stacks) survives restarts through this module.
"""
import json
import math
import os
import re
from typing import Any, Optional

from PyQt6.QtCore import QSettings

from core.algorithms import (CROP_ONLY_ALIGNMENT, fusion_algorithms, get_fusion, get_registration,
                             migrate_openfocus_parameters, resolve_fusion_parameters,
                             resolve_registration_parameters)
from locales import trans
from utils import app_paths
from constants import TILE_BLOCK_MIN, TILE_BLOCK_SIZE, TILE_OVERLAP, TILE_THRESHOLD
from constants import RETOUCH_UNDO_DEFAULT_MIB, RETOUCH_UNDO_DEFAULT_STROKES
from utils.design_tokens import PALETTES, UI_FONT_PRESETS, UI_FONT_RANGE
from utils.output_sharpen import DEFAULT_SHARPEN_STRENGTH, validate_sharpen_strength
from utils.validators import normalize_kernel_size

ORGANIZATION = "OpenFocus"
APPLICATION = "OpenFocus"
MAX_RECENT_FILES = 8
MAX_RECENT_PROJECTS = 8
MAX_RECENT_DIALOG_DIRS = 8
MAX_WATCH_FOLDER_PAIRS = 8

# First-run theme. Light reads better on a fresh install for most users; a
# saved preference always wins, so an existing dark-theme user stays dark.
DEFAULT_THEME = "light"

RECENT_FILES_KEY = "recent/files"
RECENT_PROJECTS_KEY = "recent/projects"
LANGUAGE_KEY = "ui/language"
WINDOW_GEOMETRY_KEY = "ui/window_geometry"
MAIN_SPLITTER_KEY = "ui/main_splitter"
RIGHT_SPLITTER_KEY = "ui/right_splitter"
DRAG_FORMAT_KEY = "export/drag_format"
# Last explicitly chosen Batch Image Converter target; dict order must not
# decide it, and a missing/corrupt value falls back to lossless PNG.
CONVERTER_FORMAT_KEY = "export/converter_format"
LAST_UPDATE_CHECK_KEY = "updates/last_check_epoch"
# Release tag whose startup banner the user dismissed: the same
# version must not nag again, a newer one re-shows the banner.
UPDATE_BANNER_DISMISSED_KEY = "updates/banner_dismissed_tag"
LAST_STACK_FOLDER_KEY = "ui/last_stack_folder"
LAST_STACK_MODE_KEY = "ui/last_stack_mode"
LAST_STACK_KEY = "ui/last_stack"
LAST_DIALOG_DIR_KEY = "ui/last_dialog_dir"
RECENT_DIALOG_DIRS_KEY = "ui/recent_dialog_dirs"
WATCH_FOLDER_METHODS_KEY = "watch_folder/methods_by_pair"
LAST_IMAGE_SAVE_DIR_KEY = "ui/last_image_save_dir"
LAST_IMAGE_SAVE_TYPE_KEY = "ui/last_image_save_type"
LAST_IMAGE_SAVE_FILTER_KEY = "ui/last_image_save_filter"
_WIPE_DIVIDER_KEY = 'ui/wipe_divider_ratio'
RETOUCH_FILMSTRIP_SIZE_KEY = 'retouch/filmstrip_size'
_MAGNIFIER_KEYS = {
    'source': ('ui/source_magnifier_size', 'ui/source_magnifier_zoom'),
    'result': ('ui/result_magnifier_size', 'ui/result_magnifier_zoom'),
}
IMAGE_SAVE_TYPES = frozenset({
    ".png", ".tif", ".tiff", ".jpg", ".jpeg", ".jpe", ".jfif", ".bmp", ".webp", ".dng", ".jp2", ".psd",
})
# The "AI runs on the CPU" warning is informational and repeat-per-launch
# annoying; once the user says "don't show again" it must stay gone.
AI_CPU_WARNING_DISMISSED_KEY = "rendering/ai_cpu_warning_dismissed"
# The per-method parameter memories are the authority for what a method
# renders with; the global exposure_match / base_frame_correct fields only
# mirror the method that was last touched. Each memory is stored as JSON so
# a restart no longer reverts the user's per-algorithm choices.
BRIGHTNESS_BY_METHOD_KEY = "fusion/brightness_by_method"
METHOD_PARAMETERS_KEY = "fusion/method_parameters"
METHOD_PARAMETERS_VERSION_KEY = "fusion/method_parameters_version"
REGISTRATION_PARAMETERS_KEY = "registration/parameters"
FUSION_METHOD_KEY = "fusion/method"
ALIGNMENT_METHOD_KEY = "registration/method"
# Historical keys are read only at this boundary.
SMOOTHING_BY_METHOD_KEY = "fusion/smoothing_by_method"
KERNEL_BY_MODE_KEY = "fusion/kernel_by_mode"
BRIGHTNESS_OPTIONS = ("exposure_match", "base_correct")
REPORTS_AUTO_SEND_KEY = "reports/auto_send"
REPORTS_CHOICE_KEY = "reports/auto_send_choice"



# window attribute -> (settings key, default, cast)
_PERSISTED_FIELDS = {
    "thread_count": ("rendering/thread_count", 0, int),
    "resource_preference": ("rendering/resource_preference", "balanced", "str"),
    "storage_directory": ("rendering/storage_directory", "", "str"),
    "tile_enabled": ("rendering/tile_enabled", True, "bool"),
    "tile_block_size": ("rendering/tile_block_size", TILE_BLOCK_SIZE, int),
    "tile_overlap": ("rendering/tile_overlap", TILE_OVERLAP, int),
    "tile_threshold": ("rendering/tile_threshold", TILE_THRESHOLD, int),
    "reg_downscale_width": ("registration/downscale_width", 1024, int),
    "ai_batch_size": ("rendering/ai_batch_size", 2, int),
    "use_gpu": ("rendering/use_gpu", True, "bool"),
    "align_cache_enabled": ("rendering/align_cache_enabled", True, "bool"),
    "output_name_prefix": ("export/name_prefix", "", "str"),
    "strip_exif_on_export": ("export/strip_exif_on_export", False, "bool"),
    "export_copy_path": ("export/copy_path", "default", "str"),
    "enable_ui_icc_preview": ("ui/enable_ui_icc_preview", True, "bool"),
    "output_filename_template": ("export/filename_template", "", "str"),
    "render_complete_sound": ("ui/render_complete_sound", True, "bool"),
    "restore_last_stack": ("ui/restore_last_stack", False, "bool"),
    "experimental_features": ("ui/experimental_features", False, "bool"),
    "legacy_features": ("ui/legacy_features", False, "bool"),
    "auto_error_reports": (REPORTS_AUTO_SEND_KEY, True, "bool"),
    "theme_mode": ("ui/theme", DEFAULT_THEME, "str"),
    "font_size_mode": ("ui/font_size_mode", "medium", "str"),
    "custom_font_size": ("ui/custom_font_size", UI_FONT_PRESETS['medium'], int),
    "scale_bar_enabled": ("export/scale_bar_enabled", False, "bool"),
    "scale_um_per_px_manual": ("export/scale_um_per_px_manual", 0.0, "float"),
    "scale_bar_position": ("export/scale_bar_position", "bottom-right", "str"),
    "scale_bar_target": ("export/scale_bar_target", "all", "str"),
    "scale_bar_color": ("export/scale_bar_color", "auto", "str"),
    "scale_bar_font_family": ("export/scale_bar_font_family", "", "str"),
    "scale_bar_font_size": ("export/scale_bar_font_size", 0.0, "float"),
    "scale_bar_font_bold": ("export/scale_bar_font_bold", False, "bool"),
    "scale_bar_text_align": ("export/scale_bar_text_align", "auto", "str"),
    "scale_bar_custom_x": ("export/scale_bar_custom_x", 0.95, "float"),
    "scale_bar_custom_y": ("export/scale_bar_custom_y", 0.95, "float"),
    # Watermark text is intentionally NOT a global preference: the spec keeps
    # it in explicit projects and local recovery snapshots only.  The style
    # fields below are harmless defaults for the next explicit edit.
    "watermark_font_family": ("export/watermark_font_family", "", "str"),
    "watermark_size_percent": ("export/watermark_size_percent", 3.5, "float"),
    "watermark_opacity": ("export/watermark_opacity", 0.28, "float"),
    "watermark_color": ("export/watermark_color", "white", "str"),
    "watermark_angle": ("export/watermark_angle", -25.0, "float"),
    "watermark_density": ("export/watermark_density", "standard", "str"),
    "watermark_copyright_enabled": ("export/watermark_copyright_enabled", False, "bool"),
    "watermark_copyright_position": ("export/watermark_copyright_position", "prefix", "str"),
    "watermark_source_enabled": ("export/watermark_source", True, "bool"),
    "watermark_registered_enabled": ("export/watermark_registered", False, "bool"),
    "watermark_output_enabled": ("export/watermark_output", True, "bool"),
    "base_frame_correct": ("fusion/base_frame_correct", False, "bool"),
    "exposure_match": ("fusion/exposure_match", True, "bool"),
    "exposure_match_rgb": ("fusion/exposure_match_rgb", False, "bool"),
    "auto_defect_repair": ("fusion/auto_defect_repair", False, "bool"),
    "stack_reverse_order": ("fusion/stack_reverse_order", False, "bool"),
    "sharpen_output": ("fusion/sharpen_output", False, "bool"),
    "sharpen_strength": ("fusion/sharpen_strength", DEFAULT_SHARPEN_STRENGTH, "sharpen_strength"),
    "ask_load_scale": ("ui/ask_load_scale", True, "bool"),
    "load_scale_default": ("ui/load_scale_default", 1.0, "float"),
    "retouch_undo_strokes": ("retouch/undo_strokes", RETOUCH_UNDO_DEFAULT_STROKES, "int"),
    "retouch_undo_mib": ("retouch/undo_mib", RETOUCH_UNDO_DEFAULT_MIB, "int"),
}


_settings_singleton = None


def get_settings() -> QSettings:
    """Process-wide QSettings singleton.

    A fresh instance per call risks losing writes when the temporary Python
    wrapper is garbage-collected before Qt syncs the backing store.
    An explicit data root uses its own INI file; otherwise portable mode
    stores the INI next to the executable so settings travel with it.
    """
    global _settings_singleton
    if _settings_singleton is None:
        if os.environ.get("OPENFOCUS_DATA_DIR"):
            data_dir = app_paths.user_data_dir()
            data_dir.mkdir(parents=True, exist_ok=True)
            _settings_singleton = QSettings(
                str(data_dir / "settings.ini"), QSettings.Format.IniFormat,
            )
        elif app_paths.is_portable_mode():
            _settings_singleton = QSettings(
                os.path.join(app_paths.portable_data_dir(), "settings.ini"),
                QSettings.Format.IniFormat,
            )
        else:
            _settings_singleton = QSettings(
                QSettings.Format.IniFormat,
                QSettings.Scope.UserScope,
                ORGANIZATION,
                APPLICATION,
            )
    return _settings_singleton


def reset_settings_singleton() -> None:
    """Drop the cached QSettings so the next get_settings() re-reads disk.

    The singleton caches values in memory, so wiping the settings directory
    (or calling QSettings.setPath) after it exists has no effect on it — the
    test suite wiped its sandbox but kept reading the previous values, and
    then wrote them back. Tests must call this around such a wipe.
    """
    global _settings_singleton
    if _settings_singleton is not None:
        try:
            _settings_singleton.sync()
        except Exception:
            pass
    _settings_singleton = None


_STR_KINDS = {"str": str, "float": float, "int": int}


def _cast(raw: Any, kind: Any, default: Any) -> Any:
    try:
        if raw is None:
            return default
        if kind == "bool":
            if isinstance(raw, bool):
                return raw
            return str(raw).strip().lower() in ("true", "1", "yes", "on")
        if kind == "sharpen_strength":
            # QSettings reads numeric INI entries as strings after reopening.
            if isinstance(raw, str) and raw.isdecimal():
                raw = int(raw)
            return validate_sharpen_strength(raw)
        # 字段表里的 kind 可能是类型也可能是其名字字符串（"str"/"float"）；
        # 直接 "str"(raw) 会 TypeError 被吞成 default——ui_theme、比例尺
        # 标定等所有字符串/浮点设置曾因此从未恢复过
        if isinstance(kind, str):
            kind = _STR_KINDS[kind]
        value = kind(raw)
        return default if kind is float and not math.isfinite(value) else value
    except (TypeError, ValueError, OverflowError, KeyError):
        return default


# --- Per-method parameter memories -------------------------------------------
#
# The three helpers below are the single validation point for those memories:
# QSettings reads them at startup, project files reuse the same rules, and a
# hand-edited value must never reach a spin box or a render as-is. Anything
# malformed is dropped locally; one bad entry must not discard the rest.

def _loads_object(raw: Any) -> dict:
    """JSON object from *raw*, or {} for absent/malformed/non-object input."""
    if isinstance(raw, dict):
        return raw
    if not isinstance(raw, str) or not raw.strip():
        return {}
    try:
        value = json.loads(raw)
    except (TypeError, ValueError):
        return {}
    return value if isinstance(value, dict) else {}


def _finite_number(value: Any) -> Optional[float]:
    """A finite, non-boolean number, else None (bools are ints in Python)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        number = float(value)
    except (OverflowError, ValueError, TypeError):
        return None
    return number if math.isfinite(number) else None


def _brightness_methods():
    return {"none", *(spec.id for spec in fusion_algorithms())}


def brightness_memory_from_json(raw: Any) -> dict:
    """{(option, method): bool} from the stored JSON; malformed parts dropped."""
    nested = _loads_object(raw)
    memory = {}
    for option in BRIGHTNESS_OPTIONS:
        per_method = nested.get(option)
        if not isinstance(per_method, dict):
            continue
        for method, enabled in per_method.items():
            # bool(enabled) would turn the string "false" into True, which is
            # exactly the silent revert this persistence exists to prevent.
            if isinstance(method, str) and method in _brightness_methods() \
                    and isinstance(enabled, bool):
                memory[(option, method)] = enabled
    return memory


def brightness_memory_to_json(memory: Any) -> str:
    """Stable JSON text {option: {method: bool}} for the brightness memory."""
    nested = {option: {} for option in BRIGHTNESS_OPTIONS}
    for (option, method), enabled in (memory or {}).items():
        if option in BRIGHTNESS_OPTIONS and method in _brightness_methods() \
                and isinstance(enabled, bool):
            nested[option][method] = enabled
    return json.dumps(nested, sort_keys=True)


def parameter_memory_from_json(raw: Any, *, registration=False) -> dict:
    """Restore each valid declared field without losing adjacent good values."""
    get = get_registration if registration else get_fusion
    resolve = resolve_registration_parameters if registration else resolve_fusion_parameters
    memory = {}
    for method, values in _loads_object(raw).items():
        try:
            get(method)
        except (TypeError, ValueError):
            continue
        if not isinstance(values, dict):
            continue
        valid = {}
        for key, value in values.items():
            try:
                valid[key] = resolve(method, {key: value})[key]
            except (TypeError, ValueError):
                continue
        memory[method] = valid
    return memory


def parameter_memory_to_json(memory: Any, *, registration=False) -> str:
    """Serialize canonical dictionaries, refusing invalid new state."""
    get = get_registration if registration else get_fusion
    resolve = resolve_registration_parameters if registration else resolve_fusion_parameters
    values = {}
    for method, parameters in (memory or {}).items():
        get(method)
        if not isinstance(parameters, dict):
            raise ValueError(f"Invalid parameters for {method}")
        resolved = resolve(method, parameters)
        values[method] = {key: resolved[key] for key in parameters}
    return json.dumps(values, sort_keys=True, allow_nan=False)


_LEGACY_KERNEL_METHODS = {"guided": ("guided_filter",), "dct": ("dct",),
                          "gfg": ("gfgfgf",), "ofab": ("openfocus_a", "openfocus_b")}


def _legacy_kernel_memory(raw):
    memory = {}
    for mode, value in _loads_object(raw).items():
        if mode in _LEGACY_KERNEL_METHODS and isinstance(value, int) \
                and not isinstance(value, bool) and value > 0:
            maximum = 21 if mode == 'ofab' else next(
                p.maximum for p in get_fusion(_LEGACY_KERNEL_METHODS[mode][0]).parameters
                if p.key == 'kernel_size')
            memory[mode] = normalize_kernel_size(min(value, maximum))
    return memory


def _legacy_parameters(settings):
    """Migrate the shared OF kernel identically into every declaring method."""
    memory = {}
    kernels = _legacy_kernel_memory(settings.value(KERNEL_BY_MODE_KEY))
    for mode, methods in _LEGACY_KERNEL_METHODS.items():
        if mode in kernels:
            for method in methods:
                memory.setdefault(method, {})["kernel_size"] = kernels[mode]
    smoothing = _loads_object(settings.value(SMOOTHING_BY_METHOD_KEY))
    if not settings.contains(SMOOTHING_BY_METHOD_KEY):
        for old, methods in (("fusion/ofb_depth_smoothing", ("openfocus_b",)),
                             ("fusion/of_blend_smoothing", ("openfocus_a", "openfocus_c"))):
            raw = settings.value(old)
            if settings.contains(old) and not isinstance(raw, bool):
                value = _cast(raw, "float", None)
                smoothing.update({method: value for method in methods})
    for method, key in (("openfocus_a", "blend_smoothing"),
                        ("openfocus_b", "depth_smoothing"),
                        ("openfocus_c", "blend_smoothing")):
        value = _finite_number(smoothing.get(method))
        if value is not None:
            memory.setdefault(method, {})[key] = min(max(value, 0), 8)
    if settings.contains("fusion/ai_mode"):
        memory.setdefault("stackmffv3", {})["mode"] = settings.value("fusion/ai_mode")
    raw_levels = settings.value("fusion/dtcwt_levels")
    if settings.contains("fusion/dtcwt_levels") and not isinstance(raw_levels, bool):
        memory.setdefault("dtcwt", {})["N"] = _cast(raw_levels, int, None)
    return parameter_memory_from_json({method: migrate_openfocus_parameters(method, values)
                                       for method, values in memory.items()})


def load_parameter_memories(window) -> None:
    """New empty objects are authoritative; legacy scalars never revive them."""
    settings = get_settings()
    if settings.contains(BRIGHTNESS_BY_METHOD_KEY):
        window._brightness_by_method = brightness_memory_from_json(
            settings.value(BRIGHTNESS_BY_METHOD_KEY))
    if settings.contains(METHOD_PARAMETERS_KEY):
        memory = _loads_object(settings.value(METHOD_PARAMETERS_KEY))
        if _cast(settings.value(METHOD_PARAMETERS_VERSION_KEY), int, 0) < 1:
            migrated = {}
            for method, values in memory.items():
                if isinstance(values, dict):
                    converted = {}
                    for key, value in values.items():
                        try:
                            converted.update(migrate_openfocus_parameters(method, {key: value}))
                        except (TypeError, ValueError):
                            continue
                    if method == 'openfocus_b':
                        converted.setdefault('feather', 0)
                    migrated[method] = converted
            memory = migrated
        window._fusion_parameters_by_method = parameter_memory_from_json(memory)
    else:
        window._fusion_parameters_by_method = _legacy_parameters(settings)
    window._registration_parameters_by_method = parameter_memory_from_json(
        settings.value(REGISTRATION_PARAMETERS_KEY), registration=True)


def save_parameter_memories(window) -> None:
    """Write only registry parameters and separate common brightness state."""
    settings = get_settings()
    settings.setValue(BRIGHTNESS_BY_METHOD_KEY, brightness_memory_to_json(
        getattr(window, "_brightness_by_method", {})))
    settings.setValue(METHOD_PARAMETERS_KEY, parameter_memory_to_json(
        getattr(window, "_fusion_parameters_by_method", {})))
    settings.setValue(METHOD_PARAMETERS_VERSION_KEY, 1)
    settings.setValue(REGISTRATION_PARAMETERS_KEY, parameter_memory_to_json(
        getattr(window, "_registration_parameters_by_method", {}), registration=True))
    for key in (SMOOTHING_BY_METHOD_KEY, KERNEL_BY_MODE_KEY, "fusion/ai_mode",
                "fusion/dtcwt_levels", "fusion/ofb_depth_smoothing", "fusion/of_blend_smoothing"):
        settings.remove(key)



def load_window_settings(window) -> None:
    """Restore persisted preferences onto window attributes (defaults kept)."""
    settings = get_settings()
    # Privacy: older builds stored the watermark text globally.  Never read
    # it back, and remove it as soon as the store is opened.
    if settings.contains("export/watermark_text"):
        settings.remove("export/watermark_text")
        settings.sync()
    for attr, (key, default, kind) in _PERSISTED_FIELDS.items():
        if settings.contains(key):
            setattr(window, attr, _cast(settings.value(key), kind, default))
        else:
            setattr(window, attr, getattr(window, attr, default))
    if window.tile_block_size < TILE_BLOCK_MIN:
        # Advanced Settings never saves a smaller tile; an older or edited
        # value would split each frame into millions of tiles on every render.
        window.tile_block_size = _PERSISTED_FIELDS["tile_block_size"][1]
    if window.theme_mode not in PALETTES and window.theme_mode != 'system':
        window.theme_mode = DEFAULT_THEME
    if window.font_size_mode not in (*UI_FONT_PRESETS, 'custom'):
        window.font_size_mode = 'medium'
    minimum, maximum = UI_FONT_RANGE
    window.custom_font_size = max(minimum, min(maximum, window.custom_font_size))
    if settings.value(REPORTS_CHOICE_KEY) == "unselected":
        # Old installations saved their then-current default during ordinary saves.
        window.auto_error_reports = True

    # The selectors are built later; apply only valid explicitly saved IDs.
    for key, attr, lookup in ((FUSION_METHOD_KEY, "_preferred_fusion_method", get_fusion),
                              (ALIGNMENT_METHOD_KEY, "_preferred_alignment_method", get_registration)):
        if settings.contains(key):
            value = settings.value(key)
            try:
                if value != "none" and not (key == ALIGNMENT_METHOD_KEY and value == CROP_ONLY_ALIGNMENT):
                    lookup(value)
            except (TypeError, ValueError):
                continue
            setattr(window, attr, value)

    # Must run after the scalar fields: the smoothing migration reads the
    # legacy ofb_depth_smoothing value restored just above.
    load_parameter_memories(window)

    # Watermark text/style is free-form persisted data: validate it here so a
    # corrupt INI value cannot raise on the first preview or silently render a
    # different mark.  An unusable text disables the feature (empty text).
    from utils import watermark
    mapping = {key: getattr(window, attr, default)
               for key, (attr, default) in watermark.ATTRS.items()}
    # Validate style with a temporary nonempty value; never persist user text.
    mapping["text"] = "x"
    cfg = watermark.safe_config(mapping)
    window.watermark_text = ""
    for key, value in cfg.to_dict().items():
        if key != "text":
            setattr(window, watermark.ATTRS[key][0], value)

    raw_recent = settings.value(RECENT_FILES_KEY, []) or []
    if not isinstance(raw_recent, list):
        raw_recent = [raw_recent]
    window.recent_files = [entry for entry in raw_recent if _valid_recent_file(entry)][:MAX_RECENT_FILES]

    raw_projects = settings.value(RECENT_PROJECTS_KEY, []) or []
    if not isinstance(raw_projects, list):
        raw_projects = [raw_projects]
    window.recent_projects = [str(p) for p in raw_projects][:MAX_RECENT_PROJECTS]


def automatic_reports_allowed(settings) -> bool:
    """The initial checked preference takes effect after the reporting terms are accepted."""
    return (settings.value(REPORTS_CHOICE_KEY) != "unselected"
            and settings.value(REPORTS_AUTO_SEND_KEY, False, type=bool))


def enable_account_default_reports(window) -> None:
    """Enable reports at sign-in only when no reporting choice is known.

    Legacy stores with a reporting value but no provenance are ambiguous, so
    preserve them. New ordinary saves mark their default as unselected.
    """
    settings = get_settings()
    choice = settings.value(REPORTS_CHOICE_KEY)
    if choice == "unselected" or (choice is None and not settings.contains(REPORTS_AUTO_SEND_KEY)):
        from utils.app_paths import user_data_dir
        from utils.report_client import ReportClient, revoke_automatic
        directory = user_data_dir() / "reports"
        old_values = {key: settings.value(key) if settings.contains(key) else None
                      for key in (REPORTS_AUTO_SEND_KEY, REPORTS_CHOICE_KEY)}
        ReportClient(directory).enable_automatic(preserve_sign_in=True)
        try:
            settings.setValue(REPORTS_AUTO_SEND_KEY, True)
            settings.setValue(REPORTS_CHOICE_KEY, "account_default")
            settings.sync()
            if settings.status() != QSettings.Status.NoError:
                raise OSError("Could not write OpenFocus settings")
        except BaseException:
            revoke_automatic(directory)
            for key, value in old_values.items():
                if value is None:
                    settings.remove(key)
                else:
                    settings.setValue(key, value)
            raise
        window.auto_error_reports = True


def save_window_settings(window) -> None:
    """Write current window preferences (including language) to QSettings."""
    settings = get_settings()
    if not settings.contains(REPORTS_CHOICE_KEY) and not settings.contains(REPORTS_AUTO_SEND_KEY):
        settings.setValue(REPORTS_CHOICE_KEY, "unselected")
    for attr, (key, default, _kind) in _PERSISTED_FIELDS.items():
        settings.setValue(key, getattr(window, attr, default))
    # Privacy: older builds wrote the watermark text here.  Remove the stale
    # key; the text belongs to projects/recovery snapshots only.
    if settings.contains("export/watermark_text"):
        settings.remove("export/watermark_text")
    settings.setValue(LANGUAGE_KEY, trans.current_lang)
    settings.setValue(RECENT_FILES_KEY, list(getattr(window, "recent_files", [])))
    settings.setValue(RECENT_PROJECTS_KEY, list(getattr(window, "recent_projects", [])))
    for key, attr in ((FUSION_METHOD_KEY, "_preferred_fusion_method"),
                      (ALIGNMENT_METHOD_KEY, "_preferred_alignment_method")):
        value = getattr(window, attr, None)
        if value is not None:
            settings.setValue(key, value)
    save_parameter_memories(window)
    settings.sync()
    if settings.status() != QSettings.Status.NoError:
        raise OSError("Could not write OpenFocus settings")

def restore_default_settings(window) -> None:
    """Reset preferences without touching files, outputs or location history.

    Use the same defaults as a fresh settings store. User-created colour
    schemes, recent paths, update state and installation identity are data,
    so they are deliberately outside this preference reset.
    """
    settings = get_settings()
    keys = {key for key, _default, _kind in _PERSISTED_FIELDS.values()}
    keys.discard(REPORTS_AUTO_SEND_KEY)
    keys.update((BRIGHTNESS_BY_METHOD_KEY, METHOD_PARAMETERS_KEY,
                 REGISTRATION_PARAMETERS_KEY, SMOOTHING_BY_METHOD_KEY,
                 KERNEL_BY_MODE_KEY, FUSION_METHOD_KEY, ALIGNMENT_METHOD_KEY,
                 DRAG_FORMAT_KEY, CONVERTER_FORMAT_KEY,
                 AI_CPU_WARNING_DISMISSED_KEY,
                 _WIPE_DIVIDER_KEY,
                 RETOUCH_FILMSTRIP_SIZE_KEY,
                 WATCH_FOLDER_METHODS_KEY,
                 LAST_STACK_KEY,
                 'fusion/ai_mode', 'fusion/dtcwt_levels',
                 'fusion/ofb_depth_smoothing', 'fusion/of_blend_smoothing',
                 'retouch/auto_bg_mode', 'retouch/auto_bg_clean',
                 'retouch/auto_bg_soft_parts',
                 'retouch/depth_colormap', 'retouch/depth_opacity_percent',
                 'compare/preview_size', 'compare/geometry', 'compare/splitter',
                 'depthmap/colormap', 'depthmap/gamma', 'depthmap/smooth',
                 'depthmap/invert', 'depthmap/relief', 'depthmap/surface_view',
                 'depthmap/mesh_export_format', 'depthmap/calibrations',
                 'depthmap/stereo/anaglyph', 'depthmap/stereo/stereo_pair',
                 'html_animation/max_width', 'html_animation/quality',
                 'html_animation/fps',
                 'export/turntable/format', 'export/turntable/mp4',
                 'export/turntable/avi', 'export/turntable/gif',
                 'export/video_fps', 'export/video_container',
                 'export/video_quality', 'export/video_codec',
                 'export/video_timing_mode', 'export/video_quality_mode',
                 'export/video_resolution', 'export/video_playback_mode',
                 'export/video_target_duration', 'export/video_stride',
                 'export/video_loops', 'export/video_first_hold',
                 'export/video_last_hold', 'export/video_custom_crf',
                 'export/video_bitrate_kbps', 'export/video_max_edge',
                 'export/video_skip_unchecked', 'export/video_progress_bar',
                 'export/video_filename_timestamp',
                 'export/gif_duration_ms', 'export/gif_resolution',
                 'watch_folder/expected_frames',
                 'ui/open_video_filter',
                 'raw_develop/wb_mode', 'raw_develop/wb_temp_shift',
                 'raw_develop/wb_tint_shift', 'raw_develop/highlight_mode',
                 'raw_develop/demosaic', 'raw_develop/exposure_ev',
                 'raw_develop/auto_bright', 'raw_develop/output_color',
                 'raw_develop/external_dng_converter_path'))
    keys.update(key for pair in _MAGNIFIER_KEYS.values() for key in pair)
    keys.update(key for key in settings.allKeys() if key.startswith('depthmap/calibration/'))
    previous = {key: settings.value(key) for key in keys if settings.contains(key)}
    attributes = {attr: getattr(window, attr, default)
                  for attr, (_key, default, _kind) in _PERSISTED_FIELDS.items()}
    memories = {name: getattr(window, name, {}) for name in (
        '_brightness_by_method', '_fusion_parameters_by_method',
        '_registration_parameters_by_method')}
    try:
        for key in keys:
            settings.remove(key)
        for attr, (_key, default, _kind) in _PERSISTED_FIELDS.items():
            if attr != "auto_error_reports":
                setattr(window, attr, default)
        for name in memories:
            setattr(window, name, {})
        save_window_settings(window)
        # The caller resets the visible selectors after this transaction.
        settings.remove(FUSION_METHOD_KEY)
        settings.remove(ALIGNMENT_METHOD_KEY)
        settings.sync()
        if settings.status() != QSettings.Status.NoError:
            raise OSError("Could not write OpenFocus settings")
    except Exception:
        for attr, value in attributes.items():
            setattr(window, attr, value)
        for name, value in memories.items():
            setattr(window, name, value)
        for key in keys:
            settings.remove(key)
        for key, value in previous.items():
            settings.setValue(key, value)
        settings.sync()
        raise



def bind_magnifier_settings(canvas, panel: str) -> None:
    size_key, zoom_key = _MAGNIFIER_KEYS[panel]
    settings = get_settings()
    canvas.set_magnifier_settings(size=_cast(settings.value(size_key), float, None),
                                  zoom=_cast(settings.value(zoom_key), float, None))
    canvas.magnifierSizeChanged.connect(lambda size: settings.setValue(size_key, size))
    canvas.magnifierZoomChanged.connect(lambda zoom: settings.setValue(zoom_key, zoom))


def bind_wipe_divider_settings(canvas) -> None:
    settings = get_settings()
    ratio = _cast(settings.value(_WIPE_DIVIDER_KEY), float, None)
    if ratio is not None:
        canvas.set_divider_ratio(ratio)
    canvas.dividerRatioChanged.connect(lambda value: settings.setValue(_WIPE_DIVIDER_KEY, value))


def get_saved_language():
    """Return the persisted language code or None for auto-detect."""
    settings = get_settings()
    if not settings.contains(LANGUAGE_KEY):
        return None
    lang = str(settings.value(LANGUAGE_KEY, "")).lower()
    try:
        from locales import trans
        return lang if trans.has_language(lang) else None
    except Exception:  # pragma: no cover - settings must never import-fail
        return lang if lang in ('en', 'zh', 'ja', 'es') else None


def save_window_layout(window) -> None:
    """Persist window geometry and splitter positions (call on close)."""
    settings = get_settings()
    try:
        settings.setValue(WINDOW_GEOMETRY_KEY, window.saveGeometry())
        if hasattr(window, "main_splitter"):
            settings.setValue(MAIN_SPLITTER_KEY, window.main_splitter.saveState())
        if hasattr(window, "right_splitter") and window.right_splitter is not None:
            settings.setValue(RIGHT_SPLITTER_KEY, window.right_splitter.saveState())
    except Exception:
        pass


# A window smaller than this is unusable (no menu bar, no canvas).
_MIN_RESTORABLE_WIDTH = 640
_MIN_RESTORABLE_HEIGHT = 480


def restore_window_layout(window) -> bool:
    """Restore window geometry and splitter positions saved on last close.

    A saved geometry is rejected when it is unusable or off-screen. Qt stores
    whatever size the window had when it closed, and a window created at a
    tiny size (by a script, a screenshot harness, or a broken layout) would
    otherwise be restored as a sliver the user cannot grab — the app looked
    like it failed to start. Return whether the right splitter was restored.
    """
    settings = get_settings()
    try:
        geo = settings.value(WINDOW_GEOMETRY_KEY)
        if geo is not None:
            window.restoreGeometry(geo)
            size = window.size()
            screens = window.screen() or (
                window.windowHandle().screen() if window.windowHandle() else None)
            if (size.width() < _MIN_RESTORABLE_WIDTH
                    or size.height() < _MIN_RESTORABLE_HEIGHT):
                window.resize(max(size.width(), 1280),
                              max(size.height(), 800))
            if screens is not None:
                available = screens.availableGeometry()
                frame = window.frameGeometry()
                if not available.intersects(frame):
                    window.move(available.center() - window.rect().center())
                    window.resize(min(1280, available.width()),
                                  min(800, available.height()))
        main_state = settings.value(MAIN_SPLITTER_KEY)
        if main_state is not None and hasattr(window, "main_splitter"):
            window.main_splitter.restoreState(main_state)
        right_state = settings.value(RIGHT_SPLITTER_KEY)
        if right_state is not None and getattr(window, "right_splitter", None) is not None:
            return window.right_splitter.restoreState(right_state)
    except Exception:
        pass
    return False


def get_drag_export_format(window) -> str:
    """Format extension used when dragging results out ('.jpg' default)."""
    value = getattr(window, "drag_export_format", None)
    if value in (".jpg", ".png", ".webp", ".tif", ".tiff"):
        return ".tif" if value == ".tiff" else value
    return ".jpg"


def set_drag_export_format(window, fmt: str) -> None:
    fmt = fmt.lower()
    if fmt == ".tiff":
        fmt = ".tif"
    # The context menu offers WebP; rejecting it here made that entry a
    # silent no-op (the drag stayed JPG while the menu looked selectable).
    if fmt not in (".jpg", ".png", ".webp", ".tif"):
        return
    window.drag_export_format = fmt
    get_settings().setValue(DRAG_FORMAT_KEY, fmt)


def get_converter_output_format() -> str:
    """Last explicitly chosen Batch Image Converter format label."""
    # Imported lazily: the converter module pulls in the image codecs, and
    # this preference is only read when its dialog opens. Keeping the
    # accepted labels in one place prevents the saved value and the combo
    # from drifting apart.
    from core.batch_converter import DEFAULT_OUTPUT_FORMAT, OUTPUT_EXTENSIONS
    value = str(get_settings().value(CONVERTER_FORMAT_KEY, DEFAULT_OUTPUT_FORMAT) or "")
    return value if value in OUTPUT_EXTENSIONS else DEFAULT_OUTPUT_FORMAT


def set_converter_output_format(fmt: str) -> None:
    """Persist a user-selected converter format, ignoring unknown labels."""
    from core.batch_converter import OUTPUT_EXTENSIONS
    if fmt in OUTPUT_EXTENSIONS:
        get_settings().setValue(CONVERTER_FORMAT_KEY, fmt)


def watch_folder_pair(source: str, destination: str) -> str:
    """Settings key for an ordered pair of watch folder paths."""
    if not source or not destination:
        return ""
    return json.dumps([os.path.normcase(os.path.abspath(path)) for path in (source, destination)])


def get_watch_folder_methods(store: QSettings, pair: str) -> dict:
    methods = _loads_object(store.value(WATCH_FOLDER_METHODS_KEY)).get(pair)
    return methods if isinstance(methods, dict) else {}


def save_watch_folder_methods(store: QSettings, pair: str, fusion: str, registration: str) -> None:
    if not pair:
        return
    history = _loads_object(store.value(WATCH_FOLDER_METHODS_KEY))
    recent = {pair: {"fusion": fusion, "registration": registration}}
    for key, methods in history.items():
        if len(recent) == MAX_WATCH_FOLDER_PAIRS:
            break
        if isinstance(methods, dict):
            recent.setdefault(key, methods)
    store.setValue(WATCH_FOLDER_METHODS_KEY, json.dumps(recent))


def get_recent_dialog_dirs() -> list[str]:
    """Return existing folders visited in the shared file picker, newest first."""
    raw = get_settings().value(RECENT_DIALOG_DIRS_KEY, []) or []
    if not isinstance(raw, list):
        raw = [raw]
    result = []
    seen = set()
    for value in raw:
        if not isinstance(value, str) or not value or not os.path.isdir(value):
            continue
        path = os.path.abspath(value)
        key = os.path.normcase(os.path.normpath(path))
        if key not in seen:
            seen.add(key)
            result.append(path)
            if len(result) == MAX_RECENT_DIALOG_DIRS:
                break
    return result


def add_recent_dialog_dir(path: str) -> None:
    """Remember a real folder visited in the shared file picker."""
    if not path or not os.path.isdir(path):
        return
    path = os.path.abspath(path)
    key = os.path.normcase(os.path.normpath(path))
    recent = [p for p in get_recent_dialog_dirs()
              if os.path.normcase(os.path.normpath(p)) != key]
    get_settings().setValue(RECENT_DIALOG_DIRS_KEY, [path, *recent][:MAX_RECENT_DIALOG_DIRS])


def get_last_dialog_dir() -> str:
    value = str(get_settings().value(LAST_DIALOG_DIR_KEY, "") or "")
    return value if value and os.path.isdir(value) else ""


def set_last_dialog_dir(path: str) -> None:
    """Remember the folder used for the last file dialog (stores the dir
    component when given a file path)."""
    folder = os.path.dirname(path) if os.path.isfile(path) else path
    if folder and os.path.isdir(folder):
        get_settings().setValue(LAST_DIALOG_DIR_KEY, folder)


def image_save_dir() -> str:
    """Folder an image save dialog starts in: where the last image was saved,
    else the last dialog folder, else the home folder."""
    value = str(get_settings().value(LAST_IMAGE_SAVE_DIR_KEY, "") or "")
    if value and os.path.isdir(value):
        return value
    return get_last_dialog_dir() or os.path.expanduser("~")


def _image_extensions(filters: str) -> tuple:
    """Extensions advertised by a Qt file-dialog filter string, in order."""
    extensions = []
    for token in re.findall(r"\*(\.[A-Za-z0-9]+)", filters or ""):
        extension = token.lower()
        if extension not in extensions:
            extensions.append(extension)
    return tuple(extensions)


def image_save_type(filters: str) -> str:
    """The last format chosen in a multi-format image dialog, if *filters* offers it."""
    extension = str(get_settings().value(LAST_IMAGE_SAVE_TYPE_KEY, "") or "").lower()
    if extension in (".jpeg", ".jpe", ".jfif"):
        extension = ".jpg"
    offered = _image_extensions(filters)
    if extension == ".jpg" and extension not in offered:
        extension = next((ext for ext in offered if ext in (".jpeg", ".jpe", ".jfif")), extension)
    if extension not in IMAGE_SAVE_TYPES or extension not in offered:
        return ""
    return extension


def image_save_filter(filters: str) -> str:
    """The filter entry to preselect: the one chosen last time, else its type's."""
    extension = image_save_type(filters)
    if not extension:
        return ""
    entries = (filters or "").split(";;")
    label = str(get_settings().value(LAST_IMAGE_SAVE_FILTER_KEY, "") or "")
    # Exact label first: e.g. Layered TIFF and plain TIFF share ".tif".
    if label in entries and extension in _image_extensions(label):
        return label
    return next((entry for entry in entries if extension in _image_extensions(entry)), "")


def image_save_default(filename: str, filters: str = "") -> str:
    """`filename` in `image_save_dir()`, with the last chosen type when *filters* offers it.

    Single-format dialogs omit *filters* and keep their own suffix.
    """
    basename = os.path.basename(filename or "")
    extension = image_save_type(filters) if filters else ""
    if extension:
        basename = os.path.splitext(basename)[0] + extension
    return os.path.join(image_save_dir(), basename)


def remember_image_save(path: str, selected_filter: str = "") -> None:
    """Remember the folder an image was saved to, and the format if one was chosen.

    Only multi-format dialogs pass *selected_filter*, so a fixed-format export
    (multi-page TIFF, GIF, depth map) never changes the default format.
    """
    if not path:
        return
    folder = os.path.dirname(os.path.abspath(path))
    if os.path.isdir(folder):
        settings = get_settings()
        settings.setValue(LAST_IMAGE_SAVE_DIR_KEY, folder)
        set_last_dialog_dir(folder)
        if selected_filter:
            # The format is the file actually written: a typed suffix wins
            # over the filter, which only decides for a bare name.
            offered = _image_extensions(selected_filter)
            extension = os.path.splitext(path)[1].lower() or (offered[0] if offered else "")
            if extension in (".jpeg", ".jpe", ".jfif"):
                extension = ".jpg"
            if extension in IMAGE_SAVE_TYPES:
                settings.setValue(LAST_IMAGE_SAVE_TYPE_KEY, extension)
                # Keep the label only when it offers that format; otherwise
                # the next dialog picks the first filter that does.
                settings.setValue(LAST_IMAGE_SAVE_FILTER_KEY,
                                  selected_filter if extension in offered or (
                                      extension == ".jpg" and any(
                                          ext in offered for ext in (".jpeg", ".jpe", ".jfif"))) else "")


def load_drag_export_format(window) -> None:
    settings = get_settings()
    fmt = str(settings.value(DRAG_FORMAT_KEY, ".jpg") or ".jpg").lower()
    window.drag_export_format = fmt if fmt in (".jpg", ".png", ".webp", ".tif") else ".jpg"


def _valid_recent_file(entry) -> bool:
    if isinstance(entry, str):
        return bool(entry)
    if not isinstance(entry, dict) or not isinstance(entry.get("linear_raw"), bool):
        return False
    paths = entry.get("paths")
    return isinstance(paths, list) and bool(paths) and all(isinstance(p, str) and p for p in paths)


def has_last_stack() -> bool:
    return bool(load_last_stack())


def load_last_stack() -> dict:
    settings = get_settings()
    snapshot = settings.value(LAST_STACK_KEY)
    if isinstance(snapshot, dict):
        if (snapshot.get("kind") == "frames" and _valid_recent_file(snapshot)
                or snapshot.get("kind") in ("folder", "video")
                and isinstance(snapshot.get("path"), str) and snapshot["path"]):
            return snapshot
    folder = settings.value(LAST_STACK_FOLDER_KEY, "")
    if not folder:
        return {}
    return {"kind": "folder", "path": str(folder),
            "linear_raw": settings.value(LAST_STACK_MODE_KEY) == "linear"}


def add_recent_file(window, path: str) -> None:
    """Track a successfully opened folder or video."""
    _prepend_recent_file(window, os.path.abspath(path))


def add_recent_frame_set(window, paths, *, linear_raw: bool) -> None:
    """Track an ordered file selection and the import mode used to open it."""
    paths = [os.path.abspath(path) for path in paths]
    if paths:
        _prepend_recent_file(window, {"paths": paths, "linear_raw": linear_raw})


def _prepend_recent_file(window, entry) -> None:
    def paths_for(row):
        return [row] if isinstance(row, str) else row["paths"]

    paths = paths_for(entry)
    recent = [entry]
    recent.extend(row for row in getattr(window, "recent_files", []) if paths_for(row) != paths)
    window.recent_files = recent[:MAX_RECENT_FILES]
    get_settings().setValue(RECENT_FILES_KEY, list(window.recent_files))
    if hasattr(window, "rebuild_recent_menu"):
        window.rebuild_recent_menu()


def add_recent_project(window, path: str) -> None:
    """Track a successfully opened project; dedupe, cap and persist."""
    path = os.path.abspath(path)
    recent = list(getattr(window, "recent_projects", []))
    if path in recent:
        recent.remove(path)
    recent.insert(0, path)
    window.recent_projects = recent[:MAX_RECENT_PROJECTS]
    get_settings().setValue(RECENT_PROJECTS_KEY, list(window.recent_projects))
    if hasattr(window, "rebuild_recent_projects_menu"):
        window.rebuild_recent_projects_menu()
