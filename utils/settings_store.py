"""QSettings-backed persistence for user preferences and recent files.

All user-tunable state on the main window (thread count, tile parameters,
registration downscale, AI batch size and output mode, GPU toggle, UI language,
recently opened stacks) survives restarts through this module.
"""
import json
import math
import os
import re
import threading
from typing import Any, Optional

from core.algorithms import (STACK_CROP_ALIGNMENTS, fusion_algorithms, get_fusion, get_registration,
                             migrate_openfocus_parameters, resolve_fusion_parameters,
                             resolve_registration_parameters)
from locales import trans
from utils import app_paths
from constants import (RETOUCH_UNDO_DEFAULT_MIB, RETOUCH_UNDO_DEFAULT_STROKES,
    RESOURCE_PREFERENCE_DEFAULT,
                       TILE_BLOCK_MIN, TILE_BLOCK_SIZE, TILE_OVERLAP, TILE_THRESHOLD)
from utils.design_tokens import PALETTES, UI_FONT_PRESETS, UI_FONT_RANGE
from utils.output_sharpen import DEFAULT_SHARPEN_STRENGTH, validate_sharpen_strength
from utils.validators import normalize_kernel_size
from utils.logging_setup import get_logger

_logger = get_logger(__name__)

ORGANIZATION = "OpenFocus"
APPLICATION = "OpenFocus"
MAX_RECENT_FILES = 8
MAX_RECENT_PROJECTS = 8
MAX_RECENT_DIALOG_DIRS = 8
MAX_WATCH_FOLDER_PAIRS = 8
DEFAULT_THEME = "light"

RECENT_FILES_KEY = "recent/files"
RECENT_PROJECTS_KEY = "recent/projects"
LANGUAGE_KEY = "ui/language"
WINDOW_GEOMETRY_KEY = "ui/window_geometry"
MAIN_SPLITTER_KEY = "ui/main_splitter"
RIGHT_SPLITTER_KEY = "ui/right_splitter"
DRAG_FORMAT_KEY = "export/drag_format"
CONVERTER_FORMAT_KEY = "export/converter_format"
LAST_UPDATE_CHECK_KEY = "updates/last_check_epoch"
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
SOURCE_LIST_THUMB_SIZE_KEY = 'ui/source_list_thumb_size'
_MAGNIFIER_KEYS = {
    'source': ('ui/source_magnifier_size', 'ui/source_magnifier_zoom'),
    'result': ('ui/result_magnifier_size', 'ui/result_magnifier_zoom'),
}
IMAGE_SAVE_TYPES = frozenset(
    ".png .tif .tiff .jpg .jpeg .jpe .jfif .bmp .webp .dng .jp2 .psd".split()
)
_JPG_ALIASES = (".jpeg", ".jpe", ".jfif")
_DRAG_FORMATS = (".jpg", ".png", ".webp", ".tif")
AI_CPU_WARNING_DISMISSED_KEY = "rendering/ai_cpu_warning_dismissed"
BRIGHTNESS_BY_METHOD_KEY = "fusion/brightness_by_method"
METHOD_PARAMETERS_KEY = "fusion/method_parameters"
METHOD_PARAMETERS_VERSION_KEY = "fusion/method_parameters_version"
REGISTRATION_PARAMETERS_KEY = "registration/parameters"
FUSION_METHOD_KEY = "fusion/method"
ALIGNMENT_METHOD_KEY = "registration/method"
SMOOTHING_BY_METHOD_KEY = "fusion/smoothing_by_method"
KERNEL_BY_MODE_KEY = "fusion/kernel_by_mode"
BRIGHTNESS_OPTIONS = ("exposure_match", "base_correct")
REPORTS_AUTO_SEND_KEY = "reports/auto_send"
REPORTS_CHOICE_KEY = "reports/auto_send_choice"
_MIN_RESTORABLE_WIDTH = 640
_MIN_RESTORABLE_HEIGHT = 480
_LEGACY_KERNEL_METHODS = {
    "guided": ("guided_filter",), "dct": ("dct",),
    "gfg": ("gfgfgf",), "ofab": ("openfocus_a", "openfocus_b"),
}
_RESET_EXTRA_KEYS = frozenset(
    "fusion/ai_mode fusion/dtcwt_levels fusion/ofb_depth_smoothing fusion/of_blend_smoothing "
    "retouch/auto_bg_mode retouch/auto_bg_clean retouch/auto_bg_soft_parts "
    "retouch/depth_colormap retouch/depth_opacity_percent compare/preview_size compare/geometry "
    "compare/splitter compare/settings_splitter depthmap/colormap depthmap/gamma depthmap/smooth depthmap/invert "
    "depthmap/relief depthmap/surface_view depthmap/mesh_export_format depthmap/calibrations "
    "depthmap/stereo/anaglyph depthmap/stereo/stereo_pair html_animation/max_width "
    "html_animation/quality html_animation/fps export/turntable/format export/turntable/mp4 "
    "export/turntable/avi export/turntable/gif export/video_fps export/video_container "
    "export/video_quality export/video_codec export/video_timing_mode export/video_quality_mode "
    "export/video_resolution export/video_playback_mode export/video_target_duration "
    "export/video_stride export/video_loops export/video_first_hold export/video_last_hold "
    "export/video_custom_crf export/video_bitrate_kbps export/video_max_edge "
    "export/video_skip_unchecked export/video_progress_bar export/video_filename_timestamp "
    "export/gif_duration_ms export/gif_resolution watch_folder/expected_frames "
    "ui/open_video_filter raw_develop/wb_mode raw_develop/wb_temp_shift "
    "raw_develop/wb_tint_shift raw_develop/highlight_mode raw_develop/demosaic "
    "raw_develop/exposure_ev raw_develop/auto_bright raw_develop/output_color "
    "raw_develop/external_dng_converter_path "
    "timeseries_compare/layout timeseries_compare/align_mode timeseries_compare/layer_mode "
    "timeseries_compare/wipe_motion timeseries_compare/wipe_period timeseries_compare/timestamp_source "
    "timeseries_compare/label_position timeseries_compare/label_size timeseries_compare/label_enabled "
    "timeseries_compare/label_text timeseries_compare/badges_enabled timeseries_compare/badge_position "
    "timeseries_compare/swap_sides timeseries_compare/container timeseries_compare/quality "
    "timeseries_compare/resolution timeseries_compare/fps timeseries_compare/hold_frames "
    "timeseries_compare/stride".split()
)


def _parse_float(raw: Any) -> float:
    value = float(raw)
    if not math.isfinite(value):
        raise ValueError("non-finite float")
    return value


def _parse_sharpen_strength(raw: Any) -> Any:
    return validate_sharpen_strength(int(raw) if isinstance(raw, str) and raw.isdecimal() else raw)


_parse_bool = lambda raw: raw if isinstance(raw, bool) else str(raw).strip().lower() in ("true", "1", "yes", "on")
_CASTERS: dict[Any, Any] = {
    "str": str, "float": _parse_float, "int": int, "bool": _parse_bool,
    "sharpen_strength": _parse_sharpen_strength, float: _parse_float, bool: _parse_bool,
}

_PERSISTED_FIELDS = {
    "thread_count": ("rendering/thread_count", 0, int),
    "resource_preference": ("rendering/resource_preference", RESOURCE_PREFERENCE_DEFAULT, str),
    "storage_directory": ("rendering/storage_directory", "", str),
    "tile_enabled": ("rendering/tile_enabled", True, bool),
    "tile_block_size": ("rendering/tile_block_size", TILE_BLOCK_SIZE, int),
    "tile_overlap": ("rendering/tile_overlap", TILE_OVERLAP, int),
    "tile_threshold": ("rendering/tile_threshold", TILE_THRESHOLD, int),
    "reg_downscale_width": ("registration/downscale_width", 1024, int),
    "ai_batch_size": ("rendering/ai_batch_size", 2, int),
    "use_gpu": ("rendering/use_gpu", True, bool),
    "align_cache_enabled": ("rendering/align_cache_enabled", True, bool),
    "output_name_prefix": ("export/name_prefix", "", str),
    "strip_exif_on_export": ("export/strip_exif_on_export", False, bool),
    "export_copy_path": ("export/copy_path", "default", str),
    "enable_ui_icc_preview": ("ui/enable_ui_icc_preview", True, bool),
    "output_filename_template": ("export/filename_template", "", str),
    "render_complete_sound": ("ui/render_complete_sound", True, bool),
    "restore_last_stack": ("ui/restore_last_stack", False, bool),
    "experimental_features": ("ui/experimental_features", False, bool),
    "legacy_features": ("ui/legacy_features", False, bool),
    "auto_error_reports": (REPORTS_AUTO_SEND_KEY, True, bool),
    "theme_mode": ("ui/theme", DEFAULT_THEME, str),
    "font_size_mode": ("ui/font_size_mode", "medium", str),
    "custom_font_size": ("ui/custom_font_size", UI_FONT_PRESETS['medium'], int),
    "scale_bar_enabled": ("export/scale_bar_enabled", False, bool),
    "scale_um_per_px_manual": ("export/scale_um_per_px_manual", 0.0, float),
    "scale_bar_position": ("export/scale_bar_position", "bottom-right", str),
    "scale_bar_target": ("export/scale_bar_target", "all", str),
    "scale_bar_color": ("export/scale_bar_color", "auto", str),
    "scale_bar_font_family": ("export/scale_bar_font_family", "", str),
    "scale_bar_font_size": ("export/scale_bar_font_size", 0.0, float),
    "scale_bar_font_bold": ("export/scale_bar_font_bold", False, bool),
    "scale_bar_text_align": ("export/scale_bar_text_align", "auto", str),
    "scale_bar_custom_x": ("export/scale_bar_custom_x", 0.95, float),
    "scale_bar_custom_y": ("export/scale_bar_custom_y", 0.95, float),
    "watermark_font_family": ("export/watermark_font_family", "", str),
    "watermark_size_percent": ("export/watermark_size_percent", 3.5, float),
    "watermark_opacity": ("export/watermark_opacity", 0.28, float),
    "watermark_color": ("export/watermark_color", "white", str),
    "watermark_angle": ("export/watermark_angle", -25.0, float),
    "watermark_density": ("export/watermark_density", "standard", str),
    "watermark_copyright_enabled": ("export/watermark_copyright_enabled", False, bool),
    "watermark_copyright_position": ("export/watermark_copyright_position", "prefix", str),
    "watermark_source_enabled": ("export/watermark_source", True, bool),
    "watermark_registered_enabled": ("export/watermark_registered", False, bool),
    "watermark_output_enabled": ("export/watermark_output", True, bool),
    "base_frame_correct": ("fusion/base_frame_correct", False, bool),
    "exposure_match": ("fusion/exposure_match", True, bool),
    "exposure_match_rgb": ("fusion/exposure_match_rgb", False, bool),
    "auto_defect_repair": ("fusion/auto_defect_repair", False, bool),
    "stack_reverse_order": ("fusion/stack_reverse_order", False, bool),
    "sharpen_output": ("fusion/sharpen_output", False, bool),
    "sharpen_strength": ("fusion/sharpen_strength", DEFAULT_SHARPEN_STRENGTH, _parse_sharpen_strength),
    "ask_load_scale": ("ui/ask_load_scale", True, bool),
    "load_scale_default": ("ui/load_scale_default", 1.0, float),
    "retouch_undo_strokes": ("retouch/undo_strokes", RETOUCH_UNDO_DEFAULT_STROKES, int),
    "retouch_undo_mib": ("retouch/undo_mib", RETOUCH_UNDO_DEFAULT_MIB, int),
}

_settings_singleton = None
_settings_backend_factory = None
# Render workers first read settings from several RAW decode threads at once.
# Two QSettings built concurrently for the same user file can corrupt the heap.
_settings_singleton_lock = threading.Lock()


def register_settings_backend(factory) -> None:
    """Register the desktop settings backend factory (e.g. Qt QSettings)."""
    global _settings_backend_factory
    _settings_backend_factory = factory


def _default_settings_factory(mode: str, target: str, organization: str, application: str) -> Any:
    from utils._ini_settings import IniSettings
    if mode in ("data_dir", "portable"):
        return IniSettings(target)
    return IniSettings(app_paths.user_data_dir() / "settings.ini")


def get_settings() -> Any:
    """Process-wide settings singleton (QSettings on desktop, IniSettings headless)."""
    global _settings_singleton
    settings = _settings_singleton
    if settings is not None:
        return settings
    with _settings_singleton_lock:
        if _settings_singleton is None:
            factory = _settings_backend_factory or _default_settings_factory
            if os.environ.get("OPENFOCUS_DATA_DIR"):
                data_dir = app_paths.user_data_dir()
                data_dir.mkdir(parents=True, exist_ok=True)
                _settings_singleton = factory("data_dir", str(data_dir / "settings.ini"), ORGANIZATION, APPLICATION)
            elif app_paths.is_portable_mode():
                _settings_singleton = factory(
                    "portable", os.path.join(app_paths.portable_data_dir(), "settings.ini"), ORGANIZATION, APPLICATION)
            else:
                _settings_singleton = factory("user_scope", "", ORGANIZATION, APPLICATION)
        return _settings_singleton


def reset_settings_singleton() -> None:
    """Drop the cached settings instance so the next get_settings() re-reads disk."""
    global _settings_singleton
    with _settings_singleton_lock:
        if _settings_singleton is not None:
            try:
                _settings_singleton.sync()
            except Exception:
                _logger.debug("Settings sync skipped during reset", exc_info=True)
        _settings_singleton = None


def settings_write_ok(settings: Any) -> bool:
    """Return whether a QSettings-compatible backend reported a clean write."""
    status = settings.status()
    no_error = getattr(getattr(settings, "Status", None), "NoError", 0)
    return status == no_error or status == 0 or getattr(status, "value", None) == 0


def _sync_checked(settings: Any) -> None:
    settings.sync()
    if not settings_write_ok(settings):
        raise OSError("Could not write OpenFocus settings")


def _cast(raw: Any, kind: Any, default: Any) -> Any:
    if raw is None or not callable(caster := _CASTERS.get(kind, kind)):
        return default
    try:
        return caster(raw)
    except (TypeError, ValueError, OverflowError):
        return default


def _loads_object(raw: Any) -> dict:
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
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        number = float(value)
    except (OverflowError, ValueError, TypeError):
        return None
    return number if math.isfinite(number) else None


def _raw_list(settings: Any, key: str) -> list:
    raw = settings.value(key, []) or []
    return raw if isinstance(raw, list) else [raw]


def _brightness_methods():
    return {"none", *(spec.id for spec in fusion_algorithms())}


def brightness_memory_from_json(raw: Any) -> dict:
    """{(option, method): bool} from stored JSON; malformed parts dropped."""
    nested, valid_methods = _loads_object(raw), _brightness_methods()
    return {
        (option, method): enabled
        for option in BRIGHTNESS_OPTIONS if isinstance(per_method := nested.get(option), dict)
        for method, enabled in per_method.items()
        if isinstance(method, str) and method in valid_methods and isinstance(enabled, bool)
    }


def brightness_memory_to_json(memory: Any) -> str:
    """Stable JSON text {option: {method: bool}} for brightness memory."""
    nested = {option: {} for option in BRIGHTNESS_OPTIONS}
    valid_methods = _brightness_methods()
    for (option, method), enabled in (memory or {}).items():
        if option in BRIGHTNESS_OPTIONS and method in valid_methods and isinstance(enabled, bool):
            nested[option][method] = enabled
    return json.dumps(nested, sort_keys=True)


def parameter_memory_from_json(raw: Any, *, registration=False) -> dict:
    """Restore each valid declared field without losing adjacent good values."""
    get, resolve = ((get_registration, resolve_registration_parameters) if registration
                    else (get_fusion, resolve_fusion_parameters))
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
    get, resolve = ((get_registration, resolve_registration_parameters) if registration
                    else (get_fusion, resolve_fusion_parameters))
    values = {}
    for method, parameters in (memory or {}).items():
        get(method)
        if not isinstance(parameters, dict):
            raise ValueError(f"Invalid parameters for {method}")
        resolved = resolve(method, parameters)
        values[method] = {key: resolved[key] for key in parameters}
    return json.dumps(values, sort_keys=True, allow_nan=False)


def _legacy_parameters(settings):
    """Migrate shared OF kernel and legacy scalars into declaring methods."""
    memory = {}
    for mode, value in _loads_object(settings.value(KERNEL_BY_MODE_KEY)).items():
        if mode in _LEGACY_KERNEL_METHODS and isinstance(value, int) and not isinstance(value, bool) and value > 0:
            maximum = 21 if mode == 'ofab' else next(
                p.maximum for p in get_fusion(_LEGACY_KERNEL_METHODS[mode][0]).parameters if p.key == 'kernel_size')
            k = normalize_kernel_size(min(value, maximum))
            for method in _LEGACY_KERNEL_METHODS[mode]:
                memory.setdefault(method, {})["kernel_size"] = k
    smoothing = _loads_object(settings.value(SMOOTHING_BY_METHOD_KEY))
    if not settings.contains(SMOOTHING_BY_METHOD_KEY):
        for old, methods in (("fusion/ofb_depth_smoothing", ("openfocus_b",)),
                             ("fusion/of_blend_smoothing", ("openfocus_a", "openfocus_c"))):
            raw = settings.value(old)
            if settings.contains(old) and not isinstance(raw, bool):
                smoothing.update({method: _cast(raw, float, None) for method in methods})
    for method, key in (("openfocus_a", "blend_smoothing"), ("openfocus_b", "depth_smoothing"),
                        ("openfocus_c", "blend_smoothing")):
        if (value := _finite_number(smoothing.get(method))) is not None:
            memory.setdefault(method, {})[key] = min(max(value, 0), 8)
    if settings.contains("fusion/ai_mode"):
        memory.setdefault("stackmffv3", {})["mode"] = settings.value("fusion/ai_mode")
    raw_levels = settings.value("fusion/dtcwt_levels")
    if settings.contains("fusion/dtcwt_levels") and not isinstance(raw_levels, bool):
        memory.setdefault("dtcwt", {})["N"] = _cast(raw_levels, int, None)
    return parameter_memory_from_json({m: migrate_openfocus_parameters(m, v) for m, v in memory.items()})


def load_parameter_memories(window) -> None:
    """New empty objects are authoritative; legacy scalars never revive them."""
    settings = get_settings()
    if settings.contains(BRIGHTNESS_BY_METHOD_KEY):
        window._brightness_by_method = brightness_memory_from_json(settings.value(BRIGHTNESS_BY_METHOD_KEY))
    if settings.contains(METHOD_PARAMETERS_KEY):
        memory = _loads_object(settings.value(METHOD_PARAMETERS_KEY))
        if _cast(settings.value(METHOD_PARAMETERS_VERSION_KEY), int, 0) < 1:
            migrated = {}
            for method, values in memory.items():
                if not isinstance(values, dict):
                    continue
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
    settings.setValue(BRIGHTNESS_BY_METHOD_KEY, brightness_memory_to_json(getattr(window, "_brightness_by_method", {})))
    settings.setValue(METHOD_PARAMETERS_KEY, parameter_memory_to_json(getattr(window, "_fusion_parameters_by_method", {})))
    settings.setValue(METHOD_PARAMETERS_VERSION_KEY, 1)
    settings.setValue(REGISTRATION_PARAMETERS_KEY, parameter_memory_to_json(
        getattr(window, "_registration_parameters_by_method", {}), registration=True))
    for key in (SMOOTHING_BY_METHOD_KEY, KERNEL_BY_MODE_KEY, "fusion/ai_mode",
                "fusion/dtcwt_levels", "fusion/ofb_depth_smoothing", "fusion/of_blend_smoothing"):
        settings.remove(key)


def load_window_settings(window) -> None:
    """Restore persisted preferences onto window attributes (defaults kept)."""
    settings = get_settings()
    if settings.contains("export/watermark_text"):
        settings.remove("export/watermark_text")
        settings.sync()
    for attr, (key, default, kind) in _PERSISTED_FIELDS.items():
        setattr(window, attr, _cast(settings.value(key), kind, default) if settings.contains(key)
                else getattr(window, attr, default))
    if window.tile_block_size < TILE_BLOCK_MIN:
        window.tile_block_size = _PERSISTED_FIELDS["tile_block_size"][1]
    if window.theme_mode not in PALETTES and window.theme_mode != 'system':
        window.theme_mode = DEFAULT_THEME
    if window.font_size_mode not in (*UI_FONT_PRESETS, 'custom'):
        window.font_size_mode = 'medium'
    minimum, maximum = UI_FONT_RANGE
    window.custom_font_size = max(minimum, min(maximum, window.custom_font_size))
    if settings.value(REPORTS_CHOICE_KEY) == "unselected":
        window.auto_error_reports = True
    for key, attr, lookup in ((FUSION_METHOD_KEY, "_preferred_fusion_method", get_fusion),
                              (ALIGNMENT_METHOD_KEY, "_preferred_alignment_method", get_registration)):
        if settings.contains(key):
            value = settings.value(key)
            try:
                if value != "none" and not (key == ALIGNMENT_METHOD_KEY and value in STACK_CROP_ALIGNMENTS):
                    lookup(value)
            except (TypeError, ValueError):
                continue
            setattr(window, attr, value)
    load_parameter_memories(window)
    from utils import watermark
    mapping = {key: getattr(window, attr, default) for key, (attr, default) in watermark.ATTRS.items()}
    mapping["text"] = "x"
    window.watermark_text = ""
    for key, value in watermark.safe_config(mapping).to_dict().items():
        if key != "text":
            setattr(window, watermark.ATTRS[key][0], value)
    window.recent_files = [e for e in _raw_list(settings, RECENT_FILES_KEY) if _valid_recent_file(e)][:MAX_RECENT_FILES]
    window.recent_projects = [str(p) for p in _raw_list(settings, RECENT_PROJECTS_KEY)][:MAX_RECENT_PROJECTS]


def automatic_reports_allowed(settings) -> bool:
    """The initial checked preference takes effect after the reporting terms are accepted."""
    return (settings.value(REPORTS_CHOICE_KEY) != "unselected"
            and settings.value(REPORTS_AUTO_SEND_KEY, False, type=bool))


def enable_account_default_reports(window) -> None:
    """Enable reports at sign-in only when no reporting choice is known."""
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
            _sync_checked(settings)
        except BaseException:
            revoke_automatic(directory)
            for key, value in old_values.items():
                settings.remove(key) if value is None else settings.setValue(key, value)
            raise
        window.auto_error_reports = True


def save_window_settings(window) -> None:
    """Write current window preferences (including language) to QSettings."""
    settings = get_settings()
    if not settings.contains(REPORTS_CHOICE_KEY) and not settings.contains(REPORTS_AUTO_SEND_KEY):
        settings.setValue(REPORTS_CHOICE_KEY, "unselected")
    for attr, (key, default, _kind) in _PERSISTED_FIELDS.items():
        settings.setValue(key, getattr(window, attr, default))
    if settings.contains("export/watermark_text"):
        settings.remove("export/watermark_text")
    settings.setValue(LANGUAGE_KEY, trans.current_lang)
    settings.setValue(RECENT_FILES_KEY, list(getattr(window, "recent_files", [])))
    settings.setValue(RECENT_PROJECTS_KEY, list(getattr(window, "recent_projects", [])))
    for key, attr in ((FUSION_METHOD_KEY, "_preferred_fusion_method"),
                      (ALIGNMENT_METHOD_KEY, "_preferred_alignment_method")):
        if (value := getattr(window, attr, None)) is not None:
            settings.setValue(key, value)
    save_parameter_memories(window)
    _sync_checked(settings)


def restore_default_settings(window) -> None:
    """Reset preferences without touching files, outputs or location history."""
    settings = get_settings()
    keys = ({key for key, _default, _kind in _PERSISTED_FIELDS.values()} - {REPORTS_AUTO_SEND_KEY}) | {
        BRIGHTNESS_BY_METHOD_KEY, METHOD_PARAMETERS_KEY, REGISTRATION_PARAMETERS_KEY,
        SMOOTHING_BY_METHOD_KEY, KERNEL_BY_MODE_KEY, FUSION_METHOD_KEY, ALIGNMENT_METHOD_KEY,
        DRAG_FORMAT_KEY, CONVERTER_FORMAT_KEY, AI_CPU_WARNING_DISMISSED_KEY, _WIPE_DIVIDER_KEY,
        RETOUCH_FILMSTRIP_SIZE_KEY, SOURCE_LIST_THUMB_SIZE_KEY, WATCH_FOLDER_METHODS_KEY, LAST_STACK_KEY,
    } | _RESET_EXTRA_KEYS | {k for pair in _MAGNIFIER_KEYS.values() for k in pair} | {
        k for k in settings.allKeys() if k.startswith('depthmap/calibration/')}
    previous = {key: settings.value(key) for key in keys if settings.contains(key)}
    attributes = {attr: getattr(window, attr, default) for attr, (_k, default, _t) in _PERSISTED_FIELDS.items()}
    memories = {name: getattr(window, name, {}) for name in (
        '_brightness_by_method', '_fusion_parameters_by_method', '_registration_parameters_by_method')}
    try:
        for key in keys:
            settings.remove(key)
        for attr, (_key, default, _kind) in _PERSISTED_FIELDS.items():
            if attr != "auto_error_reports":
                setattr(window, attr, default)
        for name in memories:
            setattr(window, name, {})
        save_window_settings(window)
        settings.remove(FUSION_METHOD_KEY)
        settings.remove(ALIGNMENT_METHOD_KEY)
        _sync_checked(settings)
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
    if (ratio := _cast(settings.value(_WIPE_DIVIDER_KEY), float, None)) is not None:
        canvas.set_divider_ratio(ratio)
    canvas.dividerRatioChanged.connect(lambda value: settings.setValue(_WIPE_DIVIDER_KEY, value))


def get_saved_language():
    """Return the persisted language code or None for auto-detect."""
    settings = get_settings()
    if not settings.contains(LANGUAGE_KEY):
        return None
    lang = str(settings.value(LANGUAGE_KEY, "")).lower()
    try:
        return lang if trans.has_language(lang) else None
    except Exception:
        _logger.debug("Persisted language probe failed", exc_info=True)
        return lang if lang in ('en', 'zh', 'ja', 'es') else None


def save_window_layout(window) -> None:
    """Persist window geometry and splitter positions (call on close)."""
    settings = get_settings()
    try:
        settings.setValue(WINDOW_GEOMETRY_KEY, window.saveGeometry())
        if hasattr(window, "main_splitter"):
            settings.setValue(MAIN_SPLITTER_KEY, window.main_splitter.saveState())
        if getattr(window, "right_splitter", None) is not None:
            settings.setValue(RIGHT_SPLITTER_KEY, window.right_splitter.saveState())
    except Exception:
        _logger.debug("Window layout save failed", exc_info=True)


def restore_window_layout(window) -> bool:
    """Restore window geometry and splitter positions saved on last close."""
    settings = get_settings()
    try:
        if (geo := settings.value(WINDOW_GEOMETRY_KEY)) is not None:
            window.restoreGeometry(geo)
            size = window.size()
            screens = window.screen() or (window.windowHandle().screen() if window.windowHandle() else None)
            if size.width() < _MIN_RESTORABLE_WIDTH or size.height() < _MIN_RESTORABLE_HEIGHT:
                window.resize(max(size.width(), 1280), max(size.height(), 800))
            if screens is not None and not (avail := screens.availableGeometry()).intersects(window.frameGeometry()):
                window.move(avail.center() - window.rect().center())
                window.resize(min(1280, avail.width()), min(800, avail.height()))
        if (main_state := settings.value(MAIN_SPLITTER_KEY)) is not None and hasattr(window, "main_splitter"):
            window.main_splitter.restoreState(main_state)
        if (right_state := settings.value(RIGHT_SPLITTER_KEY)) is not None and getattr(window, "right_splitter", None) is not None:
            return window.right_splitter.restoreState(right_state)
    except Exception:
        _logger.debug("Window layout restore failed", exc_info=True)
    return False


def _normalize_drag_fmt(fmt: Any) -> Optional[str]:
    if not isinstance(fmt, str):
        return None
    low = ".tif" if fmt.lower() == ".tiff" else fmt.lower()
    return low if low in _DRAG_FORMATS else None


def get_drag_export_format(window) -> str:
    """Format extension used when dragging results out ('.jpg' default)."""
    return _normalize_drag_fmt(getattr(window, "drag_export_format", None)) or ".jpg"


def set_drag_export_format(window, fmt: str) -> None:
    if (norm := _normalize_drag_fmt(fmt)) is not None:
        window.drag_export_format = norm
        get_settings().setValue(DRAG_FORMAT_KEY, norm)


def load_drag_export_format(window) -> None:
    window.drag_export_format = _normalize_drag_fmt(
        str(get_settings().value(DRAG_FORMAT_KEY, ".jpg") or ".jpg")) or ".jpg"


def get_converter_output_format() -> str:
    """Last explicitly chosen Batch Image Converter format label."""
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
    return json.dumps([os.path.normcase(os.path.abspath(p)) for p in (source, destination)]) if source and destination else ""


def get_watch_folder_methods(store: Any, pair: str) -> dict:
    methods = _loads_object(store.value(WATCH_FOLDER_METHODS_KEY)).get(pair)
    return methods if isinstance(methods, dict) else {}


def save_watch_folder_methods(store: Any, pair: str, fusion: str, registration: str) -> None:
    if not pair:
        return
    recent = {pair: {"fusion": fusion, "registration": registration}}
    for key, methods in _loads_object(store.value(WATCH_FOLDER_METHODS_KEY)).items():
        if len(recent) == MAX_WATCH_FOLDER_PAIRS:
            break
        if isinstance(methods, dict):
            recent.setdefault(key, methods)
    store.setValue(WATCH_FOLDER_METHODS_KEY, json.dumps(recent))


def _dir_key(path: str) -> str:
    return os.path.normcase(os.path.normpath(path))


def get_recent_dialog_dirs() -> list[str]:
    """Return existing folders visited in the shared file picker, newest first."""
    result, seen = [], set()
    for value in _raw_list(get_settings(), RECENT_DIALOG_DIRS_KEY):
        if isinstance(value, str) and value and os.path.isdir(value):
            path = os.path.abspath(value)
            if (key := _dir_key(path)) not in seen:
                seen.add(key)
                result.append(path)
                if len(result) == MAX_RECENT_DIALOG_DIRS:
                    break
    return result


def add_recent_dialog_dir(path: str) -> None:
    """Remember a real folder visited in the shared file picker."""
    if path and os.path.isdir(path):
        path = os.path.abspath(path)
        key = _dir_key(path)
        recent = [p for p in get_recent_dialog_dirs() if _dir_key(p) != key]
        get_settings().setValue(RECENT_DIALOG_DIRS_KEY, [path, *recent][:MAX_RECENT_DIALOG_DIRS])


def get_last_dialog_dir() -> str:
    value = str(get_settings().value(LAST_DIALOG_DIR_KEY, "") or "")
    return value if value and os.path.isdir(value) else ""


def set_last_dialog_dir(path: str) -> None:
    """Remember the folder used for the last file dialog."""
    folder = os.path.dirname(path) if os.path.isfile(path) else path
    if folder and os.path.isdir(folder):
        get_settings().setValue(LAST_DIALOG_DIR_KEY, folder)


def image_save_dir() -> str:
    """Folder an image save dialog starts in."""
    value = str(get_settings().value(LAST_IMAGE_SAVE_DIR_KEY, "") or "")
    return value if value and os.path.isdir(value) else (get_last_dialog_dir() or os.path.expanduser("~"))


def _image_extensions(filters: str) -> tuple:
    return tuple(dict.fromkeys(t.lower() for t in re.findall(r"\*(\.[A-Za-z0-9]+)", filters or "")))


def _canonical_save_ext(ext: str) -> str:
    return ".jpg" if ext in _JPG_ALIASES else ext


def image_save_type(filters: str) -> str:
    """The last format chosen in a multi-format image dialog, if *filters* offers it."""
    extension = _canonical_save_ext(str(get_settings().value(LAST_IMAGE_SAVE_TYPE_KEY, "") or "").lower())
    offered = _image_extensions(filters)
    if extension == ".jpg" and extension not in offered:
        extension = next((ext for ext in offered if ext in _JPG_ALIASES), extension)
    return extension if extension in IMAGE_SAVE_TYPES and extension in offered else ""


def image_save_filter(filters: str) -> str:
    """The filter entry to preselect: the one chosen last time, else its type's."""
    extension = image_save_type(filters)
    if not extension:
        return ""
    entries = (filters or "").split(";;")
    label = str(get_settings().value(LAST_IMAGE_SAVE_FILTER_KEY, "") or "")
    if label in entries and extension in _image_extensions(label):
        return label
    return next((entry for entry in entries if extension in _image_extensions(entry)), "")


def image_save_default(filename: str, filters: str = "") -> str:
    """`filename` in `image_save_dir()`, with the last chosen type when *filters* offers it."""
    basename = os.path.basename(filename or "")
    if filters and (extension := image_save_type(filters)):
        basename = os.path.splitext(basename)[0] + extension
    return os.path.join(image_save_dir(), basename)


def remember_image_save(path: str, selected_filter: str = "") -> None:
    """Remember the folder an image was saved to, and the format if one was chosen."""
    if not path or not os.path.isdir(folder := os.path.dirname(os.path.abspath(path))):
        return
    settings = get_settings()
    settings.setValue(LAST_IMAGE_SAVE_DIR_KEY, folder)
    set_last_dialog_dir(folder)
    if selected_filter:
        offered = _image_extensions(selected_filter)
        ext = _canonical_save_ext(os.path.splitext(path)[1].lower() or (offered[0] if offered else ""))
        if ext in IMAGE_SAVE_TYPES:
            settings.setValue(LAST_IMAGE_SAVE_TYPE_KEY, ext)
            kept = selected_filter if (ext in offered or (ext == ".jpg" and any(a in offered for a in _JPG_ALIASES))) else ""
            settings.setValue(LAST_IMAGE_SAVE_FILTER_KEY, kept)


def _valid_recent_file(entry) -> bool:
    if isinstance(entry, str):
        return bool(entry)
    return (isinstance(entry, dict) and isinstance(entry.get("linear_raw"), bool)
            and isinstance(paths := entry.get("paths"), list) and bool(paths)
            and all(isinstance(p, str) and p for p in paths))


def has_last_stack() -> bool:
    return bool(load_last_stack())


def load_last_stack() -> dict:
    settings = get_settings()
    snapshot = settings.value(LAST_STACK_KEY)
    if isinstance(snapshot, dict) and (
        (snapshot.get("kind") == "frames" and _valid_recent_file(snapshot))
        or (snapshot.get("kind") in ("folder", "video")
            and isinstance(snapshot.get("path"), str) and snapshot["path"])
    ):
        return snapshot
    folder = settings.value(LAST_STACK_FOLDER_KEY, "")
    return {"kind": "folder", "path": str(folder),
            "linear_raw": settings.value(LAST_STACK_MODE_KEY) == "linear"} if folder else {}


def _prepend_recent(window, attr: str, key: str, entry, limit: int, key_fn, menu_hook: str) -> None:
    target = key_fn(entry)
    recent = [entry, *(row for row in getattr(window, attr, []) if key_fn(row) != target)][:limit]
    setattr(window, attr, recent)
    get_settings().setValue(key, list(recent))
    if hasattr(window, menu_hook):
        getattr(window, menu_hook)()


def add_recent_file(window, path: str) -> None:
    """Track a successfully opened folder or video."""
    _prepend_recent_file(window, os.path.abspath(path))


def add_recent_frame_set(window, paths, *, linear_raw: bool) -> None:
    """Track an ordered file selection and the import mode used to open it."""
    if paths := [os.path.abspath(p) for p in paths]:
        _prepend_recent_file(window, {"paths": paths, "linear_raw": linear_raw})


def _prepend_recent_file(window, entry) -> None:
    _prepend_recent(window, "recent_files", RECENT_FILES_KEY, entry, MAX_RECENT_FILES,
                    lambda r: [r] if isinstance(r, str) else r["paths"], "rebuild_recent_menu")


def add_recent_project(window, path: str) -> None:
    """Track a successfully opened project; dedupe, cap and persist."""
    _prepend_recent(window, "recent_projects", RECENT_PROJECTS_KEY, os.path.abspath(path),
                    MAX_RECENT_PROJECTS, lambda r: r, "rebuild_recent_projects_menu")


def get_source_list_thumb_size(default: int = 40) -> int:
    """Return persisted source-list thumbnail size clamped to [24, 160]."""
    raw = get_settings().value(SOURCE_LIST_THUMB_SIZE_KEY, default)
    try:
        parsed = float(raw)
        val = int(round(parsed)) if math.isfinite(parsed) else default
    except (TypeError, ValueError, OverflowError):
        val = default
    return max(24, min(160, val))


def set_source_list_thumb_size(size: int) -> None:
    """Persist source-list thumbnail size clamped to [24, 160]."""
    get_settings().setValue(SOURCE_LIST_THUMB_SIZE_KEY, max(24, min(160, int(round(size)))))
