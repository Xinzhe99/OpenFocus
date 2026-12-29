"""Input discovery, EXIF ordering, RAW develop settings, and stack loading."""
from constants import RESOURCE_PREFERENCE_DEFAULT
import os
import sys
from contextlib import nullcontext
from typing import List, Tuple

from core.algorithms import get_fusion
from core.cli_i18n import Message
from core._cli.runtime import _warn_low_storage, facade
from core._cli.video import _validate_video_input
from utils import performance_profile
from utils.logging_setup import get_logger
from utils.sorting import natural_sort_key

_log = get_logger(__name__)
_FOCUS_ORDER_NAMES = 20


def _stack_frame_count(paths, native_raw):
    from core.image_loader import count_frames
    return len(paths) if native_raw else sum(count_frames(p) for p in paths)


def _load_standard_stack(paths, args, *, folder=None):
    args._stack_paths = [] if args.auto_background else None
    return facade()._load_images(
        paths,
        thread_count=getattr(args, "threads", 0) or 0,
        resource_preference=getattr(args, "resource_preference", RESOURCE_PREFERENCE_DEFAULT),
        registration_steps=int(args.align != 'none'),
        exposure_match=getattr(args, 'exposure_match', True),
        lazy=get_fusion(args.method).streaming_sources,
        loaded_paths=args._stack_paths,
        stack_args=args,
        stack_folder=folder,
    )


from constants import JPEG_EXTS as _COMPANION_JPEG_EXTS


def _cli_raw_develop_settings(args):
    """Build explicit ``RawDevelopSettings`` when any ``--raw-*`` flag is supplied."""
    raw_fields = (
        ("raw_wb", "wb_mode", "camera"),
        ("raw_exposure", "exposure_ev", 0.0),
        ("raw_demosaic", "demosaic", "ahd"),
        ("raw_highlights", "highlight_mode", "clip"),
        ("raw_color_space", "output_color", "srgb"),
    )
    vals = {dest: getattr(args, attr, None) for attr, dest, _ in raw_fields}
    if all(v is None for v in vals.values()):
        return None
    from core.raw_develop import RawDevelopSettings
    return RawDevelopSettings(
        wb_mode=vals["wb_mode"] or "camera",
        exposure_ev=0.0 if vals["exposure_ev"] is None else float(vals["exposure_ev"]),
        demosaic=vals["demosaic"] or "ahd",
        highlight_mode=vals["highlight_mode"] or "clip",
        output_color=vals["output_color"] or "srgb",
    ).normalized()


def _filter_companion_jpegs(paths: List[str]) -> List[str]:
    """Drop companion JPEGs whose stem matches a camera RAW file in the list."""
    if not paths:
        return paths
    jpeg_paths = {}
    for p in paths:
        stem, ext = os.path.splitext(os.path.basename(p))
        if ext.lower() in _COMPANION_JPEG_EXTS:
            jpeg_paths[p] = stem.lower()
    if not jpeg_paths:
        return paths
    jpeg_stems = set(jpeg_paths.values())
    from core.image_loader import RAW_FORMATS, is_raw_source

    raw_stems: set[str] = set()
    for p in paths:
        if p in jpeg_paths:
            continue
        stem, ext = os.path.splitext(os.path.basename(p))
        ext_low = ext.lower()
        stem_low = stem.lower()
        if ext_low in RAW_FORMATS or ext_low in (".tif", ".tiff") and stem_low in jpeg_stems and is_raw_source(p):
            raw_stems.add(stem_low)
    if not raw_stems:
        return paths
    return [p for p in paths if jpeg_paths.get(p) not in raw_stems]


def _list_folder_images(folder: str, loader, *, skip_companion_jpeg: bool = False) -> List[str]:
    supported = tuple(loader.SUPPORTED_FORMATS)
    paths = sorted(
        (os.path.join(folder, f) for f in os.listdir(folder)
         if f.lower().endswith(supported)),
        key=natural_sort_key,
    )
    if skip_companion_jpeg:
        paths = _filter_companion_jpegs(paths)
    return paths


def _folder_stack_paths(folder: str, loader, args, paths=None) -> List[str]:
    """A folder's frames: by name, or near to far by EXIF focus steps.

    Calibration files selected from the same folder (dust map, defect mask)
    are not stack frames.  Remove them before reading EXIF, otherwise their
    missing focus metadata silently disables the ordering for every frame.
    """
    skip_companion = bool(getattr(args, "prefer_raw", False) or getattr(args, "native_raw", False))
    if paths is None:
        paths = facade()._list_folder_images(folder, loader, skip_companion_jpeg=skip_companion)
    elif skip_companion:
        paths = _filter_companion_jpegs(list(paths))
    for reference in (getattr(args, "dust_map", None),
                      getattr(args, "defect_mask_path", None)):
        paths = _filter_stack_paths(paths, reference)
    if getattr(args, "frame_order", "name") == "auto":
        from core.focus_order import order_by_focus
        paths, how = order_by_focus(paths)
        if how:
            facade()._say(f"Frame order: near to far by {how}")
    return paths


def _warn_focus_order(args, paths) -> None:
    """Warn on stderr when explicitly listed files follow neither focus direction."""
    if getattr(args, "frame_order", "auto") != "auto":
        return
    from core.focus_order import misplaced_focus_order
    if (ordered := misplaced_focus_order(paths)) is None:
        return
    from core.cli_i18n import text
    names = [os.path.basename(path) for path in ordered]
    shown = ", ".join(names[:_FOCUS_ORDER_NAMES]) + (", …" if len(names) > _FOCUS_ORDER_NAMES else "")
    facade()._say(text("focus_order_warning", getattr(args, "language", "en"), order=shown), file=sys.stderr)


def _filter_stack_paths(paths, reference):
    from utils.path_identity import same_path
    return [path for path in paths if not same_path(path, reference)]


def folder_args_mask_conflict(args, path):
    from utils.path_identity import same_path
    return bool(getattr(args, "defect_mask_path", None) and path
                and same_path(args.defect_mask_path, path))


def _sensor_mask(args):
    path = getattr(args, "defect_mask_path", None)
    if not path:
        return None
    from utils.sensor_cleanup import load_sensor_defect_mask
    return load_sensor_defect_mask(path, cancel_callback=getattr(args, "_should_cancel", None))


def _validate_sensor_sources(paths, args):
    if getattr(args, "defect_mask_path", None):
        from utils.sensor_cleanup import validate_sensor_source_orientation
        validate_sensor_source_orientation(paths, cancel_callback=getattr(args, "_should_cancel", None))


def _exposure_reference_index(args, frame_count):
    frame = getattr(args, 'exposure_reference_frame', None)
    if frame is None:
        return None
    if frame > frame_count:
        raise ValueError(f'Exposure reference frame {frame} is outside the {frame_count}-frame stack')
    return frame - 1


def _resolve_stack(args, video_temp_root: str) -> Tuple[str, List[str]]:
    """Return (source_label, image file paths) from folders, videos, or files.

    Video frames are materialized as PNGs under video_temp_root (a
    TemporaryDirectory managed by the caller) so downstream code can treat
    every input as a plain file path.
    """
    from core.image_loader import ImageStackLoader

    loader = ImageStackLoader()
    paths: List[str] = []

    for entry in (os.path.abspath(p) for p in args.input):
        if os.path.isdir(entry):
            paths.extend(facade()._folder_stack_paths(entry, loader, args))
        elif loader.is_video_file(entry):
            _validate_video_input(args, check_grouped=False)
            ok, message, frames, _names = loader.load_from_video(entry)
            if not ok:
                raise RuntimeError(Message("video_read_failed", path=entry, detail=message))
            from utils.image_utils import imwrite_auto
            for i, frame in enumerate(frames):
                frame_path = os.path.join(video_temp_root, f"video_{len(paths):05d}.png")
                recorded = getattr(args, '_video_scratch', None)
                if recorded is not None:
                    recorded.append(frame_path)
                    try:
                        from core import scratch_registry
                        scratch_registry.register(frame_path)
                    except Exception as exc:
                        _log.warning('could not register video scratch frame: %s', exc)
                if not imwrite_auto(frame_path, frame):
                    raise RuntimeError(f"Failed to write frame {i + 1} from video {entry}")
                paths.append(frame_path)
        elif os.path.isfile(entry):
            paths.append(entry)
        else:
            raise FileNotFoundError(Message("missing_input", path=entry))
    for ref in (args.dust_map, getattr(args, "defect_mask_path", None)):
        paths = _filter_stack_paths(paths, ref)
    if all(os.path.isfile(entry) and not loader.is_video_file(entry) for entry in args.input):
        _warn_focus_order(args, paths)
    _validate_sensor_sources(paths, args)

    total_frames = _stack_frame_count(paths, getattr(args, "native_raw", False))
    minimum_frames, message_key = 2, "fusion_frames"
    if getattr(args, "video_out", None) and not args.output:
        if args.video_source == "rendered":
            message_key = "registration_frames"
        else:
            minimum_frames, message_key = 1, "video_frames"
    if total_frames < minimum_frames:
        raise RuntimeError(Message(message_key))
    _exposure_reference_index(args, total_frames)
    return ", ".join(args.input), paths


def _validate_native_paths(paths, destinations=()):
    from core.image_loader import is_raw_source
    from utils.path_identity import same_path

    if len(paths) < 2:
        raise ValueError("Native RAW fusion requires at least two RAW files")
    for path in paths:
        if not is_raw_source(path):
            raise ValueError(f"Native RAW fusion requires RAW or DNG inputs: {path}")
    for destination in destinations:
        if destination and any(same_path(destination, path) for path in paths):
            raise ValueError(f"Output would overwrite an input image: {destination}")


def _load_images(paths: List[str], thread_count: int = 0,
                 resource_preference: str = RESOURCE_PREFERENCE_DEFAULT,
                 should_cancel=None, registration_steps=0, exposure_match=False, lazy=False,
                 loaded_paths=None, *, stack_args=None, stack_folder=None):
    from core.frame_storage import scratch_directory
    with scratch_directory():
        return _load_images_admitted(paths, thread_count, resource_preference,
                                     should_cancel, registration_steps, exposure_match,
                                     lazy, loaded_paths, stack_args, stack_folder)


def _load_images_admitted(paths, thread_count, resource_preference,
                          should_cancel, registration_steps, exposure_match, lazy=False,
                          loaded_paths=None, stack_args=None, stack_folder=None):
    from core.image_loader import iter_decoded_sources, _DecodeCancelled, _read_icc_profile, is_raw_source
    from core.frame_storage import is_mapped_frame, store_frame
    from core.frame_storage import select_scratch, estimate_registration_space, estimate_fusion_space
    from core.source_frames import scan_source
    raw_cfg = _cli_raw_develop_settings(stack_args) if stack_args is not None else None
    raw_profile = None
    if raw_cfg is not None and raw_cfg.output_color != "srgb":
        from core.raw_develop import icc_profile_for_output_color
        raw_profile = icc_profile_for_output_color(raw_cfg.output_color)
    manifest = []
    profiles = []
    eager_profiles = {}
    for path in paths:
        if should_cancel is not None and should_cancel():
            raise RuntimeError("Loading cancelled")
        try:
            source_profiles = [] if stack_args is not None else None
            frames = scan_source(path, header_only=True, should_cancel=should_cancel,
                                 profiles_out=source_profiles)
        except InterruptedError as exc:
            raise RuntimeError("Loading cancelled") from exc
        except (OSError, ValueError, ImportError):
            if lazy:
                raise
            continue
        manifest.extend(frames)
        if source_profiles is not None:
            if raw_profile is not None and is_raw_source(path):
                source_profiles = [raw_profile] * len(frames)
            if lazy:
                profiles.extend(source_profiles)
            else:
                eager_profiles[path] = source_profiles
    if stack_args is not None:
        _warn_low_storage(stack_args, paths, folder=stack_folder, frames=manifest)
    if lazy:
        if stack_args is not None:
            _set_stack_colors(stack_args, manifest, profiles)
        if loaded_paths is not None:
            loaded_paths.extend(frame.path for frame in manifest)
        return manifest
    size = sum(frame.nbytes for frame in manifest)
    staging = estimate_registration_space(manifest, registration_steps) if registration_steps else 0
    staging += estimate_fusion_space(manifest, exposure_match)
    select_scratch(size, paths, preferred_size=size + staging)
    images = []
    try:
        decoded = iter_decoded_sources(
            paths, 1.0, thread_count=thread_count,
            resource_preference=resource_preference,
            should_cancel=should_cancel, allow_transparent_png=True,
            disk_backed=True)
        try:
            for item in decoded:
                if item.error is not None:
                    raise RuntimeError(Message("decode_failed", path=item.path, detail=item.error))
                images.extend(page if is_mapped_frame(page) else store_frame(page)
                              for page in item.pages)
                if loaded_paths is not None:
                    loaded_paths.extend([item.path] * len(item.pages))
                if stack_args is not None:
                    page_profiles = eager_profiles.get(item.path, ())
                    if len(page_profiles) != len(item.pages):
                        profile = (
                            raw_profile
                            if raw_profile is not None and is_raw_source(item.path)
                            else _read_icc_profile(item.path)
                        )
                        page_profiles = [profile] * len(item.pages)
                    profiles.extend(page_profiles)
                del item
        finally:
            decoded.close()
    except _DecodeCancelled as exc:
        raise RuntimeError("Loading cancelled") from exc
    if stack_args is not None:
        _set_stack_colors(stack_args, images, profiles,
                          allow_conversion=not any(frame.grayscale for frame in manifest))
    return images


def _set_stack_colors(args, frames, profiles, *, allow_conversion=True):
    from core.fusion_color import plan_fusion_colors
    from core.image_loader import common_profile_values

    plan = plan_fusion_colors(frames, profiles) if allow_conversion else None
    args._fusion_color_plan = plan
    args._output_icc_profile = plan.output_profile if plan is not None else common_profile_values(profiles)


def _load_native_stack(paths, args):
    from core.image_loader import ImageStackLoader

    loader = ImageStackLoader()
    if getattr(args, "_should_cancel", None) is not None:
        loader.should_cancel = args._should_cancel
    ok, message, images, _names = loader.load_linear_raw_stack(paths)
    if not ok:
        raise ValueError(message)
    metadata = loader.linear_dng_metadata
    if metadata is None:
        raise ValueError("Native RAW loader did not provide camera calibration")
    if getattr(metadata, "profile_tags", None):
        facade()._say("warning: this RAW stack contains a complex DNG color profile; "
              "the editable DNG retains it, but display rendering uses an "
              "approximate D65 matrix and white balance", file=sys.stderr)
    return images, metadata


def _load_and_fuse_still(args, paths, *, folder=None, on_frames=None,
                         profile_load=False, set_exif=False):
    native_metadata = None
    images = None
    if args.native_raw:
        images, native_metadata = _load_native_stack(paths, args)
        if on_frames is not None:
            on_frames(images, native=True)
    elif not args.group_size:
        load_ctx = performance_profile.current().stage("load", resources=True) if profile_load else nullcontext()
        with load_ctx:
            images = _load_standard_stack(paths, args, folder=folder)
        if on_frames is not None:
            on_frames(images, native=False)
    if set_exif and paths:
        from utils.image_utils import set_source_exif
        from core.image_loader import _read_exif_bytes
        set_source_exif(_read_exif_bytes(paths[0]))
    frame_count = len(images) if not args.group_size else len(paths)
    entries = None
    if args.alignment_report:
        from core.registration import alignment_report
        entries = []
        token = alignment_report.set(entries)
        try:
            fused = facade()._fuse_stack(images, args)
        finally:
            alignment_report.reset(token)
    else:
        fused = facade()._fuse_grouped(paths, args) if args.group_size else facade()._fuse_stack(images, args)
    images = None
    return fused, native_metadata, frame_count, entries
