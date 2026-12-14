"""Input discovery: folders, videos, files, RAW companions and calibration masks."""
import os
from typing import List, Tuple

from core.algorithms import get_fusion
from core.cli_i18n import Message
from core._cli.common import facade
from core._cli.video import _validate_video_input
from utils.logging_setup import get_logger
from utils.sorting import natural_sort_key

_log = get_logger(__name__)


def _stack_frame_count(paths, native_raw):
    from core.image_loader import count_frames
    return len(paths) if native_raw else sum(count_frames(p) for p in paths)


def _load_standard_stack(paths, args, *, folder=None):
    args._stack_paths = [] if args.auto_background else None
    return facade()._load_images(
        paths,
        thread_count=getattr(args, "threads", 0) or 0,
        resource_preference=getattr(args, "resource_preference", "balanced"),
        registration_steps=int(args.align != 'none'),
        exposure_match=getattr(args, 'exposure_match', False),
        lazy=get_fusion(args.method).streaming_sources,
        loaded_paths=args._stack_paths,
        stack_args=args,
        stack_folder=folder,
    )


_COMPANION_JPEG_EXTS = frozenset({".jpg", ".jpeg", ".jpe", ".jfif"})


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
    jpeg_stems = {
        os.path.splitext(os.path.basename(p))[0].lower()
        for p in paths
        if os.path.splitext(p)[1].lower() in _COMPANION_JPEG_EXTS
    }
    if not jpeg_stems:
        return paths
    from core.image_loader import RAW_FORMATS, is_raw_source

    raw_stems: set[str] = set()
    for p in paths:
        stem, ext = os.path.splitext(os.path.basename(p))
        ext_low = ext.lower()
        stem_low = stem.lower()
        if ext_low in RAW_FORMATS:
            raw_stems.add(stem_low)
        elif ext_low in (".tif", ".tiff") and stem_low in jpeg_stems and is_raw_source(p):
            raw_stems.add(stem_low)
    if not raw_stems:
        return paths
    return [
        p for p in paths
        if not (
            os.path.splitext(p)[1].lower() in _COMPANION_JPEG_EXTS
            and os.path.splitext(os.path.basename(p))[0].lower() in raw_stems
        )
    ]


def _list_folder_images(folder: str, loader, *, skip_companion_jpeg: bool = False) -> List[str]:
    paths = sorted(
        (os.path.join(folder, f) for f in os.listdir(folder)
         if f.lower().endswith(tuple(loader.SUPPORTED_FORMATS))),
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
