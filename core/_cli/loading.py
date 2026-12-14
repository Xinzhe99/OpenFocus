"""Source loading: standard stacks, native RAW stacks and the load-and-fuse pipeline."""
import sys
from contextlib import nullcontext
from typing import List

from core.cli_i18n import Message
from core._cli.common import _warn_low_storage, facade
from core._cli.inputs import _cli_raw_develop_settings, _load_standard_stack
from core._cli.video import _save_stack_video
from utils import performance_profile


def _load_images(paths: List[str], thread_count: int = 0,
                 resource_preference: str = "balanced",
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
            raise RuntimeError('Loading cancelled')
        try:
            source_profiles = [] if stack_args is not None else None
            frames = scan_source(path, header_only=True, should_cancel=should_cancel,
                                 profiles_out=source_profiles)
        except InterruptedError as exc:
            raise RuntimeError('Loading cancelled') from exc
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
    except _DecodeCancelled:
        raise RuntimeError("Loading cancelled")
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
        load_ctx = performance_profile.current().stage('load', resources=True) if profile_load else nullcontext()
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
