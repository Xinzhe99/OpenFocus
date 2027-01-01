"""Non-blocking Watch Folder / Folder Monitor engine for OpenFocus."""
from __future__ import annotations

from contextlib import suppress
from dataclasses import dataclass, field
import hashlib
import os
import stat
from typing import AbstractSet, Callable, Mapping, Optional, Sequence


from constants import AI_BATCH_SIZE, REG_DOWNSCALE_WIDTH, TILE_BLOCK_SIZE, TILE_OVERLAP, TILE_THRESHOLD, RESOURCE_PREFERENCE_DEFAULT
from core.algorithms import FUSION_DEFAULT, alignment_steps, get_fusion, get_registration
from core.capture_review import CaptureFile
from core.filename_template import apply_output_naming, build_template_context
from core.image_loader import ImageStackLoader
from utils.export_paths import create_stack_directory, derived_aligned_source, frame_export_name, publish_unique
from utils.logging_setup import get_logger
from utils.output_sharpen import DEFAULT_SHARPEN_STRENGTH
from utils.sorting import natural_sort_key

logger = get_logger(__name__)
_TEMP_SUFFIXES = frozenset({".tmp", ".temp", ".part", ".partial", ".crdownload", ".download", ".bak"})

@dataclass(frozen=True)
class WatchFolderConfig:
    """Configuration snapshot for a FolderMonitorEngine session."""
    watch_dir: str
    output_dir: str
    fusion_method: str = FUSION_DEFAULT
    alignment_method: str = "none"
    output_format: str = "png"
    settle_seconds: float = 2.0
    poll_interval_ms: int = 1000
    min_frames: int = 2
    filename_template: str = ""
    output_name_prefix: str = ""
    play_sound: bool = False
    ledger_path: Optional[str] = None
    thread_count: int = 0
    resource_preference: str = RESOURCE_PREFERENCE_DEFAULT
    use_gpu: bool = True
    capture_step_pattern: str = ""
    fusion_parameters: Mapping[str, object] = field(default_factory=dict)
    registration_parameters: Mapping[str, object] = field(default_factory=dict)
    reg_downscale_width: Optional[int] = REG_DOWNSCALE_WIDTH
    base_frame: str = "none"
    sort_mode: str = "asc"
    exposure_match: bool = True
    exposure_match_rgb: bool = False
    tile_enabled: bool = True
    tile_block_size: int = TILE_BLOCK_SIZE
    tile_overlap: int = TILE_OVERLAP
    tile_threshold: int = TILE_THRESHOLD
    ai_batch_size: int = AI_BATCH_SIZE
    sharpen_output: bool = False
    sharpen_strength: int = DEFAULT_SHARPEN_STRENGTH
    defect_mask_path: str = ""
    sensor_denoise: bool = False
    auto_defect_repair: bool = False
    exposure_reference_index: Optional[int] = None
    expected_frames: int = 0
    raw_develop: Mapping[str, object] = field(default_factory=dict)

@dataclass(frozen=True)
class StackCandidate:
    """A stabilized stack ready for background rendering."""
    stack_id: str
    name: str
    source_dir: str
    file_paths: tuple[str, ...]
    signature: str
    is_root_batch: bool = False

@dataclass(frozen=True)
class _PartialRender:
    path: str
    skipped: int
    readable_signature: str = ""

@dataclass(eq=False)
class _WatchJob:
    candidate: StackCandidate
    config: WatchFolderConfig
    folder_pair: str
    root_batch_index: int = 0
    partial_path: str = ""
    partial_signature: str = ""

_RenderProduct = str | tuple[str, int] | _PartialRender
_RenderStack = Callable[[StackCandidate, WatchFolderConfig, Callable[[], bool]], _RenderProduct]

def _supported_extensions() -> frozenset[str]:
    return frozenset(ext.lower() for ext in ImageStackLoader.SUPPORTED_FORMATS)

def _list_stack_files(
    directory: str, *, excluded_paths: AbstractSet[str] = frozenset(),
    retained_paths: frozenset[str] = frozenset(), ignore_hidden: bool = False,
) -> tuple[list[CaptureFile], bool, list[CaptureFile], list[CaptureFile]]:
    exts, entries, retained, pending, writing = _supported_extensions(), [], [], [], False
    try:
        with os.scandir(directory) as scan:
            found = sorted(scan, key=lambda entry: natural_sort_key(entry.name))
    except OSError:
        return entries, True, retained, pending
    resolve_paths = bool(excluded_paths)
    for entry in found:
        name = entry.name
        if name.startswith((".", "~")):
            continue
        if (ext := os.path.splitext(name)[1].lower()) in _TEMP_SUFFIXES:
            try:
                writing = entry.is_file() or writing
            except OSError:
                pass
            continue
        if ext not in exts or derived_aligned_source(name):
            continue
        full = os.path.join(directory, name)
        excluded = False
        if resolve_paths:
            norm_full = os.path.normcase(os.path.realpath(full))
            excluded = norm_full in excluded_paths
            if excluded and norm_full not in retained_paths:
                continue
        try:
            if not entry.is_file():
                continue
        except OSError:
            continue
        try:
            st = entry.stat()
        except OSError:
            if not excluded:
                writing = True
                pending.append((name, full, 0, 0))
            continue
        if ignore_hidden and not excluded and getattr(st, 'st_file_attributes', 0) & stat.FILE_ATTRIBUTE_HIDDEN:
            continue
        item = (name, full, int(st.st_size), int(st.st_mtime_ns))
        if excluded:
            retained.append(item)
        elif st.st_size <= 0:
            writing = True
            pending.append(item)
        else:
            entries.append(item)
    return entries, writing, retained, pending


def _list_video_files(
    directory: str, *, excluded_paths: AbstractSet[str] = frozenset(), ignore_hidden: bool = False,
) -> tuple[list[CaptureFile], bool]:
    """List supported video stack files directly inside ``directory``."""
    from core.video_import import is_video_file

    entries, writing = [], False
    try:
        with os.scandir(directory) as scan:
            found = sorted(scan, key=lambda entry: natural_sort_key(entry.name))
    except OSError:
        return entries, True
    resolve_paths = bool(excluded_paths)
    for entry in found:
        name = entry.name
        if name.startswith((".", "~")):
            continue
        ext = os.path.splitext(name)[1].lower()
        if ext in _TEMP_SUFFIXES:
            try:
                writing = entry.is_file() or writing
            except OSError:
                pass
            continue
        if not is_video_file(name):
            continue
        full = os.path.join(directory, name)
        if resolve_paths and os.path.normcase(os.path.realpath(full)) in excluded_paths:
            continue
        try:
            if not entry.is_file():
                continue
        except OSError:
            continue
        try:
            st = entry.stat()
        except OSError:
            writing = True
            continue
        if ignore_hidden and getattr(st, 'st_file_attributes', 0) & stat.FILE_ATTRIBUTE_HIDDEN:
            continue
        if st.st_size <= 0:
            writing = True
            continue
        entries.append((name, full, int(st.st_size), int(st.st_mtime_ns)))
    return entries, writing

def _capture_files(entries: list[CaptureFile], pending: list[CaptureFile]) -> list[CaptureFile]:
    return sorted(entries + pending, key=lambda item: natural_sort_key(item[0])) if pending else entries

def _snapshot_digest(entries: Sequence[tuple[str, str, int, int]]) -> str:
    digest = hashlib.sha256()
    for name, _full, size, mtime_ns in entries:
        digest.update(f"{name}|{size}|{mtime_ns}\n".encode("utf-8", errors="replace"))
    return digest.hexdigest()

def _publish_aligned_stack(output_dir, stem, extension, frames, filenames, loader, should_cancel):
    from core.source_frames import resolve_frame
    from utils.image_utils import get_imwrite_params, imwrite_auto

    params = get_imwrite_params(f'.{extension}')
    linear_meta = loader.linear_dng_metadata if extension == 'dng' else None
    linear_px = loader.px_size_um if linear_meta is not None else None
    exifs, profiles = loader.source_exifs, loader.source_icc_profiles
    directory, written = create_stack_directory(output_dir, f'{stem}_aligned'), []
    try:
        for index, frame in enumerate(frames):
            if should_cancel():
                raise InterruptedError('Export cancelled')
            exif = exifs[index] if index < len(exifs) else b''
            icc = profiles[index] if extension != 'dng' and index < len(profiles) else b''
            target = os.path.join(directory, frame_export_name(filenames[index], index, extension))
            written.append(publish_unique(
                target, lambda s: imwrite_auto(s, resolve_frame(frame), params, exif=exif, icc_profile=icc,
                                               linear_dng_metadata=linear_meta, linear_dng_px_size_um=linear_px),
                should_cancel=should_cancel))
    finally:
        if len(written) != len(frames):
            for path in written:
                with suppress(OSError):
                    os.unlink(path)
            with suppress(OSError):
                os.rmdir(directory)
    return directory, len(written)

def _readable_frame_signature(images, filenames, loader) -> str:
    paths, digest = getattr(loader, "image_paths", None) or (), hashlib.sha256()
    for index, frame in enumerate(images):
        path = getattr(frame, "path", None) or (paths[index] if index < len(paths) else "")
        page, name = getattr(frame, "page", 0), filenames[index] if index < len(filenames) else ""
        if not (fingerprint := getattr(frame, "fingerprint", None)) and path:
            try:
                st = os.stat(path)
                fingerprint = (st.st_size, st.st_mtime_ns)
            except OSError:
                fingerprint = (-1, -1)
        norm_path = os.path.normcase(os.path.abspath(path)) if path else ""
        digest.update(f"{norm_path}|{page}|{name}|{fingerprint}\n".encode("utf-8"))
    return digest.hexdigest()

def _watch_stream_eligible(config: WatchFolderConfig, frames, steps, fusion_color=None) -> bool:
    """True when this stack may skip the registration pass for single-pass streaming fusion."""
    from core.stream_align_fuse import check_streaming_eligibility
    return bool(check_streaming_eligibility(
        steps=steps, algorithm=config.fusion_method, use_gpu=config.use_gpu, frames=frames,
        reg_params=config.registration_parameters, sort_mode=config.sort_mode,
        base_frame=config.base_frame, save_aligned=False,
        tile_enabled=config.tile_enabled, tile_threshold=config.tile_threshold,
        auto_defect_repair=config.auto_defect_repair,
        defect_mask_path=config.defect_mask_path,
        exposure_match=bool(config.exposure_match),
        exposure_match_rgb=bool(config.exposure_match_rgb),
        allow_exposure_match_rgb=False, fusion_color=fusion_color,
        exposure_reference_index=config.exposure_reference_index))


def _default_render_stack(
    candidate: StackCandidate, config: WatchFolderConfig, should_cancel: Callable[[], bool],
    *, partial_path: str = "", partial_signature: str = "",
) -> _RenderProduct:
    """Run a detected stack through the standard OpenFocus alignment + fusion pipeline."""
    from core.raw_develop import RawDevelopSettings, override_raw_develop_settings
    with override_raw_develop_settings(RawDevelopSettings.from_dict(config.raw_develop) if config.raw_develop else None):
        return _render_stack_body(candidate, config, should_cancel,
                                  partial_path=partial_path, partial_signature=partial_signature)


def _render_stack_body(
    candidate: StackCandidate, config: WatchFolderConfig, should_cancel: Callable[[], bool],
    *, partial_path: str = "", partial_signature: str = "",
) -> _RenderProduct:
    from core import frame_resolution_cache
    from core.focus_order import order_by_focus
    from core.frame_storage import scratch_directory
    from core.fusion_color import plan_fusion_colors
    from core.image_loader import is_raw_source
    from core.multi_focus_fusion import MultiFocusFusion
    from core.registration import ImageRegistration, RegistrationCancelled
    from core.source_frames import match_align_only_exposure, process_frame, resolve_frame
    from core.storage_preflight import defers_warps, stream_without_snapshots
    from core.workers import _ordered_openfocus_registration, _registration_process
    from utils.image_utils import get_imwrite_params, imwrite_auto, prepare_fusion_input, quantize_fuse_output
    from utils.sensor_cleanup import (cleanup_sensor_image, denoise_fused_frame, load_sensor_defect_mask,
                                      repair_persistent_defects, require_sensor_cleanup_stack, validate_sensor_source_orientation)

    from core.video_import import is_video_file, load_video

    if should_cancel():
        raise RegistrationCancelled()
    os.makedirs(config.output_dir, exist_ok=True)
    loader = ImageStackLoader()
    loader.should_cancel = should_cancel
    ext = (config.output_format or "png").lstrip(".").lower()
    is_video = (len(candidate.file_paths) == 1
                and os.path.isfile(candidate.file_paths[0])
                and is_video_file(candidate.file_paths[0]))
    images = []
    with scratch_directory(separate=True):
        try:
            if is_video:
                if ext == "dng":
                    raise ValueError(f"Linear DNG export requires matching camera RAW frames ({candidate.name})")
                if config.defect_mask_path:
                    raise ValueError("Cannot use a sensor defect mask with video frames")
                ok, message, images = load_video(candidate.file_paths[0], 1.0, should_cancel)
                if should_cancel() or message == "CANCELLED":
                    raise RegistrationCancelled()
                if not ok or not images:
                    raise ValueError(message or f"Failed to load video: {candidate.name}")
                filenames = [f"{candidate.name}_frame_{idx:04d}.png" for idx in range(len(images))]
            else:
                load_fn = loader.load_linear_raw_stack if ext == "dng" else loader.load_from_filepaths
                try:
                    stack_paths, _how = order_by_focus(candidate.file_paths, cancelled=should_cancel)
                except InterruptedError as exc:
                    raise RegistrationCancelled() from exc
                ok, message, images, filenames = load_fn(
                    stack_paths, thread_count=config.thread_count, resource_preference=config.resource_preference)
                if should_cancel():
                    raise RegistrationCancelled()
                if not ok or not images:
                    if loader.last_load_outcome == "no_images_loaded":
                        from locales import trans
                        message = trans.t("msg_load_stack_failed_text")
                    raise ValueError(message or f"Failed to load stack: {candidate.name}")
            need_fusion = bool(config.fusion_method and config.fusion_method != "none")
            if loader.failed_count:
                if not need_fusion:
                    raise ValueError(message)
                if config.exposure_match and config.exposure_reference_index is not None:
                    from locales import trans
                    raise ValueError(trans.t("watch_folder_exposure_reference_incomplete"))
            if ext == "dng" and getattr(loader, "linear_dng_metadata", None) is None:
                raise ValueError(message or f"Linear DNG export requires matching camera RAW frames ({candidate.name})")
            if len(images) < 2 and need_fusion:
                raise ValueError(f"Fusion requires at least 2 frames ({candidate.name})")
            readable_sig = _readable_frame_signature(images, filenames, loader) if loader.failed_count else ""
            if loader.failed_count and partial_path and readable_sig == partial_signature and os.path.isfile(partial_path):
                return _PartialRender(partial_path, loader.failed_count, readable_sig)
            frames = images if isinstance(images, (list, tuple)) else ()
            align_steps = alignment_steps(config.alignment_method)
            tile_threshold = None if config.tile_enabled is False else (
                TILE_THRESHOLD if config.tile_threshold is None else config.tile_threshold)
            reuse_only = stream_without_snapshots(
                frames, get_fusion(config.fusion_method) if need_fusion else None, tile_threshold)
            mandatory = frame_resolution_cache.mandatory_staging_bytes(
                frames, alignment_steps=len(align_steps), exposure_match=config.exposure_match,
                deferred=defers_warps(align_steps, False, need_fusion, config.fusion_method) or (reuse_only and not align_steps))
            with frame_resolution_cache.render_scope(frames, mandatory_bytes=mandatory, reuse_only=reuse_only,
                                                     should_cancel=should_cancel):
                if config.defect_mask_path:
                    validate_sensor_source_orientation(candidate.file_paths, cancel_callback=should_cancel)
                if config.auto_defect_repair:
                    images = repair_persistent_defects(images, should_cancel)
                processed = list(images)
                if config.defect_mask_path:
                    require_sensor_cleanup_stack(processed, config.defect_mask_path, disk_backed=True)
                    mask = load_sensor_defect_mask(config.defect_mask_path, cancel_callback=should_cancel)
                    processed = [process_frame(frame, lambda img: cleanup_sensor_image(
                        img, defect_mask_path=mask, cancel_callback=should_cancel),
                        should_cancel=should_cancel) for frame in processed]
                steps = alignment_steps(config.alignment_method)
                # RAW photos beside ordinary ones are developed before fusion, so the look reaches no other photo.
                profiles = loader.source_icc_profiles
                color = (plan_fusion_colors(processed, profiles) if need_fusion and ext != "dng"
                         and any(map(is_raw_source, loader.image_paths)) else None)
                stream_fast = bool(steps and need_fusion) and _watch_stream_eligible(config, processed, steps, color)
                if steps and not stream_fast:
                    reverse_reg = _ordered_openfocus_registration(steps, config.fusion_method, config.sort_mode)
                    reg = ImageRegistration(
                        method=config.alignment_method, parameters=config.registration_parameters,
                        downscale_width=config.reg_downscale_width, accelerate_ecc=config.use_gpu,
                        brightness_reference="last" if config.exposure_match else "first",
                        defer_warps=defers_warps(steps, False, need_fusion, config.fusion_method),
                        recover_ecc=need_fusion and "ecc" in steps)
                    if reverse_reg:
                        processed.reverse()
                    processed = _registration_process(reg, processed, reverse_reg, thread_count=config.thread_count,
                                                      resource_preference=config.resource_preference, should_cancel=should_cancel)
                    if reverse_reg:
                        processed = list(reversed(processed))
                if should_cancel():
                    raise RegistrationCancelled()
                if not need_fusion and config.exposure_match:
                    processed = match_align_only_exposure(
                        processed, should_cancel, exposure_match_rgb=config.exposure_match_rgb,
                        exposure_reference_index=config.exposure_reference_index)
                if need_fusion:
                    fusion = MultiFocusFusion(
                        algorithm=config.fusion_method, use_gpu=config.use_gpu, resource_preference=config.resource_preference,
                        fusion_parameters=config.fusion_parameters, base_frame=config.base_frame, sort_mode=config.sort_mode,
                        exposure_match=config.exposure_match, exposure_reference_index=config.exposure_reference_index,
                        exposure_match_rgb=config.exposure_match_rgb, tile_enabled=config.tile_enabled,
                        tile_block_size=config.tile_block_size, tile_overlap=config.tile_overlap,
                        tile_threshold=config.tile_threshold, ai_batch_size=config.ai_batch_size)
                    fusion_input, is_16bit = prepare_fusion_input(
                        processed if color is None else color.apply(processed), should_cancel)
                    if stream_fast:
                        from core.stream_align_fuse import stream_align_and_fuse
                        fused, _plan = stream_align_and_fuse(
                            fusion_input, fusion=fusion, reg_params=config.registration_parameters,
                            exposure_match=config.exposure_match, thread_count=config.thread_count,
                            should_cancel=should_cancel, progress_callback=None, cache_plan=False)
                    else:
                        fused = fusion.fuse(fusion_input, thread_count=config.thread_count, should_cancel=should_cancel)
                    if config.sensor_denoise:
                        fused = denoise_fused_frame(fused, is_16bit=is_16bit, should_cancel=should_cancel)
                    if config.sharpen_output:
                        from utils.output_sharpen import sharpen_output
                        fused = sharpen_output(fused, should_cancel, strength=config.sharpen_strength, thread_count=config.thread_count)
                    result_img = resolve_frame(quantize_fuse_output(fused, is_16bit))
                if should_cancel():
                    raise RegistrationCancelled()
                h, w = (result_img if need_fusion else processed[0]).shape[:2]
                method_tag = "None" if not need_fusion else get_fusion(config.fusion_method).file_tag
                align_tag = "NoAlign" if not config.alignment_method or config.alignment_method == "none" else get_registration(config.alignment_method).file_tag
                ctx = build_template_context(filenames=filenames or [os.path.basename(p) for p in candidate.file_paths],
                                             folder_path=candidate.name, method=method_tag, align=align_tag,
                                             frame_count=len(processed), width=w, height=h,
                                             fusion_params=getattr(config, "fusion_parameters", None))
                stem = apply_output_naming(candidate.name, template=config.filename_template, prefix=config.output_name_prefix, context=ctx)
                if not need_fusion:
                    return _publish_aligned_stack(config.output_dir, stem, ext, processed, filenames, loader, should_cancel)
                target = os.path.join(config.output_dir, f"{stem}.{ext}")
                exif = getattr(loader, "source_exif", b"") or b""
                icc = b"" if ext == "dng" else color.output_profile if color is not None else (getattr(loader, "source_icc_profile", b"") or b"")
                linear_meta = getattr(loader, "linear_dng_metadata", None) if ext == "dng" else None
                linear_px = getattr(loader, "px_size_um", None) if ext == "dng" else None
                written_path = publish_unique(target, lambda s: imwrite_auto(
                    s, result_img, get_imwrite_params(f".{ext}"), exif=exif, icc_profile=icc,
                    linear_dng_metadata=linear_meta, linear_dng_px_size_um=linear_px), should_cancel=should_cancel)
        finally:
            if is_video and isinstance(images, list):
                images.clear()
    return _PartialRender(written_path, loader.failed_count, readable_sig) if loader.failed_count else written_path
