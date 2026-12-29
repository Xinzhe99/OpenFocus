"""Registration and fusion execution for stills and grouped folders."""
from constants import RESOURCE_PREFERENCE_DEFAULT
import argparse
import os
import time
from contextlib import nullcontext

from core.algorithms import CROP_ONLY_ALIGNMENT, STACK_CROP_ALIGNMENTS, alignment_steps, get_fusion
from core._cli.args import _resolve_algorithm_arguments
from core._cli.inputs import _exposure_reference_index, _sensor_mask
from core._cli.runtime import _record_telemetry, _storage_tile_threshold, facade
from core._cli.video import _save_stack_video
from core.storage_preflight import defers_warps
from utils import performance_profile
from utils.output_sharpen import DEFAULT_SHARPEN_STRENGTH


def _transparent_region(images, args):
    """Return a common constant-alpha rectangle, excluding hidden pixels."""
    if not any(image.ndim == 3 and image.shape[2] == 4 for image in images):
        return images, None
    if (args.align != "none" or getattr(args, "dust_map", None)
            or getattr(args, "defect_mask_path", None) or getattr(args, "sensor_denoise", False)
            or getattr(args, "depth_map", None) or getattr(args, "scale_bar", False)
            or getattr(args, "scale_um", None) is not None):
        raise ValueError("Transparent PNG stacks require no alignment, dust map, sensor cleanup, depth map or scale bar")
    from core.source_frames import crop_transparent_frames
    return crop_transparent_frames(images, getattr(args, '_should_cancel', None))


def _fuse_stack(images, args):
    from core import frame_storage, resource_policy
    with resource_policy.heavy_job(getattr(args, "_should_cancel", None)), frame_storage.scratch_directory():
        return facade()._fuse_stack_admitted(images, args)


def _fuse_stack_admitted(images, args):
    from core.frame_resolution_cache import mandatory_staging_bytes, render_scope
    from core.storage_preflight import stream_without_snapshots
    frames = images if isinstance(images, (list, tuple)) else ()
    spec = get_fusion(args.method)
    reuse_only = stream_without_snapshots(frames, spec, _storage_tile_threshold(args))
    mandatory = mandatory_staging_bytes(
        frames, alignment_steps=0 if getattr(args, 'align', 'none') in STACK_CROP_ALIGNMENTS else len(alignment_steps(getattr(args, 'align', 'none'))),
        exposure_match=bool(getattr(args, 'exposure_match', True)), deferred=spec.streaming_sources)
    from core.resource_policy import log_render_resources
    log_render_resources('start', getattr(args, "resource_preference", RESOURCE_PREFERENCE_DEFAULT))
    try:
        with render_scope(frames, mandatory_bytes=mandatory, reuse_only=reuse_only,
                          should_cancel=getattr(args, '_should_cancel', None)), \
                performance_profile.current().stage('render', resources=True):
            return facade()._fuse_stack_admitted_body(images, args)
    finally:
        log_render_resources('end')


def _map_frames(images, fn, streaming, should_cancel):
    from core.frame_storage import store_frame
    from core.source_frames import process_frame
    return [process_frame(image, fn, should_cancel=should_cancel) if streaming else store_frame(fn(image))
            for image in images]


def _stream_fusion_eligible(args, images, steps, fusion_order, reference_index, *, transparent=False):
    """True when this still may skip the registration pass for single-pass streaming fusion."""
    if getattr(args, "video_source", None) == "rendered" or getattr(args, "auto_background", None):
        return False
    if getattr(args, "depth_map", None):
        spec = get_fusion(args.method)
        if spec.depth is None or not spec.depth.render_attached:
            return False
    from core.stream_align_fuse import check_streaming_eligibility
    return bool(check_streaming_eligibility(
        steps=steps, algorithm=args.method, use_gpu=not args.cpu, frames=images,
        reg_params=args._registration_parameters, sort_mode=fusion_order,
        base_frame=getattr(args, "base_frame", "none"), save_aligned=False,
        tile_enabled=getattr(args, "tile_enabled", True),
        tile_threshold=getattr(args, "tile_threshold", None),
        transparent=transparent,
        auto_defect_repair=getattr(args, "auto_defect_repair", False),
        defect_mask_path=getattr(args, "defect_mask_path", None),
        dust_map=getattr(args, "dust_map", None),
        fusion_color=getattr(args, "_fusion_color_plan", None),
        fusion_parameters=getattr(args, "_fusion_parameters", None),
        exposure_match=bool(getattr(args, "exposure_match", True)),
        exposure_reference_index=reference_index,
        alignment_report=getattr(args, "alignment_report", None)))


def _fuse_stack_admitted_body(images, args):
    """Run registration and return the fused image when a still was requested."""
    from core.registration import ImageRegistration
    from core.multi_focus_fusion import MultiFocusFusion
    from utils.image_utils import prepare_fusion_input, quantize_fuse_output
    from core.source_frames import materialize_frames

    _resolve_algorithm_arguments(args)
    streaming_sources = get_fusion(args.method).streaming_sources
    reference_index = _exposure_reference_index(args, len(images))
    should_cancel = getattr(args, '_should_cancel', None)
    if getattr(args, 'auto_defect_repair', False):
        from utils.sensor_cleanup import repair_persistent_defects
        images = repair_persistent_defects(images, should_cancel)
    if not streaming_sources:
        images = materialize_frames(images, should_cancel)
    images, transparent = facade()._transparent_region(images, args)
    from utils.sensor_cleanup import cleanup_sensor_image, denoise_fused_frame, require_sensor_cleanup_stack
    if getattr(args, "defect_mask_path", None):
        require_sensor_cleanup_stack(images, getattr(args, "defect_mask_path", None), disk_backed=True)
        mask = _sensor_mask(args)
        images = _map_frames(images, lambda img: cleanup_sensor_image(img, mask, cancel_callback=should_cancel), streaming_sources, should_cancel)
    dust_white = getattr(args, "dust_map", None)
    if dust_white:
        from utils.dust_map import compute_flat_field, apply_flat_field, load_flat_field_reference
        try:
            white, _ = load_flat_field_reference(dust_white)
        except ValueError as exc:
            raise RuntimeError(f"Failed to decode white-field image: {dust_white}") from exc
        gain = compute_flat_field(white)
        images = _map_frames(images, lambda pixels: apply_flat_field(pixels, gain), streaming_sources, should_cancel)
        facade()._say(f"Flat-field (dust map) correction applied from {dust_white}")
        from utils.feature_telemetry import is_feature_telemetry_enabled, profile_stack_inputs
        if is_feature_telemetry_enabled():
            _record_telemetry("flat_field", **profile_stack_inputs(frames=images))
    preordered = (args.align == 'openfocus' and get_fusion(args.method).sort_frames
                  and getattr(args, 'sort', 'asc') == 'desc')
    if preordered:
        images = list(reversed(images))
        if reference_index is not None:
            reference_index = len(images) - 1 - reference_index
    args._alignment_reversed = preordered
    fusion_order = 'asc' if preordered else getattr(args, 'sort', 'asc')

    if args.align in STACK_CROP_ALIGNMENTS:
        from core.stack_align_crop import align_and_crop_stack, center_crop_frames

        t0 = time.time()
        with performance_profile.current().stage('registration', resources=True):
            if args.align == CROP_ONLY_ALIGNMENT:
                images = center_crop_frames(images)
            else:
                images = align_and_crop_stack(images, defer_warps=True, should_cancel=should_cancel)
        facade()._say(f"Registration ({args.align}) done in {time.time() - t0:.1f}s")
        _save_stack_video(args, images, args._video_frame_paths)
        return None

    steps = alignment_steps(args.align)
    need_fusion = bool(args.method and args.method != "none")
    stream_fast = bool(steps and need_fusion) and _stream_fusion_eligible(
        args, images, steps, fusion_order, reference_index, transparent=bool(transparent))
    if args.align != "none" and not stream_fast:
        if not streaming_sources:
            images = materialize_frames(images, should_cancel)
        t0 = time.time()
        reg = ImageRegistration(
            method=args.align, downscale_width=args.downscale, parameters=args._registration_parameters,
            brightness_reference="last" if getattr(args, "exposure_match", True) else "first",
            accelerate_ecc=not args.cpu,
            defer_warps=defers_warps(steps, False, need_fusion, args.method),
            recover_ecc=need_fusion and "ecc" in steps,
            compute_digest=False,
        )
        with performance_profile.current().stage('registration', resources=True):
            images = reg.process(images, output_path=None, thread_count=args.threads,
                                 resource_preference=getattr(args, "resource_preference", RESOURCE_PREFERENCE_DEFAULT),
                                 should_cancel=should_cancel)
        facade()._say(f"Registration ({args.align}) done in {time.time() - t0:.1f}s")
    video_frames = images if getattr(args, "video_source", None) == "rendered" else None
    if video_frames is not None and not args.output:
        _save_stack_video(args, video_frames, args._video_frame_paths)
        return None
    color_plan = getattr(args, '_fusion_color_plan', None)
    if color_plan is not None:
        indices = range(len(images) - 1, -1, -1) if preordered else range(len(images))
        images = [color_plan.frame(image, index) for image, index in zip(images, indices)]
        if not streaming_sources:
            images = materialize_frames(images, should_cancel)

    spec = get_fusion(args.method)
    fusion_kwargs = dict(
        algorithm=args.method, use_gpu=not args.cpu, fusion_parameters=args._fusion_parameters,
        resource_preference=getattr(args, "resource_preference", RESOURCE_PREFERENCE_DEFAULT),
        base_frame=getattr(args, "base_frame", "none"), sort_mode=fusion_order,
        exposure_match=getattr(args, "exposure_match", True), exposure_reference_index=reference_index,
        exposure_match_rgb=getattr(args, "exposure_match_rgb", False), ai_batch_size=args.batch_size,
    )
    for attr, dest in (("tile_size", "tile_block_size"), ("tile_overlap", "tile_overlap"),
                       ("tile_threshold", "tile_threshold")):
        if (val := getattr(args, attr, None)) is not None and (attr != "tile_size" or val):
            fusion_kwargs[dest] = val
    if not getattr(args, "tile_enabled", True):
        fusion_kwargs["tile_enabled"] = False
    fusion = MultiFocusFusion(**fusion_kwargs)
    from core.fusion_diagnostics import log_effective_fusion
    sharpen_strength = getattr(args, 'sharpen_strength', DEFAULT_SHARPEN_STRENGTH)
    log_effective_fusion(
        fusion, images, origin='cli', thread_count=args.threads, registration=alignment_steps(args.align),
        registration_parameters=args._registration_parameters, registration_downscale_width=args.downscale,
        registration_brightness_reference='last' if getattr(args, 'exposure_match', True) else 'first',
        reverse_registration=preordered, sharpen_output=bool(getattr(args, 'sharpen_output', False)),
        sharpen_strength=sharpen_strength, sensor_denoise=bool(getattr(args, 'sensor_denoise', False)),
        defect_mask=bool(getattr(args, 'defect_mask_path', None)),
        auto_defect_repair=bool(getattr(args, 'auto_defect_repair', False)),
        flat_field=bool(getattr(args, 'dust_map', None)), grouped=bool(getattr(args, '_grouped', False)),
    )
    profile = performance_profile.current()
    with profile.stage('prepare_input'):
        images, is_16bit = prepare_fusion_input(images, should_cancel)
    t0 = time.monotonic()
    fuse_kwargs = dict(input_source=images, img_resize=None, thread_count=args.threads, should_cancel=should_cancel)
    args._rendered_depth = None
    if getattr(args, "depth_map", None) and spec.depth is not None and spec.depth.render_attached:
        from core.render_context import store_rendered_focus

        def capture_focus(positions, scale):
            domain_shape = positions.shape[:2] if stream_fast else images[0].shape[:2]
            if (depth := store_rendered_focus(positions, scale, domain_shape, should_cancel=should_cancel)) is not None:
                args._rendered_depth = depth[0]

        fuse_kwargs["focus_callback"] = capture_focus
    if (model_weights := _method_weights(spec)):
        fuse_kwargs["model_path"] = model_weights
    if getattr(args, 'auto_background', None) and args.background_mode == 'clean' and not getattr(args, '_grouped', False):
        from core.frame_resolution_cache import capture_background_frames
        background_sources = capture_background_frames(images, should_cancel)
    else:
        background_sources = nullcontext(images)
    with profile.stage('fusion', resources=True), background_sources as depth_sources:
        if stream_fast:
            from core.stream_align_fuse import stream_align_and_fuse
            stream_kwargs = {key: value for key, value in fuse_kwargs.items()
                             if key not in ('input_source', 'img_resize', 'thread_count', 'should_cancel')}
            fused, _plan = stream_align_and_fuse(
                images, fusion=fusion, reg_params=args._registration_parameters,
                exposure_match=bool(getattr(args, "exposure_match", True)), thread_count=args.threads,
                should_cancel=should_cancel, progress_callback=None, fusion_kwargs=stream_kwargs,
                cache_plan=False)
        else:
            fused = fusion.fuse(**fuse_kwargs)
    info = fusion.get_info()
    if profile.enabled and fused is not None:
        profile.set(
            'render', algorithm=args.method, mode=args._fusion_parameters.get('mode'), frames=len(images),
            source_dtype=str(images[0].dtype) if len(images) else None, output_shape=list(fused.shape),
            device=info['device'], resource_preference=getattr(args, "resource_preference", RESOURCE_PREFERENCE_DEFAULT),
            use_gpu_requested=not args.cpu, tile_block_size=fusion.tile_block_size,
            tile_overlap=fusion.tile_overlap, tile_enabled=fusion.tile_enabled,
        )
        profile.set('threads', requested=args.threads)
    fusion_details = getattr(fusion, "fusion_details", None)
    args._telemetry_device = getattr(fusion_details, "device", None) or (info.get("device") if isinstance(info, dict) else None)
    args._telemetry_gpu_fallback = bool(getattr(fusion_details, "cpu_fallback", False))
    if fused is None:
        raise RuntimeError("Fusion returned no result")
    fused = denoise_fused_frame(fused, is_16bit=is_16bit, should_cancel=should_cancel) if getattr(args, "sensor_denoise", False) else fused
    if getattr(args, "sharpen_output", False):
        from utils.output_sharpen import sharpen_output
        fused = sharpen_output(fused, should_cancel, strength=sharpen_strength, thread_count=args.threads)
    fused = quantize_fuse_output(fused, is_16bit)
    from core.transparency import restore_transparent_canvas
    fused = restore_transparent_canvas(fused, transparent)
    if not getattr(args, "_grouped", False) and (args._rendered_depth is None or getattr(args, "auto_background", None)):
        depth_frames, flipped = list(depth_sources), False
        if spec.sort_frames:
            from fusion_methods.openfocus_ab import sort_frames_for_openfocus
            depth_frames, flipped = sort_frames_for_openfocus(depth_frames, fusion_order)
        args._depth_frames = depth_frames
        args._depth_paths = _depth_order_paths(args, len(depth_frames), flipped)
    raw_fusion_elapsed = time.monotonic() - t0
    deferred_align = min(float(getattr(fusion, 'deferred_alignment_seconds', 0.0) or 0.0), raw_fusion_elapsed)
    if deferred_align > 0 and args.align != "none":
        facade()._say(f"Registration warp ({args.align}) done in {deferred_align:.1f}s")
    facade()._say(f"Fusion ({args.method}, device={info['device']}) done in {max(0.0, raw_fusion_elapsed - deferred_align):.1f}s")
    if video_frames is not None:
        _save_stack_video(args, video_frames, args._video_frame_paths)
    return fused


def _depth_order_paths(args, count, flipped):
    """The loaded source paths in the order of `args._depth_frames`, or None.

    `--align openfocus --sort desc` reverses the frames before registration
    (`args._alignment_reversed`); otherwise the fusion's frame sort may
    reverse them (`flipped`).  Exactly one reversal flips the paths."""
    paths = getattr(args, "_stack_paths", None)
    if not paths or len(paths) != count:
        return None
    paths = list(paths)
    if bool(getattr(args, "_alignment_reversed", False)) != bool(flipped):
        paths.reverse()
    return paths


def _inspect_grouped_cli(paths, args, prepare_colors=False):
    from core.grouped_fusion import inspect_grouped_inputs, prepare_grouped_colors
    _resolve_algorithm_arguments(args)
    if (args.align == 'openfocus'
            and args._registration_parameters.get('reference_frame', 1) != 1):
        raise ValueError('Grouped fusion cannot use a stack-wide alignment reference; use frame 1 or disable grouping')
    inspect = prepare_grouped_colors if prepare_colors else inspect_grouped_inputs
    return inspect(paths, should_cancel=getattr(args, "_should_cancel", None))


def _fuse_grouped(paths, args):
    """Fuse an ordered folder in bounded groups, then combine the results."""
    from core.grouped_fusion import grouped_fuse
    color_preparation = facade()._inspect_grouped_cli(paths, args, True)

    group_args = argparse.Namespace(**vars(args))
    group_args._grouped = True
    group_args._fusion_color_plan = None
    group_args.sharpen_output = False
    group_args.dust_map = None
    group_args.defect_mask_path = None
    group_args.sensor_denoise = False
    gain = None
    if args.dust_map:
        from utils.dust_map import grouped_flat_field_gain
        gain = grouped_flat_field_gain(args.dust_map)
    preprocess = None
    mask = None
    if gain is not None or getattr(args, "defect_mask_path", None):
        def preprocess(image):
            nonlocal mask
            if getattr(args, "defect_mask_path", None):
                from utils.sensor_cleanup import cleanup_sensor_image, require_sensor_cleanup_stack
                mask_path = getattr(args, "defect_mask_path", None)
                require_sensor_cleanup_stack([image], mask if mask is not None else mask_path)
                if mask is None and mask_path:
                    mask = _sensor_mask(args)
                image = cleanup_sensor_image(image, mask, cancel_callback=getattr(args, "_should_cancel", None))
            if gain is not None:
                from utils.dust_map import apply_flat_field
                image = apply_flat_field(image, gain)
            return image
    if get_fusion(args.method).sort_frames and args.sort == "desc":
        paths = list(reversed(paths))
        group_args.sort = "asc"

    facade()._say("Grouped fusion is approximate and uses temporary disk space; "
         "registration and exposure matching use each group's reference.")

    def progress(stage, completed, total):
        facade()._say(f"Group stage {stage}: {completed}/{total}")
        emit = getattr(args, "_progress", None)
        if emit is not None:
            emit(event="group", stage=stage, done=completed, total=total)

    result = grouped_fuse(paths, args.group_size, args.group_overlap,
                          lambda images: facade()._fuse_stack_admitted(images, group_args),
                          thread_count=args.threads,
                          resource_preference=args.resource_preference,
                          should_cancel=getattr(args, "_should_cancel", None),
                          progress=progress, preprocess=preprocess,
                          color_preparation=color_preparation)
    if getattr(args, "sensor_denoise", False) and result is not None:
        from utils.sensor_cleanup import denoise_fused_frame
        result = denoise_fused_frame(result, is_16bit=True, should_cancel=getattr(args, "_should_cancel", None))
    args._telemetry_device = (
        getattr(group_args, "_telemetry_device", None)
        or ("cpu" if getattr(args, "cpu", False) else None)
    )
    args._telemetry_gpu_fallback = bool(getattr(group_args, "_telemetry_gpu_fallback", False))
    args._output_icc_profile = color_preparation.output_profile
    sharpen_strength = getattr(args, 'sharpen_strength', DEFAULT_SHARPEN_STRENGTH)
    if args.sharpen_output and sharpen_strength:
        from utils.image_utils import normalize_fuse_input, quantize_fuse_output
        from utils.output_sharpen import sharpen_output
        frames, is_16bit = normalize_fuse_input([result])
        result = quantize_fuse_output(sharpen_output(
            frames[0], getattr(args, '_should_cancel', None), strength=sharpen_strength,
            thread_count=args.threads), is_16bit)
    return result


def _method_weights(spec) -> str | None:
    """Resolve the descriptor's checkpoint; back-ends own their default too."""
    if not spec.weights:
        return None
    from utils.weights import weights_path
    return weights_path(os.path.basename(spec.weights))
