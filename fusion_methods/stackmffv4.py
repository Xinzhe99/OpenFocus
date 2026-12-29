"""StackMFF V4 (StreamFocusNet Flash) back-end: order-invariant streaming fusion."""
from constants import RESOURCE_PREFERENCE_DEFAULT
from fusion_methods import neural_common as common
from fusion_methods.stackmffv3 import (
    _blend_tile,
    _stage_gray,
    _validate_tiles,
    normalize_mode,
)

DEFAULT_WEIGHTS = 'weights/stackmff_v4_flash.onnx'
PAD_ALIGN = common.ATTENTION_PAD_ALIGN
INFER_SCALES = (1.0,)
SOFT_SIGMA = 0.5
VALID_MODES = ("soft", "hard")


def _forward_probabilities(batch_input, model, device, sigma, should_cancel, threads=1):
    from fusion_methods.neural_runtime import probabilities
    return probabilities(batch_input, model, device, threads, sigma, should_cancel, scales=INFER_SCALES)


def _effective_sigma(mode):
    return 0.0 if normalize_mode(mode) == 'hard' else SOFT_SIGMA


def _probabilities(batch_input, model, device, mode, should_cancel=None, threads=1):
    return _forward_probabilities(batch_input, model, device, _effective_sigma(mode), should_cancel, threads)


def _prepare_inference(frames, model_path, use_gpu, thread_count=None,
                       resource_preference=RESOURCE_PREFERENCE_DEFAULT, execution_plan=None,
                       result_count=1, fixed_bytes=0):
    from fusion_methods.neural_runtime import resolve_job_device
    device = resolve_job_device(use_gpu, linear_layers=True, model_path=model_path)
    return common.plan_attention_inference(
        'stackmffv4', frames, model_path, device,
        thread_count=thread_count, resource_preference=resource_preference,
        execution_plan=execution_plan, result_count=result_count, fixed_bytes=fixed_bytes)


def _stackmffv4_batch_impl(tiles_list, model_path, use_gpu, mode='soft', should_cancel=None,
                           thread_count=None, resource_preference=RESOURCE_PREFERENCE_DEFAULT, execution_plan=None,
                           focus_callback=None, *, tile_plan=None, smoothing=0.0,
                           _focus_only: bool = False):
    from fusion_methods import neural_runtime

    smooth_val = max(0.0, float(smoothing or 0.0))

    def _try_direct(frames, model, device, resolved_mode, plan, profile):
        if not neural_runtime.can_use_v4_gpu_direct(model, device):
            return None
        sigma = _effective_sigma(resolved_mode)
        with profile.stage('v4_gpu_direct'):
            direct = neural_runtime.fuse_v4_native(
                frames, model, device, resolved_mode, sigma, should_cancel,
                want_focus=(focus_callback is not None or smooth_val > 0.0), threads=plan.native_threads,
            )
        if direct is None:
            return None
        fused, focus_map = direct
        if smooth_val > 0.0 and focus_map is not None:
            from fusion_methods._stackmff_focus_cache import reconstruct_from_focus_map, smooth_focus_map
            smoothed = smooth_focus_map(focus_map, smooth_val, normalized=False, n_frames=len(frames))
            fused, focus_map = reconstruct_from_focus_map(
                frames, smoothed, resolved_mode, normalized=False, should_cancel=should_cancel, output_float32=True)
        if focus_callback is not None and focus_map is not None:
            focus_callback(focus_map, len(frames) - 1)
        return fused

    def blend(p, f, md, sc, fc, *, threads=1):
        return _blend_tile(p, f, md, sc, fc, threads=threads, smoothing=smooth_val,
                           _focus_only=_focus_only)
    return common.attention_batch_fuse(
        tiles_list, model_path, use_gpu, mode, should_cancel, thread_count,
        resource_preference, execution_plan, focus_callback, tile_plan,
        _validate_tiles, normalize_mode, _prepare_inference, _stage_gray,
        lambda b, m, d, md, sc, t: _probabilities(b, m, d, md, sc, t),
        blend, direct_fn=_try_direct,
    )


def _stackmffv4_impl(input_source, img_resize, model_path, use_gpu, mode='soft',
                     progress_callback=None, should_cancel=None, thread_count=None,
                     resource_preference=RESOURCE_PREFERENCE_DEFAULT, execution_plan=None,
                     focus_callback=None, *, tile_plan=None, smoothing=0.0,
                     _focus_only: bool = False):
    return common.run_whole_stack_fusion(
        input_source, img_resize, progress_callback, should_cancel, execution_plan, tile_plan,
        lambda frames: _stackmffv4_batch_impl(
            [frames], model_path, use_gpu, mode, should_cancel=should_cancel,
            thread_count=thread_count, resource_preference=resource_preference,
            execution_plan=execution_plan, focus_callback=focus_callback,
            tile_plan=tile_plan, smoothing=smoothing, _focus_only=_focus_only)[0],
        heavy_only=True,
    )


def model_probabilities(frames, model_path, use_gpu, sigma=0.0, should_cancel=None,
                        thread_count=None, resource_preference=RESOURCE_PREFERENCE_DEFAULT, execution_plan=None):
    """Per-pixel [N, H, W] probabilities from StackMFF V4 at native single scale."""
    return common.model_probabilities_common(
        frames, model_path, use_gpu, sigma, should_cancel, thread_count,
        resource_preference, execution_plan, _validate_tiles, _prepare_inference,
        _stage_gray, _forward_probabilities,
    )
