"""StackMFF back-end using its retrained attention backbone.

The network fuses stack luma; colour is reconstructed from the closest source.
The model has no user-tunable parameters.
"""

from constants import RESOURCE_PREFERENCE_DEFAULT
import numpy as np

from fusion_methods import neural_common as common

DEFAULT_WEIGHTS = 'weights/stackmff_final.onnx'
INFER_SIGMA = 0.5
INFER_SCALES = (1.0, 0.75)
_ALGORITHM = 'stackmff'


def _prepare_inference(frames, model_path, use_gpu, thread_count=None, resource_preference=RESOURCE_PREFERENCE_DEFAULT,
                       execution_plan=None, result_count=1, fixed_bytes=0):
    """Admit the retrained model and its attention workspace."""
    from fusion_methods import neural_runtime
    device = neural_runtime.resolve_job_device(use_gpu)
    return common.plan_attention_inference(
        _ALGORITHM, frames, model_path, device, thread_count=thread_count,
        resource_preference=resource_preference, execution_plan=execution_plan,
        result_count=result_count, fixed_bytes=fixed_bytes)


def _fuse_tile(frames, model_path, use_gpu, should_cancel=None, execution_plan=None,
               thread_count=None, resource_preference=RESOURCE_PREFERENCE_DEFAULT, *, tile_plan=None):
    """Fuse one tile; returns 0-255 pixels in the caller's dtype."""
    common.cancel(should_cancel)
    if tile_plan is None:
        model, device, plan = _prepare_inference(
            frames, model_path, use_gpu, thread_count=thread_count,
            resource_preference=resource_preference, execution_plan=execution_plan)
    else:
        model, device, plan = model_path, tile_plan.device_kind, tile_plan
    threads = common.clamp_threads(plan.native_threads)
    planes = common.stage_planes(frames, 1, should_cancel, threads=threads)
    from fusion_methods import neural_runtime
    probs = neural_runtime.probabilities(planes, model, device, plan.native_threads, INFER_SIGMA, should_cancel)
    common.cancel(should_cancel)
    kernels = common.load_stackmff_kernels()
    luma = None
    if (kernels is not None and probs.ndim == 4 and probs.shape[0] == 1 and probs.dtype == np.float32
            and planes.dtype == np.float32 and probs.flags.c_contiguous and planes.flags.c_contiguous):
        h, w = probs.shape[2], probs.shape[3]
        candidate = np.empty((h, w), dtype=np.float32)
        try:
            common.run_neural_ranges(
                threads, h,
                lambda rng: kernels.v1_weighted_luma_rows(probs, planes, candidate, rng[0], rng[1]),
                parallel=threads > 1 and probs.size >= 262144 and h >= 2)
            luma = candidate
        except common.StackMFFKernelUnavailable:
            del candidate
    if luma is not None:
        del probs, planes
    else:
        np.multiply(probs, planes, out=planes)
        del probs
        luma = planes.sum(axis=1)[0]
        del planes
        np.clip(luma, 0, 1, out=luma)
        luma *= 255.0
    fused = common.tensor_to_bgr(luma, frames, should_cancel, threads=threads)
    return common.finalize_fused_output(fused, frames)


def stackmff_impl(input_source, img_resize, model_path, use_gpu, should_cancel=None,
                  progress_callback=None, thread_count=None, resource_preference=RESOURCE_PREFERENCE_DEFAULT,
                  execution_plan=None, *, tile_plan=None):
    """Whole-stack fusion used by both the direct and tiled paths."""
    return common.run_whole_stack_fusion(
        input_source, img_resize, progress_callback, should_cancel, execution_plan, tile_plan,
        lambda frames: _fuse_tile(
            frames, model_path, use_gpu, should_cancel=should_cancel, execution_plan=execution_plan,
            thread_count=thread_count, resource_preference=resource_preference, tile_plan=tile_plan))
