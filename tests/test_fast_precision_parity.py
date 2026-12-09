"""Precision parity gate: OpenFocus C on the CPU reference vs the OpenCL path.

The same deterministic synthetic stack is rendered twice - once with
``use_gpu=False`` (reference) and once with ``use_gpu=True`` (accelerated) - and
the two outputs must agree to within a tight numerical tolerance.  Metrics are
computed with numpy only (a small Gaussian-window SSIM helper), so the test adds
no dependencies.  When no OpenCL device is present the accelerated case is
skipped cleanly.
"""
import numpy as np
import pytest

from core.multi_focus_fusion import MultiFocusFusion
from tools.synthetic_benchmark import make_depth, make_stack, make_texture

_CASE = dict(algorithm="openfocus_c", exposure_match=False, base_frame="none",
             sort_mode="off", tile_enabled=False)
_HEIGHT, _WIDTH, _FRAMES = 192, 256, 4
_SSIM_FLOOR = 0.9995


def _gpu_available() -> bool:
    from fusion_methods import _openfocus_gpu
    return bool(_openfocus_gpu.gpu_available())


def _stack(dtype) -> list[np.ndarray]:
    gt, depth = make_texture(_HEIGHT, _WIDTH), make_depth(_HEIGHT, _WIDTH)
    frames = make_stack(gt, depth, _FRAMES)
    if dtype == np.uint16:
        return [frame.astype(np.uint16) * 257 for frame in frames]
    return [frame.astype(np.uint8) for frame in frames]


def _to_16bit(image: np.ndarray) -> np.ndarray:
    """Express an OpenFocus output on the 16-bit scale.

    For 16-bit input OpenFocus C returns float32 pixels on the 8-bit display
    scale (0..255), so one 16-bit step is ``257`` display units.
    """
    values = image.astype(np.float64)
    if image.dtype != np.uint16 and np.issubdtype(image.dtype, np.floating):
        values = np.clip(values, 0.0, 255.0) * 257.0
    return values


def _psnr(reference: np.ndarray, accelerated: np.ndarray, data_range: float) -> float:
    mse = float(np.mean((reference - accelerated) ** 2))
    return 99.0 if mse <= 1e-12 else float(10.0 * np.log10(data_range ** 2 / mse))


def _gaussian_window(size: int = 11, sigma: float = 1.5) -> np.ndarray:
    coords = np.arange(size, dtype=np.float64) - (size - 1) / 2.0
    weights = np.exp(-(coords ** 2) / (2.0 * sigma ** 2))
    weights /= weights.sum()
    return np.outer(weights, weights)


def _filter_valid(image: np.ndarray, window: np.ndarray) -> np.ndarray:
    pad = window.shape[0] // 2
    padded = np.pad(image, pad, mode="reflect")
    view = np.lib.stride_tricks.sliding_window_view(padded, window.shape)
    return np.einsum("ijkl,kl->ij", view, window, optimize=True)


def _luma(image: np.ndarray) -> np.ndarray:
    values = image.astype(np.float64)
    if values.ndim == 3:
        values = values[..., :3] @ np.array([0.114, 0.587, 0.299])  # OpenCV BGR
    return values


def _ssim(reference: np.ndarray, accelerated: np.ndarray, data_range: float) -> float:
    x, y, window = _luma(reference), _luma(accelerated), _gaussian_window()
    mu_x, mu_y = _filter_valid(x, window), _filter_valid(y, window)
    var_x = _filter_valid(x * x, window) - mu_x ** 2
    var_y = _filter_valid(y * y, window) - mu_y ** 2
    covariance = _filter_valid(x * y, window) - mu_x * mu_y
    c1, c2 = (0.01 * data_range) ** 2, (0.03 * data_range) ** 2
    score = ((2 * mu_x * mu_y + c1) * (2 * covariance + c2)) / (
        (mu_x ** 2 + mu_y ** 2 + c1) * (var_x + var_y + c2))
    return float(score.mean())


def _within_lsb(reference: np.ndarray, accelerated: np.ndarray, tolerance: float) -> float:
    difference = np.abs(reference - accelerated)
    if difference.ndim == 3:
        difference = difference.max(axis=2)
    return float(np.mean(difference <= tolerance))


def _fuse(use_gpu: bool, frames):
    from core.resource_policy import ResourceLimitError
    fusion = MultiFocusFusion(use_gpu=use_gpu, **_CASE)
    try:
        return fusion, fusion.fuse([frame.copy() for frame in frames])
    except (ResourceLimitError, MemoryError) as exc:
        pytest.skip(f"not enough memory for OpenFocus C: {exc}")


@pytest.mark.parametrize("dtype", [np.uint8, np.uint16], ids=["8bit", "16bit"])
def test_openfocus_c_opencl_matches_cpu(dtype):
    if not _gpu_available():
        pytest.skip("OpenCL GPU is unavailable")
    frames = _stack(dtype)
    _, reference = _fuse(False, frames)
    accelerated_fusion, accelerated = _fuse(True, frames)
    device = accelerated_fusion.get_info().get("device", "")
    if not device.startswith("OpenCL:"):
        pytest.skip(f"accelerated OpenFocus C path fell back to {device or 'CPU'} "
                    "(OpenCL unavailable or out of resources)")
    assert reference.shape == accelerated.shape

    if dtype == np.uint8:
        ref, acc = reference.astype(np.float64), accelerated.astype(np.float64)
        data_range, tolerance, psnr_floor = 255.0, 1.0, 60.0
    else:
        ref, acc = _to_16bit(reference), _to_16bit(accelerated)
        data_range, tolerance, psnr_floor = 65535.0, 4.0, 68.0

    psnr, ssim, fraction = _psnr(ref, acc, data_range), _ssim(ref, acc, data_range), _within_lsb(ref, acc, tolerance)
    assert psnr >= psnr_floor, f"PSNR {psnr:.2f} dB below {psnr_floor} dB"
    assert ssim >= _SSIM_FLOOR, f"SSIM {ssim:.6f} below {_SSIM_FLOOR}"
    assert fraction >= 0.999, f"only {fraction:.4%} of pixels within {tolerance:g} LSB"
