"""Precision parity gate: OpenFocus A/B/C plus render settings, CPU vs accelerated.

The same deterministic synthetic stack is rendered twice - once with
``use_gpu=False`` (reference) and once with ``use_gpu=True`` (accelerated) - and
the two outputs must agree within the spec gates:

* 8-bit:  PSNR >= 60 dB, SSIM >= 0.9995, P99.9(|diff|) <= 1
* 16-bit: PSNR >= 68 dB, SSIM >= 0.9997, P99.9(|diff|) <= 4
* OpenFocus B: depth-map frame-index agreement >= 99.5%

The render settings are exercised as separate cases: exposure matching on,
``base_correct`` anchored to the first frame, output sharpening on, and all of
them together.  Metrics are computed with numpy only (a small Gaussian-window
SSIM helper), so the test adds no dependencies.

The accelerated cases skip cleanly (with a printed reason) when OpenCL is
unavailable, when the accelerated path falls back to the CPU, when OpenFocus B's
OpenCL kernels fail to compile, or when the machine cannot admit the stack.
"""
import numpy as np
import pytest

from core.multi_focus_fusion import MultiFocusFusion
from core.precision import BIT_EXACT, ENV_VAR, precision_mode, precision_scope
from tools.synthetic_benchmark import make_depth, make_stack, make_texture

ALGORITHMS = ("openfocus_a", "openfocus_b", "openfocus_c")
_HEIGHT, _WIDTH, _FRAMES = 257, 263, 4

_SETTINGS = (
    pytest.param({}, id="plain"),
    pytest.param({"exposure_match": True}, id="exposure-match"),
    pytest.param({"base_frame": "first"}, id="base-correct-first"),
    pytest.param({"sharpen_output": True}, id="sharpen-output"),
    pytest.param({"exposure_match": True, "base_frame": "first", "sharpen_output": True},
                 id="all-settings"),
)

_GATES = {
    np.uint8: dict(data_range=255.0, psnr=60.0, ssim=0.9995, p99_9=1.0),
    np.uint16: dict(data_range=65535.0, psnr=68.0, ssim=0.9997, p99_9=4.0),
}
_DEPTH_AGREEMENT_FLOOR = 0.995


def test_precision_defaults_to_bit_exact(monkeypatch):
    monkeypatch.delenv(ENV_VAR, raising=False)
    assert precision_mode() == BIT_EXACT


def _gpu_available() -> bool:
    from fusion_methods import _openfocus_gpu
    return bool(_openfocus_gpu.gpu_available())


def _stack(dtype) -> list[np.ndarray]:
    gt, depth = make_texture(_HEIGHT, _WIDTH), make_depth(_HEIGHT, _WIDTH)
    frames = make_stack(gt, depth, _FRAMES)
    # A deterministic per-frame brightness ramp gives exposure matching real work.
    frames = [np.clip(frame * (0.9 + 0.05 * index), 0, 255)
              for index, frame in enumerate(frames)]
    if dtype == np.uint16:
        return [(frame.astype(np.uint16) * 257) for frame in frames]
    return [frame.astype(np.uint8) for frame in frames]


def _to_16bit(image: np.ndarray) -> np.ndarray:
    """Express an OpenFocus output on the 16-bit scale.

    For 16-bit input the OpenFocus family returns float32 pixels on the 8-bit
    display scale (0..255), so one 16-bit step is ``257`` display units.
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


def _p99_9(reference: np.ndarray, accelerated: np.ndarray) -> float:
    difference = np.abs(reference - accelerated)
    if difference.ndim == 3:
        difference = difference.max(axis=2)
    return float(np.percentile(difference, 99.9))


def _depth_index_agreement(reference: np.ndarray, accelerated: np.ndarray) -> float:
    step = 65535 // max(1, _FRAMES - 1)
    ref_index = np.rint(reference.astype(np.float64) / step)
    acc_index = np.rint(accelerated.astype(np.float64) / step)
    return float(np.mean(ref_index == acc_index))


def _fuse(options: dict, frames, capture_depth: bool):
    from core.resource_policy import ResourceLimitError
    options = dict(options)
    sharpen_output = bool(options.pop("sharpen_output", False))
    fusion = MultiFocusFusion(sort_mode="off", tile_enabled=False, **options)
    depths: list[np.ndarray] = []
    kwargs = {"focus_callback": lambda depth, _maximum: depths.append(np.array(depth))} if capture_depth else {}
    if sharpen_output:
        kwargs["sharpen_output"] = True
    try:
        result = fusion.fuse([frame.copy() for frame in frames], **kwargs)
    except (ResourceLimitError, MemoryError) as exc:
        pytest.skip(f"not enough memory for this parity case: {exc}")
    return fusion, result, (depths[-1] if depths else None)


@pytest.mark.parametrize("settings", _SETTINGS)
@pytest.mark.parametrize("dtype", [np.uint8, np.uint16], ids=["8bit", "16bit"])
@pytest.mark.parametrize("algorithm", ALGORITHMS)
def test_openfocus_accelerated_matches_cpu(algorithm, dtype, settings):
    if not _gpu_available():
        pytest.skip("OpenCL GPU is unavailable")
    settings = dict(settings)
    frames = _stack(dtype)
    capture_depth = algorithm == "openfocus_b"

    with precision_scope(BIT_EXACT):
        _, reference, reference_depth = _fuse(
            {"algorithm": algorithm, "use_gpu": False, **settings}, frames, capture_depth)
        accelerated_fusion, accelerated, accelerated_depth = _fuse(
            {"algorithm": algorithm, "use_gpu": True, **settings}, frames, capture_depth)

    device = accelerated_fusion.get_info().get("device", "")
    if not device.startswith("OpenCL:"):
        if algorithm == "openfocus_b" and device.startswith("CPU +"):
            pytest.skip("OpenFocus B OpenCL kernels failed to compile; "
                        "the accelerated depth pass fell back to the CPU")
        pytest.skip(f"accelerated {algorithm} path fell back to {device or 'CPU'} "
                    "(OpenCL unavailable or out of resources)")

    assert reference.shape == accelerated.shape

    gates = _GATES[dtype]
    if dtype == np.uint8:
        ref, acc = reference.astype(np.float64), accelerated.astype(np.float64)
    else:
        ref, acc = _to_16bit(reference), _to_16bit(accelerated)

    psnr = _psnr(ref, acc, gates["data_range"])
    ssim = _ssim(ref, acc, gates["data_range"])
    p99_9 = _p99_9(ref, acc)
    assert psnr >= gates["psnr"], f"PSNR {psnr:.2f} dB below {gates['psnr']} dB"
    assert ssim >= gates["ssim"], f"SSIM {ssim:.6f} below {gates['ssim']}"
    assert p99_9 <= gates["p99_9"], f"P99.9(|diff|) {p99_9:.2f} above {gates['p99_9']:g}"

    if capture_depth:
        assert reference_depth is not None
        assert accelerated_depth is not None
        agreement = _depth_index_agreement(reference_depth, accelerated_depth)
        assert agreement >= _DEPTH_AGREEMENT_FLOOR, (
            f"depth index agreement {agreement:.4%} below {_DEPTH_AGREEMENT_FLOOR:.1%}")


def test_cpu_fuse_applies_sharpen_once():
    from utils.output_sharpen import sharpen_output

    frames = _stack(np.uint8)

    def run(sharpen):
        fusion = MultiFocusFusion(algorithm="openfocus_a", sort_mode="off", tile_enabled=False,
                                  use_gpu=False, base_frame="none")
        kwargs = {"sharpen_output": True, "sharpen_strength": 75} if sharpen else {}
        with precision_scope(BIT_EXACT):
            return fusion.fuse([frame.copy() for frame in frames], **kwargs)

    unsharpened = run(False)
    sharpened = run(True)
    expected = sharpen_output(np.array(unsharpened, copy=True), strength=75)
    np.testing.assert_array_equal(np.asarray(sharpened), np.asarray(expected))
