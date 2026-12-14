"""Cross-algorithm fusion quality invariants uncovered by the fusion quality audit.

Every fusion pipeline (OpenFocus A/B/C, guided filter, GFG-FGF, DCT, DTCWT) is
checked for the invariants that the audit verified across CPU, the compiled
kernels, and OpenCL:

* constant-level fidelity, including the two documented systematic shifts:
  OpenFocus A exits through ``output_codes(..., e37=True)`` which subtracts one
  level from uint8 outputs, and DTCWT truncates (floors) its uint8 exit instead
  of rounding;
* the uint16 -> float32 [0, 255] output domain shared by every pipeline and the
  exact ``quantize_fuse_output`` round trip back to uint16;
* parameter effectivity for every declared parameter, including the
  intentionally inert ``smoothing`` slider of OpenFocus A (its UI hint states
  "this setting has no effect");
* dark-shadow fidelity on a synthetic bright-bokeh stress stack: hard-selection
  pipelines must not lift dark regions, blending pipelines stay bounded;
* CPU vs OpenCL parity (bit-exact for the OpenFocus family, tolerance-bounded
  for the float pipelines);
* odd dimensions, tiny stacks, grayscale, opaque BGRA, and exposure-gain
  invariants (identity at gain 1, clipping at the dtype limit, black stays
  black, content-driven equalization is proportional to the mean ratio).
"""
from __future__ import annotations

import os

import numpy as np
import pytest

cv2 = pytest.importorskip('cv2')

from core.multi_focus_fusion import MultiFocusFusion  # noqa: E402

ALGORITHMS = ('openfocus_a', 'openfocus_b', 'openfocus_c', 'guided_filter',
              'gfgfgf', 'dct', 'dtcwt')
# Pipelines whose exit quantization is documented to shift or truncate levels.
LOSSY_EXIT = {'openfocus_a', 'dtcwt'}
HARD_SELECTION = ('openfocus_c', 'gfgfgf', 'dct')
BLENDING = ('openfocus_a', 'openfocus_b', 'guided_filter', 'dtcwt')

DARK = np.array([28.0, 32.0, 38.0])
BRIGHT = np.array([215.0, 170.0, 45.0])
BOKEH = np.array([140.0, 110.0, 70.0])


def _fuse(algorithm, frames, *, use_gpu=False, exposure_match=False, **parameters):
    fusion = MultiFocusFusion(algorithm, use_gpu=use_gpu, exposure_match=exposure_match,
                              base_frame='none', sort_mode='asc',
                              fusion_parameters=parameters or None)
    return np.asarray(fusion.fuse([frame.copy() for frame in frames]))


def _noisy_stack(count, height, width, dtype, seed):
    rng = np.random.default_rng(seed)
    maximum = np.iinfo(dtype).max
    scale = maximum / 255.0 if dtype == np.uint16 else 1.0
    base = rng.integers(20, 220, (height, width, 3)).astype(np.float64) * scale
    frames = []
    for index in range(count):
        frame = base + rng.normal(0, 8.0 * scale, base.shape) * (0.5 + index / max(1, count))
        frames.append(np.clip(np.rint(frame), 0, maximum).astype(dtype))
    return frames


def _stress_stack(count=25, height=96, width=96, dtype=np.uint8, seed=7):
    """Left half: dark textured membrane under bright defocused bokeh patches.

    Right half: bright high-contrast subject. Membrane texture is sharpest in
    frames 18..22, the ridged subject in frames 5..9, bokeh covers the left
    half in frames 3..11 with shot noise sigma = 0.25 * sqrt(I).
    """
    rng = np.random.default_rng(seed)
    scale = 257.0 if dtype == np.uint16 else 1.0
    split = width // 2
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float64)
    texture = 5.0 * np.sin(2 * np.pi * xx / 3.0) * np.cos(2 * np.pi * yy / 3.0)
    texture_soft = cv2.GaussianBlur(texture, (0, 0), 2.0)
    ridge = 40.0 * np.sin(2 * np.pi * xx / 4.3)
    ridge_soft = cv2.GaussianBlur(ridge, (0, 0), 2.5)
    blob = rng.normal(0, 1, (height // 8 + 1, width // 8 + 1))
    blob = cv2.resize(blob, (width, height), interpolation=cv2.INTER_CUBIC)
    blob = (blob - blob.min()) / max(1e-9, blob.max() - blob.min())
    blob = cv2.GaussianBlur(blob, (0, 0), 5.0)
    left = np.zeros((height, width))
    left[:, :split] = 1.0
    left = cv2.GaussianBlur(left, (0, 0), 3.0)[..., None]
    bokeh_layer = np.stack([BOKEH[c] * (0.55 + 0.45 * blob) for c in range(3)], axis=-1)
    frames = []
    for index in range(count):
        sharp_membrane = 18 <= index <= 22
        sharp_subject = 5 <= index <= 9
        texture_mix = texture if sharp_membrane else texture_soft
        ridge_mix = ridge if sharp_subject else ridge_soft
        image = np.concatenate([
            (DARK + texture_mix[..., None])[:, :split],
            (BRIGHT + ridge_mix[..., None])[:, split:],
        ], axis=1)
        if 3 <= index <= 11:
            image = image * (1 - 0.9 * left) + bokeh_layer * (0.9 * left)
        image = np.clip(image, 0, 255)
        image = np.clip(image + rng.normal(0, 0.25, image.shape) * np.sqrt(np.maximum(image, 0)), 0, 255)
        frames.append(np.clip(np.rint(image * scale), 0, np.iinfo(dtype).max).astype(dtype))
    return frames


def _region_means(image, width, dtype):
    values = np.asarray(image, dtype=np.float64)
    split = width // 2
    channels = values.shape[2] if values.ndim == 3 else 1
    dark = values[8:-8, 8:split - 8].reshape(-1, channels).mean(axis=0)
    bright = values[8:-8, split + 8:-8].reshape(-1, channels).mean(axis=0)
    return np.asarray(dark)[:3], np.asarray(bright)[:3]


def _opencl_available():
    try:
        from fusion_methods import _openfocus_gpu
        return bool(_openfocus_gpu.gpu_available())
    except Exception:
        return False


_OPENCL_MARK = pytest.mark.skipif(not _opencl_available(), reason='No OpenCL GPU available')


# ---------------------------------------------------------------- constants


@pytest.mark.parametrize('algorithm', ALGORITHMS)
def test_constant_stack_preserves_levels(algorithm):
    color = (10, 20, 30)
    frames = [np.full((32, 32, 3), color, np.uint8) for _ in range(3)]
    out = _fuse(algorithm, frames)
    assert out.dtype == np.uint8 and out.shape == (32, 32, 3)
    center = out[16, 16].astype(np.int64)
    if algorithm in LOSSY_EXIT:
        # OpenFocus A applies the E-37 one-level shift on uint8 exits and DTCWT
        # truncates its reconstruction; both stay within one level of source.
        assert np.all(np.abs(center - np.array(color)) <= 1)
    else:
        assert np.array_equal(center, np.array(color))
    bright_frames = [np.full((32, 32, 3), (240, 245, 250), np.uint8) for _ in range(3)]
    out_bright = _fuse(algorithm, bright_frames)
    center_bright = out_bright[16, 16].astype(np.int64)
    bound = 1 if algorithm in LOSSY_EXIT else 0
    assert np.all(np.abs(center_bright - np.array([240, 245, 250])) <= bound)


@pytest.mark.parametrize('algorithm', ALGORITHMS)
def test_uint16_domain_and_quantize_roundtrip(algorithm):
    from utils.image_utils import quantize_fuse_output

    color = (2560, 5120, 7680)  # (10, 20, 30) * 256
    frames = [np.full((32, 32, 3), color, np.uint16) for _ in range(3)]
    out = _fuse(algorithm, frames)
    # Every pipeline emits float32 in the shared [0, 255] domain for uint16 stacks.
    assert out.dtype == np.float32
    center = out[16, 16]
    np.testing.assert_allclose(center, np.array(color) / 257.0, atol=0.02)
    quantized = quantize_fuse_output(out, True)
    assert quantized.dtype == np.uint16
    assert np.array_equal(quantized[16, 16], np.array(color, np.uint16))


# ---------------------------------------------------------------- parameters


def test_openfocus_a_smoothing_slider_is_inert():
    # Declared for openfocus_a but intentionally unused by its kernels; the UI
    # hint (label_of_smoothing_a_hint) documents "this setting has no effect".
    frames = _noisy_stack(6, 64, 64, np.uint8, 17)
    low = _fuse('openfocus_a', frames, smoothing=0.0)
    high = _fuse('openfocus_a', frames, smoothing=8.0)
    assert np.array_equal(low, high)


@pytest.mark.parametrize('algorithm,param,low,high', [
    ('openfocus_a', 'radius', 2, 20),
    ('openfocus_b', 'radius', 2, 20),
    ('openfocus_b', 'smoothing', 0.0, 34.0),
    ('openfocus_b', 'feather', 0, 10),
    ('openfocus_c', 'smoothing', 0.0, 14.0),
    ('guided_filter', 'kernel_size', 3, 51),
    ('gfgfgf', 'kernel_size', 1, 51),
    ('dct', 'kernel_size', 1, 51),
    ('dtcwt', 'N', 1, 6),
])
def test_declared_parameters_change_output(algorithm, param, low, high):
    # Structured stack: GFG/DCT knobs act on smooth-region decision fallbacks
    # that pure noise never triggers.
    frames = _stress_stack(count=8, height=96, width=96, seed=5)
    first = _fuse(algorithm, frames, **{param: low})
    second = _fuse(algorithm, frames, **{param: high})
    assert first.shape == second.shape
    assert not np.array_equal(first, second), f'{algorithm}:{param} had no effect'


# ---------------------------------------------------------------- stress stack


@pytest.mark.parametrize('algorithm', HARD_SELECTION)
def test_hard_selection_keeps_dark_shadows(algorithm):
    width = 96
    frames = _stress_stack(count=25, height=96, width=width)
    out = _fuse(algorithm, frames)
    dark, bright = _region_means(out, width, np.uint8)
    assert np.all(np.abs(dark - DARK) <= 2.0), f'{algorithm} lifted dark shadows: {dark}'
    assert np.all(np.abs(bright - BRIGHT) <= 4.0), f'{algorithm} shifted the bright subject: {bright}'


@pytest.mark.parametrize('algorithm', BLENDING)
def test_blending_dark_lift_stays_bounded(algorithm):
    # Blending pipelines replace low-detail pixels with a weighted average of
    # collected frames, so dark regions next to bright bokeh rise toward the
    # bokeh brightness. The audit measured at most ~+33 levels (DTCWT, 160x160,
    # N=30, bright bokeh); these bounds catch unbounded regressions.
    width = 96
    frames = _stress_stack(count=25, height=96, width=width)
    out = _fuse(algorithm, frames)
    dark, bright = _region_means(out, width, np.uint8)
    lift = dark - DARK
    assert np.all(lift <= 40.0), f'{algorithm} unbounded dark lift: {dark}'
    assert float(dark[0] - dark[2]) <= float(DARK[0] - DARK[2]) + 25.0, \
        f'{algorithm} cyan cast in dark shadows: {dark}'
    assert np.all(np.abs(bright - BRIGHT) <= 6.0), f'{algorithm} shifted the bright subject: {bright}'


# ---------------------------------------------------------------- parity


@pytest.fixture(scope='module')
def parity_stack():
    return _noisy_stack(5, 96, 96, np.uint8, 31)


@_OPENCL_MARK
@pytest.mark.parametrize('algorithm', ALGORITHMS)
def test_cpu_gpu_parity_uint8(algorithm, parity_stack, monkeypatch):
    from fusion_methods import _openfocus_gpu
    monkeypatch.setattr(_openfocus_gpu, '_free_vram',
                        lambda device: (int(device.global_mem_size),) * 2)
    cpu = _fuse(algorithm, parity_stack)
    gpu = _fuse(algorithm, parity_stack, use_gpu=True)
    assert gpu.shape == cpu.shape and gpu.dtype == cpu.dtype
    diff = np.abs(gpu.astype(np.int64) - cpu.astype(np.int64))
    if algorithm in ('openfocus_a', 'openfocus_b', 'openfocus_c', 'dct'):
        assert diff.max() == 0, f'{algorithm} CPU/OpenCL divergence: max {diff.max()}'
    else:
        # Float reconstruction pipelines may differ by one LSB at decision ties.
        assert diff.max() <= 2, f'{algorithm} CPU/OpenCL divergence: max {diff.max()}'


@pytest.mark.parametrize('algorithm', ('openfocus_a', 'openfocus_b', 'openfocus_c'))
def test_cpu_gpu_parity_uint16_and_gray(algorithm):
    if not _opencl_available():
        pytest.skip('No OpenCL GPU available')
    from fusion_methods import _openfocus_gpu
    stack16 = [frame.astype(np.uint16) * 257 for frame in _noisy_stack(4, 64, 64, np.uint8, 41)]
    cpu16, gpu16 = _fuse(algorithm, stack16), _fuse(algorithm, stack16, use_gpu=True)
    assert np.array_equal(cpu16, gpu16), f'{algorithm} uint16 CPU/OpenCL divergence'
    gray = [frame[:, :, 0] for frame in _noisy_stack(4, 64, 64, np.uint8, 43)]
    cpu_gray = _fuse(algorithm, gray)
    gpu_gray = _fuse(algorithm, gray, use_gpu=True)
    assert cpu_gray.ndim == 2 and np.array_equal(cpu_gray, gpu_gray), \
        f'{algorithm} grayscale CPU/OpenCL divergence'


# ---------------------------------------------------------------- shapes


@pytest.mark.parametrize('algorithm', ALGORITHMS)
@pytest.mark.parametrize('shape', [(127, 131), (65, 97), (33, 33)])
def test_odd_dimensions_are_stable(algorithm, shape):
    rng = np.random.default_rng(2)
    frames = [rng.integers(0, 256, (shape[0], shape[1], 3)).astype(np.uint8) for _ in range(4)]
    out = _fuse(algorithm, frames)
    assert out.shape == (shape[0], shape[1], 3)
    assert out.dtype == np.uint8
    assert np.isfinite(out.astype(np.float64)).all()


@pytest.mark.parametrize('algorithm', ALGORITHMS)
@pytest.mark.parametrize('count', [2, 3])
def test_tiny_stacks_are_stable(algorithm, count):
    frames = _noisy_stack(count, 48, 48, np.uint8, 51)
    out = _fuse(algorithm, frames)
    assert out.shape == (48, 48, 3) and out.dtype == np.uint8
    assert np.isfinite(out.astype(np.float64)).all()


@pytest.mark.parametrize('algorithm', ALGORITHMS)
def test_grayscale_input_shape_contract(algorithm):
    frames = [frame[:, :, 1] for frame in _noisy_stack(4, 48, 48, np.uint8, 53)]
    out = _fuse(algorithm, frames)
    assert out.dtype == np.uint8
    assert np.isfinite(out.astype(np.float64)).all()
    if algorithm in ('openfocus_a', 'openfocus_b', 'openfocus_c'):
        assert out.ndim == 2
    else:
        # These algorithms are registered promotes_color: gray stacks exit as
        # three identical channels.
        assert out.ndim == 3 and out.shape[2] == 3
        np.testing.assert_array_equal(out[:, :, 0], out[:, :, 1])
        np.testing.assert_array_equal(out[:, :, 1], out[:, :, 2])


@pytest.mark.parametrize('algorithm', ('openfocus_a', 'dct', 'guided_filter'))
def test_opaque_bgra_drops_alpha(algorithm):
    rng = np.random.default_rng(4)
    frames = [np.dstack([rng.integers(0, 256, (48, 48, 3)).astype(np.uint8),
                         np.full((48, 48), 255, np.uint8)]) for _ in range(4)]
    out = _fuse(algorithm, frames)
    assert out.shape == (48, 48, 3)
    assert np.isfinite(out.astype(np.float64)).all()


# ---------------------------------------------------------------- exposure


def test_exposure_gain_identity_and_clipping():
    from utils.image_utils import _exposure_lut, apply_exposure_gain

    frame = np.full((16, 16, 3), 120, np.uint8)
    assert np.array_equal(apply_exposure_gain(frame, 1.0), frame)
    lut = _exposure_lut(2.0, np.uint8, 255.0)
    assert int(lut[200]) == 255 and int(lut[255]) == 255
    half = _exposure_lut(0.5, np.uint8, 255.0)
    assert int(half[0]) == 0  # the LUT floors; documented truncation bias
    boosted = apply_exposure_gain(np.zeros((8, 8, 3), np.uint8), 3.0)
    assert int(boosted.max()) == 0  # multiplicative gain never lifts black
    clipped = apply_exposure_gain(np.full((8, 8, 3), 220, np.uint8), (1.3, 1.15, 1.05))
    assert clipped.dtype == np.uint8
    assert int(clipped[0, 0, 0]) == 255  # per-channel highlights clip, never wrap


def test_exposure_equalization_tracks_mean_ratio():
    # Constant camera exposure, but a bright bokeh patch enters and leaves the
    # scene: the mean-based matcher equalizes scene content, not exposure.
    # Frames equal to the reference keep gain ~1; brighter frames are scaled
    # down proportionally to their mean. This documents the measured behavior.
    height, width = 64, 96
    rng = np.random.default_rng(21)
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float64)
    texture = 5.0 * np.sin(2 * np.pi * xx / 3.0)
    dark_layer = np.stack([25 + texture, 30 + texture, 35 + texture], axis=-1)
    blob = cv2.resize(rng.normal(0, 1, (9, 13)), (width, height), interpolation=cv2.INTER_CUBIC)
    bokeh_layer = np.stack([90 + 40 * blob, 82 + 40 * blob, 60 + 40 * blob], axis=-1)
    frames, means = [], []
    for index in range(16):
        image = dark_layer if not 8 <= index < 12 else dark_layer * 0.2 + bokeh_layer * 0.8
        image = np.clip(np.rint(image), 0, 255).astype(np.uint8)
        frames.append(image)
        means.append(float(image.astype(np.float64).mean()))
    fusion = MultiFocusFusion('openfocus_a', use_gpu=False, exposure_match=True)
    gains = fusion._exposure_gains_for_source(frames)
    reference = means[0]
    for gain, mean in zip(gains, means):
        if mean > reference:
            # Brighter-than-reference frames are scaled down by the mean ratio.
            assert gain == pytest.approx(reference / mean, rel=0.02)
        else:
            assert gain == pytest.approx(1.0, abs=0.01)
    rgb_gains = MultiFocusFusion('openfocus_a', use_gpu=False, exposure_match=True,
                                 exposure_match_rgb=True)._exposure_gains_for_source(frames)
    assert isinstance(rgb_gains[9], tuple) and len(rgb_gains[9]) == 3


def test_exposure_match_does_not_produce_nan():
    frames = _stress_stack(count=8, height=64, width=64)
    out = _fuse('openfocus_b', frames, exposure_match=True)
    assert np.isfinite(out.astype(np.float64)).all()
    assert out.dtype == np.uint8


# ---------------------------------------------------------------- neural smoke


def test_stackmff_v3_mode_parameter_is_effective():
    pytest.importorskip('onnxruntime')
    weights = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                           'weights', 'stackmff_v3_final.onnx')
    if not os.path.isfile(weights):
        pytest.skip('StackMFF V3 weights are not installed')
    frames = _noisy_stack(4, 32, 32, np.uint8, 61)
    soft = _fuse('stackmffv3', frames, mode='soft')
    hard = _fuse('stackmffv3', frames, mode='hard')
    assert soft.dtype == np.uint8 and hard.dtype == np.uint8
    assert np.isfinite(soft.astype(np.float64)).all()
    assert not np.array_equal(soft, hard)