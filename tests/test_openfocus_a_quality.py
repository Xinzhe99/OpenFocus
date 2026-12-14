"""Quality regressions for the Weber-normalized OpenFocus A response.

Covers the dark-shadow/bright-bokeh blotch fix, the real spatial smoothing,
CPU/OpenCL parity across pixel formats, and exact constant-image identity.
"""
import numpy as np
import pytest

from fusion_methods.openfocus_a import openfocus_a_impl
from utils.image_utils import quantize_fuse_output


def _gpu_available():
    from fusion_methods import _openfocus_gpu
    return _openfocus_gpu.gpu_available()


@pytest.fixture(params=[False, True])
def use_gpu(request):
    if request.param and not _gpu_available():
        pytest.skip('No OpenCL GPU is available')
    return request.param


def _fuse(frames, use_gpu, **kwargs):
    if use_gpu and not _gpu_available():
        pytest.skip('No OpenCL GPU is available')
    devices = []
    out = openfocus_a_impl(frames, thread_count=1, use_gpu=use_gpu,
                           device_callback=devices.append, **kwargs)
    if use_gpu:
        assert devices[0].startswith('OpenCL: '), 'OpenFocus A silently fell back to CPU'
    return out


def _box_mask(size, r0, r1, c0, c1, ramp=8):
    """Cosine-feathered 0..1 mask over a box so region edges stay smooth."""
    axes = []
    for lo, hi in ((r0, r1), (c0, c1)):
        coordinate = np.arange(size)
        edge = np.clip(np.minimum(coordinate - lo + ramp, hi - 1 - coordinate + ramp) / ramp, 0.0, 1.0)
        axes.append(0.5 - 0.5 * np.cos(np.pi * edge))
    return axes[0][:, None] * axes[1][None, :]


@pytest.mark.parametrize('dtype', [np.uint8, np.uint16])
def test_bright_bokeh_does_not_blotch_dark_shadows(dtype, use_gpu):
    """Out-of-focus bright bokeh must not outvote a sharp dark subject.

    Photon shot noise scales with sqrt(intensity): across the whole pyramid,
    noisy bright frames accumulate a larger unnormalized Burt response than a
    low-contrast dark subject, so winner-take-all fills dark shadows with milky
    bokeh averages. The Weber-normalized response keeps the dark subject in
    charge and the bright texture sharp.
    """
    rng = np.random.default_rng(411)
    scale = 257 if dtype == np.uint16 else 1
    size = 192
    base = 30.0
    parity = np.indices((size, size)).sum(axis=0) % 2
    shadow_mask = _box_mask(size, 8, 112, 8, 112, ramp=36)
    bright_mask = _box_mask(size, 128, 184, 128, 184, ramp=20)
    dark_texture = base - 4.0 + 8.0 * parity
    bright_texture = 120.0 + 60.0 * parity

    sharp_shadow = base + shadow_mask * (dark_texture - base)
    # Out-of-focus bokeh: a smooth bright plateau over the shadow plus heavy
    # shot noise, so its only response is noise-scale detail.
    bokeh_shadow = base + shadow_mask * 160.0
    sharp_texture = base + bright_mask * (bright_texture - base)

    frames = []
    for index in range(6):
        sharp_dark = index < 2
        sigma = 2.0 if sharp_dark else 6.0
        shadow = sharp_shadow if sharp_dark else bokeh_shadow
        frame = shadow + bright_mask * (bright_texture - base)
        frame = frame + rng.normal(0.0, sigma, (size, size))
        frames.append(np.clip(frame * scale, 0, np.iinfo(dtype).max).astype(dtype))

    out = _fuse(frames, use_gpu).astype(np.float64)
    shadow_out = out[48:72, 48:72]
    texture_out = out[150:162, 150:162]
    assert np.mean(np.abs(shadow_out - sharp_shadow[48:72, 48:72])) < 5.0
    assert float(shadow_out.mean()) < 80.0, 'dark shadows filled with bright bokeh'
    assert np.mean(np.abs(texture_out - sharp_texture[150:162, 150:162])) < 5.0


@pytest.mark.parametrize('use_gpu', [False, True])
def test_blend_smoothing_widens_the_selected_sharp_region(use_gpu):
    """blend_smoothing must spatially smooth the response, not be a no-op.

    Frame 1 carries a fine checkerboard patch; only the patch has response.
    Unsmoothed, exactly the patch prefers frame 1 and everything else ties.
    With smoothing, frame 1's response bleeds one box radius outward and the
    ring around the patch follows frame 1 instead of the tie average.
    """
    size = 64
    frame0 = np.full((size, size, 3), 100, np.uint8)
    frame1 = np.full((size, size, 3), 120, np.uint8)
    yy, xx = np.mgrid[0:size, 0:size]
    frame1[24:40, 24:40] = np.where((yy + xx) % 2, 145, 95)[24:40, 24:40][:, :, None]

    inside = np.zeros((size, size), bool)
    inside[24:40, 24:40] = True
    ring = np.zeros((size, size), bool)
    ring[16:48, 16:48] = True
    ring &= ~inside

    sharp = _fuse([frame0, frame1], use_gpu, blend_smoothing=0.0)
    smooth = _fuse([frame0, frame1], use_gpu, blend_smoothing=4.0)

    np.testing.assert_array_equal(sharp[inside], frame1[inside])
    np.testing.assert_array_equal(sharp[ring], 110)
    assert np.abs(smooth[ring].astype(np.int64) - 120).max() <= 1
    assert not np.array_equal(sharp, smooth)


@pytest.mark.parametrize('dtype', [np.uint8, np.uint16])
@pytest.mark.parametrize('shape', [(65, 67), (128, 128), (65, 67, 3), (128, 128, 3), (65, 67, 4)])
@pytest.mark.parametrize('smoothing', [0.0, 4.0])
def test_cpu_gpu_parity_across_formats(dtype, shape, smoothing):
    if not _gpu_available():
        pytest.skip('No OpenCL GPU is available')
    rng = np.random.default_rng(900 + len(shape) + int(smoothing) + (0 if dtype == np.uint8 else 7))
    frames = [rng.integers(0, np.iinfo(dtype).max + 1, shape, dtype=dtype) for _ in range(4)]
    cpu = openfocus_a_impl(frames, thread_count=1, use_gpu=False, blend_smoothing=smoothing)
    gpu = _fuse(frames, True, blend_smoothing=smoothing)
    assert gpu.dtype == cpu.dtype
    diff = np.abs(gpu.astype(np.float64) - cpu.astype(np.float64))
    assert diff.max() <= 1.5
    assert diff.mean() < 0.3


@pytest.mark.parametrize('use_gpu', [False, True])
def test_constant_uint8_image_is_preserved_exactly(use_gpu):
    frame = np.zeros((24, 32, 3), np.uint8)
    frame[..., 0], frame[..., 1], frame[..., 2] = 100, 120, 140
    out = _fuse([frame, frame.copy(), frame.copy()], use_gpu)
    assert out.dtype == np.uint8
    np.testing.assert_array_equal(out, frame)


def test_constant_uint16_image_is_preserved_exactly():
    frame = np.zeros((24, 32, 3), np.uint16)
    frame[..., 0], frame[..., 1], frame[..., 2] = 100 * 257, 120 * 257, 140 * 257
    out = openfocus_a_impl([frame, frame.copy(), frame.copy()], thread_count=1, use_gpu=False)
    np.testing.assert_array_equal(quantize_fuse_output(out, True), frame)