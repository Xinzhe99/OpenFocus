"""Fused exposure-in-warp and DCT-reduced scaled JPEG decode coverage."""
import cv2
import numpy as np
import pytest

from core import _lanczos_warp as lw
from core import image_loader as loader
from core.precision import precision_scope
from utils.image_utils import apply_exposure_gain

# Odd edges exercise the int() truncation both decode paths share for their
# target sizes, while the DCT pixels still differ slightly from area resize.
_W, _H = 1030, 1027


def _scene():
    """A smooth, low-frequency BGR scene: DCT reduction stays near area resize."""
    yy, xx = np.mgrid[0:_H, 0:_W].astype(np.float32)
    scene = np.zeros((_H, _W, 3), np.float32)
    for channel in range(3):
        scene[:, :, channel] = (127 + 90 * np.sin(xx * 0.011 + channel * 2.1) * np.cos(yy * 0.013 - channel)
                                + 30 * np.sin((xx + yy) * 0.005 + channel))
    return np.clip(scene, 0, 255).astype(np.uint8)


def _write_jpeg(path, image, quality=95):
    ok, encoded = cv2.imencode('.jpg', image, [cv2.IMWRITE_JPEG_QUALITY, quality])
    assert ok
    with open(path, 'wb') as stream:
        stream.write(encoded.tobytes())
    return str(path)


def _matrix(w, h):
    affine = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), 0.35, 1.002)
    affine[0, 2] += 2.25
    affine[1, 2] -= 1.5
    return np.vstack([affine, [0.0, 0.0, 1.0]])


def _mae(actual, reference):
    return float(np.abs(actual.astype(np.int32) - reference.astype(np.int32)).mean())


@pytest.fixture(scope='module')
def scene_jpegs(tmp_path_factory):
    """One Unicode-named color JPEG and one grayscale JPEG for the module."""
    directory = tmp_path_factory.mktemp('fused_warp_jpegs')
    scene = _scene()
    color = _write_jpeg(directory / '富士_テスト_画像.jpg', scene)
    gray = _write_jpeg(directory / 'gray_テスト.jpg', cv2.cvtColor(scene, cv2.COLOR_BGR2GRAY))
    return color, gray


@pytest.mark.parametrize('scale', [0.5, 0.25, 0.125])
def test_decode_image_dct_scaled_parity(scene_jpegs, scale):
    color, _gray = scene_jpegs
    full = loader.decode_image(color)
    with precision_scope('fast'):
        scaled = loader.decode_image(color, scale_factor=scale)
    target = (max(1, int(_W * scale)), max(1, int(_H * scale)))
    assert scaled.shape == (target[1], target[0], 3) and scaled.dtype == np.uint8
    assert _mae(scaled, cv2.resize(full, target, interpolation=cv2.INTER_AREA)) < 2.0


def test_decode_image_bit_exact_keeps_full_decode_path(scene_jpegs):
    color, _gray = scene_jpegs
    full = loader.decode_image(color)
    with precision_scope('bit-exact'):
        scaled = loader.decode_image(color, scale_factor=0.25)
    target = (int(_W * 0.25), int(_H * 0.25))
    assert scaled.shape == (target[1], target[0], 3)
    np.testing.assert_array_equal(scaled, cv2.resize(full, target, interpolation=cv2.INTER_AREA))


def test_decode_image_gate_cases_keep_the_legacy_path(tmp_path, scene_jpegs):
    color, _gray = scene_jpegs
    small = _write_jpeg(tmp_path / 'small.jpg', _scene()[:512, :512])
    full_small, full = loader.decode_image(small), loader.decode_image(color)
    with precision_scope('fast'):
        # Below the 1024 long-edge floor and above the half-scale ceiling the
        # full decode plus area resize stays byte-identical.
        assert np.array_equal(loader.decode_image(small, scale_factor=0.5),
                              cv2.resize(full_small, (256, 256), interpolation=cv2.INTER_AREA))
        assert np.array_equal(loader.decode_image(color, scale_factor=0.6),
                              cv2.resize(full, (int(_W * 0.6), int(_H * 0.6)), interpolation=cv2.INTER_AREA))


def test_decode_image_grayscale_jpeg(scene_jpegs):
    _color, gray_path = scene_jpegs
    full = loader.decode_image(gray_path, preserve_grayscale=True)
    assert full.ndim == 2
    with precision_scope('fast'):
        keep = loader.decode_image(gray_path, scale_factor=0.5, preserve_grayscale=True)
        color = loader.decode_image(gray_path, scale_factor=0.5)
    target = (int(_W * 0.5), int(_H * 0.5))
    assert keep.shape == (target[1], target[0]) and color.shape == (target[1], target[0], 3)
    reference = cv2.resize(full, target, interpolation=cv2.INTER_AREA)
    assert _mae(keep, reference) < 2.0
    assert _mae(color[:, :, 0], reference) < 2.0


def test_decode_image_oriented_jpeg_applies_orientation_once(tmp_path):
    from PIL import Image as PILImage

    path = str(tmp_path / 'oriented_テスト.jpg')
    exif = PILImage.Exif()
    exif[274] = 6  # rotate 90 degrees clockwise for display
    PILImage.fromarray(_scene()[:, :, ::-1]).save(path, quality=95, exif=exif)
    stored = cv2.imdecode(np.fromfile(path, dtype=np.uint8),
                          cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    assert stored.shape == (_H, _W, 3)
    assert loader.decode_image(path).shape == (_W, _H, 3)
    with precision_scope('fast'):
        scaled = loader.decode_image(path, scale_factor=0.5)
    with precision_scope('bit-exact'):
        legacy = loader.decode_image(path, scale_factor=0.5)
    # The reduced decode resizes the stored axes, then the turn happens once;
    # both precision modes truncate to the same target dimensions.
    assert scaled.shape == (int(_W * 0.5), int(_H * 0.5), 3)
    assert legacy.shape == (int(_W * 0.5), int(_H * 0.5), 3)
    target = (int(_W * 0.5), int(_H * 0.5))
    reference = loader._apply_orientation_value(
        cv2.resize(stored, (target[0], target[1]), interpolation=cv2.INTER_AREA), 6)
    assert _mae(scaled, reference) < 2.0


@pytest.mark.parametrize('denominator', [2, 4, 8])
def test_decode_jpeg_reduced_helper(scene_jpegs, denominator):
    color, gray = scene_jpegs
    reduced = loader.decode_jpeg_reduced(color, denominator)
    shape = ((_H + denominator - 1) // denominator, (_W + denominator - 1) // denominator)
    assert reduced is not None and reduced.dtype == np.uint8
    assert reduced.shape == shape + (3,)
    assert _mae(reduced, cv2.resize(loader.decode_image(color), shape[::-1],
                                    interpolation=cv2.INTER_AREA)) < 2.0
    gray_reduced = loader.decode_jpeg_reduced(gray, denominator, grayscale=True)
    assert gray_reduced is not None and gray_reduced.ndim == 2
    assert gray_reduced.shape == shape


def test_decode_jpeg_reduced_rejects_bad_denominator(scene_jpegs):
    with pytest.raises(ValueError):
        loader.decode_jpeg_reduced(scene_jpegs[0], 3)


def test_decode_jpeg_reduced_unicode_path_matches_ascii(scene_jpegs, tmp_path):
    color, _gray = scene_jpegs
    ascii_path = str(tmp_path / 'ascii_copy.jpg')
    with open(color, 'rb') as source, open(ascii_path, 'wb') as dest:
        dest.write(source.read())
    np.testing.assert_array_equal(loader.decode_jpeg_reduced(color, 4),
                                  loader.decode_jpeg_reduced(ascii_path, 4))


GAINS = (1.25, (1.1, 1.0, 0.9), (0.9, 1.0, 1.1))


@pytest.mark.parametrize('dtype', [np.uint8, np.uint16])
@pytest.mark.parametrize('gain', GAINS)
def test_warp_exposure_gain_matches_separate_pass(dtype, gain):
    rng = np.random.default_rng(7)
    src = rng.integers(0, np.iinfo(dtype).max + 1, (97, 83, 3), dtype=dtype)
    M, dsize, flags = _matrix(83, 97), (96, 101), cv2.INTER_LANCZOS4
    fused = lw.warp(src, M, dsize, flags, exposure_gain=gain)
    assert fused is not None and fused.dtype == dtype
    reference = apply_exposure_gain(
        cv2.warpPerspective(src, M, dsize, flags=flags, borderMode=cv2.BORDER_CONSTANT), gain)
    assert int(np.abs(fused.astype(np.int64) - reference.astype(np.int64)).max()) <= 1


@pytest.mark.parametrize('dtype', [np.uint8, np.uint16])
def test_warp_exposure_gain_threads_and_destination(dtype):
    rng = np.random.default_rng(8)
    src = rng.integers(0, np.iinfo(dtype).max + 1, (97, 83, 3), dtype=dtype)
    M, dsize, flags = _matrix(83, 97), (96, 101), cv2.INTER_LANCZOS4
    gain = (0.9, 1.0, 1.1)
    reference = apply_exposure_gain(
        cv2.warpPerspective(src, M, dsize, flags=flags, borderMode=cv2.BORDER_CONSTANT), gain)
    banded = lw.warp(src, M, dsize, flags, threads=2, exposure_gain=gain)
    assert banded is not None
    assert int(np.abs(banded.astype(np.int64) - reference.astype(np.int64)).max()) <= 1
    dest = np.empty((dsize[1], dsize[0], 3), dtype)
    assert lw.warp(src, M, dsize, flags, destination=dest, exposure_gain=1.25) is dest
    unit = apply_exposure_gain(cv2.warpPerspective(src, M, dsize, flags=flags,
                                                   borderMode=cv2.BORDER_CONSTANT), 1.25)
    assert int(np.abs(dest.astype(np.int64) - unit.astype(np.int64)).max()) <= 1


@pytest.mark.parametrize('dtype', [np.uint8, np.uint16])
def test_warp_unit_gain_leaves_the_untouched_path(dtype):
    rng = np.random.default_rng(9)
    src = rng.integers(0, np.iinfo(dtype).max + 1, (64, 64, 3), dtype=dtype)
    M, dsize, flags = _matrix(64, 64), (64, 64), cv2.INTER_LANCZOS4
    plain = lw.warp(src, M, dsize, flags)
    for gain in (1.0, (1.0, 1.0, 1.0)):
        unit = lw.warp(src, M, dsize, flags, exposure_gain=gain)
        assert (plain is None) == (unit is None)
        if plain is not None:
            np.testing.assert_array_equal(unit, plain)


@pytest.mark.parametrize('bad', [(1.0, 2.0), float('nan'), float('inf'), 'x', [1.0, 2.0, 3.0, 4.0]])
def test_warp_rejects_invalid_gain(bad):
    rng = np.random.default_rng(10)
    src = rng.integers(0, 256, (64, 64, 3), np.uint8)
    with pytest.raises(ValueError):
        lw.warp(src, _matrix(64, 64), (64, 64), cv2.INTER_LANCZOS4, exposure_gain=bad)


def test_warp_rejects_gain_layouts_it_cannot_apply():
    rng = np.random.default_rng(10)
    gray = rng.integers(0, 256, (64, 64), np.uint8)
    with pytest.raises(ValueError):
        lw.warp(gray, _matrix(64, 64), (64, 64), cv2.INTER_LANCZOS4, exposure_gain=(1.1, 1.0, 0.9))
    float16 = rng.integers(0, 256, (64, 64, 3), np.uint8).astype(np.float16)
    with pytest.raises(ValueError):
        lw.warp(float16, _matrix(64, 64), (64, 64), cv2.INTER_LANCZOS4, exposure_gain=1.25)
    # A scalar gain still works on a single-channel warp.
    assert lw.warp(gray, _matrix(64, 64), (64, 64), cv2.INTER_LANCZOS4, exposure_gain=1.25) is not None


@pytest.fixture
def warp_gpu(monkeypatch):
    """Admit a real OpenCL device with FP64, mirroring tests/test_perspective_gpu.py."""
    from core import _perspective_gpu as gpu

    if not gpu._cpu_contract() or cv2.ipp.useIPP_NotExact():
        pytest.skip('outside the audited OpenCV Windows warp path')
    cl = pytest.importorskip('pyopencl')
    from fusion_methods import _openfocus_gpu

    device = _openfocus_gpu._device(cl)
    if (device is None or not device.endian_little
            or 'cl_khr_fp64' not in device.extensions.split()
            or not device.double_fp_config & cl.device_fp_config.ROUND_TO_NEAREST
            or not _openfocus_gpu._free_vram(device)):
        pytest.skip('outside an admitted OpenCL GPU with FP64')
    from core import resource_policy

    monkeypatch.setattr(resource_policy, 'require_memory',
                        lambda required_bytes, *args, **kwargs: required_bytes)
    monkeypatch.setattr(gpu, '_MIN_PIXELS', 0)
    monkeypatch.setattr(gpu, '_program', None)
    return cl, device


@pytest.mark.parametrize('dtype', [np.uint8, np.uint16])
@pytest.mark.parametrize('gain', [1.25, (1.1, 1.0, 0.9)])
def test_gpu_fused_exposure_gain(warp_gpu, dtype, gain):
    from core import _perspective_gpu as gpu

    rng = np.random.default_rng(11)
    image = rng.integers(0, np.iinfo(dtype).max + 1, (257, 331, 3), dtype=dtype)
    M, dsize = _matrix(331, 257), (331, 257)
    backend = gpu.ExactPerspectiveGpu()
    try:
        result = backend.warp(image, M, dsize, None, exposure_gain=gain)
        assert result is not None and result.dtype == dtype
        reference = apply_exposure_gain(
            cv2.warpPerspective(image, M, dsize, flags=cv2.INTER_LANCZOS4,
                                borderMode=cv2.BORDER_CONSTANT), gain)
        assert int(np.abs(result.astype(np.int64) - reference.astype(np.int64)).max()) <= 1
    finally:
        backend.close()


def test_gpu_fused_exposure_gain_bgr_rev_and_unit(warp_gpu):
    from core import _perspective_gpu as gpu

    rng = np.random.default_rng(12)
    image = rng.integers(0, 256, (257, 331, 3), np.uint8)
    M, dsize = _matrix(331, 257), (331, 257)
    backend = gpu.ExactPerspectiveGpu()
    try:
        plain = backend.warp(image, M, dsize, None)
        reference = cv2.warpPerspective(image, M, dsize, flags=cv2.INTER_LANCZOS4,
                                        borderMode=cv2.BORDER_CONSTANT)
        assert plain is not None and np.array_equal(plain, reference)
        result = backend.warp(image, M, dsize, None, bgr_rev=True, exposure_gain=(1.1, 1.0, 0.9))
        logical = np.ascontiguousarray(image[..., ::-1])
        expected = apply_exposure_gain(
            cv2.warpPerspective(logical, M, dsize, flags=cv2.INTER_LANCZOS4,
                                borderMode=cv2.BORDER_CONSTANT), (1.1, 1.0, 0.9))
        assert result is not None
        assert int(np.abs(result.astype(np.int64) - expected.astype(np.int64)).max()) <= 1
    finally:
        backend.close()