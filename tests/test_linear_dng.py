"""Behavioral tests for camera-linear decoding and DNG interchange."""

import os
from pathlib import Path
import struct
import time
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
import rawpy
import tifffile

from utils import linear_dng


@pytest.fixture
def camera_metadata():
    return linear_dng.LinearDNGMetadata(
        ((0.8293, -0.1611, -0.1132),
         (-0.4759, 1.2711, 0.2275),
         (-0.1013, 0.2415, 0.5509)),
        (1024 / 1853, 1.0, 1024 / 1667),
        "Example", "Example Camera")


def test_linear_raw_decode_preserves_unbalanced_color_and_scales(tmp_path, camera_metadata):
    y, x = np.indices((128, 128))
    source = np.stack((2000 + x * 40, 5000 + y * 40,
                       10000 + (x + y) * 30), axis=2).astype(np.uint16)
    path = tmp_path / 'camera.dng'
    linear_dng.write_linear_dng(path, source, camera_metadata)
    admissions = []
    image, metadata = linear_dng.load_linear_raw(
        path, 0.5, before_decode=lambda width, height: admissions.append((width, height)))

    expected = np.rint(source.reshape(64, 2, 64, 2, 3).mean(axis=(1, 3)))
    assert image.shape == (64, 64, 3)
    assert image.dtype == np.uint16 and image.flags.c_contiguous
    np.testing.assert_allclose(image[2:-2, 2:-2], expected[2:-2, 2:-2], atol=4)
    np.testing.assert_allclose(metadata.color_matrix, camera_metadata.color_matrix, atol=1e-5)
    np.testing.assert_allclose(metadata.as_shot_neutral, camera_metadata.as_shot_neutral, rtol=1e-4)
    assert (metadata.camera_make, metadata.camera_model) == ('Example', 'Example Camera')
    assert len(admissions) == 1 and admissions[0][0] * admissions[0][1] >= 128 * 128


@pytest.mark.parametrize('orientation', [1, 6, 8])
def test_raw_develop_patch_matches_full_oriented_linear_develop(tmp_path, camera_metadata, orientation):
    from core.raw_develop import RawDevelopSettings, render_raw_develop_region
    from core.source_frames import scan_source

    y, x = np.indices((405, 517))
    source = np.stack((x * 17, y * 42, 8000 + x * 12 + y * 39), axis=2).astype(np.uint16)
    path = tmp_path / 'odd.dng'
    linear_dng.write_linear_dng(path, source, camera_metadata)
    if orientation != 1:
        with tifffile.TiffFile(path, mode='r+') as tif:
            tif.pages[0].tags[274].overwrite(orientation)
    frame = scan_source(path, scale=0.5, linear=True, header_only=True)[0]
    settings = RawDevelopSettings(wb_mode='custom', wb_temp_shift=0.31, exposure_ev=0.42)
    linear, profile = linear_dng.load_linear_raw(path, develop_settings=settings)
    turns = {1: 0, 6: -1, 8: 1}[orientation]
    np.testing.assert_array_equal(linear, np.rot90(source, turns))
    full = linear_dng.develop_linear(linear, profile, develop_settings=settings)

    fallbacks = []
    patch, origin, shape = render_raw_develop_region(
        path, settings, size=(320, 273), position=(1, 0.5), linear_frame=frame,
        on_full_decode=lambda: fallbacks.append(True),
    )
    h, w = full.shape[:2]
    left, top = w - 320, round((h - 273) / 2)
    assert origin == (left, top)
    assert shape == (w, h)
    assert bool(fallbacks) == (orientation != 1)
    assert patch.flags.owndata
    np.testing.assert_array_equal(patch, full[top:top + 273, left:])


def test_raw_develop_patch_matches_full_linear_dng_fallback(tmp_path, monkeypatch, camera_metadata):
    from core import raw_develop
    from core.image_loader import decode_image

    source = np.arange(71 * 89 * 3, dtype=np.uint16).reshape(71, 89, 3)
    path = tmp_path / 'fallback.dng'
    linear_dng.write_linear_dng(path, source, camera_metadata)

    def reject_raw(*_args, **_kwargs):
        raise rawpy.LibRawFileUnsupportedError('unsupported fixture')

    monkeypatch.setattr(raw_develop, 'open_raw_with_dng_fallback', reject_raw)
    settings = raw_develop.RawDevelopSettings(exposure_ev=0.6)
    full = decode_image(str(path), raw_develop_settings=settings)
    patch, origin, full_size = raw_develop.render_raw_develop_region(
        path, settings, size=(29, 27), position=(1, 1),
    )
    assert origin == (60, 44) and full_size == (89, 71)
    np.testing.assert_array_equal(patch, full[44:, 60:])


@pytest.mark.parametrize('flip, expected', [(0, (21, 22)), (6, (22, 21))])
def test_scaled_bayer_admits_before_unpack_and_preserves_oriented_size(
        tmp_path, monkeypatch, camera_metadata, flip, expected):
    from types import SimpleNamespace

    path = tmp_path / 'sensor.raf'
    path.write_bytes(b'RAW')
    events = []

    class Sensor:
        sizes = SimpleNamespace(raw_width=104, raw_height=98, width=104, height=98,
                                pixel_aspect=1.0, flip=flip)
        raw_type = rawpy.RawType.Flat
        raw_pattern = np.array([[0, 1], [3, 2]], np.uint8)
        num_colors = 3
        rgb_xyz_matrix = np.asarray(camera_metadata.color_matrix)
        camera_whitebalance = [2, 1, 2, 1]
        black_level_per_channel = [100, 100, 100, 100]
        white_level = 1100

        def __enter__(self): return self
        def __exit__(self, *_args): pass
        def open_file(self, _path): events.append('open')
        def unpack(self):
            assert events == ['open', 'admit']
            events.append('unpack')
        def postprocess(self, **kwargs):
            assert kwargs['half_size']
            assert kwargs['no_auto_scale'] and kwargs['output_color'] == rawpy.ColorSpace.raw
            shape = (52, 49, 3) if flip else (49, 52, 3)
            return np.full(shape, 500, np.uint16)

    monkeypatch.setattr(rawpy, 'RawPy', Sensor)
    monkeypatch.setattr(linear_dng, '_camera_identity', lambda *_args: ('Example', 'Camera'))
    def admit(amount):
        if events == ['open']:
            assert amount == 104 * 98 * 8
            events.append('admit')
        elif events == ['open', 'admit', 'unpack']:
            assert amount == 104 * 98 * 4 + ((104 + 1) // 2) * ((98 + 1) // 2) * 6
            events.append('post_admit')
    monkeypatch.setattr(linear_dng, 'require_memory', admit)
    image, metadata = linear_dng.load_linear_raw(path, .22)
    assert image.shape == (*expected, 3)
    assert np.all(image == round(500 * 65535 / 1000))
    assert metadata.camera_model == 'Camera'
    assert events == ['open', 'admit', 'unpack', 'post_admit']


def _sensor_returning(monkeypatch, camera_metadata, pixels, white_level):
    """Patch rawpy so a decode returns ``pixels`` (RGB, from black level 0)."""
    from types import SimpleNamespace

    class Sensor:
        sizes = SimpleNamespace(raw_width=pixels.shape[1], raw_height=pixels.shape[0],
                                width=pixels.shape[1], height=pixels.shape[0],
                                pixel_aspect=1.0, flip=0)
        raw_type = rawpy.RawType.Stack
        raw_pattern = None
        num_colors = 3
        rgb_xyz_matrix = np.asarray(camera_metadata.color_matrix)
        camera_whitebalance = [2, 1, 2, 1]
        black_level_per_channel = [0, 0, 0, 0]

        def __init__(self):
            self.white_level = white_level

        def __enter__(self): return self
        def __exit__(self, *_args): pass
        def open_file(self, _path): pass
        def unpack(self): pass
        def postprocess(self, **_kwargs): return pixels.copy()

    monkeypatch.setattr(rawpy, 'RawPy', Sensor)
    monkeypatch.setattr(linear_dng, '_camera_identity', lambda *_args: ('Example', 'Camera'))


def test_sensor_range_uses_the_lowest_of_all_four_black_levels(tmp_path, monkeypatch, camera_metadata):
    """A Bayer RAW whose second-green black level is lowest sets the range from it.

    OM-1 files can report [255, 255, 255, 254]. With white 4095 the usable range
    is 4095 - 254 = 3841, so a fully exposed sample still maps to 65535.
    """
    white = 4095
    pixels = np.array([[[0, 0, 0], [1000, 1000, 1000], [3841, 3841, 3841]]], np.uint16)
    path = tmp_path / 'sensor.orf'
    path.write_bytes(b'RAW')
    _sensor_returning(monkeypatch, camera_metadata, pixels, white)
    rawpy.RawPy.black_level_per_channel = [255, 255, 255, 254]
    image, _metadata = linear_dng.load_linear_raw(path, 1.0)
    expected = [0, round(1000 * 65535 / 3841), 65535]
    assert image[0, :, 0].tolist() == expected
    assert np.array_equal(image[..., 0], image[..., 1])
    assert np.array_equal(image[..., 0], image[..., 2])

@pytest.mark.parametrize('scale', [1.0, 0.7, 0.37])
@pytest.mark.parametrize('kernels', ['compiled', 'unavailable'])
def test_sensor_range_scaling_returns_bgr_codes(tmp_path, monkeypatch, camera_metadata,
                                                scale, kernels):
    """The sensor-range LUT and the RGB-to-BGR swap give the reference codes,
    whether one compiled pass applies both or NumPy and OpenCV do."""
    import cv2
    from utils import image_utils

    if kernels == 'unavailable':
        monkeypatch.setattr(image_utils, '_load_image_kernels', lambda: None)
    else:
        if image_utils._load_image_kernels() is None:
            pytest.skip('compiled image kernels unavailable')
        applied = []
        apply_lut_as_bgr = linear_dng._apply_lut_as_bgr
        monkeypatch.setattr(linear_dng, '_apply_lut_as_bgr',
                            lambda rgb, lut: applied.append(apply_lut_as_bgr(rgb, lut)) or applied[-1])
    rng = np.random.default_rng(7)
    white = 4095
    pixels = rng.integers(0, white + 1, (61, 83, 3)).astype(np.uint16)
    path = tmp_path / 'sensor.orf'
    path.write_bytes(b'RAW')
    _sensor_returning(monkeypatch, camera_metadata, pixels, white)

    image, _ = linear_dng.load_linear_raw(path, scale)

    lut = np.minimum(np.rint(np.arange(65536.0) * (65535.0 / white)), 65535).astype(np.uint16)
    expected = lut[pixels]
    if scale != 1:
        size = (max(1, int(83 * scale)), max(1, int(61 * scale)))
        expected = cv2.resize(expected, size, interpolation=cv2.INTER_AREA)
    np.testing.assert_array_equal(image, expected[..., ::-1])
    assert image.dtype == np.uint16 and image.flags.c_contiguous
    if kernels == 'compiled':
        assert applied == [True]


def test_lut_exchange_kernel_reads_each_pixel_before_writing_it():
    kernels = pytest.importorskip('utils._image_kernels')
    if not kernels._JIT_ENABLED:
        pytest.skip('Numba JIT disabled')
    rng = np.random.default_rng(3)
    image = rng.integers(0, 65536, (130, 37, 3)).astype(np.uint16)
    lut = rng.integers(0, 65536, 65536).astype(np.uint16)
    expected = lut[image][..., ::-1].copy()
    assert kernels.run_image_bands(130, 128, kernels.apply_lut_exchange_red_blue_rows,
                                   image, lut) is not None
    np.testing.assert_array_equal(image, expected)


@pytest.mark.parametrize('shape', [(99, 104), (100, 103)])
def test_odd_sized_bayer_keeps_the_full_decode_at_half_scale(tmp_path, shape):
    """An odd edge holds an incomplete 2x2 block, which half-size decoding
    would develop with a colour missing along the last row or column."""
    from core.image_loader import _downscale_page
    from tests.test_raw_input import _gradient, _write_bayer_dng

    path = str(tmp_path / 'sensor.dng')
    _write_bayer_dng(path, _gradient(*shape))
    full, _ = linear_dng.load_linear_raw(path, 1.0)
    half, _ = linear_dng.load_linear_raw(path, 0.5)
    np.testing.assert_array_equal(half, _downscale_page(full, 0.5))
    assert half[:, -1].min() > 1000 and half[-1].min() > 1000


_NEUTRAL = np.array((0.45, 1.0, 0.55))


def _gray_edges_dng(path, shape=(120, 144), pattern=((0, 1), (1, 2)), white=16383, mosaic=None, black=((0,),)):
    """A gray subject with hard edges, as a mosaic sensor that is most sensitive to green sees it.

    ``mosaic`` holds other sensor codes to write instead.
    """
    y, x = np.indices(shape)
    # Edges as soft as a sharp lens leaves them.
    gray = cv2.GaussianBlur(np.where((x + y / 3) % 24 < 12, .8 * white, .08 * white), (0, 0), 1)
    pattern = np.asarray(pattern, np.uint8)
    sites = pattern[y % len(pattern), x % len(pattern)]
    if mosaic is None:
        mosaic = np.rint(gray * _NEUTRAL[sites]).astype(np.uint16)
        mosaic[60:64, 40:44] = white
    black = np.asarray(black)
    rational = lambda values: tuple(int(part) for value in values for part in (round(value * 10000), 10000))  # noqa: E731
    tifffile.imwrite(path, mosaic, photometric=32803, compression=None, subfiletype=0, metadata=None, extratags=[
        (271, 's', 0, 'Example', False), (272, 's', 0, 'Example Camera', False),
        (33421, 'H', 2, pattern.shape, False), (33422, 'B', pattern.size, tuple(pattern.ravel().tolist()), False),
        (50706, 'B', 4, (1, 4, 0, 0), False), (50707, 'B', 4, (1, 1, 0, 0), False),
        (50708, 's', 0, 'Example Camera', False), (50713, 'H', 2, black.shape, False),
        (50714, 'H', black.size, tuple(black.ravel().tolist()), False), (50717, 'H', 1, white, False),
        (50721, '2i', 9, rational((0.8293, -0.1611, -0.1132, -0.4759, 1.2711, 0.2275, -0.1013, 0.2415, 0.5509)), False),
        (50728, '2I', 3, rational(_NEUTRAL), False), (50778, 'H', 1, 21, False),
    ])
    return mosaic, sites


_XTRANS = ((1, 2, 1, 1, 0, 1), (0, 1, 0, 2, 1, 2), (1, 2, 1, 1, 0, 1),
           (1, 0, 1, 1, 2, 1), (2, 1, 2, 0, 1, 0), (1, 0, 1, 1, 2, 1))


def _color_on_gray(linear):
    """Mean difference between the white-balanced colours of a gray subject, away from borders and white."""
    balanced = linear[..., ::-1] / _NEUTRAL
    balanced[50:74, 30:54] = 0
    return float(np.ptp(balanced[12:-12, 12:-12], axis=2).mean())


@pytest.mark.parametrize('demosaic, most', [('ahd', .25), ('dcb', .3), ('vng', .85), ('ppg', .3)])
def test_linear_demosaic_leaves_gray_edges_gray(tmp_path, monkeypatch, demosaic, most):
    """Demosaicing without white balance drew green and magenta fringes along every edge."""
    from core import raw_develop

    path = tmp_path / 'edges.dng'
    _gray_edges_dng(path)
    settings = raw_develop.RawDevelopSettings(demosaic=demosaic)
    fringe = _color_on_gray(linear_dng.load_linear_raw(path, develop_settings=settings)[0])
    monkeypatch.setattr(raw_develop, 'linear_demosaic_balance', lambda *_args, **_kwargs: None)
    unbalanced = _color_on_gray(linear_dng.load_linear_raw(path, develop_settings=settings)[0])
    assert fringe < most * unbalanced, (fringe, unbalanced)


@pytest.mark.parametrize('shape, pattern', [((120, 144), ((0, 1), (1, 2))), ((120, 144), ((1, 2), (0, 1))),
                                            ((516, 516), _XTRANS)])
def test_balanced_demosaic_keeps_every_sensor_sample(tmp_path, shape, pattern):
    """The pixels stay camera-linear: no white balance, no earlier clipping, no brightness of their own."""
    path = tmp_path / 'edges.dng'
    mosaic, sites = _gray_edges_dng(path, shape, pattern)
    linear, metadata = linear_dng.load_linear_raw(path)
    sampled = np.take_along_axis(linear[..., ::-1], sites[..., None].astype(np.intp), axis=2)[..., 0]
    away = np.abs(sampled.astype(np.int64) - np.rint(mosaic * (65535 / 16383)).astype(np.int64))
    if len(pattern) == 6:       # LibRaw smooths the green samples of these sensors
        away = away[sites != 1]
    assert away.max() <= 2      # one step of this 14-bit sensor is 4
    assert sampled[60:64, 40:44].min() >= 65534 or len(pattern) == 6
    np.testing.assert_allclose(metadata.as_shot_neutral, _NEUTRAL, rtol=1e-4)


def test_balance_is_skipped_where_colors_do_not_mix():
    from core.raw_develop import RawDevelopSettings, build_linear_rawpy_postprocess_kwargs, linear_demosaic_balance

    def balance(neutral=_NEUTRAL, demosaic='ahd', **options):
        kwargs = build_linear_rawpy_postprocess_kwargs(RawDevelopSettings(demosaic=demosaic), rawpy_module=rawpy, **options)
        return linear_demosaic_balance(neutral, kwargs, rawpy_module=rawpy)

    np.testing.assert_allclose(balance(), (1, .45, .45 / .55))
    assert balance(half_size=True) is None
    assert balance(demosaic='linear') is None
    assert balance((1.0, 1.0, 1.0)) is None
    np.testing.assert_allclose(balance((.01, 1.0, .5)), (1, 1 / 8, 2 / 8))


@pytest.mark.parametrize('ramp', [False, True])
def test_rgb_proxy_matches_the_balanced_decode(tmp_path, ramp):
    from core.raw_proxy import decode_raw_rgb_proxy
    from core.source_frames import scan_source

    path = tmp_path / 'odd.dng'
    codes = (np.arange(121 * 144) % 16384).reshape(121, 144).astype(np.uint16) if ramp else None
    _gray_edges_dng(path, (121, 144), mosaic=codes)
    frame = scan_source(path, linear=True, header_only=True)[0]
    proxy = decode_raw_rgb_proxy(frame, 144)
    assert proxy.shape == (121, 144, 3)
    np.testing.assert_array_equal(proxy, linear_dng.load_linear_raw(path)[0])


def test_rgb_proxy_stops_undoing_the_balance_when_cancelled(tmp_path, monkeypatch):
    from core import raw_develop, raw_proxy
    from core.registration import RegistrationCancelled
    from core.source_frames import scan_source

    path = tmp_path / 'tall.dng'
    _gray_edges_dng(path, (2049, 1024))
    frame = scan_source(path, linear=True, header_only=True)[0]
    bands, transform = [], cv2.transform

    def counted(*args):
        bands.append(1)
        return transform(*args)

    monkeypatch.setattr(raw_develop.cv2, 'transform', counted)
    with pytest.raises(RegistrationCancelled):
        raw_proxy.decode_raw_rgb_proxy(frame, 1024, should_cancel=lambda: bool(bands))
    assert len(bands) == 1


def test_frames_of_a_stack_keep_one_brightness(tmp_path):
    """LibRaw would otherwise take the white level from a photo that nearly reaches it."""
    frames = []
    for name, brightest in (('dim', 13106), ('bright', 16383)):
        codes = np.full((96, 100), 4096, np.uint16)
        codes[40:60, 40:60] = brightest
        _gray_edges_dng(tmp_path / f'{name}.dng', mosaic=codes, shape=codes.shape)
        frames.append(linear_dng.load_linear_raw(tmp_path / f'{name}.dng')[0])
    np.testing.assert_array_equal(frames[0][:24], frames[1][:24])


def test_black_stays_black(tmp_path):
    _gray_edges_dng(tmp_path / 'black.dng', mosaic=np.full((96, 100), 64, np.uint16), shape=(96, 100), black=((64,),))
    assert not linear_dng.load_linear_raw(tmp_path / 'black.dng')[0].any()


def test_wide_black_pattern_does_not_depend_on_the_frame_before(tmp_path):
    """The native demosaic knows black levels that repeat over 2x2 sites only."""
    from core import raw_native_demosaic

    y, x = np.indices((96, 100))
    black = 64 + 10 * np.arange(16).reshape(4, 4)
    _gray_edges_dng(tmp_path / 'flat.dng', mosaic=np.full((96, 100), 64, np.uint16), shape=(96, 100), black=black)
    _gray_edges_dng(tmp_path / 'lit.dng', mosaic=(black[y % 4, x % 4] + 5000).astype(np.uint16), shape=(96, 100), black=black)
    assert raw_native_demosaic._wide_black_pattern(tmp_path / 'lit.dng')
    try:
        raw_native_demosaic.reset_verdicts()
        linear_dng.load_linear_raw(tmp_path / 'flat.dng')
        after = linear_dng.load_linear_raw(tmp_path / 'lit.dng')[0]
        raw_native_demosaic.reset_verdicts()
        np.testing.assert_array_equal(after, linear_dng.load_linear_raw(tmp_path / 'lit.dng')[0])
        assert np.ptp(after) <= 2
    finally:
        raw_native_demosaic.reset_verdicts()


def test_highlight_setting_is_kept_for_balanced_decodes(tmp_path):
    from core.raw_develop import RawDevelopSettings

    codes = np.full((96, 100), 4000, np.uint16)
    codes[30:60, 30:60] = 16383
    _gray_edges_dng(tmp_path / 'clipped.dng', mosaic=codes, shape=codes.shape)
    decoded = {mode: linear_dng.load_linear_raw(tmp_path / 'clipped.dng', develop_settings=RawDevelopSettings(highlight_mode=mode))[0]
               for mode in ('clip', 'ignore', 'blend', 'rebuild')}
    np.testing.assert_array_equal(decoded['clip'], decoded['ignore'])
    assert decoded['clip'][45, 45].min() >= 65534
    assert np.ptp(decoded['blend'][45, 45].astype(int)) > 1000
    for mode in ('blend', 'rebuild'):
        np.testing.assert_array_equal(decoded[mode][:20], decoded['clip'][:20])


def test_alignment_plans_made_before_the_balanced_decode_are_not_reused(tmp_path, monkeypatch):
    from core.source_frames import scan_source
    from utils import align_cache

    path = tmp_path / 'edges.dng'
    _gray_edges_dng(path)
    linear, plain = (scan_source(path, linear=kind, header_only=True) for kind in (True, False))
    requests = []
    monkeypatch.setattr(align_cache, '_request_hash', lambda request: requests.append(request))
    for sources in (linear, plain):
        align_cache._plan_signature(str(tmp_path), [path.name], sources, None)
    assert [request['sources'][0].get('decode') for request in requests] == ['linear-balanced', None]


def test_even_sized_bayer_still_decodes_at_half_size(tmp_path):
    from core.image_loader import _downscale_page
    from tests.test_raw_input import _gradient, _write_bayer_dng

    path = str(tmp_path / 'sensor.dng')
    _write_bayer_dng(path, _gradient(100, 104))
    full, _ = linear_dng.load_linear_raw(path, 1.0)
    half, _ = linear_dng.load_linear_raw(path, 0.5)
    expected = _downscale_page(full, 0.5)
    # Half-size decoding interpolates differently from the full decode.
    assert half.shape == expected.shape == (50, 52, 3)
    assert not np.array_equal(half, expected)
    assert np.abs(half.astype(np.int32) - expected).max() < 400


def test_dng_round_trip_opens_in_libraw_and_preserves_linear_pixels(tmp_path, camera_metadata):
    y, x = np.indices((128, 128))
    image = np.stack((2000 + x * 40, 5000 + y * 40,
                      10000 + (x + y) * 30), axis=2).astype(np.uint16)
    path = tmp_path / "帧.dng"
    linear_dng.write_linear_dng(path, image, camera_metadata)
    with tifffile.TiffFile(path) as tif:
        page = tif.pages[0]
        assert page.photometric.value == 34892
        assert page.tags[254].value == 0
        assert page.tags[274].value == 1
        assert page.bitspersample == 16
        assert page.tags[50714].count == 3
        assert page.tags[50714].value == (0, 1, 0, 1, 0, 1)
        assert page.tags[50717].count == 3
        assert page.tags[50717].value == (65535, 65535, 65535)
        assert page.tags[50778].value == 21
        for tag, expected in ((50721, np.asarray(camera_metadata.color_matrix).ravel()),
                              (50728, camera_metadata.as_shot_neutral)):
            values = np.asarray(page.tags[tag].value, dtype=np.float64).reshape(-1, 2)
            np.testing.assert_allclose(values[:, 0] / values[:, 1], expected, atol=1e-6)
        np.testing.assert_array_equal(page.asarray(), image[:, :, ::-1])
    with open(path, 'rb') as stream, rawpy.imread(stream) as raw:
        # rawpy takes gamma as (decoding exponent, linear slope) and inverts
        # the exponent before passing it to LibRaw.
        decoded = raw.postprocess(use_camera_wb=True, no_auto_bright=True, output_bps=16,
                                  gamma=(2.4, 12.92))
    developed = linear_dng.develop_linear(image, camera_metadata)
    assert decoded.shape == image.shape
    difference = np.abs(decoded[4:-4, 4:-4].astype(np.int32)
                        - developed[4:-4, 4:-4, ::-1].astype(np.int32))
    assert difference.mean() < 100
    assert difference.max() < 512


def test_develop_white_balances_neutral_and_applies_display_curve(camera_metadata):
    neutral = np.asarray(camera_metadata.as_shot_neutral)
    rgb = np.rint(neutral * 12000).astype(np.uint16)
    image = np.broadcast_to(rgb[::-1], (3, 4, 3)).copy()
    developed = linear_dng.develop_linear(image, camera_metadata)
    assert developed.dtype == np.uint16
    assert developed.shape == image.shape
    assert int(developed.max()) - int(developed.min()) < 10
    assert int(developed.mean()) > int(image.mean())


def test_develop_uses_srgb_transfer_at_toe_and_midtones():
    matrix = np.linalg.inv(linear_dng._RGB_TO_XYZ)
    metadata = linear_dng.LinearDNGMetadata(tuple(map(tuple, matrix)), (1., 1., 1.),
                                            'Example', 'Camera')
    values = np.array([0, 100, 205, 206, 32768, 65535], dtype=np.uint16)
    image = np.broadcast_to(values[None, :, None], (1, values.size, 3)).copy()
    linear = values.astype(np.float64) / 65535
    expected = np.where(linear <= 0.0031308, 12.92 * linear,
                        1.055 * linear ** (1 / 2.4) - 0.055)
    result = linear_dng.develop_linear(image, metadata)
    np.testing.assert_allclose(result[0, :, 0], np.rint(expected * 65535), atol=1)


def _develop_reference(linear_bgr, metadata, gain=1.0):
    """The original single-threaded strip formula, kept as the output contract."""
    import cv2
    matrix, neutral = linear_dng._validate_metadata(metadata)
    conversion = matrix @ linear_dng._RGB_TO_XYZ
    conversion /= conversion.sum(axis=1)[:, None]
    conversion = np.linalg.inv(conversion)
    wb = 1.0 / neutral
    wb /= wb.min()
    result = np.empty_like(linear_bgr)
    scale = (wb * (gain / 65535.0)).astype(np.float32)
    for start in range(0, linear_bgr.shape[0], 128):
        stop = min(start + 128, linear_bgr.shape[0])
        rgb = linear_bgr[start:stop, :, ::-1].astype(np.float32)
        rgb *= scale
        rgb = cv2.transform(rgb, conversion.astype(np.float32))
        np.maximum(rgb, 0, out=rgb)
        rgb = np.where(rgb <= 0.0031308, 12.92 * rgb,
                       1.055 * np.power(rgb, 1.0 / 2.4) - 0.055)
        result[start:stop] = np.rint(np.clip(rgb[:, :, ::-1], 0, 1) * 65535).astype(np.uint16)
    return result


@pytest.mark.parametrize("workers", [1, 3])
@pytest.mark.parametrize("exposure_ev", [0.0, 1.5])
def test_develop_matches_reference_formula_exactly(camera_metadata, workers, exposure_ev):
    from core.raw_develop import RawDevelopSettings
    rng = np.random.default_rng(7)
    # Odd height spans a partial final strip; codes cover black, the toe,
    # midtones and clipped highlights.
    image = rng.integers(0, 65536, size=(128 * 5 + 37, 61, 3), dtype=np.uint16)
    image[:40] = rng.integers(0, 400, size=(40, 61, 3), dtype=np.uint16)
    image[40, :, :] = 0
    image[41, :, :] = 65535
    settings = RawDevelopSettings(exposure_ev=exposure_ev)
    expected = _develop_reference(image, camera_metadata, gain=2.0 ** exposure_ev)
    actual = linear_dng.develop_linear(image, camera_metadata, develop_settings=settings, workers=workers)
    np.testing.assert_allclose(actual, expected, atol=1, rtol=0)


@pytest.mark.parametrize('height,kwargs', [(128 * 3, {'workers': 4}), (128 * 6, {})])
def test_develop_stays_serial_for_small_images_or_without_lent_workers(monkeypatch, camera_metadata, height, kwargs):
    import concurrent.futures

    def refuse(*_args, **_kwargs):
        pytest.fail('serial developments must not start a thread pool')

    monkeypatch.setattr(concurrent.futures, "ThreadPoolExecutor", refuse)
    image = np.full((height, 8, 3), 12000, dtype=np.uint16)
    np.testing.assert_allclose(linear_dng.develop_linear(image, camera_metadata, **kwargs),
                               _develop_reference(image, camera_metadata), atol=1, rtol=0)


@pytest.mark.parametrize("spare_strips,expected_workers", [(1, 1), (2, 2), (100, 4)])
def test_develop_workers_fit_the_admitted_budget(monkeypatch, camera_metadata, spare_strips, expected_workers):
    import concurrent.futures
    from core import _native
    image = np.full((128 * 6, 16, 3), 12000, dtype=np.uint16)
    strip_bytes = 128 * image.shape[1] * 80
    requests, pools = [], []

    def admit(required):
        requests.append(required)
        # A tight budget returns exactly the request; a comfortable one more.
        return image.nbytes + strip_bytes * spare_strips

    real_pool = concurrent.futures.ThreadPoolExecutor

    def pool(*args, **kwargs):
        pools.append(kwargs.get("max_workers"))
        return real_pool(*args, **kwargs)

    monkeypatch.setattr(_native, "load_native", lambda: None)
    monkeypatch.setattr(linear_dng, "require_memory", admit)
    monkeypatch.setattr(concurrent.futures, "ThreadPoolExecutor", pool)
    np.testing.assert_array_equal(linear_dng.develop_linear(image, camera_metadata, workers=4),
                                  _develop_reference(image, camera_metadata))
    assert requests == [image.nbytes + strip_bytes]
    assert pools == ([] if expected_workers == 1 else [expected_workers])


def test_parallel_develop_checks_cancellation_between_batches(monkeypatch, camera_metadata):
    from threading import Event, get_ident
    from core import _native

    image = np.full((128 * 6, 16, 3), 12000, dtype=np.uint16)
    cancelled = Event()
    owner = get_ident()
    transformed = []
    real_transform = linear_dng.cv2.transform

    def transform(*args, **kwargs):
        transformed.append(args[0].shape)
        cancelled.set()
        return real_transform(*args, **kwargs)

    def should_cancel():
        assert get_ident() == owner
        return cancelled.is_set()

    strip_bytes = 128 * image.shape[1] * 80
    monkeypatch.setattr(_native, "load_native", lambda: None)
    monkeypatch.setattr(linear_dng, 'require_memory', lambda required: required + 2 * strip_bytes)
    monkeypatch.setattr(linear_dng.cv2, 'transform', transform)
    with pytest.raises(InterruptedError, match='RAW development cancelled'):
        linear_dng.develop_linear(image, camera_metadata, workers=3, should_cancel=should_cancel)
    assert len(transformed) == 3


@pytest.mark.parametrize("metadata", [
    linear_dng.LinearDNGMetadata(((0, 0, 0),) * 3, (1, 1, 1)),
    linear_dng.LinearDNGMetadata(np.eye(3), (1, 0, 1)),
    linear_dng.LinearDNGMetadata(np.eye(3), (1, float('nan'), 1)),
])
def test_invalid_metadata_rejected_before_writing(tmp_path, metadata):
    path = tmp_path / "out.dng"
    with pytest.raises(ValueError):
        linear_dng.write_linear_dng(path, np.zeros((16, 16, 3), np.uint16), metadata)
    assert not path.exists()


def test_failed_dng_write_preserves_destination(tmp_path, camera_metadata, monkeypatch):
    path = tmp_path / "out.dng"
    path.write_bytes(b"old content")

    def fail(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(linear_dng.tifffile.TiffWriter, "write", fail)
    with pytest.raises(OSError):
        linear_dng.write_linear_dng(path, np.zeros((16, 16, 3), np.uint16), camera_metadata)
    assert path.read_bytes() == b"old content"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["out.dng"]


def test_canon_metadata_extraction_respects_box_boundaries(tmp_path):
    from PIL import Image

    def box(kind, payload):
        return (len(payload) + 8).to_bytes(4, 'big') + kind + payload

    exif = Image.Exif()
    exif[271] = 'Canon'
    exif[272] = 'Canon EOS R6'
    canon_uuid = bytes.fromhex('85c0b687820f11e08111f4ce462b6a48')
    payload = box(b'free', b'junk') + box(b'CMT1', exif.tobytes()[6:])
    path = tmp_path / 'camera.cr3'
    path.write_bytes(box(b'ftyp', b'crx ') + box(b'moov', box(b'uuid', canon_uuid + payload)))
    assert linear_dng._canon_cr3_identity(path) == ('Canon', 'Canon EOS R6')

    # A CMT1-looking string in another box is not trusted as metadata.
    path.write_bytes(box(b'moov', box(b'free', box(b'CMT1', exif.tobytes()[6:]))))
    assert linear_dng._canon_cr3_identity(path) is None


@pytest.mark.parametrize('magic,make,model', [
    (b'IIRO', 'OM Digital Solutions', 'OM-1'),
    (b'IIRS', 'OLYMPUS', 'E-M1'),
    (b'IIU\x00', 'Panasonic', 'DC-G9'),
])
def test_tiff_based_raw_identity_is_read_without_decoding(tmp_path, magic, make, model):
    from PIL import Image

    exif = Image.Exif()
    exif[271], exif[272] = make, model
    path = tmp_path / 'camera.raw'
    Image.new('RGB', (8, 8)).save(path, format='TIFF', exif=exif)
    with path.open('r+b') as stream:
        stream.write(magic)
    assert linear_dng._camera_identity(path) == (make, model)


def test_invalid_raw_identity_offsets_do_not_escape_file(tmp_path):
    path = tmp_path / 'invalid.orf'
    path.write_bytes(b'IIRO\xff\xff\xff\xff')
    assert linear_dng._camera_identity(path) == ('OpenFocus', 'Linear RAW')


def _raf_header(model: bytes = b'FinePix S5000', pad: bytes = b'\x00',
                offset: int | None = None, length: int | None = None) -> bytearray:
    header = bytearray(92)
    header[:16] = b'FUJIFILMCCD-RAW '
    header[28:60] = model.ljust(32, pad)
    if offset is not None:
        header[84:88] = offset.to_bytes(4, 'big')
    if length is not None:
        header[88:92] = length.to_bytes(4, 'big')
    return header


def test_raf_preview_identity_is_bounded(tmp_path, monkeypatch):
    from io import BytesIO
    from PIL import Image

    exif = Image.Exif()
    exif[271] = 'FUJIFILM'
    exif[272] = 'FinePix S5000'
    output = BytesIO()
    Image.new('RGB', (8, 8)).save(output, format='JPEG', exif=exif)
    jpeg = output.getvalue()
    header = _raf_header(b'Header Model', offset=92, length=len(jpeg))
    path = tmp_path / 'test.raf'
    path.write_bytes(header + jpeg)
    reservations = []
    monkeypatch.setattr(linear_dng, 'require_memory', reservations.append)

    class Raw:
        def extract_thumb(self):
            pytest.fail('LibRaw thumbnail extraction must never be called')

    assert linear_dng._camera_identity(path, Raw()) == ('FUJIFILM', 'FinePix S5000')
    assert reservations == [len(jpeg) * 3]
    header[88:92] = (17 * 1024 * 1024).to_bytes(4, 'big')
    path.write_bytes(header + jpeg)
    assert linear_dng._camera_identity(path, Raw()) == ('FUJIFILM', 'Header Model')
    assert reservations == [len(jpeg) * 3]
    header[88:92] = (8).to_bytes(4, 'big')
    path.write_bytes(header + b'\xff\xd8broken!')
    assert linear_dng._camera_identity(path, Raw()) == ('FUJIFILM', 'Header Model')
    assert reservations == [len(jpeg) * 3, 24]


def test_raf_header_identity_fallback_and_preview_precedence(tmp_path, monkeypatch):
    path = tmp_path / 'camera.raf'
    path.write_bytes(_raf_header())
    assert linear_dng._camera_identity(path) == ('FUJIFILM', 'FinePix S5000')
    monkeypatch.setattr(linear_dng, '_raf_preview_identity',
                        lambda path: ('FUJIFILM', 'Precise EXIF model'))
    assert linear_dng._camera_identity(path, object()) == ('FUJIFILM', 'Precise EXIF model')


@pytest.mark.parametrize('field', [b'', b'   ', b'\xffinvalid', b'bad\x01model',
                                   b'model\x00junk', b'---'])
def test_raf_header_identity_rejects_invalid_model(tmp_path, field):
    path = tmp_path / 'invalid.raf'
    path.write_bytes(_raf_header(field))
    assert linear_dng._raf_header_identity(path) is None
    assert linear_dng._camera_identity(path) == ('OpenFocus', 'Linear RAW')


def test_raf_header_identity_requires_complete_header_and_magic(tmp_path):
    header = _raf_header(pad=b' ')
    path = tmp_path / 'camera.raf'
    path.write_bytes(header[:60])
    assert linear_dng._raf_header_identity(path) is None
    header[0] = ord('X')
    path.write_bytes(header)
    assert linear_dng._raf_header_identity(path) is None


def test_cancelled_dng_write_preserves_destination(tmp_path, camera_metadata):
    from core.registration import RegistrationCancelled

    path = tmp_path / 'out.dng'
    path.write_bytes(b'old content')
    calls = []

    def should_cancel():
        calls.append(None)
        return len(calls) >= 3

    with pytest.raises(RegistrationCancelled):
        linear_dng.write_linear_dng(path, np.zeros((256, 32, 3), np.uint16),
                                    camera_metadata, should_cancel=should_cancel)
    assert path.read_bytes() == b'old content'
    assert sorted(p.name for p in tmp_path.iterdir()) == ['out.dng']


def test_dng_calibration_fallback_rejects_multiple_directories(tmp_path):
    path = tmp_path / 'multi.dng'
    with tifffile.TiffWriter(path) as writer:
        writer.write(np.zeros((16, 16, 3), np.uint16), photometric=34892)
        writer.write(np.zeros((16, 16, 3), np.uint16), photometric=34892)
    with pytest.raises(ValueError, match='multiple image directories'):
        linear_dng._linear_dng_calibration(path)


def test_dng_calibration_rejects_incomplete_second_illuminant(tmp_path):
    path = tmp_path / 'dual.dng'
    tifffile.imwrite(path, np.zeros((16, 16, 3), np.uint16), photometric=34892, planarconfig='contig',
                     extratags=[(50706, 'B', 4, (1, 4, 0, 0), False),
                                (50722, '2i', 9, (1, 1) * 9, False),
                                (50778, 'H', 1, 21, False)])
    with pytest.raises(ValueError, match='Incomplete DNG second illuminant'):
        linear_dng._linear_dng_calibration(path)


def _calibrated_frame(tmp_path, name, metadata, px_size_um, value=5000):
    path = tmp_path / name
    linear_dng.write_linear_dng(
        path, np.full((64, 64, 3), value, np.uint16), metadata,
        px_size_um=px_size_um)
    return str(path)


def test_linear_stack_reports_native_dng_calibration_across_load_scales(tmp_path, camera_metadata):
    """The loader stores file-native µm/px; source_manager applies the scale."""
    from core.image_loader import ImageStackLoader

    paths = [_calibrated_frame(tmp_path, f'frame-{i}.dng', camera_metadata, 0.5)
             for i in range(2)]
    for scale in (1.0, 0.5):
        loader = ImageStackLoader()
        ok, message, _images, _names = loader.load_linear_raw_stack(paths, scale)
        assert ok, message
        assert loader.px_size_um == pytest.approx(0.5)


def test_linear_stack_requires_every_frame_to_agree_on_calibration(tmp_path, camera_metadata):
    from core.image_loader import ImageStackLoader

    consistent = ImageStackLoader()
    ok, message, _images, _names = consistent.load_linear_raw_stack([
        _calibrated_frame(tmp_path, 'a.dng', camera_metadata, 0.5),
        _calibrated_frame(tmp_path, 'b.dng', camera_metadata, 0.5),
    ])
    assert ok, message
    assert consistent.px_size_um == pytest.approx(0.5)

    disagreeing = ImageStackLoader()
    ok, message, _images, _names = disagreeing.load_linear_raw_stack([
        _calibrated_frame(tmp_path, 'c.dng', camera_metadata, 0.5),
        _calibrated_frame(tmp_path, 'd.dng', camera_metadata, 0.6),
    ])
    assert ok, message
    assert disagreeing.px_size_um is None

    incomplete = ImageStackLoader()
    ok, message, _images, _names = incomplete.load_linear_raw_stack([
        _calibrated_frame(tmp_path, 'e.dng', camera_metadata, 0.5),
        _calibrated_frame(tmp_path, 'f.dng', camera_metadata, None),
    ])
    assert ok, message
    assert incomplete.px_size_um is None


def test_linear_stack_rejects_different_white_balance(tmp_path, camera_metadata):
    from dataclasses import replace
    from core.image_loader import ImageStackLoader

    other = replace(camera_metadata, as_shot_neutral=(0.8, 1.0, 0.7))
    first = _calibrated_frame(tmp_path, 'first.dng', camera_metadata, None)
    second = _calibrated_frame(tmp_path, 'second.dng', other, None)
    loader = ImageStackLoader()
    ok, message, images, _ = loader.load_linear_raw_stack([first, second])
    assert not ok and message and not images
    assert not loader.images


def test_unicode_tiff_wrapped_dng_loads_and_round_trips(tmp_path, camera_metadata):
    from core.image_loader import ImageStackLoader, is_raw_source

    source = tmp_path / '帧.tiff'
    pixels = np.full((128, 128, 3), 12345, np.uint16)
    dng = tmp_path / '帧.dng'
    linear_dng.write_linear_dng(dng, pixels, camera_metadata)
    dng.rename(source)
    ordinary = tmp_path / 'ordinary.tiff'
    tifffile.imwrite(ordinary, pixels, photometric='rgb')
    assert is_raw_source(source)
    assert not is_raw_source(ordinary)
    loader = ImageStackLoader()
    ok, message, images, _ = loader.load_linear_raw_stack([source])
    assert ok, message
    from core.source_frames import resolve_frame
    loaded = resolve_frame(images[0])
    np.testing.assert_allclose(loaded[4:-4, 4:-4], pixels[4:-4, 4:-4], atol=4)
    out = tmp_path / 'out.dng'
    linear_dng.write_linear_dng(out, loaded, loader.linear_dng_metadata)
    reloaded, profile = linear_dng.load_linear_raw(out)
    np.testing.assert_allclose(reloaded[4:-4, 4:-4], pixels[4:-4, 4:-4], atol=8)
    from core.image_loader import linear_raw_metadata_matches
    assert linear_raw_metadata_matches(loader.linear_dng_metadata, profile)


def test_bayer_dng_demosaics_and_exports_linear_dng(tmp_path, camera_metadata):
    path = tmp_path / 'bayer.dng'
    matrix = linear_dng._rationals(np.asarray(camera_metadata.color_matrix).flat, signed=True)
    neutral = linear_dng._rationals(camera_metadata.as_shot_neutral)
    mosaic = np.empty((128, 128), np.uint16)
    mosaic[0::2, 0::2] = 20000
    mosaic[0::2, 1::2] = 10000
    mosaic[1::2, 0::2] = 10000
    mosaic[1::2, 1::2] = 5000
    tags = [(271, 's', 0, camera_metadata.camera_make, False),
            (272, 's', 0, camera_metadata.camera_model, False),
            (33421, 'H', 2, (2, 2), False), (33422, 'B', 4, (0, 1, 1, 2), False),
            (50706, 'B', 4, (1, 4, 0, 0), False),
            (50707, 'B', 4, (1, 1, 0, 0), False),
            (50708, 's', 0, camera_metadata.camera_model, False),
            (50710, 'B', 3, (0, 1, 2), False), (50711, 'H', 1, 1, False),
            (50714, '2I', 1, (0, 1), False), (50717, 'I', 1, 65535, False),
            (50721, '2i', 9, matrix, False), (50728, '2I', 3, neutral, False),
            (50778, 'H', 1, 21, False)]
    tifffile.imwrite(path, mosaic, photometric=32803, metadata=None, extratags=tags)
    image, profile = linear_dng.load_linear_raw(path)
    assert image.dtype == np.uint16 and image.ndim == 3 and image.shape[2] == 3
    np.testing.assert_allclose(image[image.shape[0] // 2, image.shape[1] // 2],
                               (5000, 10000, 20000), atol=8)
    output = tmp_path / 'linear.dng'
    linear_dng.write_linear_dng(output, image, profile)
    with tifffile.TiffFile(output) as tif:
        assert tif.pages[0].photometric.value == 34892
        assert 33421 not in tif.pages[0].tags and 33422 not in tif.pages[0].tags


def test_preview_root_dual_profile_is_preserved_and_compared(tmp_path):
    from core.image_loader import linear_raw_metadata_matches

    identity = (1, 1, 0, 1, 0, 1, 0, 1, 1, 1, 0, 1, 0, 1, 0, 1, 1, 1)
    tags = [(271, 's', 0, 'Example', False), (272, 's', 0, 'Camera', False),
            (50706, 'B', 4, (1, 4, 0, 0), False),
            (50707, 'B', 4, (1, 1, 0, 0), False),
            (50708, 's', 0, 'Camera', False),
            (50721, '2i', 9, identity, False), (50722, '2i', 9, identity, False),
            (50723, '2i', 9, identity, False), (50724, '2i', 9, identity, False),
            (50727, '2I', 3, (1, 1) * 3, False),
            (50728, '2I', 3, (1, 1) * 3, False),
            (50730, '2i', 1, (1, 3), False),
            (50778, 'H', 1, 17, False), (50779, 'H', 1, 21, False),
            (50931, 's', 0, 'signature', False), (50932, 's', 0, 'signature', False),
            (50936, 's', 0, 'Profile', False), (50941, 'I', 1, 0, False),
            (50942, 's', 0, 'Copyright', False),
            (50937, 'I', 3, (1, 1, 1), False),
            (50938, 'f', 3, (0., 1., 1.), False),
            (50939, 'f', 3, (0., 1., 1.), False),
            (50964, '2i', 9, identity, False), (50965, '2i', 9, identity, False),
            (50981, 'I', 3, (1, 1, 1), False),
            (50982, 'f', 3, (0., 1., 1.), False)]
    source = tmp_path / 'profile.tiff'
    with tifffile.TiffWriter(source) as writer:
        writer.write(np.zeros((8, 8, 3), np.uint8), photometric='rgb', subifds=1,
                     metadata=None, extratags=tags)
        writer.write(np.full((128, 128, 3), 10000, np.uint16), photometric=34892,
                     metadata=None)
    profile = linear_dng._linear_dng_calibration(source)
    assert profile.profile_tags
    out = tmp_path / 'result.dng'
    linear_dng.write_linear_dng(out, np.full((128, 128, 3), 10000, np.uint16), profile)
    recovered = linear_dng._linear_dng_calibration(out)
    assert linear_raw_metadata_matches(profile, recovered)
    from dataclasses import replace
    changed = replace(profile, profile_tags=profile.profile_tags[:-1])
    assert not linear_raw_metadata_matches(profile, changed)
    with tifffile.TiffFile(source) as original, tifffile.TiffFile(out) as result:
        for code, _, _, _ in profile.profile_tags:
            before, after = original.pages[0].tags[code], result.pages[0].tags[code]
            assert before.dtype == after.dtype and before.count == after.count
            np.testing.assert_array_equal(before.value, after.value)


def test_dng_unsupported_opcode_is_rejected_before_libraw(tmp_path, monkeypatch):
    source = tmp_path / 'opcode.dng'
    payload = struct.pack('>IIIII', 1, 99, 0x01030000, 0, 0)
    tifffile.imwrite(source, np.zeros((16, 16, 3), np.uint16), photometric=34892,
                     metadata=None, extratags=[(50706, 'B', 4, (1, 4, 0, 0), False),
                                               (51009, 'B', len(payload), tuple(payload), False)])
    def forbidden(*args, **kwargs):
        pytest.fail('LibRaw must not decode unsupported profiles')
    monkeypatch.setattr(linear_dng.rawpy, 'imread', forbidden)
    with pytest.raises(ValueError, match='opcode list'):
        linear_dng.load_linear_raw(source)


_CALIB_MATRIX = np.array([[0.9, -0.3, -0.1], [-0.4, 1.2, 0.2], [-0.1, 0.2, 0.6], [0, 0, 0]], np.float32)
_CALIB_WB = [2.25, 1.0, 1.5, 0.0]


@pytest.fixture
def calibration_reads(monkeypatch):
    from core import image_loader

    reads = []

    class HeaderRaw:
        sizes = SimpleNamespace(width=80, height=60, raw_width=80, raw_height=60,
                                pixel_aspect=1.0, flip=0)

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            pass

        def open_file(self, path):
            self.path = Path(path)
            self.generation = self.path.read_bytes()[0]

        @property
        def rgb_xyz_matrix(self):
            reads.append(self.path)
            matrix = _CALIB_MATRIX.copy()
            matrix[0, 0] += self.generation / 100
            return matrix

        @property
        def camera_whitebalance(self):
            return [_CALIB_WB[0] + self.generation / 100, *_CALIB_WB[1:]]

    monkeypatch.setattr(rawpy, 'RawPy', HeaderRaw)
    monkeypatch.setattr(image_loader, 'is_raw_source', lambda _path: True)
    monkeypatch.setattr('utils.linear_dng._camera_identity', lambda *_args: ('OM Digital Solutions', 'OM-1'))
    return reads


def _scan_linear_header(path):
    from core import source_frames
    return source_frames.scan_source(path, linear=True, header_only=True)[0]


def test_reopening_unchanged_frames_reuses_each_files_verified_calibration(
        tmp_path, calibration_reads):
    first, second = tmp_path / 'first.orf', tmp_path / 'second.orf'
    first.write_bytes(b'A-header')
    second.write_bytes(b'B-header')

    initial = [_scan_linear_header(path).linear_metadata for path in (first, second)]
    assert initial[0].camera_model == initial[1].camera_model
    assert initial[0].color_matrix != initial[1].color_matrix
    assert initial[0].as_shot_neutral != initial[1].as_shot_neutral
    assert [_scan_linear_header(path).linear_metadata for path in (first, second)] == initial
    assert calibration_reads == [first, second]


@pytest.mark.parametrize('replace_file', [False, True])
def test_calibration_is_refreshed_after_same_size_change_with_original_mtime(
        tmp_path, calibration_reads, replace_file):
    frame = tmp_path / 'frame.orf'
    frame.write_bytes(b'A-header')
    old = frame.stat()
    original = _scan_linear_header(frame)
    time.sleep(0.05)

    target = tmp_path / 'replacement.orf' if replace_file else frame
    target.write_bytes(b'B-header')
    os.utime(target, ns=(old.st_atime_ns, old.st_mtime_ns))
    if replace_file:
        target.replace(frame)
    updated = _scan_linear_header(frame)

    assert updated.fingerprint == original.fingerprint
    assert updated.linear_metadata != original.linear_metadata
    assert _scan_linear_header(frame).linear_metadata == updated.linear_metadata
    assert calibration_reads == [frame, frame]


def test_raw_calibration_without_file_generation_uses_authoritative_reader(
        tmp_path, calibration_reads, monkeypatch):
    from core import source_frames

    frame = tmp_path / 'uncached.orf'
    frame.write_bytes(b'A-header')
    monkeypatch.setattr(source_frames, '_raw_file_generation', lambda _path: None)
    assert _scan_linear_header(frame).linear_metadata == _scan_linear_header(frame).linear_metadata
    assert calibration_reads == [frame, frame]


def test_raw_calibration_cache_matches_pixel_resolution(tmp_path, calibration_reads, monkeypatch):
    from core import source_frames

    path = tmp_path / 'frame.orf'
    path.write_bytes(b'B-header')
    first = _scan_linear_header(path)
    reopened = _scan_linear_header(path)
    pixels = np.full(first.shape, 32000, np.uint16)

    def decode(path, **_kwargs):
        with rawpy.RawPy() as raw:
            raw.open_file(path)
            return pixels, linear_dng._camera_raw_calibration(path, raw)

    monkeypatch.setattr(linear_dng, 'load_linear_raw', decode)
    np.testing.assert_array_equal(source_frames.resolve_frame(reopened), pixels)
    assert calibration_reads == [path, path]


def test_reading_a_raw_stack_counts_the_unpacked_photos(tmp_path, camera_metadata, monkeypatch):
    from core import image_loader, resource_policy

    paths = [_calibrated_frame(tmp_path, f'frame-{i}.dng', camera_metadata, 0.5) for i in range(2)]
    asked, plan = [], resource_policy.plan_execution
    monkeypatch.setattr(resource_policy, 'plan_execution', lambda work, **options: asked.append(work) or plan(work, **options))
    assert image_loader.ImageStackLoader().load_linear_raw_stack(paths)[0]
    work = next(work for work in asked if work.algorithm == 'source_manifest')
    assert work.per_worker_bytes >= (64 << 20) + 4 * max(map(os.path.getsize, paths))
