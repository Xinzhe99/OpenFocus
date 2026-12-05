"""Native AHD demosaic: byte parity with LibRaw's linear develop, and the gates around it."""
from __future__ import annotations

import os
import sys

import numpy as np
import pytest

rawpy = pytest.importorskip("rawpy")
tifffile = pytest.importorskip("tifffile")

from core import raw_native_demosaic as rnd  # noqa: E402
from core._native import load_native  # noqa: E402
from core.raw_develop import RawDevelopSettings, build_linear_rawpy_postprocess_kwargs  # noqa: E402

_native = load_native()
_kernel = getattr(_native, "bayer_ahd_linear_u16", None) if _native is not None else None

needs_kernel = pytest.mark.skipif(
    _kernel is None
    or not rnd.supported_platform(rawpy)
    or rnd.cube_root_table() is None
    or rnd._load_libraw_capi(rawpy) is None,
    reason="native AHD kernel, a tested LibRaw, its C API or the C runtime powf is unavailable",
)

@pytest.mark.skipif(not rnd.supported_platform(rawpy) or sys.platform not in ("linux", "win32"),
                    reason="the kernel is only expected on x86-64 Linux and Windows with LibRaw 0.22")
def test_kernel_engages_where_supported():
    # The parity tests skip without these; on the platforms that ship the kernel, fail instead.
    assert _kernel is not None
    assert rnd.cube_root_table() is not None
    assert rnd._load_libraw_capi(rawpy) is not None


# CFAPattern bytes (0 red, 1 green, 2 blue) for the four Bayer layouts.
LAYOUTS = {
    "RGGB": (0, 1, 1, 2),
    "GRBG": (1, 0, 2, 1),
    "GBRG": (1, 2, 0, 1),
    "BGGR": (2, 1, 1, 0),
}
# TIFF Orientation -> LibRaw flip 0, 3, 6 and 5 (two transposes).
ORIENTATIONS = (1, 3, 6, 8)


def _scene(height, width, seed, *, black, white=16383):
    """Noise across the range, saturated primaries, hot pixels and a smooth ramp."""
    rng = np.random.default_rng(seed)
    mosaic = rng.integers(0, white + 1, size=(height, width), dtype=np.int64)
    yy, xx = np.indices((height, width))
    ramp = (yy * 37 + xx * 53) % (white + 1)
    mosaic[: height // 3] = ramp[: height // 3]
    # Saturated blocks give large a/b differences (their squares wrap 32 bits).
    mosaic[height // 3: height // 3 + 6, : width // 2: 2] = white
    mosaic[height // 2: height // 2 + 5, width // 3: width // 3 + 9] = 0
    for _ in range(max(4, height * width // 400)):
        mosaic[rng.integers(0, height), rng.integers(0, width)] = white
    mosaic += max(black)
    return np.clip(mosaic, 1, 65535).astype(np.uint16)


def _write_bayer_dng(path, mosaic, *, layout="RGGB", black=(64, 64, 64, 64),
                     orientation=1, white=16383):
    def rational(values, denominator=10000):
        return tuple(int(part) for value in values
                     for part in (round(value * denominator), denominator))

    matrix = (0.8293, -0.1611, -0.1132, -0.4759, 1.2711, 0.2275, -0.1013, 0.2415, 0.5509)
    tifffile.imwrite(path, mosaic, photometric=32803, compression=None, subfiletype=0,
                     metadata=None, extratags=[
                         (271, "s", 0, "Example", False),
                         (272, "s", 0, "Example Camera", False),
                         (274, "H", 1, orientation, False),
                         (33421, "H", 2, (2, 2), False),
                         (33422, "B", 4, LAYOUTS[layout], False),
                         (50706, "B", 4, (1, 4, 0, 0), False),
                         (50707, "B", 4, (1, 1, 0, 0), False),
                         (50708, "s", 0, "Example Camera", False),
                         (50713, "H", 2, (2, 2), False),           # BlackLevelRepeatDim
                         (50714, "H", 4, tuple(black), False),     # BlackLevel per position
                         (50717, "H", 1, white, False),
                         (50721, "2i", 9, rational(matrix), False),
                         (50728, "2I", 3, rational((0.6, 1.0, 0.7)), False),
                         (50778, "H", 1, 21, False),
                     ])
    return path


def _linear_kwargs():
    return build_linear_rawpy_postprocess_kwargs(None, rawpy_module=rawpy)


def _native_inputs(raw, path):
    color, black = rnd._bayer_layout(raw)
    cam, _ = rnd.libraw_probe(path, rawpy)
    return color, black, cam, int(raw.sizes.flip), raw.raw_image_visible


def _run_kernel(inputs, threads=1):
    color, black, cam, flip, mosaic = inputs
    height, width = mosaic.shape
    out = np.empty((width, height, 3) if flip & 4 else (height, width, 3), np.uint16)
    saw_zero = _kernel(mosaic, color, black, cam, rnd.cube_root_table(), flip, out, threads)
    return out, saw_zero


def _assert_libraw_parity(path, *, threads=(1, 3)):
    with rawpy.imread(str(path)) as raw:
        inputs = _native_inputs(raw, path)
        results = []
        for force_scalar in (False, True):
            _native.set_force_scalar(force_scalar)
            try:
                for count in threads:
                    results.append(_run_kernel(inputs, count))
            finally:
                _native.set_force_scalar(False)
        reference = raw.postprocess(**_linear_kwargs())
    for out, saw_zero in results:
        assert not saw_zero
        assert out.shape == reference.shape
        differing = int(np.any(out != reference, axis=-1).sum())
        assert differing == 0, f"{differing} pixels differ from LibRaw"


@needs_kernel
@pytest.mark.parametrize("layout", sorted(LAYOUTS))
@pytest.mark.parametrize("orientation", ORIENTATIONS)
def test_every_layout_and_orientation_matches_libraw(tmp_path, layout, orientation):
    path = _write_bayer_dng(tmp_path / "frame.dng",
                            _scene(46, 62, 1 + orientation, black=(70, 64, 66, 80)),
                            layout=layout, black=(70, 64, 66, 80), orientation=orientation)
    _assert_libraw_parity(path)


@needs_kernel
@pytest.mark.parametrize("shape", [(22, 22), (23, 29), (37, 22), (61, 47), (22, 1031), (1030, 23)])
def test_small_odd_and_multi_tile_sizes_match_libraw(tmp_path, shape):
    # LibRaw opens nothing under 22 pixels and demosaics in 512-pixel tiles stepping 506,
    # so 1030 and 1031 span three.
    path = _write_bayer_dng(tmp_path / "frame.dng", _scene(*shape, seed=sum(shape), black=(64,) * 4),
                            layout="GBRG")
    _assert_libraw_parity(path)


@needs_kernel
def test_full_range_sensor_matches_libraw(tmp_path):
    black = (0, 3, 1, 2)
    mosaic = _scene(90, 120, 7, black=black, white=65535)
    path = _write_bayer_dng(tmp_path / "frame.dng", mosaic, black=black, white=65535)
    _assert_libraw_parity(path)


@needs_kernel
def test_zero_sample_is_reported(tmp_path):
    mosaic = _scene(40, 40, 3, black=(64,) * 4)
    mosaic[20, 21] = 0
    path = _write_bayer_dng(tmp_path / "frame.dng", mosaic)
    with rawpy.imread(str(path)) as raw:
        _, saw_zero = _run_kernel(_native_inputs(raw, path))
    assert saw_zero


@needs_kernel
def test_cube_root_table_follows_libraw_formula():
    table = rnd.cube_root_table()
    t = np.arange(65536, dtype=np.float32) / np.float32(65535.0)
    below = t <= np.float32(0.008856)
    linear = t * np.float32(7.787) + np.float32(16.0) / np.float32(116.0)
    assert table.dtype == np.float32 and table.shape == (65536,)
    np.testing.assert_array_equal(table[below], linear[below])
    np.testing.assert_allclose(table[~below], np.cbrt(t[~below].astype(np.float64)), rtol=2e-7)
    assert table[-1] == np.float32(1.0)


def _develop(path, *, admit_check=lambda n: n, camera=("Example", "Camera")):
    with rawpy.imread(str(path)) as raw:
        post_kwargs = _linear_kwargs()
        calls = []

        def libraw():
            calls.append(1)
            return raw.postprocess(**post_kwargs)

        out = rnd.develop_linear_ahd(raw, path, post_kwargs, libraw, camera=camera,
                                     is_dng=False, rawpy_module=rawpy,
                                     admit_check=admit_check)
    return out, calls


@needs_kernel
def test_first_frame_is_checked_then_native_is_trusted(tmp_path, monkeypatch):
    rnd.reset_verdicts()
    monkeypatch.delenv("OPENFOCUS_NATIVE_AHD", raising=False)
    # A DNG body under a non-DNG name: LibRaw reads it by content, the gate by name.
    first = _write_bayer_dng(tmp_path / "a.nef", _scene(40, 56, 1, black=(64,) * 4))
    second = _write_bayer_dng(tmp_path / "b.nef", _scene(40, 56, 2, black=(64,) * 4))
    out1, calls1 = _develop(first)
    out2, calls2 = _develop(second)
    assert calls1 == [1] and calls2 == []
    with rawpy.imread(str(second)) as raw:
        np.testing.assert_array_equal(out2, raw.postprocess(**_linear_kwargs()))
    assert list(rnd._verdicts.values()) == [True]
    rnd.reset_verdicts()


@needs_kernel
def test_mismatch_keeps_the_camera_on_libraw(tmp_path, monkeypatch):
    rnd.reset_verdicts()
    monkeypatch.delenv("OPENFOCUS_NATIVE_AHD", raising=False)
    real = rnd._native_kernel()

    def corrupted(mosaic, color, black, cam, table, flip, out, threads):
        saw_zero = real(mosaic, color, black, cam, table, flip, out, threads)
        out[5, 5, 0] ^= 1
        return saw_zero

    monkeypatch.setattr(rnd, "_native_kernel", lambda: corrupted)
    first = _write_bayer_dng(tmp_path / "a.nef", _scene(40, 56, 1, black=(64,) * 4))
    second = _write_bayer_dng(tmp_path / "b.nef", _scene(40, 56, 2, black=(64,) * 4))
    out1, calls1 = _develop(first)
    out2, calls2 = _develop(second)
    assert calls1 == [1] and calls2 == [1]
    assert list(rnd._verdicts.values()) == [False]
    with rawpy.imread(str(first)) as raw:
        np.testing.assert_array_equal(out1, raw.postprocess(**_linear_kwargs()))
    rnd.reset_verdicts()


@needs_kernel
def test_no_room_to_check_stays_on_libraw(tmp_path, monkeypatch):
    from core.resource_policy import ResourceLimitError

    rnd.reset_verdicts()
    monkeypatch.delenv("OPENFOCUS_NATIVE_AHD", raising=False)
    path = _write_bayer_dng(tmp_path / "a.nef", _scene(40, 56, 1, black=(64,) * 4))

    asked = []

    def refuse(extra):
        asked.append(extra)
        raise ResourceLimitError("no room")

    _, calls = _develop(path, admit_check=refuse)
    # Room for the native output (40 x 56 x 3 uint16) next to LibRaw's develop.
    assert asked == [40 * 56 * 3 * 2]
    assert calls == [1] and rnd._verdicts == {}


@needs_kernel
@pytest.mark.parametrize("camera", [("OpenFocus", "Linear RAW"), ("", "Camera"), ("Example", " ")])
def test_unidentified_camera_stays_on_libraw(tmp_path, monkeypatch, camera):
    rnd.reset_verdicts()
    monkeypatch.delenv("OPENFOCUS_NATIVE_AHD", raising=False)
    path = _write_bayer_dng(tmp_path / "a.nef", _scene(40, 56, 1, black=(64,) * 4))
    _, calls = _develop(path, camera=camera)
    assert calls == [1] and rnd._verdicts == {}


@needs_kernel
def test_a_mismatch_overrides_a_concurrent_match(tmp_path, monkeypatch):
    rnd.reset_verdicts()
    monkeypatch.delenv("OPENFOCUS_NATIVE_AHD", raising=False)
    real = rnd._native_kernel()
    key = ("Example", "Camera", ".nef", 40, 56)

    def corrupted(mosaic, color, black, cam, table, flip, out, threads):
        saw_zero = real(mosaic, color, black, cam, table, flip, out, threads)
        out[5, 5, 0] ^= 1
        # Another first frame of the camera finished its check meanwhile and matched.
        rnd._verdicts[key] = True
        return saw_zero

    monkeypatch.setattr(rnd, "_native_kernel", lambda: corrupted)
    _develop(_write_bayer_dng(tmp_path / "a.nef", _scene(40, 56, 1, black=(64,) * 4)))
    assert rnd._verdicts == {key: False}
    rnd.reset_verdicts()


@needs_kernel
def test_padded_output_is_refused(tmp_path):
    path = _write_bayer_dng(tmp_path / "frame.dng", _scene(40, 56, 1, black=(64,) * 4))
    with rawpy.imread(str(path)) as raw:
        color, black, cam, flip, mosaic = _native_inputs(raw, path)
        padded = np.zeros((40, 60, 3), np.uint16)[:, :56]
        with pytest.raises(TypeError):
            _kernel(mosaic, color, black, cam, rnd.cube_root_table(), flip, padded, 1)


@needs_kernel
def test_zero_sample_frame_uses_libraw(tmp_path, monkeypatch):
    rnd.reset_verdicts()
    monkeypatch.delenv("OPENFOCUS_NATIVE_AHD", raising=False)
    _develop(_write_bayer_dng(tmp_path / "a.nef", _scene(40, 56, 1, black=(64,) * 4)))
    mosaic = _scene(40, 56, 2, black=(64,) * 4)
    mosaic[10, 10] = 0
    _, calls = _develop(_write_bayer_dng(tmp_path / "b.nef", mosaic))
    assert calls == [1]
    # The camera's next zero frame skips the kernel; a clean frame still uses it.
    real = rnd._native_kernel()
    ran = []
    monkeypatch.setattr(rnd, "_native_kernel", lambda: lambda *a: ran.append(1) or real(*a))
    mosaic[30, 31] = 0
    _, calls = _develop(_write_bayer_dng(tmp_path / "c.nef", mosaic))
    assert calls == [1] and ran == []
    _, calls = _develop(_write_bayer_dng(tmp_path / "d.nef", _scene(40, 56, 3, black=(64,) * 4)))
    assert calls == [] and ran == [1]
    rnd.reset_verdicts()


@needs_kernel
@pytest.mark.parametrize("setting", ["env", "dng_name", "dng_flag"])
def test_gates_fall_back_to_libraw(tmp_path, monkeypatch, setting):
    rnd.reset_verdicts()
    monkeypatch.delenv("OPENFOCUS_NATIVE_AHD", raising=False)
    name = "a.dng" if setting == "dng_name" else "a.nef"
    path = _write_bayer_dng(tmp_path / name, _scene(40, 56, 1, black=(64,) * 4))
    if setting == "env":
        monkeypatch.setenv("OPENFOCUS_NATIVE_AHD", "0")
    with rawpy.imread(str(path)) as raw:
        plan = rnd._plan_native(raw, path, _linear_kwargs(), is_dng=setting == "dng_flag",
                                rawpy_module=rawpy)
    assert plan is None


@needs_kernel
def test_developed_session_falls_back(tmp_path, monkeypatch):
    monkeypatch.delenv("OPENFOCUS_NATIVE_AHD", raising=False)
    path = _write_bayer_dng(tmp_path / "a.nef", _scene(40, 56, 1, black=(64, 64, 64, 70)))
    with rawpy.imread(str(path)) as raw:
        assert rnd._plan_native(raw, path, _linear_kwargs(), is_dng=False, rawpy_module=rawpy)
        raw.postprocess(**_linear_kwargs())
        assert rnd._plan_native(raw, path, _linear_kwargs(), is_dng=False, rawpy_module=rawpy) is None


@pytest.mark.parametrize("change", [
    dict(demosaic="ppg"), dict(demosaic="dcb"), dict(highlight_mode="blend"),
])
def test_only_the_linear_ahd_develop_qualifies(change):
    kwargs = build_linear_rawpy_postprocess_kwargs(RawDevelopSettings(**change), rawpy_module=rawpy)
    assert not rnd._linear_ahd_kwargs(kwargs, rawpy)


def test_linear_ahd_kwargs_qualify():
    assert rnd._linear_ahd_kwargs(_linear_kwargs(), rawpy)
    explicit = build_linear_rawpy_postprocess_kwargs(RawDevelopSettings(demosaic="ahd"), rawpy_module=rawpy)
    assert rnd._linear_ahd_kwargs(explicit, rawpy)
    assert not rnd._linear_ahd_kwargs(
        build_linear_rawpy_postprocess_kwargs(None, half_size=True, rawpy_module=rawpy), rawpy)
    assert not rnd._linear_ahd_kwargs(dict(_linear_kwargs(), median_filter_passes=1), rawpy)


def test_decode_threads_follow_the_openmp_scope():
    from threadpoolctl import ThreadpoolController

    from core.raw_proxy import raw_decode_openmp_scope, rawpy_openmp_threads

    with rawpy_openmp_threads(3):
        assert rnd.decode_threads() == 3
    with raw_decode_openmp_scope(10 ** 6):
        assert rnd.decode_threads() == 1
    # Outside a scope: the team LibRaw's OpenMP would start, under any limit in force.
    if rnd._libraw_openmp_threads() > 1 or (os.cpu_count() or 1) > 1:
        with ThreadpoolController().select(user_api="openmp").limit(limits=2):
            assert rnd.decode_threads() == (2 if rnd._omp_max_threads is not None else 1)
    assert rnd.decode_threads() >= 1
