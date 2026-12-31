"""Regression, parity, and pipeline optimization tests for RAW alignment, sensor cleanup, and fusion."""
from __future__ import annotations

import contextlib
import os
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import cv2
import numpy as np
import pytest
import rawpy

from core import frame_resolution_cache, raw_native_demosaic, raw_proxy, raw_sessions, source_frames
from core.multi_focus_fusion import MultiFocusFusion
from core.openfocus_alignment import AlignmentTransform, estimate_alignment_plan, gpu_params, map_coords
from core.registration import ImageRegistration, PerspectiveWarp, RegistrationCancelled
from fusion_methods import dct, gff, gfg_fgf
from utils import linear_dng, sensor_cleanup


_MATRIX = (
    (0.8293, -0.1611, -0.1132),
    (-0.4759, 1.2711, 0.2275),
    (-0.1013, 0.2415, 0.5509),
)
_XTRANS = np.array(
    [
        [1, 2, 1, 1, 0, 1],
        [0, 1, 0, 2, 1, 2],
        [1, 2, 1, 1, 0, 1],
        [1, 0, 1, 1, 2, 1],
        [2, 1, 2, 0, 1, 0],
        [1, 0, 1, 1, 2, 1],
    ],
    dtype=np.uint8,
)


class _SyntheticCfaSensor:
    def __init__(
        self,
        cfa_pixels: np.ndarray,
        *,
        pattern: np.ndarray | None = None,
        flip: int = 0,
        black: tuple[int, int, int, int] = (64, 64, 64, 64),
        white: int = 16383,
    ) -> None:
        self.raw_pattern = (
            np.array([[0, 1], [3, 2]], dtype=np.uint8) if pattern is None else pattern
        )
        self.raw_type = rawpy.RawType.Flat
        self.num_colors = 3
        self.color_desc = b"RGBG"
        h, w = cfa_pixels.shape
        self.sizes = SimpleNamespace(
            raw_width=w,
            raw_height=h,
            width=w,
            height=h,
            top_margin=0,
            left_margin=0,
            pixel_aspect=1.0,
            flip=flip,
        )
        self.rgb_xyz_matrix = np.array((*_MATRIX, (0.0, 0.0, 0.0)))
        self.camera_whitebalance = (1.8, 1.0, 1.4, 1.0)
        self.black_level_per_channel = black
        self.white_level = white
        self.camera_white_level_per_channel = None
        self.raw_image = np.ascontiguousarray(cfa_pixels, dtype=np.uint16)

    def raw_color(self, row: int, col: int) -> int:
        return int(
            self.raw_pattern[row % self.raw_pattern.shape[0], col % self.raw_pattern.shape[1]]
        )

    @property
    def raw_image_visible(self) -> np.ndarray:
        s = self.sizes
        return self.raw_image[s.top_margin : s.top_margin + s.height, s.left_margin : s.left_margin + s.width]

    def extract_thumb(self) -> None:
        raise rawpy.LibRawNoThumbnailError()

    def open_file(self, path: str) -> None:
        assert isinstance(path, str)

    def __enter__(self) -> _SyntheticCfaSensor:
        return self

    def __exit__(self, *args: object) -> None:
        pass


def _make_textured_rgb_u16(height: int, width: int, *, seed: int = 0, gain: float = 1.0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    canvas = np.full((height, width), 0.20, dtype=np.float32)
    count = max(120, (height * width) // 2400)
    for _ in range(count):
        x1 = int(rng.integers(8, max(9, width - 8)))
        y1 = int(rng.integers(8, max(9, height - 8)))
        x2 = int(rng.integers(8, max(9, width - 8)))
        y2 = int(rng.integers(8, max(9, height - 8)))
        cv2.line(canvas, (x1, y1), (x2, y2), float(rng.uniform(0.10, 0.95)), int(rng.integers(3, 8)))
    canvas = cv2.GaussianBlur(canvas, (5, 5), 1.2)
    r = np.clip(canvas * 14500.0 * gain, 200.0, 15800.0)
    g = np.clip(canvas * 14000.0 * gain, 200.0, 15800.0)
    b = np.clip(canvas * 13500.0 * gain, 200.0, 15800.0)
    return np.stack([r, g, b], axis=-1).astype(np.uint16)


def _mosaic_rggb(rgb_u16: np.ndarray, *, black: int = 64, white: int = 16383) -> np.ndarray:
    cfa = np.empty(rgb_u16.shape[:2], dtype=np.uint16)
    cfa[0::2, 0::2] = rgb_u16[0::2, 0::2, 0]
    cfa[0::2, 1::2] = rgb_u16[0::2, 1::2, 1]
    cfa[1::2, 0::2] = rgb_u16[1::2, 0::2, 1]
    cfa[1::2, 1::2] = rgb_u16[1::2, 1::2, 2]
    return np.clip(cfa.astype(np.int32) + black, 0, white).astype(np.uint16)


def _write_cfa_dng(
    dng_path: Path,
    cfa_pixels: np.ndarray,
    *,
    pattern: np.ndarray | None = None,
    flip: int = 0,
    black: tuple[int, int, int, int] = (64, 64, 64, 64),
    white: int = 16383,
) -> Path:
    sensor = _SyntheticCfaSensor(cfa_pixels, pattern=pattern, flip=flip, black=black, white=white)
    stub = dng_path.with_suffix(".nef")
    stub.write_bytes(b"synthetic-cfa-container")
    with (
        mock.patch.object(rawpy, "RawPy", return_value=sensor),
        mock.patch.object(linear_dng, "_camera_identity", return_value=("Nikon", "Nikon Synthetic")),
    ):
        linear_dng.convert_raw_to_dng(dng_path, stub)
    stub.unlink(missing_ok=True)
    return dng_path


def _write_bayer_dng_stack(
    tmp_path: Path,
    *,
    count: int = 4,
    height: int = 384,
    width: int = 512,
    shifts: list[tuple[float, float, float]] | None = None,
    exposure_gains: list[float] | None = None,
) -> tuple[list[Path], list[source_frames.SourceFrame]]:
    base_rgb = _make_textured_rgb_u16(height, width, seed=11)
    paths: list[Path] = []
    frames: list[source_frames.SourceFrame] = []
    for idx in range(count):
        img = base_rgb
        if shifts is not None and idx < len(shifts):
            dx, dy, deg = shifts[idx]
            if dx != 0.0 or dy != 0.0 or deg != 0.0:
                center = (width * 0.5, height * 0.5)
                mat = cv2.getRotationMatrix2D(center, deg, 1.0)
                mat[0, 2] += dx
                mat[1, 2] += dy
                img = cv2.warpAffine(
                    base_rgb,
                    mat,
                    (width, height),
                    flags=cv2.INTER_CUBIC,
                    borderMode=cv2.BORDER_REFLECT_101,
                )
        if exposure_gains is not None and idx < len(exposure_gains) and exposure_gains[idx] != 1.0:
            img = np.clip(img.astype(np.float32) * exposure_gains[idx], 100.0, 15800.0).astype(np.uint16)
        cfa = _mosaic_rggb(img)
        p = _write_cfa_dng(tmp_path / f"frame_{idx:02d}.dng", cfa)
        paths.append(p)
        frames.append(source_frames.scan_source(str(p), linear=False)[0])
    return paths, frames


def _spy_rawpy_factory(calls_out: list[dict[str, object]]):
    orig_cls = rawpy.RawPy

    class _TrackedRawPy:
        def __init__(self) -> None:
            self._inner = orig_cls()

        def __getattr__(self, name: str):
            return getattr(self._inner, name)

        def postprocess(self, *args, **kwargs):
            calls_out.append(dict(kwargs))
            return self._inner.postprocess(*args, **kwargs)

        def __enter__(self):
            self._inner.__enter__()
            return self

        def __exit__(self, *args):
            return self._inner.__exit__(*args)

    return _TrackedRawPy


def _transform_corners(transform: AlignmentTransform, height: int, width: int) -> np.ndarray:
    xs = np.array([0.0, float(width - 1), 0.0, float(width - 1)], dtype=np.float32)
    ys = np.array([0.0, 0.0, float(height - 1), float(height - 1)], dtype=np.float32)
    u, v = map_coords(gpu_params(transform.f8), xs, ys)
    return np.stack([u, v], axis=-1)


@pytest.mark.parametrize("flip,expected_shape", [(0, (256, 384)), (3, (256, 384)), (6, (384, 256))])
def test_raw_proxy_bayer_green_orientations_and_dtypes(tmp_path: Path, flip: int, expected_shape: tuple[int, int]) -> None:
    rgb = _make_textured_rgb_u16(256, 384, seed=7)
    cfa = _mosaic_rggb(rgb)
    dng = _write_cfa_dng(tmp_path / f"flip_{flip}.dng", cfa, flip=flip)
    frame = source_frames.scan_source(str(dng), linear=False)[0]

    assert raw_proxy.is_raw_proxy_candidate(frame) is True
    assert tuple(frame.shape[:2]) == expected_shape

    pp_calls: list[dict[str, object]] = []
    with mock.patch.object(rawpy, "RawPy", _spy_rawpy_factory(pp_calls)):
        luma_u8 = raw_proxy.decode_raw_luma_proxy(frame, 192, dtype=np.uint8)
        luma_u16 = raw_proxy.decode_raw_luma_proxy(frame, 192, dtype=np.uint16)

    assert len(pp_calls) == 0
    assert luma_u8 is not None and luma_u8.dtype == np.uint8 and luma_u8.ndim == 2
    assert luma_u16 is not None and luma_u16.dtype == np.uint16 and luma_u16.ndim == 2
    assert luma_u8.shape[1] == 192
    assert abs(luma_u8.shape[0] - round(expected_shape[0] * 192 / expected_shape[1])) <= 1

    rgb_proxy = raw_proxy.decode_raw_rgb_proxy(frame, 192, dtype=np.uint8)
    assert rgb_proxy is not None and rgb_proxy.dtype == np.uint8 and rgb_proxy.ndim == 3
    assert rgb_proxy.shape[:2] == luma_u8.shape and rgb_proxy.shape[2] == 3


def test_raw_proxy_xtrans_uses_half_size_linear_and_linear_raw_skips_rawpy(tmp_path: Path) -> None:
    rgb_x = _make_textured_rgb_u16(192, 240, seed=13)
    cfa_x = np.empty((192, 240), dtype=np.uint16)
    for r in range(6):
        for c in range(6):
            ch = int(_XTRANS[r, c])
            cfa_x[r::6, c::6] = np.clip(rgb_x[r::6, c::6, ch].astype(np.int32) + 64, 0, 16383).astype(np.uint16)
    xtrans_dng = _write_cfa_dng(tmp_path / "xtrans.dng", cfa_x, pattern=_XTRANS)
    x_frame = source_frames.scan_source(str(xtrans_dng), linear=False)[0]

    seen_kwargs: list[dict[str, object]] = []
    with mock.patch.object(rawpy, "RawPy", _spy_rawpy_factory(seen_kwargs)):
        x_luma = raw_proxy.decode_raw_luma_proxy(x_frame, 120, dtype=np.uint8)
    assert x_luma is not None and x_luma.shape == (96, 120) and x_luma.dtype == np.uint8
    assert seen_kwargs == []

    lin_path = tmp_path / "linear_raw.dng"
    lin_rgb = _make_textured_rgb_u16(160, 200, seed=17) * 4
    meta = linear_dng.LinearDNGMetadata(_MATRIX, (0.5, 1.0, 2.0 / 3.0), "Nikon", "Nikon Synthetic")
    linear_dng.write_linear_dng(lin_path, lin_rgb, meta)
    lin_frame = source_frames.scan_source(str(lin_path), linear=True)[0]

    with mock.patch.object(rawpy, "RawPy", side_effect=AssertionError("LinearRaw proxy should skip rawpy")):
        lin_luma = raw_proxy.decode_raw_luma_proxy(lin_frame, 100, dtype=np.uint16)
        lin_bgr = raw_proxy.decode_raw_rgb_proxy(lin_frame, 100, dtype=np.uint16)

    assert lin_luma is not None and lin_luma.shape == (80, 100) and lin_luma.dtype == np.uint16
    assert lin_bgr is not None and lin_bgr.shape == (80, 100, 3) and lin_bgr.dtype == np.uint16


def test_raw_proxy_unwrapping_rejects_mutated_sources_and_detects_tampering(tmp_path: Path) -> None:
    _, frames = _write_bayer_dng_stack(tmp_path, count=1, height=128, width=160)
    raw_src = frames[0]

    passthrough = source_frames.exposure_frames([raw_src], [1.0], normalize=False)[0]
    assert raw_proxy.unwrap_raw_proxy_source(passthrough) is raw_src

    mutated = source_frames.process_frame(
        raw_src,
        lambda img: img,
        shape=raw_src.shape,
        dtype=raw_src.dtype,
    )
    assert raw_proxy.unwrap_raw_proxy_source(mutated) is None
    assert raw_proxy.unwrap_raw_geometry_chain(mutated) is None
    assert raw_proxy.decode_raw_luma_proxy(mutated, 80) is None

    png_path = tmp_path / "plain.png"
    cv2.imwrite(str(png_path), np.zeros((64, 64, 3), dtype=np.uint8))
    png_frame = source_frames.scan_source(str(png_path))[0]
    assert raw_proxy.is_raw_proxy_candidate(png_frame) is False
    assert raw_proxy.decode_raw_luma_proxy(png_frame, 32) is None

    warped = source_frames.process_frame(
        raw_src,
        PerspectiveWarp(
            source=raw_src,
            matrix=tuple(float(v) for v in np.eye(3, dtype=np.float64).ravel()),
            matrix_dtype="float64",
            dsize=(160, 128),
        ),
        shape=(128, 160, 3),
        dtype=raw_src.dtype,
    )
    cropped = source_frames.crop_frame(warped, 8, 8, 144, 112)
    exposed = source_frames.exposure_frames([cropped], [1.2], normalize=False)[0]
    chain = raw_proxy.unwrap_raw_geometry_chain(exposed)
    assert chain is not None and chain[0] is raw_src
    rgb_p = raw_proxy.decode_raw_rgb_proxy(chain[0], 80, dtype=raw_src.dtype)
    assert rgb_p is not None
    warped_p = raw_proxy.apply_proxy_geometry_ops(rgb_p, chain[0].shape, chain[1])
    assert warped_p is not None and warped_p.shape[:2] == (56, 72)

    from threadpoolctl import ThreadpoolController

    with ThreadpoolController().limit(limits=1):
        with raw_proxy.rawpy_openmp_threads(2):
            pass

    with open(raw_src.path, "ab") as fh:
        fh.write(b"corrupt")
    with pytest.raises(OSError, match="Source changed"):
        raw_proxy.decode_raw_luma_proxy(raw_src, 80)


def test_corrupt_dng_falls_back_during_alignment_admission(tmp_path: Path) -> None:
    paths, frames = _write_bayer_dng_stack(tmp_path, count=2)
    corrupt = paths[1]
    corrupt.write_bytes(b"not a TIFF file")

    assert raw_proxy._probe_linear_proxy_details(str(corrupt)) is None
    assert raw_proxy.estimate_raw_proxy_decode_bytes(frames[1], 256) > 0
    assert raw_proxy.estimate_raw_full_decode_bytes(frames[1]) > 0

    with pytest.raises(OSError, match="Source changed") as error:
        estimate_alignment_plan(frames)
    assert str(corrupt) in str(error.value)


def test_openfocus_alignment_proxy_parity_and_single_demosaic(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    shifts = [(0.0, 0.0, 0.0), (2.4, -1.7, 0.15), (4.8, -3.4, 0.30)]
    _, frames = _write_bayer_dng_stack(tmp_path, count=3, height=1280, width=1920, shifts=shifts)

    pp_calls: list[dict[str, object]] = []
    monkeypatch.setattr(rawpy, "RawPy", _spy_rawpy_factory(pp_calls))
    source_frames.SOURCE_CACHE.clear()
    plan_proxy = estimate_alignment_plan(frames, rotation=2.0)
    assert len(pp_calls) == 0

    source_frames.SOURCE_CACHE.clear()
    monkeypatch.setattr(raw_proxy, "decode_raw_luma_proxy", lambda *a, **k: None)
    plan_full = estimate_alignment_plan(frames, rotation=2.0)
    assert len(pp_calls) == len(frames)

    max_corner_err = 0.0
    for idx in range(1, len(frames)):
        c_proxy = _transform_corners(plan_proxy.transforms[idx], 1280, 1920)
        c_full = _transform_corners(plan_full.transforms[idx], 1280, 1920)
        err = float(np.max(np.linalg.norm(c_proxy - c_full, axis=-1)))
        max_corner_err = max(max_corner_err, err)
    assert max_corner_err <= 0.15, f"Corner diff {max_corner_err:.4f} exceeded 0.15 px"

    monkeypatch.undo()
    source_frames.SOURCE_CACHE.clear()
    pp_e2e: list[dict[str, object]] = []
    monkeypatch.setattr(rawpy, "RawPy", _spy_rawpy_factory(pp_e2e))
    monkeypatch.setattr(frame_resolution_cache, "RETAINED_FRAME_LIMIT_BYTES", 1)
    with frame_resolution_cache.render_scope(frames):
        reg = ImageRegistration(method="openfocus", defer_warps=True, max_rotation_deg=2.0)
        aligned = reg.process(frames, thread_count=2)
        assert len(pp_e2e) == 0
        fused = MultiFocusFusion(
            algorithm="openfocus_a",
            use_gpu=False,
            exposure_match=True,
            base_frame="none",
        ).fuse(aligned, thread_count=2)
    assert fused is not None and fused.dtype in (np.uint16, np.float32)
    full_pp = [call for call in pp_e2e if not call.get("half_size")]
    assert len(full_pp) == len(frames), f"Expected 1 full-res postprocess per frame ({len(frames)}), got {len(full_pp)}"


def test_ecc_and_homography_raw_proxy_and_strict_cancellation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    shifts = [(0.0, 0.0, 0.0), (2.5, -1.5, 0.0), (-1.8, 2.2, 0.2)]
    _, frames = _write_bayer_dng_stack(tmp_path, count=3, height=320, width=416, shifts=shifts)

    pp_calls: list[dict[str, object]] = []
    monkeypatch.setattr(rawpy, "RawPy", _spy_rawpy_factory(pp_calls))

    ecc = ImageRegistration(method="ecc", downscale_width=200, defer_warps=True)
    aligned_ecc = ecc.process(frames, thread_count=2)
    assert len(aligned_ecc) == 3
    assert len(pp_calls) == 0

    pp_calls.clear()
    homog = ImageRegistration(method="homography", downscale_width=200, defer_warps=True)
    aligned_homog = homog.process(frames, thread_count=2)
    assert len(aligned_homog) == 3
    assert [c for c in pp_calls if not c.get("half_size")] == []

    seen = 0
    orig_proxy = raw_proxy.decode_raw_rgb_proxy

    def cancel_on_second(frame, target_width, *, dtype=np.uint8, should_cancel=None):
        nonlocal seen
        seen += 1
        return orig_proxy(frame, target_width, dtype=dtype, should_cancel=should_cancel)

    monkeypatch.setattr(raw_proxy, "decode_raw_rgb_proxy", cancel_on_second)
    previous_threads = cv2.getNumThreads()
    try:
        cv2.setNumThreads(3)
        # Some backends report their pool size after enabling parallelism.
        expected_threads = cv2.getNumThreads()
        with pytest.raises(RegistrationCancelled):
            ImageRegistration(method="homography", downscale_width=200, defer_warps=True).process(
                frames,
                thread_count=2,
                should_cancel=lambda: seen >= 1,
            )
        assert cv2.getNumThreads() == expected_threads
    finally:
        cv2.setNumThreads(0 if previous_threads == 1 else previous_threads)


def test_ecc_raw_proxy_keeps_precision_on_dark_smooth_linear_stacks(tmp_path: Path) -> None:
    # Defocused areas of a dark linear RAW stack span only a few dozen 8-bit
    # levels; ECC must still recover the breathing scale and shift from them.
    height, width = 768, 1024
    base = cv2.GaussianBlur(_make_textured_rgb_u16(height, width, seed=11).astype(np.float32), (0, 0), 8)
    base = np.clip(base * 0.03, 0, 65535).astype(np.uint16)
    truths, frames = [], []
    for idx in range(5):
        mat = cv2.getRotationMatrix2D((width / 2, height / 2), 0.0, 1.0 + 0.004 * idx)
        mat[0, 2] += 0.7 * idx
        mat[1, 2] -= 0.4 * idx
        img = cv2.warpAffine(base, mat, (width, height), flags=cv2.INTER_CUBIC,
                             borderMode=cv2.BORDER_REFLECT_101)
        path = _write_cfa_dng(tmp_path / f"dark_{idx:02d}.dng", _mosaic_rggb(img))
        frames.append(source_frames.scan_source(str(path), linear=True)[0])
        truths.append(np.vstack([mat, [0.0, 0.0, 1.0]]))

    aligned = ImageRegistration(method="ecc", downscale_width=512, defer_warps=True).process(
        frames, thread_count=2)

    def warp_matrix(frame):
        for _ in range(6):
            if isinstance(frame, PerspectiveWarp):
                return np.asarray(frame.matrix, dtype=np.float64).reshape(3, 3)
            frame = getattr(frame, "processor", None) or getattr(frame, "source", None)
        raise AssertionError("aligned frame has no deferred warp")

    mats = [warp_matrix(frame) for frame in aligned]
    corners = np.array([[0, 0, 1], [width - 1, 0, 1], [0, height - 1, 1], [width - 1, height - 1, 1]],
                       dtype=np.float64).T
    worst = 0.0
    for idx in range(1, len(frames)):
        estimated = np.linalg.inv(mats[0]) @ mats[idx] @ corners
        expected = np.linalg.inv(truths[idx]) @ corners
        worst = max(worst, float(np.abs(estimated[:2] / estimated[2] - expected[:2] / expected[2]).max()))
    # An 8-bit proxy leaves about 0.17 px here; 16 bits about 0.03 px.
    assert worst <= 0.08, f"ECC corner error {worst:.3f} px"


def test_sensor_cleanup_defect_and_denoise_parity_and_reuse() -> None:
    rng = np.random.default_rng(2026)
    yy, xx = np.mgrid[0:256, 0:320]
    smooth = (8000 + yy * 20 + xx * 15).astype(np.int32)
    base_u16 = np.stack([smooth, smooth + 200, smooth - 200], axis=-1).astype(np.uint16)
    stack_u16: list[np.ndarray] = []
    for _k in range(5):
        img = np.clip(
            base_u16.astype(np.int32) + rng.integers(-80, 81, size=(256, 320, 3)),
            0,
            65535,
        ).astype(np.uint16)
        img[40, 50] = (65000, 65000, 65000)
        img[120, 210] = (10, 10, 10)
        img[180:182, 90:92] = (64000, 64000, 64000)
        stack_u16.append(img)

    class _TrackedFrame:
        def __init__(self, arr: np.ndarray, idx: int) -> None:
            self._arr = arr
            self.shape = arr.shape
            self.dtype = arr.dtype
            self.size = arr.size
            self.nbytes = arr.nbytes
            self.ndim = arr.ndim
            self.index = idx

    resolve_calls = [0] * len(stack_u16)
    wrapped = [_TrackedFrame(arr, i) for i, arr in enumerate(stack_u16)]

    def fake_resolve(frame, should_cancel=None):
        resolve_calls[frame.index] += 1
        return frame._arr

    # The search for sharp defects and the one for soft marks each read a photo once.
    # 1) Isolated-only stack: single pass resolve per seed/rest frame (0 re-resolves).
    iso_only = [arr.copy() for arr in stack_u16]
    for arr in iso_only:
        arr[180:182, 90:92] = base_u16[180:182, 90:92]
    wrapped_iso = [_TrackedFrame(arr, i) for i, arr in enumerate(iso_only)]
    with mock.patch("core.source_frames.resolve_frame", side_effect=fake_resolve):
        with mock.patch.object(sensor_cleanup, "_defect_sample_workers", return_value=4):
            _, iso_report = sensor_cleanup.repair_persistent_defects(wrapped_iso, return_report=True)
    assert iso_report.count > 0
    assert all(c <= 2 for c in resolve_calls)

    # 2) Isolated + 2x2 cluster stack: serial vs parallel parity and non-seed frames resolved once.
    resolve_calls[:] = [0] * len(stack_u16)
    with mock.patch("core.source_frames.resolve_frame", side_effect=fake_resolve):
        with mock.patch.object(sensor_cleanup, "_defect_sample_workers", return_value=1):
            _, serial_report = sensor_cleanup.repair_persistent_defects(wrapped, return_report=True)
        calls_after_serial = list(resolve_calls)
        resolve_calls[:] = [0] * len(stack_u16)
        with mock.patch.object(sensor_cleanup, "_defect_sample_workers", return_value=4):
            _, parallel_report = sensor_cleanup.repair_persistent_defects(wrapped, return_report=True)

    assert serial_report.count == parallel_report.count and serial_report.count > 0
    assert serial_report.site_indices == parallel_report.site_indices
    assert all(c <= 2 for c in calls_after_serial[2:])
    assert all(c <= 2 for c in resolve_calls[2:])

    sites = np.frombuffer(serial_report.site_indices, dtype=np.int64)
    coords = {(int(s // 320), int(s % 320)) for s in sites}
    assert (40, 50) in coords
    assert (120, 210) in coords
    assert (180, 90) in coords

    for dtype in (np.uint8, np.uint16):
        max_v = 255 if dtype == np.uint8 else 65535
        sample = rng.integers(0, max_v, size=(320, 128, 3), dtype=dtype)
        sample[32, 48] = (max_v, max_v, max_v)
        f32 = sample.astype(np.float32)
        blur = cv2.GaussianBlur(f32, (3, 3), 0)
        thr = 4 if dtype == np.uint8 else 1028
        ref = np.rint(np.where(np.abs(f32 - blur) <= thr, (f32 + blur) * np.float32(0.5), f32)).astype(dtype)

        admitted: list[int] = []
        with mock.patch("core.resource_policy.require_memory", side_effect=lambda b, **kw: admitted.append(int(b))):
            out_nomask = sensor_cleanup.cleanup_sensor_image(sample, None, sensor_denoise=True)
        expected_max = sample.nbytes + sensor_cleanup._cleanup_temporary_bytes(sample, True)
        assert max(admitted) == expected_max
        np.testing.assert_array_equal(out_nomask, ref)

        mask = np.zeros((320, 128), dtype=bool)
        mask[255, 16] = True  # boundary row across 256-row band split
        mask[256, 32] = True
        plan = sensor_cleanup.SensorDefectMask(128, 320, float(2.0 / (320 * 128)), mask)
        inpainted = sensor_cleanup.cleanup_sensor_image(sample, plan, sensor_denoise=False)
        inpainted_f = inpainted.astype(np.float32)
        blur_m = cv2.GaussianBlur(inpainted_f, (3, 3), 0)
        ref_masked = np.rint(
            np.where(np.abs(inpainted_f - blur_m) <= thr, (inpainted_f + blur_m) * np.float32(0.5), inpainted_f)
        ).astype(dtype)
        out_masked = sensor_cleanup.cleanup_sensor_image(sample, plan, sensor_denoise=True)
        np.testing.assert_array_equal(out_masked, ref_masked)


def test_parallel_proxy_exposure_gains_and_reuse_only_fusion(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    gains = [1.0, 1.35, 0.78, 1.15]
    _, frames = _write_bayer_dng_stack(
        tmp_path, count=4, height=320, width=448, exposure_gains=gains,
    )

    fusion = MultiFocusFusion(algorithm="dct", exposure_match=True, base_frame="first", use_gpu=False)

    orig_resolve = source_frames.resolve_frame
    resolve_calls = 0

    def tracked_resolve(frame, **kwargs):
        nonlocal resolve_calls
        resolve_calls += 1
        return orig_resolve(frame, **kwargs)

    monkeypatch.setattr(source_frames, "resolve_frame", tracked_resolve)
    proxy_gains = fusion._exposure_gains_for_source(frames, thread_count=4)
    assert resolve_calls == 0

    monkeypatch.setattr(raw_proxy, "decode_raw_rgb_proxy", lambda *a, **k: None)
    ref_gains = fusion._exposure_gains_for_source(frames, thread_count=4)
    assert resolve_calls == len(frames)
    # Site-sampled RGB proxies trade demosaic interpolation for speed; clip-plateau
    # means drift a few percent from full-resolve means (measured worst ~6.3%).
    np.testing.assert_allclose(proxy_gains, ref_gains, rtol=0.08)

    monkeypatch.undo()
    with frame_resolution_cache.render_scope(frames) as scope:
        assert scope is not None
        for alg in ("openfocus_a", "openfocus_c"):
            res = MultiFocusFusion(
                algorithm=alg,
                use_gpu=False,
                exposure_match=True,
                base_frame="first",
            ).fuse(frames, thread_count=2)
            assert res is not None and res.shape == frames[0].shape
        assert scope._cache is None or len(scope._cache._entries) == 0


def test_openfocus_b_half_proxy_depth_skips_snapshot_and_pp(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _, frames = _write_bayer_dng_stack(tmp_path, count=3, height=320, width=416)
    pp_calls: list[dict[str, object]] = []
    monkeypatch.setattr(rawpy, "RawPy", _spy_rawpy_factory(pp_calls))
    snap_stages: list[str] = []
    orig_snap = source_frames.materialize_for_repeated_access

    def tracked_snap(*args, **kwargs):
        snap_stages.append("snapshot")
        return orig_snap(*args, **kwargs)

    monkeypatch.setattr(source_frames, "materialize_for_repeated_access", tracked_snap)

    with frame_resolution_cache.render_scope(frames) as scope:
        fused = MultiFocusFusion(
            algorithm="openfocus_b",
            use_gpu=False,
            exposure_match=True,
            tile_enabled=False,
            base_frame="none",
        ).fuse(frames, smoothing=3, edge_detail=False, thread_count=2)
        assert fused.shape == frames[0].shape
        assert snap_stages == []
        full_pp = [call for call in pp_calls if not call.get("half_size")]
        assert len(full_pp) <= len(frames)
        assert scope._cache is None or len(scope._cache._entries) == 0

    # raw_decode_openmp_scope must cleanly enter and exit without raising
    with raw_proxy.raw_decode_openmp_scope(active_workers=2):
        assert len(frames) == 3


def test_gff_skips_zero_win_resolve_and_dct_gfg_u16_parity() -> None:
    rng = np.random.default_rng(99)
    arr0 = rng.integers(500, 60000, size=(64, 80, 3), dtype=np.uint16)
    arr1 = rng.integers(500, 60000, size=(64, 80, 3), dtype=np.uint16)
    flat = np.full((64, 80, 3), 20000, dtype=np.uint16)

    class _CountingFrame:
        def __init__(self, arr: np.ndarray, idx: int) -> None:
            self._arr = arr
            self.shape = arr.shape
            self.dtype = arr.dtype
            self.size = arr.size
            self.nbytes = arr.nbytes
            self.ndim = arr.ndim
            self.idx = idx
            self.resolves = 0

    f0 = _CountingFrame(arr0, 0)
    f1 = _CountingFrame(flat, 1)

    def resolve_stub(frame, should_cancel=None):
        if isinstance(frame, _CountingFrame):
            frame.resolves += 1
            return frame._arr
        return frame

    with mock.patch("core.source_frames.resolve_frame", side_effect=resolve_stub):
        out_gff = gff.gff_impl([f0, f1], None, kernel_size=5, thread_count=1)

    assert out_gff.shape == arr0.shape
    assert f1.resolves == 1

    dct_u16 = dct.dct_focus_stack_fusion([arr0, arr1], block_size=8, kernel_size=5, use_gpu=False, thread_count=1)
    assert dct_u16.shape == arr0.shape
    assert np.array_equal(
        dct_u16,
        dct.dct_focus_stack_fusion([arr0, arr1], block_size=8, kernel_size=5, use_gpu=False, thread_count=2),
    )

    out_gfg_u16 = gfg_fgf.gfgfgf_impl([arr0, arr1], kernel_size=7, thread_count=1)
    arr0_f = arr0.astype(np.float32) * np.float32(255.0 / 65535.0)
    arr1_f = arr1.astype(np.float32) * np.float32(255.0 / 65535.0)
    out_gfg_f32 = gfg_fgf.gfgfgf_impl([arr0_f, arr1_f], kernel_size=7, thread_count=1)
    diff = np.abs(out_gfg_u16.astype(np.float32) - out_gfg_f32)
    assert float(np.max(diff)) <= 0.5


def test_sliding_raw_prefetcher_bounds_depth_and_cancels_cleanly() -> None:
    import threading
    from core.multi_focus_fusion import _SlidingRawPrefetcher

    active = 0
    peak_active = 0
    lock = threading.Lock()
    started = threading.Event()
    release = threading.Event()
    tokens = [object() for _ in range(5)]

    def fake_resolve(frame, should_cancel=None):
        nonlocal active, peak_active
        idx = tokens.index(frame)
        with lock:
            active += 1
            if active > peak_active:
                peak_active = active
        try:
            if should_cancel is not None and should_cancel():
                raise RegistrationCancelled("cancelled")
            if idx == 0:
                started.set()
                release.wait(timeout=1.0)
            return np.full((8, 8, 3), idx + 1, dtype=np.uint16)
        finally:
            with lock:
                active -= 1

    with mock.patch("core.source_frames.resolve_frame", side_effect=fake_resolve):
        prefetcher = _SlidingRawPrefetcher(
            list(enumerate(tokens)), depth=2, should_cancel=None, omp_workers=2,
        )
        prefetcher.start()
        try:
            assert started.wait(timeout=1.0)
            assert prefetcher._max_in_flight <= 2
            release.set()
            for idx, tok in enumerate(tokens):
                out = prefetcher.take(idx, tok)
                assert out.shape == (8, 8, 3)
                assert int(out[0, 0, 0]) == idx + 1
            # Re-requesting an already-consumed frame falls back directly.
            retry = prefetcher.take(0, tokens[0])
            assert int(retry[0, 0, 0]) == 1
        finally:
            prefetcher.close()
        assert prefetcher._pool is None
        assert prefetcher._stop.is_set()
        assert peak_active <= 2

        cancelled = threading.Event()
        gate = threading.Event()

        def blocking_resolve(frame, should_cancel=None):
            started.set()
            gate.wait(timeout=1.0)
            if should_cancel is not None and should_cancel():
                raise RegistrationCancelled("cancelled")
            return np.zeros((4, 4, 3), dtype=np.uint16)

        started.clear()
        with mock.patch("core.source_frames.resolve_frame", side_effect=blocking_resolve):
            cancel_prefetcher = _SlidingRawPrefetcher(
                list(enumerate(tokens[:3])),
                depth=2,
                should_cancel=cancelled.is_set,
                omp_workers=2,
            )
            cancel_prefetcher.start()
            try:
                assert started.wait(timeout=1.0)
                cancelled.set()
                gate.set()
                with pytest.raises(RegistrationCancelled):
                    cancel_prefetcher.take(0, tokens[0])
            finally:
                cancel_prefetcher.close()
            assert cancel_prefetcher._pool is None


def test_openfocus_alignment_crop_parity_and_lanczos_region_warp(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from core import openfocus_alignment as oa

    shifts = [(i * 2.2, -i * 1.4, i * 0.12) for i in range(6)]
    _, frames = _write_bayer_dng_stack(tmp_path, count=6, height=1024, width=1536, shifts=shifts)

    source_frames.SOURCE_CACHE.clear()
    plan_proxy = estimate_alignment_plan(frames, rotation=2.0)

    source_frames.SOURCE_CACHE.clear()
    monkeypatch.setattr(raw_proxy, "is_raw_proxy_candidate", lambda *a, **k: False)
    plan_full = estimate_alignment_plan(frames, rotation=2.0)

    def _crop_rect(plan) -> tuple[int, int, int, int]:
        bounds = [t.valid_bounds for t in plan.transforms]
        return (
            max(b[0] for b in bounds),
            max(b[1] for b in bounds),
            min(b[2] for b in bounds),
            min(b[3] for b in bounds),
        )

    cp = _crop_rect(plan_proxy)
    cf = _crop_rect(plan_full)
    assert abs((cp[2] - cp[0]) - (cf[2] - cf[0])) <= 2
    assert abs((cp[3] - cp[1]) - (cf[3] - cf[1])) <= 2

    # Verify _warp_alignment_cv_region produces identical pixels with native Lanczos4 vs cv2.
    monkeypatch.undo()
    source_frames.SOURCE_CACHE.clear()
    sample = source_frames.resolve_frame(frames[0])
    tf = plan_proxy.transforms[3]
    fast_crop = oa._warp_alignment_cv_region(
        sample, tf, cp[0], cp[1], cp[2] - cp[0], cp[3] - cp[1], "lanczos", None,
    )
    from core import _lanczos_warp

    monkeypatch.setattr(_lanczos_warp, "warp", lambda *a, **k: None)
    cv_crop = oa._warp_alignment_cv_region(
        sample, tf, cp[0], cp[1], cp[2] - cp[0], cp[3] - cp[1], "lanczos", None,
    )
    assert np.array_equal(fast_crop, cv_crop)


def test_bayer_chroma_only_luma_proxy_recovers_alignment_shift(tmp_path: Path) -> None:
    height, width = 512, 768
    base = _make_textured_rgb_u16(height, width, seed=219)
    base[..., 1] = 1800  # Constant green channel; all detail sits in R and B.
    offsets = [(0.0, 0.0, 0.0), (12.0, -8.0, 0.0)]
    frames = []
    for idx, (dx, dy, angle) in enumerate(offsets):
        mat = cv2.getRotationMatrix2D((width / 2.0, height / 2.0), angle, 1.0)
        mat[:, 2] += (dx, dy)
        warped = cv2.warpAffine(
            base, mat, (width, height), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT_101,
        )
        cfa = _mosaic_rggb(warped)
        assert np.ptp(cfa[0::2, 1::2]) == 0 and np.ptp(cfa[1::2, 0::2]) == 0
        p = _write_cfa_dng(tmp_path / f"chroma_{idx:02d}.dng", cfa)
        frames.append(source_frames.scan_source(str(p), linear=False, header_only=True)[0])

    proxy_half = raw_proxy.decode_raw_luma_proxy(frames[0], 384, dtype=np.uint16)
    proxy_full = raw_proxy.decode_raw_luma_proxy(frames[0], None, dtype=np.uint16)
    assert proxy_half is not None and int(np.ptp(proxy_half)) > 5000
    assert proxy_full is not None and int(np.ptp(proxy_full)) > 5000

    plan = estimate_alignment_plan(frames, reference_frame=1, rotation=0, magnification=0)
    tx, ty = plan.transforms[1].inverse_matrix[:2, 2]
    assert abs(float(tx) - 12.0) <= 0.35 and abs(float(ty) + 8.0) <= 0.35

    ecc = ImageRegistration(method="ecc", defer_warps=True, downscale_width=384, accelerate_ecc=False, auto_crop=False)
    ecc.process(frames, thread_count=2)
    m_ecc = np.asarray(ecc.alignment_plan.stages[0].matrices[1]).reshape(3, 3)
    assert abs(float(m_ecc[0, 2]) + 12.0) <= 0.25 and abs(float(m_ecc[1, 2]) - 8.0) <= 0.25


def test_linear_raw_proxy_rational_black_level_and_forbidden_tag_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    import tifffile

    height, width = 128, 768
    black = 1024
    meta = linear_dng.LinearDNGMetadata(_MATRIX, (0.5, 1.0, 2.0 / 3.0), "Nikon", "Nikon Synthetic")
    frames = []
    for name, sig in (("ref", 256), ("dim", 128)):
        path = tmp_path / f"{name}.dng"
        linear_dng.write_linear_dng(path, np.full((height, width, 3), black + sig, dtype=np.uint16), meta)
        with tifffile.TiffFile(path, mode="r+b") as tif:
            tif.pages[0].tags[50714].overwrite((black, 1, black, 1, black, 1))
        frames.append(source_frames.scan_source(str(path), linear=True, header_only=True)[0])

    proxy_codes = [int(raw_proxy.decode_raw_rgb_proxy(f, 512)[0, 0, 0]) for f in frames]
    source_frames.SOURCE_CACHE.clear()
    dev_codes = [int(source_frames.resolve_frame(f)[0, 0, 0]) for f in frames]
    assert proxy_codes == dev_codes == [260, 130]

    gains = MultiFocusFusion(algorithm="dct", exposure_match=True, base_frame="first", use_gpu=False)._exposure_gains_for_source(
        frames, thread_count=1,
    )
    assert abs(float(gains[0]) - 1.0) < 1e-3 and abs(float(gains[1]) - 2.0) < 1e-2

    # Non-trivial layout tags (e.g. LinearizationTable tag 50712) must skip direct proxy
    # cleanly and fall back to full RAW decoding.
    with mock.patch.object(
        linear_dng, "_read_linear_dng_header_from_tif", return_value=(meta, None),
    ):
        assert raw_proxy._read_linear_raw_tiff_proxy(
            frames[0], 512, is_luma=False, dtype=np.dtype(np.uint16), should_cancel=None,
        ) is None
        fallback = raw_proxy.decode_raw_rgb_proxy(frames[0], 512)
        assert fallback is not None and fallback.dtype == np.uint16


def test_depth_proxy_frames_and_raw_prefetch_respect_process_budget(tmp_path: Path) -> None:
    import shutil
    import tifffile
    from core import resource_policy
    from core.multi_focus_fusion import _prepare_raw_prefetch_sources
    from fusion_methods.openfocus_bc import _depth_proxy_frames

    height, width, count = 2048, 3072, 4
    budget = 85 << 20
    meta = linear_dng.LinearDNGMetadata(_MATRIX, (0.5, 1.0, 2.0 / 3.0), "Nikon", "Nikon Synthetic")
    hdr = tmp_path / "hdr.dng"
    linear_dng.write_linear_dng(hdr, np.full((64, 64, 3), 2500, dtype=np.uint16), meta)
    with tifffile.TiffFile(hdr) as tif:
        tags = [
            (t.code, int(t.dtype), t.count, t.value, False)
            for t in tif.pages[0].tags.values()
            if t.code in (271, 272) or t.code >= 50706
        ]
    hdr.unlink()

    fixture = tmp_path / "deflate_0.dng"
    px = np.full((height, width, 3), 2048, dtype=np.uint16)
    tifffile.imwrite(fixture, px, photometric=34892, planarconfig="contig", metadata=None, compression=8, extratags=tags)
    paths = [fixture] + [Path(shutil.copyfile(fixture, tmp_path / f"deflate_{i}.dng")) for i in range(1, count)]
    frames = [source_frames.scan_source(str(p), linear=True, header_only=True)[0] for p in paths]

    est = raw_proxy.estimate_raw_proxy_decode_bytes(frames[0], width // 2, is_luma=True)
    assert est >= height * width * 3 * 2  # Includes full uncompressed IFD workspace

    envelope = resource_policy.ProcessBudget(comfortable_ram=budget, maximum_ram=budget)
    with resource_policy.process_budget(envelope):
        batch = _depth_proxy_frames(frames, frames[0].shape, None, thread_count=count)
        assert batch is not None and batch._prefetcher is None
        _, fusion_prefetcher = _prepare_raw_prefetch_sources(
            frames,
            None,
            image_shape=(height, width),
            use_gpu=False,
            allow_pool=True,
            requested_thread_count=count,
        )
        assert fusion_prefetcher is None


@pytest.mark.parametrize("aligned", [False, True])
def test_aligned_raw_photos_are_judged_at_full_size(tmp_path: Path, aligned: bool) -> None:
    """Aligning half-size copies softens all but the reference photo, which would then win in smooth areas."""
    import functools
    from core import openfocus_alignment as oa
    from fusion_methods import openfocus_bc as bc

    meta = linear_dng.LinearDNGMetadata(_MATRIX, (0.5, 1.0, 2.0 / 3.0), "Nikon", "Nikon Synthetic")
    rng, frames = np.random.default_rng(3), []
    for index in range(3):
        path = tmp_path / f"photo_{index}.dng"
        linear_dng.write_linear_dng(path, rng.integers(2000, 9000, (512, 768, 3), dtype=np.uint16), meta)
        frame = source_frames.scan_source(str(path), linear=True, header_only=True)[0]
        if aligned and index:
            f8 = (384.4, 256.7, 384., 256., .1, 1.002, 1.002, 1.)
            fingerprint = oa._build_source_fingerprint(frame, frame.full_resolution(), None)
            frame = source_frames.process_frame(frame, functools.partial(
                oa.apply_alignment, transform=oa.AlignmentTransform(1, f8, f8, fingerprint, 0, 1, "")))
        frames.append(frame)
    source_frames.SOURCE_CACHE.clear()
    assert (bc._depth_proxy_frames(frames, frames[0].shape, None, thread_count=1) is None) == aligned


def test_linear_raw_proxy_preserves_fractional_black_and_white_levels(tmp_path: Path) -> None:
    import tifffile

    meta = linear_dng.LinearDNGMetadata(_MATRIX, (0.5, 1.0, 2.0 / 3.0), "Nikon", "Nikon Synthetic")
    frames = []
    for name, code in (("ref", 1036), ("dim", 1026)):
        path = tmp_path / f"{name}_frac.dng"
        linear_dng.write_linear_dng(path, np.full((128, 768, 3), code, dtype=np.uint16), meta)
        with tifffile.TiffFile(path, mode="r+b") as tif:
            tif.pages[0].tags[50714].overwrite((2049, 2) * 3)
            tif.pages[0].tags[50717].overwrite(4095)
        frames.append(source_frames.scan_source(str(path), linear=True, header_only=True)[0])

    proxy_codes = [int(raw_proxy.decode_raw_rgb_proxy(f, 512)[0, 0, 0]) for f in frames]
    source_frames.SOURCE_CACHE.clear()
    dev_codes = [int(source_frames.resolve_frame(f)[0, 0, 0]) for f in frames]
    assert proxy_codes == [245, 32]
    assert dev_codes == [245, 32]

    fusion = MultiFocusFusion(algorithm="dct", exposure_match=True, base_frame="first", use_gpu=False)
    gains = fusion._exposure_gains_for_source(frames, thread_count=1)
    assert gains == [1.0, 7.65625]


@pytest.mark.parametrize('cores,limit', [(None, 4), (2, 4), (4, 4), (8, 8), (12, 12), (20, 12)])      # there are twelve photos
def test_raw_alignment_uses_all_cores_but_no_more_than_memory_allows(monkeypatch, cores, limit):
    from core import registration, resource_policy
    monkeypatch.setattr(registration.os, 'cpu_count', lambda: cores)
    photos = [SimpleNamespace(raw_sensor_shape=(3000, 4000))] * 12
    assert registration._cap_raw_workers(photos, 32, 1024, None, is_luma=True) == limit
    assert registration._cap_raw_workers(photos, 2, 1024, None, is_luma=True) == 2
    monkeypatch.setattr(raw_proxy, 'is_raw_proxy_candidate', lambda _photo: True)
    monkeypatch.setattr(raw_proxy, 'estimate_raw_proxy_decode_bytes', lambda *_args, **_options: 100)
    monkeypatch.setattr(resource_policy, 'ram_ceiling', lambda _snapshot: 350)
    assert registration._cap_raw_workers(photos, 32, 1024, None, is_luma=True) == 3


def test_exposure_workers_respect_process_budget_for_raw_proxies(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    import shutil
    import threading
    import tifffile
    from core import resource_policy

    height, width, count = 2048, 3072, 4
    budget = 85 << 20
    meta = linear_dng.LinearDNGMetadata(_MATRIX, (0.5, 1.0, 2.0 / 3.0), "Nikon", "Nikon Synthetic")
    hdr = tmp_path / "hdr_exp.dng"
    linear_dng.write_linear_dng(hdr, np.full((64, 64, 3), 2500, dtype=np.uint16), meta)
    with tifffile.TiffFile(hdr) as tif:
        tags = [
            (t.code, int(t.dtype), t.count, t.value, False)
            for t in tif.pages[0].tags.values()
            if t.code in (271, 272) or t.code >= 50706
        ]
    hdr.unlink()

    fixture = tmp_path / "exp_0.dng"
    px = np.full((height, width, 3), 2048, dtype=np.uint16)
    px[:, ::2, 1] = 4096
    tifffile.imwrite(fixture, px, photometric=34892, planarconfig="contig", metadata=None, compression=8, extratags=tags)
    paths = [fixture] + [Path(shutil.copyfile(fixture, tmp_path / f"exp_{i}.dng")) for i in range(1, count)]
    frames = [source_frames.scan_source(str(p), linear=True, header_only=True)[0] for p in paths]

    lock = threading.Lock()
    live = 0
    max_live = 0
    orig_read = tifffile.TiffPage.asarray

    def tracked_read(page, *args, **kwargs):
        nonlocal live, max_live
        arr = orig_read(page, *args, **kwargs)
        if int(page.photometric) == 34892:
            with lock:
                live += 1
                max_live = max(max_live, live)
            try:
                return arr
            finally:
                with lock:
                    live -= 1
        return arr

    envelope = resource_policy.ProcessBudget(comfortable_ram=budget, maximum_ram=budget)
    fusion = MultiFocusFusion(algorithm="dct", exposure_match=True, base_frame="first", use_gpu=False)
    with resource_policy.process_budget(envelope), mock.patch.object(tifffile.TiffPage, "asarray", tracked_read):
        gains = fusion._exposure_gains_for_source(frames, thread_count=4)
    assert gains == [1.0, 1.0, 1.0, 1.0]
    assert max_live == 1


@pytest.mark.parametrize("compression", [None, 8], ids=["uncompressed", "deflate"])
def test_linear_raw_proxy_calibrates_shadows_before_resize(tmp_path: Path, compression: int | None) -> None:
    import tifffile

    meta = linear_dng.LinearDNGMetadata(_MATRIX, (0.5, 1.0, 2.0 / 3.0), "Nikon", "Nikon Synthetic")
    hdr = tmp_path / "hdr_shadow.dng"
    linear_dng.write_linear_dng(hdr, np.full((64, 64, 3), 2500, dtype=np.uint16), meta)
    with tifffile.TiffFile(hdr) as tif:
        tags = [
            (t.code, int(t.dtype), t.count, t.value, False)
            for t in tif.pages[0].tags.values()
            if t.code in (271, 272) or t.code >= 50706
        ]
    hdr.unlink()

    frames = []
    for name, even_code in (("ref", 1036), ("shadow", 1012)):
        path = tmp_path / f"{name}_{compression or 'raw'}.dng"
        pixels = np.full((256, 2048, 3), 1036, dtype=np.uint16)
        pixels[:, ::2] = even_code
        tifffile.imwrite(
            path,
            pixels,
            photometric=34892,
            planarconfig="contig",
            metadata=None,
            compression=compression,
            extratags=tags,
        )
        with tifffile.TiffFile(path, mode="r+b") as tif:
            tif.pages[0].tags[50714].overwrite((2049, 2) * 3)
            tif.pages[0].tags[50717].overwrite(4095)
        frames.append(source_frames.scan_source(str(path), linear=True, header_only=True)[0])

    proxy_rgb = raw_proxy.decode_raw_rgb_proxy(frames[1], 1024)
    proxy_luma = raw_proxy.decode_raw_luma_proxy(frames[1], 1024, dtype=np.uint16)
    assert proxy_rgb is not None and proxy_luma is not None
    assert proxy_rgb.shape == (128, 1024, 3)
    assert proxy_luma.shape == (128, 1024)
    assert int(proxy_rgb.mean()) >= 120
    assert int(proxy_luma.mean()) >= 120

    fusion = MultiFocusFusion(algorithm="dct", exposure_match=True, base_frame="first", use_gpu=False)
    gains = fusion._exposure_gains_for_source(frames, thread_count=1)
    assert gains[0] == 1.0
    assert gains[1] == pytest.approx(2.0, abs=0.02)


def test_linear_raw_luma_proxy_rejects_tight_budget_before_tiff_decode(tmp_path: Path) -> None:
    import shutil
    import tifffile
    from core import resource_policy
    from core.registration import ImageRegistration

    height, width = 2048, 3072
    meta = linear_dng.LinearDNGMetadata(_MATRIX, (0.5, 1.0, 2.0 / 3.0), "Nikon", "Nikon Synthetic")
    hdr = tmp_path / "hdr_tight.dng"
    linear_dng.write_linear_dng(hdr, np.full((64, 64, 3), 2500, dtype=np.uint16), meta)
    with tifffile.TiffFile(hdr) as tif:
        tags = [
            (t.code, int(t.dtype), t.count, t.value, False)
            for t in tif.pages[0].tags.values()
            if t.code in (271, 272) or t.code >= 50706
        ]
    hdr.unlink()

    src = tmp_path / "tight_0.dng"
    pixels = np.full((height, width, 3), 2048, dtype=np.uint16)
    tifffile.imwrite(
        src,
        pixels,
        photometric=34892,
        planarconfig="contig",
        metadata=None,
        compression=8,
        extratags=tags,
    )
    src1 = tmp_path / "tight_1.dng"
    shutil.copyfile(src, src1)
    frames = [source_frames.scan_source(str(p), linear=True, header_only=True)[0] for p in (src, src1)]

    reads: list[int] = []
    orig_read = tifffile.TiffPage.asarray

    def tracked_read(page, *args, **kwargs):
        arr = orig_read(page, *args, **kwargs)
        if int(page.photometric) == 34892:
            reads.append(int(arr.nbytes))
        return arr

    budget = 44 << 20
    envelope = resource_policy.ProcessBudget(comfortable_ram=budget, maximum_ram=budget)
    with resource_policy.process_budget(envelope), mock.patch.object(tifffile.TiffPage, "asarray", tracked_read):
        with pytest.raises(resource_policy.ResourceLimitError):
            ImageRegistration(method="openfocus", defer_warps=True, use_gpu=False).process(frames, thread_count=1)
    assert reads == []


@pytest.mark.parametrize(
    ("width", "target_width"),
    [(1536, 1024), (3072, 512)],
    ids=["stride1", "strided_memmap"],
)
def test_linear_raw_proxy_handles_big_endian_tiff(
    tmp_path: Path, width: int, target_width: int,
) -> None:
    import tifffile

    meta = linear_dng.LinearDNGMetadata(_MATRIX, (0.5, 1.0, 2.0 / 3.0), "Nikon", "Nikon Synthetic")
    hdr = tmp_path / "hdr_be.dng"
    linear_dng.write_linear_dng(hdr, np.full((64, 64, 3), 2500, dtype=np.uint16), meta)
    with tifffile.TiffFile(hdr) as tif:
        tags = [
            (t.code, int(t.dtype), t.count, t.value, False)
            for t in tif.pages[0].tags.values()
            if t.code in (271, 272) or t.code >= 50706
        ]
    hdr.unlink()

    by_order: dict[str, list[int]] = {}
    gains_by_order: dict[str, list[float]] = {}
    for byteorder in ("<", ">"):
        frames = []
        for name, code in (("ref", 1280), ("dim", 1279)):
            path = tmp_path / f"{name}_{width}_{'le' if byteorder == '<' else 'be'}.dng"
            tifffile.imwrite(
                path,
                np.full((256, width, 3), code, dtype=np.uint16),
                byteorder=byteorder,
                photometric=34892,
                planarconfig="contig",
                metadata=None,
                extratags=tags,
            )
            with tifffile.TiffFile(path, mode="r+b") as tif:
                tif.pages[0].tags[50714].overwrite((2049, 2) * 3)
                tif.pages[0].tags[50717].overwrite(4095)
            frames.append(source_frames.scan_source(str(path), linear=True, header_only=True)[0])

        by_order[byteorder] = [
            int(raw_proxy.decode_raw_rgb_proxy(f, target_width)[0, 0, 0]) for f in frames
        ]
        fusion = MultiFocusFusion(algorithm="dct", exposure_match=True, base_frame="first", use_gpu=False)
        gains_by_order[byteorder] = fusion._exposure_gains_for_source(frames, thread_count=1)

    assert by_order[">"] == by_order["<"] == [5453, 5432]
    assert gains_by_order[">"] == pytest.approx(gains_by_order["<"], rel=1e-6)


def test_linear_raw_scheduler_matches_decoder_admission_for_calibrated_uncompressed(tmp_path: Path) -> None:
    import tifffile
    from core import resource_policy

    meta = linear_dng.LinearDNGMetadata(_MATRIX, (0.5, 1.0, 2.0 / 3.0), "Nikon", "Nikon Synthetic")
    hdr = tmp_path / "hdr_sched.dng"
    linear_dng.write_linear_dng(hdr, np.full((64, 64, 3), 2500, dtype=np.uint16), meta)
    with tifffile.TiffFile(hdr) as tif:
        tags = [
            (t.code, int(t.dtype), t.count, t.value, False)
            for t in tif.pages[0].tags.values()
            if t.code in (271, 272) or t.code >= 50706
        ]
    hdr.unlink()

    path = tmp_path / "calibrated_uncompressed.dng"
    pixels = np.full((512, 1024, 3), 1036, dtype=np.uint16)
    tifffile.imwrite(
        path,
        pixels,
        byteorder="<",
        photometric=34892,
        planarconfig="contig",
        metadata=None,
        extratags=tags,
    )
    with tifffile.TiffFile(path, mode="r+b") as tif:
        tif.pages[0].tags[50714].overwrite((2049, 2) * 3)
        tif.pages[0].tags[50717].overwrite(4095)
    frame = source_frames.scan_source(str(path), linear=True, header_only=True)[0]

    for target_width in (512, 128):
        for is_luma in (True, False):
            planned = raw_proxy.estimate_raw_proxy_decode_bytes(frame, target_width, is_luma=is_luma)
            seen: list[int] = []
            orig_req = resource_policy.require_memory

            def capture_req(required, *args, **kwargs):
                seen.append(int(required))
                return orig_req(required, *args, **kwargs)

            with mock.patch.object(resource_policy, "require_memory", capture_req):
                if is_luma:
                    raw_proxy.decode_raw_luma_proxy(frame, target_width, dtype=np.uint16)
                else:
                    raw_proxy.decode_raw_rgb_proxy(frame, target_width)
            assert seen == [planned]


def test_linear_raw_strip_staging_accounting_distinguishes_single_and_multi_strip(
    tmp_path: Path,
) -> None:
    import shutil
    import tifffile
    from core import resource_policy
    from core.registration import ImageRegistration

    height, width = 2048, 3072
    meta = linear_dng.LinearDNGMetadata(_MATRIX, (0.5, 1.0, 2.0 / 3.0), "Nikon", "Nikon Synthetic")
    hdr = tmp_path / "hdr_strip.dng"
    linear_dng.write_linear_dng(hdr, np.full((64, 64, 3), 2500, dtype=np.uint16), meta)
    with tifffile.TiffFile(hdr) as tif:
        tags = [
            (t.code, int(t.dtype), t.count, t.value, False)
            for t in tif.pages[0].tags.values()
            if t.code in (271, 272) or t.code >= 50706
        ]
    hdr.unlink()

    pixels = np.full((height, width, 3), 1036, dtype=np.uint16)
    pixels[:, ::2] = 1012
    frames_by_rps: dict[int, list[source_frames.SourceFrame]] = {}
    for rps in (2048, 32):
        p0 = tmp_path / f"strip_{rps}_0.dng"
        tifffile.imwrite(
            p0,
            pixels,
            byteorder="<",
            photometric=34892,
            planarconfig="contig",
            metadata=None,
            compression=8,
            rowsperstrip=rps,
            extratags=tags,
        )
        with tifffile.TiffFile(p0, mode="r+b") as tif:
            tif.pages[0].tags[50714].overwrite((2049, 2) * 3)
            tif.pages[0].tags[50717].overwrite(4095)
        p1 = tmp_path / f"strip_{rps}_1.dng"
        shutil.copyfile(p0, p1)
        frames_by_rps[rps] = [source_frames.scan_source(str(p), linear=True, header_only=True)[0] for p in (p0, p1)]

    est_single = raw_proxy.estimate_raw_proxy_decode_bytes(frames_by_rps[2048][0], None, is_luma=True)
    est_multi = raw_proxy.estimate_raw_proxy_decode_bytes(frames_by_rps[32][0], None, is_luma=True)
    assert est_single > (56 << 20)
    assert est_multi <= (56 << 20)

    budget = 56 << 20
    envelope = resource_policy.ProcessBudget(comfortable_ram=budget, maximum_ram=budget)

    reads_single: list[int] = []
    orig_read = tifffile.TiffPage.asarray

    def tracked_read(page, *args, **kwargs):
        arr = orig_read(page, *args, **kwargs)
        if int(page.photometric) == 34892:
            reads_single.append(int(arr.nbytes))
        return arr

    with resource_policy.process_budget(envelope), mock.patch.object(tifffile.TiffPage, "asarray", tracked_read):
        with pytest.raises(resource_policy.ResourceLimitError):
            ImageRegistration(method="openfocus", defer_warps=True, use_gpu=False).process(
                frames_by_rps[2048], thread_count=1,
            )
    assert reads_single == []

    # 64-strip compressed DNG proxy decode stays admitted within the 56 MiB budget.
    with resource_policy.process_budget(envelope):
        luma = raw_proxy.decode_raw_luma_proxy(frames_by_rps[32][0], None, dtype=np.uint16)
    assert luma is not None and luma.shape == (height, width) and luma.dtype == np.uint16


def test_linear_raw_staging_accounts_for_noisy_multistrip_and_be_byteswap(
    tmp_path: Path,
) -> None:
    import shutil
    import tifffile
    from core import resource_policy
    from core.registration import ImageRegistration

    height, width = 2048, 3072
    meta = linear_dng.LinearDNGMetadata(_MATRIX, (0.5, 1.0, 2.0 / 3.0), "Nikon", "Nikon Synthetic")
    hdr = tmp_path / "hdr_staging.dng"
    linear_dng.write_linear_dng(hdr, np.full((64, 64, 3), 2500, dtype=np.uint16), meta)
    with tifffile.TiffFile(hdr) as tif:
        tags = [
            (t.code, int(t.dtype), t.count, t.value, False)
            for t in tif.pages[0].tags.values()
            if t.code in (271, 272) or t.code >= 50706
        ]
    hdr.unlink()

    noisy_px = np.random.default_rng(509).integers(0, 4096, (height, width, 3), dtype=np.uint16)
    be_px = np.full((height, width, 3), 1036, dtype=np.uint16)
    be_px[:, ::2] = 1012

    cases = (
        ("noisy", noisy_px, "<", 32, 56 << 20),
        ("big", be_px, ">", 2048, 88 << 20),
    )
    for label, px, order, rps, budget in cases:
        p0 = tmp_path / f"{label}_0.dng"
        tifffile.imwrite(
            p0,
            px,
            byteorder=order,
            photometric=34892,
            planarconfig="contig",
            metadata=None,
            compression=8,
            rowsperstrip=rps,
            extratags=tags,
        )
        with tifffile.TiffFile(p0, mode="r+b") as tif:
            tif.pages[0].tags[50714].overwrite((2049, 2) * 3)
            tif.pages[0].tags[50717].overwrite(4095)
        p1 = tmp_path / f"{label}_1.dng"
        shutil.copyfile(p0, p1)
        frames = [source_frames.scan_source(str(p), linear=True, header_only=True)[0] for p in (p0, p1)]

        assert raw_proxy.estimate_raw_proxy_decode_bytes(frames[0], None, is_luma=True) > budget
        reads: list[int] = []
        orig_read = tifffile.TiffPage.asarray

        def tracked_read(page, *args, **kwargs):
            arr = orig_read(page, *args, **kwargs)
            if int(page.photometric) == 34892:
                reads.append(int(arr.nbytes))
            return arr

        envelope = resource_policy.ProcessBudget(comfortable_ram=budget, maximum_ram=budget)
        with resource_policy.process_budget(envelope), mock.patch.object(tifffile.TiffPage, "asarray", tracked_read):
            with pytest.raises(resource_policy.ResourceLimitError):
                ImageRegistration(method="openfocus", defer_warps=True, use_gpu=False).process(
                    frames, thread_count=1,
                )
        assert reads == []


def test_linear_raw_staging_sorts_reversed_strips_and_accounts_for_batch_handoff(
    tmp_path: Path,
) -> None:
    import itertools
    import shutil
    import zlib
    import tifffile
    from core import resource_policy
    from core.registration import ImageRegistration

    meta = linear_dng.LinearDNGMetadata(_MATRIX, (0.5, 1.0, 2.0 / 3.0), "Nikon", "Nikon Synthetic")
    hdr = tmp_path / "hdr_batch.dng"
    linear_dng.write_linear_dng(hdr, np.full((64, 64, 3), 2500, dtype=np.uint16), meta)
    with tifffile.TiffFile(hdr) as tif:
        tags = [
            (t.code, int(t.dtype), t.count, t.value, False)
            for t in tif.pages[0].tags.values()
            if t.code in (271, 272) or t.code >= 50706
        ]
    hdr.unlink()

    # 1. Reversed-order physically contiguous strips must still be treated as 2x contiguous.
    rev_h, rev_w = 2048, 3072
    rev_px = np.random.default_rng(509).integers(0, 4096, (rev_h, rev_w, 3), dtype=np.uint16)
    rev0 = tmp_path / "rev_0.dng"
    tifffile.imwrite(
        rev0,
        rev_px,
        byteorder="<",
        photometric=34892,
        planarconfig="contig",
        metadata=None,
        compression=8,
        rowsperstrip=32,
        extratags=tags,
    )
    del rev_px
    with tifffile.TiffFile(rev0, mode="r+b") as tif:
        pg = tif.pages[0]
        pg.tags[273].overwrite(pg.dataoffsets[::-1])
        pg.tags[279].overwrite(pg.databytecounts[::-1])
    rev1 = tmp_path / "rev_1.dng"
    shutil.copyfile(rev0, rev1)
    rev_frames = [source_frames.scan_source(str(p), linear=True, header_only=True)[0] for p in (rev0, rev1)]
    assert raw_proxy.estimate_raw_proxy_decode_bytes(rev_frames[0], None, is_luma=True) > (80 << 20)

    rev_reads: list[int] = []
    orig_read = tifffile.TiffPage.asarray

    def tracked_read(page, *args, **kwargs):
        arr = orig_read(page, *args, **kwargs)
        if int(page.photometric) == 34892:
            rev_reads.append(int(arr.nbytes))
        return arr

    rev_budget = resource_policy.ProcessBudget(comfortable_ram=80 << 20, maximum_ram=80 << 20)
    with resource_policy.process_budget(rev_budget), mock.patch.object(tifffile.TiffPage, "asarray", tracked_read):
        with pytest.raises(resource_policy.ResourceLimitError):
            ImageRegistration(method="openfocus", defer_warps=True, use_gpu=False).process(
                rev_frames, thread_count=1,
            )
    assert rev_reads == []

    # 2. Multi-batch contiguous read_segments overlap (2 * batch_0 + batch_1) exceeds 832 MiB.
    mb_h, mb_w, mb_rows = 6272, 8192, 128
    strip = np.random.default_rng(509).integers(0, 4096, (mb_rows, mb_w, 3), dtype=np.uint16)
    encoded = zlib.compress(strip, level=0)
    del strip
    mb0 = tmp_path / "mb_0.dng"
    tifffile.imwrite(
        mb0,
        itertools.repeat(encoded, mb_h // mb_rows),
        shape=(mb_h, mb_w, 3),
        dtype=np.uint16,
        byteorder="<",
        photometric=34892,
        planarconfig="contig",
        metadata=None,
        extratags=tags,
        compression=8,
        rowsperstrip=mb_rows,
        maxworkers=1,
    )
    del encoded
    mb_frame = source_frames.scan_source(str(mb0), linear=True, header_only=True)[0]
    assert raw_proxy.estimate_raw_proxy_decode_bytes(mb_frame, None, is_luma=True) > (832 << 20)


def test_linear_raw_staging_accounts_for_packed12_and_noncontig_handoff(
    tmp_path: Path,
) -> None:
    import shutil
    import tifffile
    from core import resource_policy
    from core.registration import ImageRegistration

    meta = linear_dng.LinearDNGMetadata(_MATRIX, (0.5, 1.0, 2.0 / 3.0), "Nikon", "Nikon Synthetic")
    hdr = tmp_path / "hdr_uncomp.dng"
    linear_dng.write_linear_dng(hdr, np.full((64, 64, 3), 2500, dtype=np.uint16), meta)
    with tifffile.TiffFile(hdr) as tif:
        tags = [
            (t.code, int(t.dtype), t.count, t.value, False)
            for t in tif.pages[0].tags.values()
            if t.code in (271, 272) or t.code >= 50706
        ]
    hdr.unlink()

    # 1. Packed 12-bit uncompressed TIFF triggers decode_other packints_decode allocation.
    packed_path = tmp_path / "packed12_0.dng"
    payload = bytes.fromhex("40c3f4") * (2048 * 3072 * 3 // 2)
    tifffile.imwrite(
        packed_path,
        iter((payload,)),
        shape=(2048, 3072, 3),
        dtype=np.uint16,
        byteorder="<",
        photometric=34892,
        planarconfig="contig",
        metadata=None,
        extratags=tags,
        bitspersample=12,
    )
    del payload
    packed1 = tmp_path / "packed12_1.dng"
    shutil.copyfile(packed_path, packed1)
    packed_frames = [source_frames.scan_source(str(p), linear=True, header_only=True)[0] for p in (packed_path, packed1)]
    assert raw_proxy.estimate_raw_proxy_decode_bytes(packed_frames[0], None, is_luma=True) > (80 << 20)

    reads: list[int] = []
    orig_read = tifffile.TiffPage.asarray

    def tracked_read(page, *args, **kwargs):
        arr = orig_read(page, *args, **kwargs)
        if int(page.photometric) == 34892:
            reads.append(int(arr.nbytes))
        return arr

    budget_packed = resource_policy.ProcessBudget(comfortable_ram=80 << 20, maximum_ram=80 << 20)
    with resource_policy.process_budget(budget_packed), mock.patch.object(tifffile.TiffPage, "asarray", tracked_read):
        with pytest.raises(resource_policy.ResourceLimitError):
            ImageRegistration(method="openfocus", defer_warps=True, use_gpu=False).process(
                packed_frames, thread_count=1,
            )
    assert reads == []

    # 2. Non-contiguous uncompressed TIFF with multi-batch segments holds last_seg_0 + batch_sum_1.
    gapped_path = tmp_path / "gapped16.dng"
    g_h, g_w, g_rows = 12288, 8192, 1024
    tifffile.imwrite(
        gapped_path,
        shape=(g_h, g_w, 3),
        dtype=np.uint16,
        byteorder="<",
        photometric=34892,
        planarconfig="contig",
        metadata=None,
        extratags=tags,
        rowsperstrip=g_rows,
    )
    gap_off = gapped_path.stat().st_size + 4096
    with gapped_path.open("r+b") as handle:
        handle.seek(gap_off + g_rows * g_w * 3 * 2 - 1)
        handle.write(b"\x00")
    with tifffile.TiffFile(gapped_path, mode="r+b") as tif:
        pg = tif.pages[0]
        pg.tags[273].overwrite((*pg.dataoffsets[:-1], gap_off))
    g_frame = source_frames.scan_source(str(gapped_path), linear=True, header_only=True)[0]
    assert raw_proxy.estimate_raw_proxy_decode_bytes(g_frame, None, is_luma=True) > (880 << 20)


def test_openfocus_exposure_match_on_ndarray_and_homography_in_render_scope(tmp_path: Path) -> None:
    shifts = [(0.0, 0.0, 0.0), (2.0, -1.5, 0.0), (-1.5, 1.5, 0.0)]
    gains = [1.0, 1.25, 0.85]
    _, frames = _write_bayer_dng_stack(
        tmp_path, count=3, height=288, width=384, shifts=shifts, exposure_gains=gains,
    )
    materialized = [np.array(source_frames.resolve_frame(f), copy=True) for f in frames]
    expected_a = MultiFocusFusion(
        algorithm="openfocus_a",
        use_gpu=False,
        exposure_match=True,
        base_frame="first",
    ).fuse(materialized, thread_count=2)

    with frame_resolution_cache.render_scope(frames) as scope:
        source_frames.select_frame_scratch(frames)
        # Populate the scope so ScopedCache._cache is active and entries dict is live.
        frames[0].full_resolution()
        assert scope.enabled is True

        for alg in ("openfocus_a", "openfocus_b"):
            fused_arr = MultiFocusFusion(
                algorithm=alg,
                use_gpu=False,
                exposure_match=True,
                base_frame="first",
            ).fuse(materialized, thread_count=2)
            assert fused_arr is not None and fused_arr.shape == materialized[0].shape
            if alg == "openfocus_a":
                np.testing.assert_array_equal(fused_arr, expected_a)

    for defer_warps in (False, True):
        with frame_resolution_cache.render_scope(frames):
            source_frames.select_frame_scratch(frames)
            frames[0].full_resolution()
            aligned = ImageRegistration(
                method="homography",
                downscale_width=200,
                defer_warps=defer_warps,
                use_gpu=False,
            ).process(frames, thread_count=2)
            assert len(aligned) == len(frames)
            if not defer_warps:
                assert all(isinstance(item, np.ndarray) for item in aligned)
            fused_homog = MultiFocusFusion(
                algorithm="openfocus_a",
                use_gpu=False,
                exposure_match=True,
                base_frame="first",
            ).fuse(aligned, thread_count=2)
            assert fused_homog is not None and fused_homog.shape == aligned[0].shape


def test_raw_preview_cache_ceiling_adapts_to_frame_budget(monkeypatch) -> None:
    from core import resource_policy, raw_develop

    entry = SimpleNamespace(nbytes=100 * 1024 * 1024)
    key = ('path', 'cfg', 720)
    monkeypatch.setattr(resource_policy, 'probe_memory',
                        lambda: SimpleNamespace(available_ram=4 * 1024 ** 3, total_ram=8 * 1024 ** 3))
    monkeypatch.setattr(resource_policy, 'frame_ram_budget', lambda _s: 6 * 1024 ** 3)
    raw_develop.clear_raw_develop_preview_cache()
    raw_develop._store_raw_preview_entry(key, entry)
    assert raw_develop._raw_preview_cache_ceiling() == 512 * 1024 * 1024
    assert key in raw_develop._RAW_PREVIEW_CACHE
    raw_develop.clear_raw_develop_preview_cache()

    monkeypatch.setattr(resource_policy, 'frame_ram_budget', lambda _s: 64 * 1024 * 1024)
    assert raw_develop._raw_preview_cache_ceiling() == 32 * 1024 * 1024
    raw_develop._store_raw_preview_entry(key, entry)
    assert key in raw_develop._RAW_PREVIEW_CACHE
    raw_develop.clear_raw_develop_preview_cache()


def test_sliding_raw_prefetcher_ledgers_decode_budget(tmp_path: Path) -> None:
    from core import resource_policy as policy
    from core.multi_focus_fusion import _SlidingRawPrefetcher

    _, frames = _write_bayer_dng_stack(tmp_path, count=3, height=128, width=160)
    samples: list[int] = []
    real_resolve = source_frames.resolve_frame

    def spy_resolve(frame, *, should_cancel=None):
        samples.append(policy._inflight_decode_bytes())
        return real_resolve(frame, should_cancel=should_cancel)

    with mock.patch.object(source_frames, "resolve_frame", spy_resolve):
        prefetcher = _SlidingRawPrefetcher(list(enumerate(frames)), 3, None, omp_workers=1)
        prefetcher.start()
        try:
            outputs = [prefetcher.take(idx, frame) for idx, frame in enumerate(frames)]
        finally:
            prefetcher.close()
    assert len(samples) == 3 and all(value > 0 for value in samples)
    assert all(out is not None for out in outputs)
    assert policy._inflight_decode_bytes() == 0


def test_prepare_raw_prefetch_sources_converges_under_decode_pressure(tmp_path: Path, monkeypatch) -> None:
    from core import multi_focus_fusion as mff, resource_policy as policy

    _, frames = _write_bayer_dng_stack(tmp_path, count=2, height=128, width=160)
    kwargs = dict(image_shape=(128, 160), use_gpu=False, allow_pool=True, requested_thread_count=4)
    _, prefetcher = mff._prepare_raw_prefetch_sources(frames, None, **kwargs)
    assert prefetcher is not None
    with monkeypatch.context() as mp:
        mp.setattr(policy, "available_decode_budget", lambda snapshot: 1)
        _, pressured = mff._prepare_raw_prefetch_sources(frames, None, **kwargs)
    assert pressured is None


def test_openfocus_b_proxy_depth_decodes_the_exposure_reference_like_the_rest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from fusion_methods import openfocus_bc

    # Frame 0 is the exposure reference: all proxies must come from one decoder, or it wins every flat area.
    _, frames = _write_bayer_dng_stack(tmp_path, count=3, height=512, width=640, exposure_gains=[1.0, 0.8, 1.25])
    luma_decodes: list[int] = []
    original_luma, original_depth = raw_proxy.decode_raw_luma_proxy, openfocus_bc._depth
    proxies: list[list[np.ndarray]] = []

    def counting_luma(*args, **kwargs):
        luma_decodes.append(1)
        return original_luma(*args, **kwargs)

    def recording_depth(frames_arg, *args, **kwargs):
        if not kwargs.get("half_resolution", True):
            proxies.append([np.asarray(source_frames.resolve_frame(frame)) for frame in frames_arg])
        return original_depth(frames_arg, *args, **kwargs)

    monkeypatch.setattr(raw_proxy, "decode_raw_luma_proxy", counting_luma)
    monkeypatch.setattr(openfocus_bc, "_depth", recording_depth)
    with frame_resolution_cache.render_scope(frames):
        MultiFocusFusion(algorithm="openfocus_b", use_gpu=False, exposure_match=True,
                         tile_enabled=False, base_frame="none").fuse(frames, smoothing=3, thread_count=2)
    assert len(proxies) == 1 and luma_decodes == []
    means = [float(proxy.mean()) for proxy in proxies[0]]
    assert max(means) / min(means) < 1.03, means


def test_raw_prefetch_depth_is_capped_only_by_a_positive_thread_count(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from core import multi_focus_fusion, resource_policy as policy
    from core.multi_focus_fusion import _prepare_raw_prefetch_sources

    paths, _ = _write_bayer_dng_stack(tmp_path, count=4, height=128, width=160)
    frames = [source_frames.scan_source(str(p), linear=True)[0] for p in paths]
    monkeypatch.setattr(multi_focus_fusion, "memory_budget_bytes", lambda: 8 << 30)
    monkeypatch.setattr(policy, "require_memory", lambda *a, **k: 8 << 30)
    monkeypatch.setattr(policy, "available_decode_budget", lambda snapshot: 8 << 30)

    def depth(thread_count):
        _, prefetcher = _prepare_raw_prefetch_sources(
            frames, None, image_shape=(128, 160), use_gpu=False, allow_pool=True,
            requested_thread_count=thread_count,
        )
        if prefetcher is None:
            return 1
        prefetcher.close()
        return prefetcher._depth

    # Zero is the app's automatic thread setting, not a one-thread cap.
    assert depth(None) == depth(0) == 3
    assert depth(2) == 2



def _counting_rawpy(calls: list[str]):
    """RawPy that records explicit unpack and postprocess calls."""
    base = rawpy.RawPy

    class _Counting(base):
        def unpack(self):
            calls.append("unpack")
            return base.unpack(self)

        def postprocess(self, *args, **kwargs):
            calls.append("postprocess")
            return base.postprocess(self, *args, **kwargs)

        def __exit__(self, *exc):
            calls.append("exit")
            return base.__exit__(self, *exc)

    return _Counting


def _deferred_matrix(frame) -> np.ndarray:
    for _ in range(6):
        if isinstance(frame, PerspectiveWarp):
            return np.asarray(frame.matrix, dtype=np.float64).reshape(3, 3)
        frame = getattr(frame, "processor", None) or getattr(frame, "source", None)
    raise AssertionError("aligned frame has no deferred warp")


@pytest.mark.parametrize("linear", [True, False])
def test_render_develops_alignment_proxy_sessions_without_unpacking_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, linear: bool,
) -> None:
    shifts = [(0.0, 0.0, 0.0), (2.5, -1.5, 0.0), (-1.8, 2.2, 0.2)]
    paths, _ = _write_bayer_dng_stack(tmp_path, count=3, height=320, width=416, shifts=shifts)
    frames = [source_frames.scan_source(str(p), linear=linear)[0] for p in paths]
    monkeypatch.setenv("OPENFOCUS_RAW_SESSION_BYTES", str(1 << 30))
    original = rawpy.RawPy

    def render(in_scope: bool):
        calls: list[str] = []
        monkeypatch.setattr(rawpy, "RawPy", _counting_rawpy(calls))
        # The native AHD kernel checks its first develop per camera against LibRaw; repeat that check each time.
        monkeypatch.setattr(raw_native_demosaic, "_verdicts", {})
        source_frames.SOURCE_CACHE.clear()
        scope = frame_resolution_cache.render_scope(frames) if in_scope else contextlib.nullcontext()
        with scope:
            aligned = ImageRegistration(method="ecc", downscale_width=200, defer_warps=True).process(
                frames, thread_count=2)
            proxy_calls = list(calls)
            pixels = [np.array(source_frames.resolve_frame(frame)) for frame in frames]
        monkeypatch.setattr(rawpy, "RawPy", original)
        return proxy_calls, calls, [_deferred_matrix(frame) for frame in aligned], pixels

    proxy_alone, alone, matrices_alone, pixels_alone = render(False)
    proxy_reused, reused, matrices_reused, pixels_reused = render(True)

    # Alignment reads proxies without developing either way.
    assert "postprocess" not in proxy_alone and "postprocess" not in proxy_reused
    assert alone.count("unpack") == 2 * len(frames)
    assert reused.count("unpack") == len(frames)
    assert alone.count("postprocess") == reused.count("postprocess")
    # Camera-linear frames develop natively after that check; the others all develop in LibRaw.
    assert linear or reused.count("postprocess") == len(frames)
    assert reused.count("exit") == len(frames)
    for before, after in zip(matrices_alone, matrices_reused):
        np.testing.assert_array_equal(before, after)
    for before, after in zip(pixels_alone, pixels_reused):
        assert before.dtype == after.dtype
        np.testing.assert_array_equal(before, after)


def test_kept_raw_session_is_not_reused_after_the_file_changes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    paths, _ = _write_bayer_dng_stack(tmp_path, count=1, height=128, width=160)
    frame = source_frames.scan_source(str(paths[0]), linear=True)[0]
    monkeypatch.setenv("OPENFOCUS_RAW_SESSION_BYTES", str(1 << 30))
    expected, _ = linear_dng.load_linear_raw(str(paths[0]))
    with frame_resolution_cache.render_scope([frame]):
        sessions = raw_sessions.active_sessions()
        assert raw_proxy.decode_raw_luma_proxy(frame, 64, dtype=np.uint16) is not None
        assert sessions.retained == 1
        stat = os.stat(paths[0])
        os.utime(paths[0], ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000))
        calls: list[str] = []
        monkeypatch.setattr(rawpy, "RawPy", _counting_rawpy(calls))
        image, _ = linear_dng.load_linear_raw(str(paths[0]))
    assert sessions.reused == 0
    assert calls.count("unpack") == 1
    np.testing.assert_array_equal(image, expected)


def test_raw_sessions_follow_the_memory_limit_and_close_with_the_render(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    paths, _ = _write_bayer_dng_stack(tmp_path, count=3, height=128, width=160)
    frames = [source_frames.scan_source(str(p), linear=True)[0] for p in paths]

    monkeypatch.setenv("OPENFOCUS_RAW_SESSION_BYTES", "0")
    with frame_resolution_cache.render_scope(frames):
        sessions = raw_sessions.active_sessions()
        assert raw_proxy.decode_raw_luma_proxy(frames[0], 64, dtype=np.uint16) is not None
        assert (sessions.retained, sessions.declined) == (0, 1)

    calls: list[str] = []
    monkeypatch.setattr(rawpy, "RawPy", _counting_rawpy(calls))
    monkeypatch.delenv("OPENFOCUS_RAW_SESSION_BYTES")
    session_bytes = 128 * 160 * 2
    readings = iter([2 * session_bytes] + [100 * session_bytes] * 3)
    monkeypatch.setattr(raw_sessions, "_comfortable_ram", lambda snapshot: next(readings))
    with frame_resolution_cache.render_scope(frames):
        sessions = raw_sessions.active_sessions()
        for frame in frames:
            assert raw_proxy.decode_raw_luma_proxy(frame, 64, dtype=np.uint16) is not None
        # The cap is the comfortable share when the first session was kept.
        assert (sessions.retained, sessions.declined) == (2, 1)
        assert raw_proxy.decode_raw_luma_proxy(frames[0], 64, dtype=np.uint16) is not None
        assert sessions.reused == 1 and sessions.retained == 3
        assert calls.count("exit") == 1
    # Closing the render closes every session it still kept.
    assert calls.count("exit") == 3
    assert raw_sessions.active_sessions() is None

    # Below half of the first reading, something else is taking memory.
    readings = iter([4 * session_bytes, session_bytes])
    with frame_resolution_cache.render_scope(frames):
        sessions = raw_sessions.active_sessions()
        for frame in frames[:2]:
            assert raw_proxy.decode_raw_luma_proxy(frame, 64, dtype=np.uint16) is not None
        assert (sessions.retained, sessions.declined) == (1, 1)

    # Each kept session holds its file open, so their number is bounded too.
    monkeypatch.setattr(raw_sessions, "_session_limit", lambda: 1)
    monkeypatch.setenv("OPENFOCUS_RAW_SESSION_BYTES", str(1 << 30))
    with frame_resolution_cache.render_scope(frames):
        sessions = raw_sessions.active_sessions()
        for frame in frames:
            assert raw_proxy.decode_raw_luma_proxy(frame, 64, dtype=np.uint16) is not None
        assert (sessions.retained, sessions.declined) == (1, 2)


def _keep_proxy_sessions(frames) -> raw_sessions.UnpackedRawSessions:
    sessions = raw_sessions.active_sessions()
    for frame in frames:
        assert raw_proxy.decode_raw_luma_proxy(frame, 64, dtype=np.uint16) is not None
    assert sessions.retained == len(frames)
    return sessions


def test_fusion_plan_releases_kept_sessions_until_it_matches_the_plan_without_them(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    paths, _ = _write_bayer_dng_stack(tmp_path, count=3, height=128, width=160)
    frames = [source_frames.scan_source(str(p), linear=True)[0] for p in paths]
    monkeypatch.setenv("OPENFOCUS_RAW_SESSION_BYTES", str(1 << 30))
    session_bytes = 128 * 160 * 2
    with frame_resolution_cache.render_scope(frames):
        sessions = _keep_proxy_sessions(frames)
        free_without_sessions = 5 * session_bytes

        def plan_for(extra):
            free = free_without_sessions - sessions.kept_bytes + extra
            return min(4, free // session_bytes)

        # Releasing the two sessions fusion needs last gives the plan it
        # would make if none had been kept.
        assert raw_sessions.match_plan(plan_for) == 4
        assert (sessions.released, sessions.kept_bytes) == (2, session_bytes)
        assert sessions.take(str(paths[0])) is not None
        assert sessions.take(str(paths[2])) is None

        # Once fusion has planned, only sessions it took out may come back.
        assert raw_proxy.decode_raw_luma_proxy(frames[0], 64, dtype=np.uint16) is not None
        assert raw_proxy.decode_raw_luma_proxy(frames[1], 64, dtype=np.uint16) is not None
        assert sessions.kept_bytes == session_bytes
        assert sessions.take(str(paths[1])) is None


def test_memory_admission_releases_kept_sessions_before_it_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from core import resource_policy

    paths, _ = _write_bayer_dng_stack(tmp_path, count=3, height=128, width=160)
    frames = [source_frames.scan_source(str(p), linear=True)[0] for p in paths]
    monkeypatch.setenv("OPENFOCUS_RAW_SESSION_BYTES", str(1 << 30))
    session_bytes = 128 * 160 * 2
    state = {"sessions": None}

    def admit(required, snapshot, user_limit, context=None):
        if state["sessions"] is not None and state["sessions"].kept_bytes > session_bytes:
            raise resource_policy.ResourceLimitError("full")
        return required

    monkeypatch.setattr(resource_policy, "_require_memory", admit)
    with frame_resolution_cache.render_scope(frames):
        state["sessions"] = sessions = _keep_proxy_sessions(frames)
        assert resource_policy.require_memory(1) == 1
        assert (sessions.released, sessions.kept_bytes) == (2, session_bytes)
        # An admission with the caller's own snapshot is left alone.
        state["sessions"] = None
    monkeypatch.setattr(resource_policy, "_require_memory",
                        mock.Mock(side_effect=resource_policy.ResourceLimitError("full")))
    with pytest.raises(resource_policy.ResourceLimitError):
        resource_policy.require_memory(1)


def test_fusion_methods_other_than_openfocus_release_kept_sessions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from core import multi_focus_fusion

    paths, _ = _write_bayer_dng_stack(tmp_path, count=2, height=128, width=160)
    frames = [source_frames.scan_source(str(p), linear=True)[0] for p in paths]
    monkeypatch.setenv("OPENFOCUS_RAW_SESSION_BYTES", str(1 << 30))
    with frame_resolution_cache.render_scope(frames):
        sessions = _keep_proxy_sessions(frames)
        raw_sessions.yield_for_fusion(False)
        assert (sessions.kept_bytes, sessions.released) == (0, 2)
        assert raw_proxy.decode_raw_luma_proxy(frames[0], 64, dtype=np.uint16) is not None
        assert sessions.kept_bytes == 0
    with frame_resolution_cache.render_scope(frames):
        sessions = _keep_proxy_sessions(frames)
        # Plenty of memory: OpenFocus fusion keeps them for its full develop.
        raw_sessions.yield_for_fusion(True)
        assert sessions.released == 0 and sessions.kept_bytes == 2 * 128 * 160 * 2


def test_ecc_then_openfocus_c_develops_kept_sessions_with_identical_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    shifts = [(0.0, 0.0, 0.0), (2.5, -1.5, 0.0), (-1.8, 2.2, 0.2), (1.2, 0.8, -0.1)]
    paths, _ = _write_bayer_dng_stack(tmp_path, count=4, height=320, width=416, shifts=shifts)
    frames = [source_frames.scan_source(str(p), linear=True)[0] for p in paths]
    monkeypatch.setenv("OPENFOCUS_RAW_SESSION_BYTES", str(1 << 30))
    original = rawpy.RawPy

    # Settle the per-camera native AHD verdict once before comparing fresh vs kept
    # sessions so multi-threaded decode order cannot pick different frames to probe.
    monkeypatch.setattr(raw_native_demosaic, "_verdicts", {})
    source_frames.resolve_frame(frames[0])
    source_frames.SOURCE_CACHE.clear()

    def render(in_scope: bool):
        calls: list[str] = []
        monkeypatch.setattr(rawpy, "RawPy", _counting_rawpy(calls))
        source_frames.SOURCE_CACHE.clear()
        scope = frame_resolution_cache.render_scope(frames) if in_scope else contextlib.nullcontext()
        with scope:
            aligned = ImageRegistration(method="ecc", downscale_width=200, defer_warps=True).process(
                frames, thread_count=2)
            fused = MultiFocusFusion(algorithm="openfocus_c", use_gpu=False, exposure_match=True,
                                     base_frame="first").fuse(aligned, thread_count=2)
            sessions = raw_sessions.active_sessions(create=False)
            reused = sessions.reused if sessions is not None else 0
        monkeypatch.setattr(rawpy, "RawPy", original)
        return calls, fused, reused

    alone, fused_alone, _ = render(False)
    kept, fused_kept, reused = render(True)
    assert reused >= len(frames)
    assert kept.count("unpack") == alone.count("unpack") - reused
    assert kept.count("postprocess") == alone.count("postprocess")
    assert fused_kept.dtype == fused_alone.dtype
    np.testing.assert_array_equal(fused_kept, fused_alone)
