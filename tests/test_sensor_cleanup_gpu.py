"""GPU seed scan parity with the C++ reference and its dense fallback."""
from __future__ import annotations

import cv2
import numpy as np
import pytest

from core import _native
from utils import sensor_cleanup


def _gpu_available() -> bool:
    try:
        from core._sensor_cleanup_gpu import gpu_available
        return gpu_available()
    except Exception:
        return False


def _cpu_scan(image, channels, color_channels, use_median7):
    """The reference band loop of :func:`utils.sensor_cleanup._scan_seed_candidates`."""
    height, width = image.shape[:2]
    is_uint16, halo = image.dtype == np.uint16, 3 if use_median7 else 1
    band_sites, band_flags, total_found, cols = [], [], 0, slice(0, width)
    for y in range(0, height, sensor_cleanup._DEFECT_TILE):
        bottom = min(y + sensor_cleanup._DEFECT_TILE, height)
        top, b_pad = sensor_cleanup._tile_bounds(y, bottom, halo, height, use_median7)
        flags = sensor_cleanup._tile_outlier_flags(
            image[top:b_pad, 0:width], slice(y - top, bottom - top), cols,
            channels, color_channels, is_uint16=is_uint16, use_median7=use_median7)
        dy, dx = np.nonzero(flags)
        if dy.size:
            total_found += int(dy.size)
            if total_found > sensor_cleanup._SPARSE_DEFECT_LIMIT:
                return None
            band_sites.append((y + dy.astype(np.intp)) * width + dx.astype(np.intp))
            band_flags.append(flags[dy, dx])
    if not band_sites:
        return np.empty(0, dtype=np.intp), np.empty(0, dtype=np.uint8)
    all_sites, all_flags = np.concatenate(band_sites), np.concatenate(band_flags)
    order = np.argsort(all_sites)
    return all_sites[order], all_flags[order]


@pytest.mark.skipif(not _native.native_available(), reason="the native scan is unavailable")
@pytest.mark.skipif(not _gpu_available(), reason="OpenCL GPU is unavailable")
@pytest.mark.parametrize("dtype", [np.uint8, np.uint16])
@pytest.mark.parametrize("channels,color_channels", [(1, 1), (1, 3), (3, 3)])
@pytest.mark.parametrize("use_median7", [True, False])
def test_gpu_seed_scan_matches_cpp(dtype, channels, color_channels, use_median7):
    from core._sensor_cleanup_gpu import scan_seed_candidates

    rng = np.random.default_rng(1234 + channels + int(use_median7))
    ceiling = np.iinfo(dtype).max
    h, w = 71, 53
    pc = 1 if channels == 1 else 3
    image = rng.integers(ceiling // 4, 3 * ceiling // 4, (h, w, pc), dtype=np.uint64).astype(dtype)
    for _ in range(12):
        image[rng.integers(0, h), rng.integers(0, w), rng.integers(0, pc)] = ceiling
    for _ in range(8):
        image[rng.integers(0, h), rng.integers(0, w), rng.integers(0, pc)] = 0

    reference = _cpu_scan(image, channels, color_channels, use_median7)
    result = scan_seed_candidates(
        image, channels, color_channels, use_median7, sensor_cleanup._SPARSE_DEFECT_LIMIT)
    assert reference is not None and result is not None
    np.testing.assert_array_equal(result[0], reference[0])
    np.testing.assert_array_equal(result[1], reference[1])


@pytest.mark.skipif(not _native.native_available(), reason="the native scan is unavailable")
@pytest.mark.skipif(not _gpu_available(), reason="OpenCL GPU is unavailable")
def test_gpu_over_limit_scan_falls_back_to_dense_detector(monkeypatch):
    """The externally visible over-limit behavior matches the CPU path."""
    from core.source_frames import resolve_frame

    img = np.full((520, 520, 3), 40, dtype=np.uint8)
    img[::4, ::4, 2] = 220
    frames = [img.copy() for _ in range(9)]

    gpu_repaired, gpu_report = sensor_cleanup.repair_persistent_defects(frames, return_report=True)
    monkeypatch.setattr(sensor_cleanup, '_gpu_scan_candidates',
                        lambda *args, **kwargs: sensor_cleanup._GPU_SCAN_UNAVAILABLE)
    cpu_repaired, cpu_report = sensor_cleanup.repair_persistent_defects(frames, return_report=True)

    assert gpu_report.count == cpu_report.count
    for descriptor in gpu_repaired:
        np.testing.assert_array_equal(resolve_frame(descriptor), np.full((520, 520, 3), 40, np.uint8))
    for descriptor, expected in zip(gpu_repaired, cpu_repaired):
        np.testing.assert_array_equal(resolve_frame(descriptor), resolve_frame(expected))


@pytest.mark.skipif(not _native.native_available(), reason="the native scan is unavailable")
@pytest.mark.skipif(not _gpu_available(), reason="OpenCL GPU is unavailable")
def test_gpu_seed_scan_cost_on_hd_frame():
    """Records the 1024x768 scan cost the defect waterfall pays per frame."""
    import time

    from core._sensor_cleanup_gpu import scan_seed_candidates

    rng = np.random.default_rng(4)
    h, w = 768, 1024
    smooth = cv2.GaussianBlur(rng.integers(60, 190, (h, w, 3)).astype(np.float32), (0, 0), 6)
    image = np.clip(smooth + rng.normal(0, 1.5, (h, w, 3)), 0, 255).astype(np.uint8)
    image[rng.random((h, w)) < 5e-4] = 255
    image[rng.random((h, w)) < 5e-4] = 0
    scan_seed_candidates(image[:128, :128], 3, 3, True, sensor_cleanup._SPARSE_DEFECT_LIMIT)
    best = float("inf")
    for _ in range(5):
        start = time.perf_counter()
        scan_seed_candidates(image, 3, 3, True, sensor_cleanup._SPARSE_DEFECT_LIMIT)
        best = min(best, time.perf_counter() - start)
    print(f"1024x768 seed scan: {best * 1e3:.2f} ms")
    assert best < 0.1
