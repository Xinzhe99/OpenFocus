"""Exact integer exposure matching and masked range cleaning."""

import cv2
import numpy as np
import pytest

from core.background_fill import _apply_match_gains, _match_medians, _u16, recorded_range


@pytest.mark.parametrize("dtype", [np.uint8, np.uint16])
@pytest.mark.parametrize("layout", ["gray", "bgr", "bgra"])
def test_integer_matching_reproduces_float32_reference(dtype, layout):
    rng = np.random.default_rng(846)
    shape = (271, 301) if layout == "gray" else (271, 301, 3 if layout == "bgr" else 4)
    frame = rng.integers(0, np.iinfo(dtype).max, size=shape, dtype=dtype)[:, ::-1]
    sample = np.ones(frame.shape[:2], bool)
    sample[::3, ::4] = False
    reference = _u16(frame).astype(np.float32)
    # The large sample exercises the full 65536-bin histogram for 16-bit
    # input. A pair of pixels also exercises exact even-sample averaging.
    for selection in (sample, np.indices(sample.shape).sum(axis=0) == 1):
        expected = [np.median(reference[..., c][selection]) for c in range(3)]
        np.testing.assert_array_equal(_match_medians(frame, selection, np.count_nonzero(selection)), expected)
    gains = np.array([0.8927963, 1.0018321, 1.2472357], np.float32)
    np.testing.assert_array_equal(_apply_match_gains(frame, gains), reference * gains)


def test_range_reports_each_completed_frame_and_preserves_warp_fill():
    rng = np.random.default_rng(519)
    frames = [rng.random((77, 105, 3), dtype=np.float32) for _ in range(3)]
    shape = frames[0].shape[:2]
    mask = np.ones(shape, bool)
    mask[:, :60] = False
    # Absent data in every frame must leave the recorded interval open.
    recorded = []
    for frame in frames:
        small = cv2.resize(frame * mask[..., None], (26, 19), interpolation=cv2.INTER_AREA)
        numerator = cv2.GaussianBlur(small, (0, 0), 1.5)
        denominator = cv2.GaussianBlur(cv2.resize(mask.astype(np.float32), (26, 19),
                                                   interpolation=cv2.INTER_AREA), (0, 0), 1.5)
        recorded.append(numerator / np.maximum(denominator, 1e-12)[..., None])
    expected_lo = np.min(recorded, axis=0)
    expected_hi = np.max(recorded, axis=0)
    expected_lo[denominator <= 1e-3] = -np.inf
    expected_hi[denominator <= 1e-3] = np.inf
    fractions = []
    lo, hi = recorded_range(3, lambda k: (frames[k], None), shape, sigma=6,
                            valid_masks=[mask] * 3, progress=fractions.append)
    np.testing.assert_array_equal(lo, expected_lo)
    np.testing.assert_array_equal(hi, expected_hi)
    assert fractions == [1 / 3, 2 / 3, 1.0]


@pytest.mark.parametrize("height,width,expect_native", [
    (128, 204, True), (77, 105, False), (80, 69, False), (77, 128, False),
])
@pytest.mark.parametrize("masked", [True, False])
def test_recorded_range_area_matches_opencv(monkeypatch, height, width, expect_native, masked):
    from core import _native, background_fill as bf

    called = []
    if expect_native:
        module = _native.load_native()
        kernel = getattr(module, "background_area4", None)
        if kernel is None:
            pytest.skip("requires the native background area kernel")

        def observe(*args):
            called.append(1)
            kernel(*args)

        monkeypatch.setattr(module, "background_area4", observe)
    else:
        def unexpected_native_load():
            pytest.fail("fractional area reduction must use OpenCV")

        monkeypatch.setattr(_native, "load_native", unexpected_native_load)
    rng = np.random.default_rng(958)
    frame = rng.integers(0, 65536, (height, width, 3), dtype=np.uint16)
    mask = rng.random((height, width)) > 0.18 if masked else None
    gains = np.array([0.8927963, 1.0018321, 1.2472357], dtype=np.float32)
    size = (width // 4, height // 4)

    small, coverage = bf._range_area(frame, mask, size, gains, threads=2)
    assert called == ([1] if expect_native else [])
    matched = _apply_match_gains(frame, gains)
    if masked:
        expected_mask = cv2.resize(mask.astype(np.float32), size, interpolation=cv2.INTER_AREA)
        np.testing.assert_array_equal(coverage, expected_mask)
        matched = cv2.copyTo(matched, mask.view(np.uint8))
    else:
        assert coverage is None
    expected = cv2.resize(matched, size, interpolation=cv2.INTER_AREA)
    np.testing.assert_allclose(small, expected, atol=1e-3 if expect_native else 0, rtol=0)


@pytest.mark.parametrize("module", [None, object()])
def test_recorded_range_area_with_missing_capability(monkeypatch, module):
    from core import _native, background_fill as bf

    monkeypatch.setattr(_native, "load_native", lambda: module)
    frame = np.arange(64 * 68 * 3, dtype=np.uint16).reshape(64, 68, 3)
    mask = frame[..., 0] % 7 != 0
    gains = np.array([0.7, 1, 1.3], np.float32)
    small, coverage = bf._range_area(frame, mask, (17, 16), gains, threads=2)
    expected = cv2.copyTo(_apply_match_gains(frame, gains), mask.view(np.uint8))
    np.testing.assert_array_equal(small, cv2.resize(expected, (17, 16), interpolation=cv2.INTER_AREA))
    np.testing.assert_array_equal(coverage, cv2.resize(mask.astype(np.float32), (17, 16),
                                                      interpolation=cv2.INTER_AREA))


@pytest.mark.parametrize("gains,expect_native", [
    ((0.8927963, 1.0018321, 1.2472357), False),
    (np.array([0.8927963, 1.0018321, 1.2472357], dtype=np.float64), False),
    (np.array([0.8927963, 0.0, 1.0018321, 0.0, 1.2472357], dtype=np.float32)[::2], True),
])
def test_recorded_range_area_handles_gain_layouts(monkeypatch, gains, expect_native):
    from core import _native, background_fill as bf

    module = _native.load_native()
    kernel = getattr(module, "background_area4", None)
    if kernel is None:
        pytest.skip("requires the native background area kernel")
    rng = np.random.default_rng(107)
    frame = rng.integers(0, 65536, (64, 68, 3), dtype=np.uint16)
    mask = rng.random((64, 68)) > 0.2
    called = []

    def observe(*args):
        called.append(1)
        kernel(*args)

    monkeypatch.setattr(module, "background_area4", observe)
    small, coverage = bf._range_area(frame, mask, (17, 16), gains, threads=2)
    assert called == ([1] if expect_native else [])
    expected = cv2.copyTo(_apply_match_gains(frame, gains), mask.view(np.uint8))
    np.testing.assert_allclose(small, cv2.resize(expected, (17, 16), interpolation=cv2.INTER_AREA),
                               atol=1e-3 if expect_native else 0, rtol=0)
    np.testing.assert_array_equal(coverage, cv2.resize(mask.astype(np.float32), (17, 16),
                                                       interpolation=cv2.INTER_AREA))


@pytest.mark.parametrize("preference, requested_threads, cv_threads, expected_threads", [
    ("balanced", None, 8, 1),
    ("balanced", 1, 8, 1),
    ("balanced", 0, 0, 1),
    ("balanced", 0, 2, 2),
    ("balanced", 0, 8, 6),
    ("balanced", 2, 0, 2),
    ("balanced", -3, 0, 1),
    ("balanced", 16, 8, 6),
    ("responsive", 16, 8, 4),
    ("maximum", 16, 8, 8),
    (None, 16, 8, 16),
])
def test_recorded_range_uses_thread_allowance(monkeypatch, preference, requested_threads,
                                             cv_threads, expected_threads):
    from core import background_fill as bf, resource_policy as policy

    snapshot = policy.ResourceSnapshot(available_ram=8 << 30, total_ram=16 << 30,
                                       physical_cores=8, logical_cpus=16)
    monkeypatch.setattr(policy, "probe_resources", lambda *args: snapshot)
    monkeypatch.setattr(cv2, "getNumThreads", lambda: cv_threads)
    image = np.full((64, 68, 3), 12345, np.uint16)
    gains = np.ones(3, np.float32)
    range_area = bf._range_area
    thread_counts = []

    def observe_range_area(frame, mask, size, gains, threads):
        thread_counts.append(threads)
        return range_area(frame, mask, size, gains, threads)

    monkeypatch.setattr(bf, "_range_area", observe_range_area)
    recorded_range(2, lambda k: (image, None), image.shape[:2],
                   match_frame=lambda k, frame, mask: (frame, gains), threads=requested_threads,
                   resource_preference=preference)
    assert thread_counts == [expected_threads, expected_threads]
