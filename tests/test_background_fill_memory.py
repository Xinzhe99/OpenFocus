"""Memory admission, cancellation, distance bins, exposure matching, GPU focus, and source preservation."""
from contextlib import contextmanager
import logging
import os
import tracemalloc
import weakref

import cv2
import numpy as np
import pytest

from core import _background_focus_gpu as gpu, background_fill as bf
from tests.test_background_fill import _scene


def _focus_reference(gray, sigma=0.5):
    energies = []
    for plane in gray:
        lap = cv2.Laplacian(plane, cv2.CV_32F, ksize=3)
        energies.append(cv2.GaussianBlur(lap * lap, (0, 0), sigma))
    energy = np.stack(energies)
    peak = energy.max(axis=0) + 1e-10
    median = np.median(energy, axis=0) + 1e-10
    index_type = np.uint8 if len(energy) <= 256 else np.uint16
    return np.log10(peak / median), np.log10(peak), energy.argmax(axis=0).astype(index_type)


def _compare_focus(result, expected):
    measures, index = result
    for actual, reference in zip((measures["ratio"], measures["peak"], index), expected):
        assert actual.dtype == reference.dtype
        assert actual.tobytes() == reference.tobytes()


@contextmanager
def _measure_peak_alloc():
    already_tracing = tracemalloc.is_tracing()
    if not already_tracing:
        tracemalloc.start()
    baseline = tracemalloc.get_traced_memory()[0]
    tracemalloc.reset_peak()
    peak_box = [0]
    try:
        yield peak_box
        peak_box[0] = tracemalloc.get_traced_memory()[1] - baseline
    finally:
        if not already_tracing:
            tracemalloc.stop()


def _mock_resources(monkeypatch):
    from core import resource_policy as policy

    snapshot = policy.ResourceSnapshot(available_ram=8 << 30, total_ram=16 << 30,
                                       physical_cores=8, logical_cpus=16)
    monkeypatch.setattr(policy, "probe_resources", lambda *args: snapshot)
    return policy


def _observe_pools(monkeypatch):
    import concurrent.futures

    executor = concurrent.futures.ThreadPoolExecutor
    pools = []

    def observe_pool(*args, max_workers, **kwargs):
        pools.append(max_workers)
        return executor(*args, max_workers=max_workers, **kwargs)

    monkeypatch.setattr(concurrent.futures, "ThreadPoolExecutor", observe_pool)
    return pools


def _observe_native_area(monkeypatch):
    from core import _native

    module = _native.load_native()
    kernel = getattr(module, "background_area4", None)
    if kernel is None:
        pytest.skip("requires the native background area kernel")
    called = []

    def observe(*args):
        called.append(1)
        kernel(*args)

    monkeypatch.setattr(module, "background_area4", observe)
    return called


@pytest.fixture
def opencl_gpu():
    from fusion_methods._openfocus_gpu import gpu_available

    if not gpu_available():
        pytest.skip("No OpenCL GPU available")
    import pyopencl as cl
    return cl


def _assert_same_result(actual, expected):
    assert actual.changed and actual.background_frame == expected.background_frame
    np.testing.assert_array_equal(actual.image, expected.image)
    for (_, actual_mask, _), (_, expected_mask, _) in zip(
            actual.missing.layers(), expected.missing.layers(), strict=True):
        np.testing.assert_array_equal(actual_mask, expected_mask)


@pytest.mark.parametrize("frame_count", [2, 7, 257, 300])
def test_destructive_energy_median_keeps_focus_values_and_frame_indices(frame_count):
    rng = np.random.default_rng(29)
    stack = rng.random((frame_count, 9, 11), dtype=np.float32) * 0.01
    stack[-1, 4, 5] += 2.0
    original = stack.copy()
    expected_ratio, expected_peak, expected_indices = _focus_reference(stack, sigma=0.5)

    measures, indices = bf.focus_measures(stack, sigma=0.5)

    np.testing.assert_array_equal(indices, expected_indices)
    np.testing.assert_array_equal(measures["peak"], expected_peak)
    np.testing.assert_array_equal(measures["ratio"], expected_ratio)
    np.testing.assert_array_equal(stack, original)
    assert indices[4, 5] == frame_count - 1
    assert indices.dtype == (np.uint8 if frame_count <= 256 else np.uint16)


@pytest.mark.parametrize("height,width,frame_count", [(64, 64, 300), (65, 67, 513)])
def test_admitted_peak_covers_many_frame_focus_and_protection(height, width, frame_count):
    # Allocate G inside the measurement: it belongs to the algorithm, whereas
    # the caller's full-resolution frames and masks do not belong to its peak.
    seed = np.random.default_rng(31).random(
        (frame_count, height // 2, width // 2), dtype=np.float32)
    subject = np.zeros(seed.shape[1:], bool)
    subject[10:20, 10:20] = True
    with _measure_peak_alloc() as peak_box:
        stack = seed.copy()
        measures, indices = bf.focus_measures(stack)
        bf.protect_missed_subject(subject, stack, frame_count - 1, 1)
    assert peak_box[0] <= bf.background_working_set_bytes(height, width, frame_count)
    assert measures["peak"].shape == indices.shape == subject.shape


@pytest.mark.parametrize("disk_backed", [False, True])
def test_admitted_peak_covers_the_brightness_samples_of_a_deep_narrow_stack(disk_backed, tmp_path):
    from core.frame_storage import scratch_directory

    height, width, frame_count = 128, 1024, 600
    frames = [np.random.default_rng(37).integers(60, 200, (height, width, 3), np.uint8)] * frame_count
    # The samples of photos this small are as large as the gray stack, and stay in RAM when that is on disk.
    assert bf._smooth.places_bytes(height // 2, width // 2) * frame_count == bf._gray_stack_bytes(height, width, frame_count)
    with scratch_directory(separate=True, explicit_directory=str(tmp_path)), _measure_peak_alloc() as peak_box:
        bf._build_gray_stack(frames, height, width, None, None, disk_backed, False, 1, 1, 1, "default",
                             frames.__getitem__, lambda k, f: None, None, None, None)
    assert peak_box[0] <= bf.background_working_set_bytes(
        height, width, frame_count, disk_backed=disk_backed, use_gpu=False)


@pytest.mark.parametrize("height,width", [(128, 130), (300, 201), (1023, 770), (4097, 6145)])
def test_brightness_samples_take_the_memory_that_admission_counts(height, width):
    sample = bf._smooth.places(np.zeros((height, width), np.float32))
    assert sample.nbytes == bf._smooth.places_bytes(height, width)


def test_working_set_accounts_for_repeated_stack_buffers_at_resource_boundary():
    # No image allocation is needed to reject a large stack. protect_missed_subject
    # streams in O(1) extra memory, while retained G plus one half-res stack E
    # (GPU path) or bounded stripes remain within 2 * stack_bytes.
    height, width, frame_count = 4097, 6145, 600
    stack_bytes = (height // 2) * (width // 2) * frame_count * 4
    required = bf.background_working_set_bytes(height, width, frame_count)
    assert isinstance(required, int)
    assert required >= 2 * stack_bytes
    assert required > bf.background_working_set_bytes(height, width, 15)


def test_replace_background_cancels_during_focus_before_scanning_the_whole_stack(monkeypatch):
    frame = np.full((64, 64, 3), 80, np.uint8)
    processed = []
    laplacian = cv2.Laplacian

    def observed_laplacian(*args, **kwargs):
        processed.append(1)
        return laplacian(*args, **kwargs)

    monkeypatch.setattr(cv2, "Laplacian", observed_laplacian)
    with pytest.raises(bf.BackgroundFillCancelled):
        bf.replace_background([frame] * 300, frame, cancelled=lambda: bool(processed))
    assert len(processed) == 1


@pytest.mark.parametrize("phase", ["fine_outline", "protect_missed_subject", "background_curve",
                                   "protect_visible_detail", "protect_focused_objects", "recorded_range"])
def test_later_frame_scans_cooperate_with_cancellation(phase):
    stack = np.random.default_rng(37).random((300, 32, 32), dtype=np.float32)
    subject = np.zeros((32, 32), bool)
    subject[10:20, 10:20] = True
    calls = []

    def cancelled():
        calls.append(1)
        return len(calls) == 4

    with pytest.raises(bf.BackgroundFillCancelled):
        if phase == "fine_outline":
            bf.fine_outline(subject, stack, cancelled=cancelled)
        elif phase == "protect_missed_subject":
            bf.protect_missed_subject(subject, stack, 299, 1, cancelled=cancelled)
        elif phase == "background_curve":
            bf.background_curve(stack, ~subject, cancelled=cancelled)
        elif phase == "protect_visible_detail":
            bf.protect_visible_detail(subject, stack, 0, levels=[1.0] * 300,
                                      cancelled=cancelled)
        elif phase == "protect_focused_objects":
            bf.protect_focused_objects(subject, stack, 0, stack[0], levels=[1.0] * 300,
                                       cancelled=cancelled)
        else:
            bf.recorded_range(300, lambda k: (np.repeat(stack[k, ..., None], 3, axis=2), None),
                              (32, 32), cancelled=cancelled)
    assert len(calls) == 4


@pytest.fixture(scope="module")
def preservation_scene():
    frames, fused, subject = _scene()
    # Exercise the same textured scene at a smaller size. Reversed strided
    # views also check that the inputs do not need contiguous storage.
    return ([frame[::2, ::2, :][:, ::-1] for frame in frames],
            fused[::2, ::2, :][:, ::-1], subject[::2, ::2][:, ::-1])


@pytest.mark.parametrize("energy_scratch_fails", [False, True])
def test_deep_stack_keeps_pixels_and_diagnostics_with_disk_backed_focus(
    preservation_scene, tmp_path, monkeypatch, caplog, energy_scratch_fails,
):
    from core import frame_storage
    from core.resource_policy import ProcessBudget, process_budget

    frames, fused, _ = preservation_scene
    frames = [frame for frame in frames for _ in range(10)]
    notices = []
    expected = bf.replace_background(frames, fused, resource_notice=notices.append)
    assert notices == []
    # Enough headroom for the colour passes, but not for holding those
    # passes and the 70-frame focus analysis entirely in memory.
    limit = 14 * 1024**2
    expected_notices = ["disk_focus"]
    if energy_scratch_fails:
        create_frame = frame_storage.create_frame
        scratch_available = True
        monkeypatch.setattr(bf, "_GPU_FOCUS_MIN_BYTES", 0)
        monkeypatch.setattr(gpu, "device_available", lambda: True)

        def create_with_room_for_one_table(shape, dtype):
            nonlocal scratch_available
            if not scratch_available:
                size = int(np.prod(shape)) * np.dtype(dtype).itemsize
                raise frame_storage.ScratchSpaceError(str(tmp_path), size, 0)
            scratch_available = False
            return create_frame(shape, dtype)

        monkeypatch.setattr(frame_storage, "create_frame", create_with_room_for_one_table)
        expected_notices.append("cpu_focus")
    caplog.set_level(logging.INFO, logger=bf.log.name)
    with process_budget(ProcessBudget(comfortable_ram=limit, maximum_ram=limit)):
        with frame_storage.scratch_directory(separate=True, explicit_directory=str(tmp_path)):
            actual = bf.replace_background(frames, fused, resource_notice=notices.append)
    assert notices == expected_notices
    _assert_same_result(actual, expected)
    assert not list(tmp_path.glob("openfocus-frame-*.bin"))
    if energy_scratch_fails:
        assert any(message.startswith("Background focus using CPU bands: ") and str(tmp_path) in message
                   for message in caplog.messages)


@pytest.mark.parametrize("mode", ["disk", "on_demand", "cpu_fallback", "memory_error"])
def test_retouch_background_reports_resource_path(qapp, tmp_path, monkeypatch, preservation_scene, mode):
    from time import monotonic

    from PyQt6.QtCore import QSettings
    from PyQt6.QtTest import QTest
    from PyQt6.QtWidgets import QMessageBox

    from core import frame_storage, source_frames
    from core.render_context import build_render_context
    from core.resource_policy import ProcessBudget, process_budget
    from dialogs.retouch import _AutoBackgroundDialog
    from locales import trans
    from utils import settings_store
    from utils.retouch import RetouchDocument

    settings = QSettings(str(tmp_path / "settings.ini"), QSettings.Format.IniFormat)
    settings.setValue("rendering/use_gpu", mode == "cpu_fallback")
    settings.setValue("rendering/thread_count", 1)
    monkeypatch.setattr(settings_store, "_settings_singleton", settings)
    monkeypatch.setattr(frame_storage, "_storage_directory", str(tmp_path))
    errors = []
    monkeypatch.setattr(QMessageBox, "critical", lambda _parent, _title, detail: errors.append(detail))

    frames, fused, _ = preservation_scene
    limit = 512 * 1024**2
    if mode == "disk":
        frames = frames * 10
        limit = 14 * 1024**2
    elif mode == "on_demand":
        frames = [source_frames.ProcessedFrame(frame, np.copy, frame.shape, frame.dtype,
                                               scratch_bytes=frame.nbytes) for frame in frames]
        monkeypatch.setattr(frame_storage, "_space", lambda _directory: (0, 0, 0))
    elif mode == "cpu_fallback":
        monkeypatch.setattr(bf, "_GPU_FOCUS_MIN_BYTES", 0)
        monkeypatch.setattr(gpu, "device_available", lambda: True)
        monkeypatch.setattr(gpu, "reduce_focus", lambda *args: None)
    else:
        limit = 1

    context = build_render_context(frames, fused, algorithm="openfocus_a")
    document = RetouchDocument(fused, context)
    dialog = _AutoBackgroundDialog(document)
    dialog.show()
    try:
        with process_budget(ProcessBudget(comfortable_ram=limit, maximum_ram=limit)):
            dialog.run_button.click()
            deadline = monotonic() + 8
            while dialog.worker is not None and monotonic() < deadline:
                QTest.qWait(10)
            assert dialog.worker is None
        if mode == "memory_error":
            assert len(errors) == 1
            assert trans.t("retouch_auto_bg_memory_help") in errors[0]
            assert dialog.run_button.text() == trans.t("btn_retry")
            np.testing.assert_array_equal(document.working, fused)
            assert not document.can_undo
        else:
            key = {
                "disk": "retouch_auto_bg_disk_focus",
                "on_demand": "retouch_auto_bg_on_demand",
                "cpu_fallback": "render_gpu_cpu_fallback",
            }[mode]
            assert dialog.resource_notice_label.text() == trans.t(key)
            assert not errors and document.can_undo
    finally:
        if dialog.worker is not None:
            dialog.worker.requestInterruption()
            dialog.worker.wait()
            qapp.processEvents()
        dialog.close()
        dialog.deleteLater()


@pytest.fixture(scope="module")
def deep_cpu_scene(preservation_scene):
    frames, fused, _ = preservation_scene
    frames = [frame for frame in frames for _ in range(10)]
    return frames, fused, bf.replace_background(frames, fused, use_gpu=False)


def test_gpu_focus_without_a_device_is_admitted_for_cpu_stripes(deep_cpu_scene, monkeypatch):
    from core import frame_storage
    from core.resource_policy import ProcessBudget, process_budget

    frames, fused, expected = deep_cpu_scene
    height, width = fused.shape[:2]
    # GPU acceleration is on and the gray stack counts as large, but OpenCL
    # offers no device for the focus reduction.
    monkeypatch.setattr(bf, "_GPU_FOCUS_MIN_BYTES", 0)
    monkeypatch.setattr(gpu, "_device", lambda cl: None)
    stripes = bf.background_working_set_bytes(height, width, len(frames), use_gpu=False)
    assert bf.background_working_set_bytes(height, width, len(frames), use_gpu=True) > stripes

    def no_scratch(size, directory=None):
        raise frame_storage.ScratchSpaceError(directory, size, 0)

    # RAM for the CPU focus stripes but not for a full energy stack, and no
    # scratch space to move the focus tables to.
    monkeypatch.setattr(frame_storage, "require_disk_space", no_scratch)
    notices = []
    with process_budget(ProcessBudget(comfortable_ram=stripes, maximum_ram=stripes)):
        actual = bf.replace_background(frames, fused, resource_notice=notices.append)

    assert notices == []
    _assert_same_result(actual, expected)


def test_gpu_focus_declined_after_admission_reduces_energies_on_cpu(
        deep_cpu_scene, monkeypatch, caplog):
    from core.resource_policy import ProcessBudget, process_budget

    frames, fused, expected = deep_cpu_scene
    height, width = fused.shape[:2]
    monkeypatch.setattr(bf, "_GPU_FOCUS_MIN_BYTES", 0)
    monkeypatch.setattr(gpu, "device_available", lambda: True)
    offered = []

    def decline(energy, check_cancel):
        offered.append(energy.shape)
        raise gpu.GpuError("Focus energy reduction exceeds the resource budget")

    monkeypatch.setattr(gpu, "reduce_focus", decline)
    caplog.set_level(logging.INFO, logger=bf.log.name)
    # The device declines only after the full energy stack exists, so the
    # admitted RAM must hold it beside the gray stack.
    limit = bf.background_working_set_bytes(height, width, len(frames), use_gpu=True)
    notices = []
    with process_budget(ProcessBudget(comfortable_ram=limit, maximum_ram=limit)):
        actual = bf.replace_background(frames, fused, resource_notice=notices.append)

    assert (f"Background working set: {limit} admitted RAM bytes, 0 focus table scratch bytes"
            in caplog.text)
    assert offered == [(len(frames), height // 2, width // 2)]
    assert notices == ["cpu_focus"]
    _assert_same_result(actual, expected)


def _source_layout(image, dtype, layout):
    color = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if layout == "gray" else image
    values = color.astype(dtype)
    if dtype == np.uint16:
        values = values * np.uint16(257) + np.uint16(13)
    elif np.issubdtype(dtype, np.floating):
        values += dtype(0.123456789)
    if layout == "bgra":
        alpha = np.broadcast_to(np.arange(values.shape[1], dtype=dtype), values.shape[:2])
        values = np.dstack([values, alpha])
    # A crop with a padding column retains ordinary H/W/channel layout while
    # giving every row a non-contiguous stride, including for grayscale.
    padded = np.empty((values.shape[0], values.shape[1] + 1) + values.shape[2:], dtype=dtype)
    padded[:, :-1] = values
    return padded[:, :-1]


@pytest.mark.parametrize("dtype", [np.uint8, np.uint16, np.float32, np.float64])
@pytest.mark.parametrize("layout", ["gray", "bgr", "bgra"])
@pytest.mark.parametrize("clean", [False, True])
def test_unmodified_subject_and_invalid_pixels_are_exact(preservation_scene, dtype, layout, clean):
    frames, fused, subject = preservation_scene
    frames = [_source_layout(frame, dtype, layout) for frame in frames]
    fused = _source_layout(fused, dtype, layout)
    original = fused.copy()
    frame_originals = [frame.copy() for frame in frames]
    masks = [None] * len(frames)
    masks[0] = np.ones(fused.shape[:2], bool)
    masks[0][:, :12] = False
    inner = cv2.erode(subject.astype(np.uint8), np.ones((15, 15), np.uint8)) > 0

    result = bf.replace_background(frames, fused, background_frame=0, clean=clean, valid_masks=masks)

    assert result.changed
    assert inner.any()
    assert result.image.shape == fused.shape and result.image.dtype == fused.dtype
    assert not np.shares_memory(result.image, fused)
    np.testing.assert_array_equal(result.image[inner], fused[inner])
    np.testing.assert_array_equal(result.image[:, :12], fused[:, :12])
    if layout == "bgra":
        np.testing.assert_array_equal(result.image[..., 3], fused[..., 3])
    assert np.any(result.image[:, 12:] != fused[:, 12:])
    np.testing.assert_array_equal(fused, original)
    for frame, original_frame in zip(frames, frame_originals):
        np.testing.assert_array_equal(frame, original_frame)


@pytest.mark.parametrize("dtype", [np.uint8, np.uint16, np.float32, np.float64])
@pytest.mark.parametrize("layout", ["gray", "bgr", "bgra"])
def test_no_op_returns_exact_independent_source_pixels(preservation_scene, dtype, layout):
    frames, fused, _subject = preservation_scene
    frames = [_source_layout(frame, dtype, layout) for frame in frames]
    fused = _source_layout(fused, dtype, layout)

    result = bf.replace_background(frames, fused, background_frame=0, clean=False, max_subject=0.0)

    assert result.subject_fraction > 0.0
    assert not result.changed
    assert result.image.shape == fused.shape and result.image.dtype == fused.dtype
    np.testing.assert_array_equal(result.image, fused)
    assert not np.shares_memory(result.image, fused)
    assert all(layer.shape == fused.shape[:2] for _name, layer, _color in result.missing.layers())


def test_public_background_scan_stops_before_remaining_frames(preservation_scene, monkeypatch):
    frames, fused, _subject = preservation_scene
    scanning = [False]
    processed = []
    real_curve = bf.background_curve
    real_laplacian = cv2.Laplacian

    def observed_curve(*args, **kwargs):
        scanning[0] = True
        try:
            return real_curve(*args, **kwargs)
        finally:
            scanning[0] = False

    def observed_laplacian(*args, **kwargs):
        if scanning[0]:
            processed.append(1)
        return real_laplacian(*args, **kwargs)

    monkeypatch.setattr(bf, "background_curve", observed_curve)
    monkeypatch.setattr(cv2, "Laplacian", observed_laplacian)
    with pytest.raises(bf.BackgroundFillCancelled):
        bf.replace_background(frames, fused, cancelled=lambda: bool(processed))
    assert 0 < len(processed) < len(frames)


@pytest.mark.parametrize("sigma", [0.5, 1.5, 6.0])
@pytest.mark.parametrize("frames", [7, 258])
def test_striped_cpu_focus_measures_matches_full_frame_bytes_and_progress(monkeypatch, sigma, frames):
    stack = np.random.default_rng(113).random((frames, 123, 97), dtype=np.float32)
    expected = _focus_reference(stack, sigma=sigma)

    # Force multiple overlapping spatial stripes across the 123-row image.
    monkeypatch.setattr(bf, "_CPU_FOCUS_STRIPE_BYTES", 8 * 1024)
    progress = []
    _compare_focus(bf.focus_measures(stack, sigma=sigma, use_gpu=False, progress=progress.append), expected)
    assert len(progress) > frames
    assert progress == sorted(progress)
    assert progress[-1] == 1.0

    calls = 0

    def cancel_mid_stripe():
        nonlocal calls
        calls += 1
        return calls >= 12

    with pytest.raises(bf.BackgroundFillCancelled):
        bf.focus_measures(stack, sigma=sigma, use_gpu=False, cancelled=cancel_mid_stripe)
    assert calls == 12


@pytest.mark.parametrize("k_far", [-1, 0, 199])
def test_protect_missed_subject_streams_with_bounded_memory_and_exact_output(k_far):
    rng = np.random.default_rng(117)
    stack = rng.random((200, 64, 64), dtype=np.float32) * 0.05
    stack[50, 5:15, 5:15] += 1.0
    subject = np.zeros((64, 64), bool)
    subject[30:55, 30:55] = True

    energies = []
    for g in stack:
        lap = cv2.Laplacian(cv2.GaussianBlur(g, (0, 0), 1.0), cv2.CV_32F, ksize=3)
        energies.append(cv2.GaussianBlur(lap * lap, (0, 0), 2.0))
    stacked = np.stack(energies)
    R = np.log10((stacked.max(0) + 1e-9) / (stacked[k_far] + 1e-9))
    d = cv2.distanceTransform((~subject).astype(np.uint8), cv2.DIST_L2, 5)
    away = d > 30
    bg_noise = np.percentile(R[away], 99.9)
    exp_t = min(bf.otsu_threshold(R), max(0.8, bg_noise + 0.05))
    covered = cv2.dilate(subject.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13)))
    missed = ((R > exp_t) & (covered == 0)).astype(np.uint8)
    missed = cv2.morphologyEx(missed, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    _, lab, st, _ = cv2.connectedComponentsWithStats(missed, 8)
    keep = np.zeros(st.shape[0], bool)
    keep[1:] = st[1:, cv2.CC_STAT_AREA] >= 4
    missed = cv2.dilate(keep[lab].astype(np.uint8), np.ones((5, 5), np.uint8))
    exp_sub = subject | (missed > 0)

    with _measure_peak_alloc() as peak_box:
        sub_out, thresh, count, pct = bf.protect_missed_subject(subject, stack, k_far, 4, near=6, sigma=2.0)

    np.testing.assert_array_equal(sub_out, exp_sub)
    assert thresh == pytest.approx(exp_t)
    assert count == int(keep[1:].sum())
    assert pct == pytest.approx(float(missed.mean() * 100))
    assert peak_box[0] < 0.25 * stack.nbytes


@pytest.mark.parametrize("r,eps", [(4, 2e-4), (12, 1e-6)])
def test_guided_filter_color_matches_linalg_solve_reference(r, eps):
    rng = np.random.default_rng(121)
    guide = rng.random((97, 131, 3), dtype=np.float32)
    p = (rng.random((97, 131)) > 0.5).astype(np.float32)
    box = lambda x: cv2.boxFilter(x, -1, (2 * r + 1, 2 * r + 1), borderType=cv2.BORDER_REFLECT)
    mI = [box(guide[..., c]) for c in range(3)]
    mp = box(p)
    cov_Ip = [box(guide[..., c] * p) - mI[c] * mp for c in range(3)]
    var = np.empty(guide.shape[:2] + (3, 3), np.float32)
    for i in range(3):
        for j in range(i, 3):
            v = box(guide[..., i] * guide[..., j]) - mI[i] * mI[j]
            if i == j:
                v = v + eps
            var[..., i, j] = var[..., j, i] = v
    a = np.linalg.solve(var, np.stack(cov_Ip, -1)[..., None])[..., 0]
    b = mp - (a * np.stack(mI, -1)).sum(-1)
    expected = (np.stack([box(a[..., c]) for c in range(3)], -1) * guide).sum(-1) + box(b)

    actual = bf.guided_filter_color(guide, p, r, eps)
    assert actual.dtype == np.float32
    np.testing.assert_allclose(actual, expected, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("clean", [True, False])
@pytest.mark.parametrize("extra,expected_workers", [(0, 1), (1, 2), (6, 3)])
def test_background_preparation_admits_extra_decodes(preservation_scene, monkeypatch, tmp_path,
                                                      extra, expected_workers, clean):
    """Clean snapshots and Faithful's ordered read-ahead share one worker plan."""
    from core import source_frames as sources
    from core.frame_storage import scratch_directory

    frames, fused, _ = preservation_scene
    decode = frames[0].nbytes * 4
    lazy = [sources.ProcessedFrame(f, np.copy, f.shape, f.dtype, scratch_bytes=decode) for f in frames]
    base = bf.background_working_set_bytes(*fused.shape[:2], len(frames), use_gpu=False, decode_bytes=decode)
    policy = _mock_resources(monkeypatch)
    pools = _observe_pools(monkeypatch)
    expected = bf.replace_background(frames, fused, use_gpu=False, clean=clean)
    limit = base + extra * decode
    admitted = []
    original = policy.require_memory

    def observe_admission(required, *args, **kwargs):
        admitted.append(required)
        return original(required, *args, **kwargs)

    monkeypatch.setattr(policy, "require_memory", observe_admission)
    progress = []
    with (policy.process_budget(policy.ProcessBudget(comfortable_ram=limit, maximum_ram=limit)),
          scratch_directory(separate=True, explicit_directory=str(tmp_path))):
        actual = bf.replace_background(lazy, fused, use_gpu=False, thread_count=3, clean=clean,
                                       progress=lambda fraction, stage: progress.append(fraction))

    assert pools == ([expected_workers] if expected_workers > 1 else [])
    assert base + (expected_workers - 1) * decode in admitted
    assert progress == sorted(progress) and progress[-1] == 1.0
    _assert_same_result(actual, expected)


def test_single_worker_faithful_releases_each_frame_before_decoding_the_next(tmp_path):
    from core.frame_storage import scratch_directory
    from core.source_frames import ProcessedFrame

    pixels = np.ones((64, 64, 3), dtype=np.uint8)
    decoded = []

    def decode(source):
        assert all(ref() is None for ref in decoded)
        image = source.copy()
        decoded.append(weakref.ref(image))
        return image

    def stop_after_preparing(_, stage):
        if stage == "analysing focus":
            raise bf.BackgroundFillCancelled()

    frames = [ProcessedFrame(pixels, decode, pixels.shape, pixels.dtype, scratch_bytes=pixels.nbytes)
              for _ in range(3)]
    with (scratch_directory(separate=True, explicit_directory=str(tmp_path)),
          pytest.raises(bf.BackgroundFillCancelled)):
        bf.replace_background(frames, pixels, clean=False, use_gpu=False, thread_count=1,
                              progress=stop_after_preparing)
    assert len(decoded) == len(frames)
    assert all(ref() is None for ref in decoded)


def test_parallel_background_preparation_stops_on_cancel(preservation_scene, monkeypatch, tmp_path):
    from core.frame_storage import scratch_directory
    from core.registration import RegistrationCancelled
    from core.source_frames import ProcessedFrame

    frames, fused, _ = preservation_scene
    lazy = [ProcessedFrame(f, np.copy, f.shape, f.dtype, scratch_bytes=f.nbytes) for f in frames]
    _mock_resources(monkeypatch)
    pools = _observe_pools(monkeypatch)
    progress = []

    def observe(fraction, stage):
        assert stage == "preparing source frames"
        progress.append(fraction)

    with (scratch_directory(separate=True, explicit_directory=str(tmp_path)),
          pytest.raises((RegistrationCancelled, bf.BackgroundFillCancelled))):
        bf.replace_background(lazy, fused, use_gpu=False, thread_count=2, progress=observe,
                              cancelled=lambda: any(progress))
    assert pools == [2]
    assert progress[-1] > 0 and progress == sorted(progress)


@pytest.mark.parametrize("thread_count, expected_pools", [(1, []), (2, [2])])
def test_background_worker_limit_reaches_lazy_tiff_decoders(tmp_path, monkeypatch, thread_count, expected_pools):
    import threading
    import tifffile
    from core import source_frames as sources
    from core.frame_storage import scratch_directory
    from core.registration import RegistrationCancelled
    from utils import platform_utils

    _mock_resources(monkeypatch)
    monkeypatch.setattr(platform_utils, "physical_core_count", lambda: 8)
    monkeypatch.setattr("core.image_loader.os.cpu_count", lambda: 8)
    pixels = np.random.default_rng(403).integers(0, 65536, (1024, 1024, 3), dtype=np.uint16)
    frames = []
    for index in range(2):
        path = tmp_path / f"frame-{index}.tif"
        tifffile.imwrite(path, pixels, photometric="rgb", compression="deflate", rowsperstrip=16)
        frame, = sources.scan_source(path, header_only=True)
        assert frame._tiff_strip_bytes > 0
        frames.append(frame)

    pools = _observe_pools(monkeypatch)
    stop = threading.Event()
    prepared = []

    def progress(fraction, stage):
        if stage == "preparing source frames" and fraction > 0:
            prepared.append(fraction)
            if len(prepared) == len(frames):
                stop.set()

    with (scratch_directory(separate=True, explicit_directory=str(tmp_path)),
          pytest.raises((RegistrationCancelled, bf.BackgroundFillCancelled))):
        bf.replace_background(frames, pixels, use_gpu=False, thread_count=thread_count,
                              progress=progress, cancelled=stop.is_set)
    assert len(prepared) == len(frames)
    assert pools == expected_pools


@pytest.mark.parametrize("preference, expected_workers", [
    ("responsive", 4), ("balanced", 6), ("maximum", 8),
])
def test_background_preparation_uses_resource_preference(tmp_path, monkeypatch,
                                                         preference, expected_workers):
    from core.frame_storage import scratch_directory
    from core.registration import RegistrationCancelled
    from core.source_frames import ProcessedFrame

    policy = _mock_resources(monkeypatch)
    image = np.zeros((64, 64, 3), np.uint16)
    frames = [ProcessedFrame(image, np.copy, image.shape, image.dtype, scratch_bytes=image.nbytes)
              for _ in range(8)]
    plan_execution = policy.plan_execution
    plans = []

    def observe_plan(*args, **kwargs):
        plan = plan_execution(*args, **kwargs)
        plans.append((kwargs.get("preference"), plan.workers))
        return plan

    monkeypatch.setattr(policy, "plan_execution", observe_plan)
    progress = []
    with (scratch_directory(separate=True, explicit_directory=str(tmp_path)),
          pytest.raises((RegistrationCancelled, bf.BackgroundFillCancelled))):
        bf.replace_background(frames, image, use_gpu=False, thread_count=0,
                              resource_preference=preference,
                              progress=lambda fraction, stage: progress.append(fraction),
                              cancelled=lambda: any(progress))
    assert plans == [(preference, expected_workers)] * 2


def test_background_working_set_bytes_clamps_prepare_workers():
    base = bf.background_working_set_bytes(128, 128, 4, use_gpu=False, decode_bytes=4096)
    assert bf.background_working_set_bytes(128, 128, 4, use_gpu=False, decode_bytes=4096,
                                           prepare_workers=0) == base
    assert bf.background_working_set_bytes(128, 128, 4, use_gpu=False, decode_bytes=4096,
                                           prepare_workers=-2) == base


# ------------------------------------------------------- distance bins
def _original_means(image, selection, distance, edges):
    profile = []
    for lower, upper in zip(edges[:-1], edges[1:]):
        mask = selection & (distance > lower) & (distance <= upper)
        profile.append(float(image[mask].mean()) if mask.sum() > bf._area(200) else np.nan)
    return np.array(profile)


@pytest.mark.parametrize("edges", [(0, 8, 16, 24, 32, 48, 64, 96, 128, 160, 320),
                                   (0, 16, 32, 48, 64, 96, 128, 192, 256, 384)])
def test_distance_bin_means_match_raster_order(edges):
    rng = np.random.default_rng(453)
    distance = rng.choice(np.array([*edges, -1, 999, np.nan], np.float32), size=(191, 253))
    image = rng.normal(size=distance.shape).astype(np.float32)[:, ::-1]
    bins = bf._DistanceBins(distance, edges)
    for fraction in (0, .05, .8, 1):
        selection = rng.random(distance.shape) < fraction
        expected = _original_means(image, selection, distance, edges)
        actual = bf._bin_means(image, bins.select(selection))
        assert actual.tobytes() == expected.tobytes()


def test_distance_bin_means_on_captured_frames():
    capture = os.environ.get("OPENFOCUS_BACKGROUND_OUTLINE_CAPTURE")
    if not capture:
        pytest.skip("requires a captured fine-outline input")
    with np.load(capture) as data:
        subject = data["sub_half"].astype(bool)
        frames = data["G"]
    selection = ~subject
    distance = cv2.distanceTransform(selection.astype(np.uint8), cv2.DIST_L2, 5) * 2
    for edges in [(0, 8, 16, 24, 32, 48, 64, 96, 128, 160, 320),
                  (0, 16, 32, 48, 64, 96, 128, 192, 256, 384)]:
        groups = bf._DistanceBins(distance, edges).select(selection)
        for frame in frames:
            expected = _original_means(frame, selection, distance, edges)
            assert bf._bin_means(frame, groups).tobytes() == expected.tobytes()


# ------------------------------------------------------- exposure & range
@pytest.mark.parametrize("dtype", [np.uint8, np.uint16])
@pytest.mark.parametrize("layout", ["gray", "bgr", "bgra"])
def test_integer_matching_reproduces_float32_reference(dtype, layout):
    rng = np.random.default_rng(846)
    shape = (271, 301) if layout == "gray" else (271, 301, 3 if layout == "bgr" else 4)
    frame = rng.integers(0, np.iinfo(dtype).max, size=shape, dtype=dtype)[:, ::-1]
    sample = np.ones(frame.shape[:2], bool)
    sample[::3, ::4] = False
    reference = bf._u16(frame).astype(np.float32)
    # The large sample exercises the full 65536-bin histogram for 16-bit
    # input. A pair of pixels also exercises exact even-sample averaging.
    for selection in (sample, np.indices(sample.shape).sum(axis=0) == 1):
        expected = [np.median(reference[..., c][selection]) for c in range(3)]
        np.testing.assert_array_equal(bf._match_medians(frame, selection, np.count_nonzero(selection)), expected)
    gains = np.array([0.8927963, 1.0018321, 1.2472357], np.float32)
    np.testing.assert_array_equal(bf._apply_match_gains(frame, gains), reference * gains)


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
    lo, hi = bf.recorded_range(3, lambda k: (frames[k], None), shape, sigma=6,
                               valid_masks=[mask] * 3, progress=fractions.append)
    np.testing.assert_array_equal(lo, expected_lo)
    np.testing.assert_array_equal(hi, expected_hi)
    assert fractions == [1 / 3, 2 / 3, 1.0]


@pytest.mark.parametrize("height,width,expect_native", [
    (128, 204, True), (77, 105, False), (80, 69, False), (77, 128, False),
])
@pytest.mark.parametrize("masked", [True, False])
def test_recorded_range_area_matches_opencv(monkeypatch, height, width, expect_native, masked):
    from core import _native

    if expect_native:
        called = _observe_native_area(monkeypatch)
    else:
        called = []
        monkeypatch.setattr(_native, "load_native",
                            lambda: pytest.fail("fractional area reduction must use OpenCV"))
    rng = np.random.default_rng(958)
    frame = rng.integers(0, 65536, (height, width, 3), dtype=np.uint16)
    mask = rng.random((height, width)) > 0.18 if masked else None
    gains = np.array([0.8927963, 1.0018321, 1.2472357], dtype=np.float32)
    size = (width // 4, height // 4)

    small, coverage = bf._range_area(frame, mask, size, gains, threads=2)
    assert called == ([1] if expect_native else [])
    matched = bf._apply_match_gains(frame, gains)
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
    from core import _native

    monkeypatch.setattr(_native, "load_native", lambda: module)
    frame = np.arange(64 * 68 * 3, dtype=np.uint16).reshape(64, 68, 3)
    mask = frame[..., 0] % 7 != 0
    gains = np.array([0.7, 1, 1.3], np.float32)
    small, coverage = bf._range_area(frame, mask, (17, 16), gains, threads=2)
    expected = cv2.copyTo(bf._apply_match_gains(frame, gains), mask.view(np.uint8))
    np.testing.assert_array_equal(small, cv2.resize(expected, (17, 16), interpolation=cv2.INTER_AREA))
    np.testing.assert_array_equal(coverage, cv2.resize(mask.astype(np.float32), (17, 16),
                                                      interpolation=cv2.INTER_AREA))


@pytest.mark.parametrize("gains,expect_native", [
    ((0.8927963, 1.0018321, 1.2472357), False),
    (np.array([0.8927963, 1.0018321, 1.2472357], dtype=np.float64), False),
    (np.array([0.8927963, 0.0, 1.0018321, 0.0, 1.2472357], dtype=np.float32)[::2], True),
])
def test_recorded_range_area_handles_gain_layouts(monkeypatch, gains, expect_native):
    called = _observe_native_area(monkeypatch)
    rng = np.random.default_rng(107)
    frame = rng.integers(0, 65536, (64, 68, 3), dtype=np.uint16)
    mask = rng.random((64, 68)) > 0.2
    small, coverage = bf._range_area(frame, mask, (17, 16), gains, threads=2)
    assert called == ([1] if expect_native else [])
    expected = cv2.copyTo(bf._apply_match_gains(frame, gains), mask.view(np.uint8))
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
    policy = _mock_resources(monkeypatch)
    monkeypatch.setattr(cv2, "getNumThreads", lambda: cv_threads)
    image = np.full((64, 68, 3), 12345, np.uint16)
    gains = np.ones(3, np.float32)
    range_area = bf._range_area
    thread_counts = []

    def observe_range_area(frame, mask, size, gains, threads):
        thread_counts.append(threads)
        return range_area(frame, mask, size, gains, threads)

    monkeypatch.setattr(bf, "_range_area", observe_range_area)
    bf.recorded_range(2, lambda k: (image, None), image.shape[:2],
                      match_frame=lambda k, frame, mask: (frame, gains), threads=requested_threads,
                      resource_preference=preference)
    assert thread_counts == [expected_threads, expected_threads]
    assert policy is not None


# ------------------------------------------------------- GPU focus reduction
@pytest.mark.parametrize("dtype,frames", [(np.uint8, 29), (np.uint16, 30), (np.float32, 258)])
def test_camera_focus_matches_numpy_on_multiple_device_bands(opencl_gpu, dtype, frames, monkeypatch, caplog):
    monkeypatch.setattr(bf, "_GPU_FOCUS_MIN_BYTES", 0)
    # Cross a transfer boundary within an image row, including a short tail.
    monkeypatch.setattr(gpu, "_band_pixels", lambda *args: 157)
    caplog.set_level(logging.INFO, logger=gpu.log.name)
    rng = np.random.default_rng(44)
    gray = []
    for _ in range(frames):
        if dtype == np.float32:
            frame = rng.uniform(0, 255, (47, 49, 3)).astype(dtype)
        else:
            frame = rng.integers(0, np.iinfo(dtype).max, (47, 49, 3), dtype=dtype)
        plane = cv2.cvtColor(bf._u16(frame).astype(np.float32) / 65535.0, cv2.COLOR_BGR2GRAY)
        gray.append(cv2.resize(plane, (24, 23), interpolation=cv2.INTER_AREA))
    gray = np.stack(gray)
    gray[:, :5] = 0  # Regions with identical energies must retain the first frame.
    gray[-1, 12, 12] += 1
    expected = _focus_reference(gray)
    progress = []
    _compare_focus(bf.focus_measures(gray, 0.5, use_gpu=True, progress=progress.append), expected)
    assert "Background focus reduction completed on OpenCL" in caplog.text
    assert len(progress) >= frames + 1 and progress == sorted(progress) and progress[-1] == 1.0
    assert expected[-1][12, 12] == frames - 1


def test_forced_cpu_skips_probe_and_gpu_failure_reuses_original_energies(monkeypatch):
    gray = np.random.default_rng(52).random((8, 31, 33), dtype=np.float32)
    expected = _focus_reference(gray)
    monkeypatch.setattr(bf, "_GPU_FOCUS_MIN_BYTES", 0)
    calls = []

    def unavailable(*args):
        calls.append(1)
        raise gpu.GpuError("device unavailable")

    monkeypatch.setattr(gpu, "reduce_focus", unavailable)
    _compare_focus(bf.focus_measures(gray, 0.5, use_gpu=False), expected)
    assert not calls
    _compare_focus(bf.focus_measures(gray, 0.5, use_gpu=True), expected)
    assert calls == [1]


def test_mid_run_device_failure_discards_partial_results(opencl_gpu, monkeypatch, caplog):
    cl = opencl_gpu
    gray = np.random.default_rng(63).random((7, 25, 23), dtype=np.float32)
    expected = _focus_reference(gray)
    monkeypatch.setattr(bf, "_GPU_FOCUS_MIN_BYTES", 0)
    monkeypatch.setattr(gpu, "_band_pixels", lambda *args: 50)
    copy = cl.enqueue_copy

    def fail_second_upload(queue, destination, source, **kwargs):
        if kwargs.get("host_origin") == (50 * 4, 0):
            raise cl.RuntimeError("second band failed")
        return copy(queue, destination, source, **kwargs)

    monkeypatch.setattr(cl, "enqueue_copy", fail_second_upload)
    _compare_focus(bf.focus_measures(gray, 0.5, use_gpu=True), expected)
    assert "second band failed" in caplog.text


def test_reduce_focus_reuses_cached_program_and_drains_queue_on_cancel(opencl_gpu, monkeypatch):
    cl = opencl_gpu
    gpu._PROGRAM_CACHE.clear()
    energy = np.random.default_rng(77).random((5, 19, 17), dtype=np.float32)
    builds, finishes = [], []

    class ObservedProgram(cl.Program):
        def build(self, *args, **kwargs):
            builds.append(1)
            return super().build(*args, **kwargs)

    class ObservedQueue(cl.CommandQueue):
        def finish(self):
            finishes.append(1)
            return super().finish()

    monkeypatch.setattr(cl, "Program", ObservedProgram)
    monkeypatch.setattr(cl, "CommandQueue", ObservedQueue)

    out1 = gpu.reduce_focus(energy, lambda: None)
    out2 = gpu.reduce_focus(energy, lambda: None)
    assert len(builds) == 1
    assert len(finishes) == 2
    for a, b in zip(out1, out2):
        assert a.tobytes() == b.tobytes()

    # Cancellation during band execution must still drain the command queue.
    monkeypatch.setattr(gpu, "_band_pixels", lambda *args: 50)
    calls = 0

    def cancel_on_band():
        nonlocal calls
        calls += 1
        if calls >= 4:
            raise bf.BackgroundFillCancelled()

    finishes.clear()
    with pytest.raises(bf.BackgroundFillCancelled):
        gpu.reduce_focus(energy, cancel_on_band)
    assert len(finishes) == 1
    gpu._PROGRAM_CACHE.clear()


def test_opencl_sync_failure_falls_back_and_rebuilds_queue(opencl_gpu, monkeypatch, caplog):
    cl = opencl_gpu
    gray = np.random.default_rng(84).random((7, 25, 23), dtype=np.float32)
    expected = _focus_reference(gray)
    monkeypatch.setattr(bf, "_GPU_FOCUS_MIN_BYTES", 0)
    monkeypatch.setattr(gpu, "_PROGRAM_CACHE", {})
    caplog.set_level(logging.INFO, logger=gpu.log.name)

    class FailedFinishQueue(cl.CommandQueue):
        def finish(self):
            super().finish()
            raise cl.RuntimeError("OpenCL command queue rejected synchronization")

    with monkeypatch.context() as fault:
        fault.setattr(cl, "CommandQueue", FailedFinishQueue)
        _compare_focus(bf.focus_measures(gray, 0.5, use_gpu=True), expected)
    assert "Background focus reduction using CPU: OpenCL command queue rejected synchronization" in caplog.text
    caplog.clear()

    _compare_focus(bf.focus_measures(gray, 0.5, use_gpu=True), expected)
    assert "Background focus reduction completed on OpenCL" in caplog.text
