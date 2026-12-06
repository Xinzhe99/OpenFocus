"""Memory admission, cancellation and exact source preservation for background fill."""

import logging
import tracemalloc
import weakref

import cv2
import numpy as np
import pytest

from core import background_fill as bf
from tests.test_background_fill import _scene


@pytest.mark.parametrize("frame_count", [2, 7, 257, 300])
def test_destructive_energy_median_keeps_focus_values_and_frame_indices(frame_count):
    rng = np.random.default_rng(29)
    stack = rng.random((frame_count, 9, 11), dtype=np.float32) * 0.01
    stack[-1, 4, 5] += 2.0
    original = stack.copy()
    energies = []
    for frame in stack:
        laplacian = cv2.Laplacian(frame, cv2.CV_32F, ksize=3)
        energies.append(cv2.GaussianBlur(laplacian * laplacian, (0, 0), 0.5))
    energies = np.stack(energies)
    peak = energies.max(axis=0)
    expected_indices = energies.argmax(axis=0)
    expected_ratio = np.log10((peak + 1e-10) / (np.median(energies, axis=0) + 1e-10))

    measures, indices = bf.focus_measures(stack, sigma=0.5)

    np.testing.assert_array_equal(indices, expected_indices)
    np.testing.assert_array_equal(measures["peak"], np.log10(peak + 1e-10))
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
    already_tracing = tracemalloc.is_tracing()
    if not already_tracing:
        tracemalloc.start()
    baseline = tracemalloc.get_traced_memory()[0]
    tracemalloc.reset_peak()
    try:
        stack = seed.copy()
        measures, indices = bf.focus_measures(stack)
        bf.protect_missed_subject(subject, stack, frame_count - 1, 1)
        peak = tracemalloc.get_traced_memory()[1] - baseline
        assert peak <= bf.background_working_set_bytes(height, width, frame_count)
        assert measures["peak"].shape == indices.shape == subject.shape
    finally:
        if not already_tracing:
            tracemalloc.stop()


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
            bf.protect_visible_detail(subject, stack, 0, frame_medians=[0.5] * 300,
                                      cancelled=cancelled)
        elif phase == "protect_focused_objects":
            bf.protect_focused_objects(subject, stack, 0, stack[0], frame_medians=[0.5] * 300,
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


@pytest.mark.parametrize('energy_scratch_fails', [False, True])
def test_deep_stack_keeps_pixels_and_diagnostics_with_disk_backed_focus(
    preservation_scene, tmp_path, monkeypatch, energy_scratch_fails,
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
    expected_notices = ['disk_focus']
    if energy_scratch_fails:
        from core import _background_focus_gpu as gpu

        create_frame = frame_storage.create_frame
        scratch_available = True
        monkeypatch.setattr(bf, '_GPU_FOCUS_MIN_BYTES', 0)
        monkeypatch.setattr(gpu, 'device_available', lambda: True)

        def create_with_room_for_one_table(shape, dtype):
            nonlocal scratch_available
            if not scratch_available:
                size = int(np.prod(shape)) * np.dtype(dtype).itemsize
                raise frame_storage.ScratchSpaceError(str(tmp_path), size, 0)
            scratch_available = False
            return create_frame(shape, dtype)

        monkeypatch.setattr(frame_storage, 'create_frame', create_with_room_for_one_table)
        expected_notices.append('cpu_focus')
    with process_budget(ProcessBudget(comfortable_ram=limit, maximum_ram=limit)):
        with frame_storage.scratch_directory(separate=True, explicit_directory=str(tmp_path)):
            actual = bf.replace_background(frames, fused, resource_notice=notices.append)
    assert notices == expected_notices

    assert actual.changed and actual.background_frame == expected.background_frame
    np.testing.assert_array_equal(actual.image, expected.image)
    for (_, actual_mask, _), (_, expected_mask, _) in zip(
            actual.missing.layers(), expected.missing.layers(), strict=True):
        np.testing.assert_array_equal(actual_mask, expected_mask)
    assert not list(tmp_path.glob('openfocus-frame-*.bin'))


@pytest.mark.parametrize('mode', ['disk', 'on_demand', 'cpu_fallback', 'memory_error'])
def test_retouch_background_reports_resource_path(qapp, tmp_path, monkeypatch, preservation_scene, mode):
    from time import monotonic

    from PyQt6.QtCore import QSettings
    from PyQt6.QtTest import QTest
    from PyQt6.QtWidgets import QMessageBox

    from core import _background_focus_gpu as gpu
    from core import frame_storage, source_frames
    from core.render_context import build_render_context
    from core.resource_policy import ProcessBudget, process_budget
    from dialogs.retouch import _AutoBackgroundDialog
    from locales import trans
    from utils import settings_store
    from utils.retouch import RetouchDocument

    settings = QSettings(str(tmp_path / 'settings.ini'), QSettings.Format.IniFormat)
    settings.setValue('rendering/use_gpu', mode == 'cpu_fallback')
    settings.setValue('rendering/thread_count', 1)
    monkeypatch.setattr(settings_store, '_settings_singleton', settings)
    monkeypatch.setattr(frame_storage, '_storage_directory', str(tmp_path))
    errors = []
    monkeypatch.setattr(QMessageBox, 'critical', lambda _parent, _title, detail: errors.append(detail))

    frames, fused, _ = preservation_scene
    limit = 512 * 1024**2
    if mode == 'disk':
        frames = frames * 10
        limit = 14 * 1024**2
    elif mode == 'on_demand':
        frames = [source_frames.ProcessedFrame(frame, np.copy, frame.shape, frame.dtype,
                                               scratch_bytes=frame.nbytes) for frame in frames]

        def no_source_scratch(*args, **kwargs):
            raise frame_storage.ScratchSpaceError(str(tmp_path), 4096, 0)

        monkeypatch.setattr(source_frames, 'materialize_for_repeated_access', no_source_scratch)
    elif mode == 'cpu_fallback':
        monkeypatch.setattr(bf, '_GPU_FOCUS_MIN_BYTES', 0)
        monkeypatch.setattr(gpu, 'device_available', lambda: True)
        monkeypatch.setattr(gpu, 'reduce_focus', lambda *args: None)
    else:
        limit = 1

    context = build_render_context(frames, fused, algorithm='openfocus_a')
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
        if mode == 'memory_error':
            assert len(errors) == 1
            assert trans.t('retouch_auto_bg_memory_help') in errors[0]
            assert dialog.run_button.text() == trans.t('btn_retry')
            np.testing.assert_array_equal(document.working, fused)
            assert not document.can_undo
        else:
            key = {
                'disk': 'retouch_auto_bg_disk_focus',
                'on_demand': 'retouch_auto_bg_on_demand',
                'cpu_fallback': 'render_gpu_cpu_fallback',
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


def _assert_same_result(actual, expected):
    assert actual.changed and actual.background_frame == expected.background_frame
    np.testing.assert_array_equal(actual.image, expected.image)
    for (_, actual_mask, _), (_, expected_mask, _) in zip(
            actual.missing.layers(), expected.missing.layers(), strict=True):
        np.testing.assert_array_equal(actual_mask, expected_mask)


def test_gpu_focus_without_a_device_is_admitted_for_cpu_stripes(deep_cpu_scene, monkeypatch):
    from core import _background_focus_gpu as gpu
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


def test_gpu_focus_declined_after_admission_reduces_energies_on_cpu(deep_cpu_scene, monkeypatch,
                                                                    caplog):
    from core import _background_focus_gpu as gpu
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
    assert notices == ['cpu_focus']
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
    rng = np.random.default_rng(113)
    stack = rng.random((frames, 123, 97), dtype=np.float32)
    energies = []
    for frame in stack:
        lap = cv2.Laplacian(frame, cv2.CV_32F, ksize=3)
        energies.append(cv2.GaussianBlur(lap * lap, (0, 0), sigma))
    energy = np.stack(energies)
    expected_peak = energy.max(axis=0)
    expected_ratio = np.log10((expected_peak + 1e-10) / (np.median(energy, axis=0) + 1e-10))
    expected_log_peak = np.log10(expected_peak + 1e-10)
    expected_idx = energy.argmax(axis=0).astype(np.uint8 if frames <= 256 else np.uint16)

    # Force multiple overlapping spatial stripes across the 123-row image.
    monkeypatch.setattr(bf, "_CPU_FOCUS_STRIPE_BYTES", 8 * 1024)
    progress = []
    measures, indices = bf.focus_measures(stack, sigma=sigma, use_gpu=False, progress=progress.append)

    assert indices.tobytes() == expected_idx.tobytes()
    assert measures["peak"].tobytes() == expected_log_peak.tobytes()
    assert measures["ratio"].tobytes() == expected_ratio.tobytes()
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

    already_tracing = tracemalloc.is_tracing()
    if not already_tracing:
        tracemalloc.start()
    baseline = tracemalloc.get_traced_memory()[0]
    tracemalloc.reset_peak()
    try:
        sub_out, thresh, count, pct = bf.protect_missed_subject(subject, stack, k_far, 4, near=6, sigma=2.0)
        peak = tracemalloc.get_traced_memory()[1] - baseline
    finally:
        if not already_tracing:
            tracemalloc.stop()

    np.testing.assert_array_equal(sub_out, exp_sub)
    assert thresh == pytest.approx(exp_t)
    assert count == int(keep[1:].sum())
    assert pct == pytest.approx(float(missed.mean() * 100))
    assert peak < 0.25 * stack.nbytes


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
    from concurrent.futures import ThreadPoolExecutor
    from core import resource_policy as policy, source_frames as sources
    from core.frame_storage import scratch_directory

    frames, fused, _ = preservation_scene
    decode = frames[0].nbytes * 4
    lazy = [sources.ProcessedFrame(f, np.copy, f.shape, f.dtype, scratch_bytes=decode) for f in frames]
    base = bf.background_working_set_bytes(*fused.shape[:2], len(frames), use_gpu=False, decode_bytes=decode)
    snapshot = policy.ResourceSnapshot(available_ram=8 << 30, total_ram=16 << 30,
                                       physical_cores=8, logical_cpus=16)
    monkeypatch.setattr(policy, "probe_resources", lambda *args: snapshot)
    pools = []

    def observe_pool(*args, max_workers, **kwargs):
        pools.append(max_workers)
        return ThreadPoolExecutor(*args, max_workers=max_workers, **kwargs)

    monkeypatch.setattr("concurrent.futures.ThreadPoolExecutor", observe_pool)
    expected = bf.replace_background(frames, fused, use_gpu=False, clean=clean)
    limit = base + extra * decode
    admitted = []
    original = policy.require_memory

    def observe_admission(required, *args):
        admitted.append(required)
        return original(required, *args)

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
        if stage == 'analysing focus':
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
    from concurrent.futures import ThreadPoolExecutor
    from core import resource_policy as policy
    from core.frame_storage import scratch_directory
    from core.registration import RegistrationCancelled
    from core.source_frames import ProcessedFrame

    frames, fused, _ = preservation_scene
    lazy = [ProcessedFrame(f, np.copy, f.shape, f.dtype, scratch_bytes=f.nbytes) for f in frames]
    snapshot = policy.ResourceSnapshot(available_ram=8 << 30, total_ram=16 << 30,
                                       physical_cores=8, logical_cpus=16)
    monkeypatch.setattr(policy, "probe_resources", lambda *args: snapshot)
    pools = []

    def observe_pool(*args, max_workers, **kwargs):
        pools.append(max_workers)
        return ThreadPoolExecutor(*args, max_workers=max_workers, **kwargs)

    monkeypatch.setattr("concurrent.futures.ThreadPoolExecutor", observe_pool)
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
    import concurrent.futures
    import threading
    import tifffile
    from core import resource_policy as policy, source_frames as sources
    from core.frame_storage import scratch_directory
    from core.registration import RegistrationCancelled
    from utils import platform_utils

    snapshot = policy.ResourceSnapshot(available_ram=8 << 30, total_ram=16 << 30,
                                       physical_cores=8, logical_cpus=16)
    monkeypatch.setattr(policy, "probe_resources", lambda *args: snapshot)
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

    executor = concurrent.futures.ThreadPoolExecutor
    pools = []

    def observe_pool(max_workers, **kwargs):
        pools.append(max_workers)
        return executor(max_workers, **kwargs)

    monkeypatch.setattr(concurrent.futures, "ThreadPoolExecutor", observe_pool)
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
    from core import resource_policy as policy
    from core.frame_storage import scratch_directory
    from core.registration import RegistrationCancelled
    from core.source_frames import ProcessedFrame

    snapshot = policy.ResourceSnapshot(available_ram=8 << 30, total_ram=16 << 30,
                                       physical_cores=8, logical_cpus=16)
    monkeypatch.setattr(policy, "probe_resources", lambda *args: snapshot)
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
