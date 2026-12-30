"""Depth-map (focus-position index) and pseudo-color colormap tests."""

import cv2
import numpy as np
import pytest
import importlib.util
import subprocess
import sys

from core.depth_map import (
    DepthMapCancelled,
    compute_focus_index,
    smooth_index_map,
)
from core.algorithms import depth_algorithms
from utils.colormap import (
    build_lut_from_stops,
    builtin_choices,
    colorize,
    get_lut,
)


def _synthetic_thirds(h=240, w=320):
    """3-frame stack: left sharp in f0, middle in f1, right in f2."""
    rng = np.random.default_rng(3)
    base = cv2.GaussianBlur(rng.integers(0, 256, (h, w, 3), np.uint8), (0, 0), 2)
    tex = rng.integers(0, 256, (h, w, 3), np.uint8)
    sharp = cv2.addWeighted(base, 0.5, tex, 0.5, 0)
    blur = cv2.GaussianBlur(sharp, (31, 31), 8)
    f0, f1, f2 = blur.copy(), blur.copy(), blur.copy()
    third = w // 3
    f0[:, :third] = sharp[:, :third]
    f1[:, third:2 * third] = sharp[:, third:2 * third]
    f2[:, 2 * third:] = sharp[:, 2 * third:]
    return [f0, f1, f2]


def _skip_if_missing_dtcwt(method):
    if method in ("dtcwt", "_measure_dtcwt"):
        pytest.importorskip("dtcwt")


@pytest.mark.skipif(importlib.util.find_spec("dtcwt") is None,
                    reason="dtcwt backend not installed")
def test_dtcwt_depth_first_in_fresh_process():
    # Depth must initialize the compatibility adapter without a prior fusion.
    script = """
import numpy as np
from core.depth_map import compute_focus_index
checker = (np.indices((32, 32)).sum(axis=0) % 2 * 255).astype(np.uint8)
sharp = np.repeat(checker[:, :, None], 3, axis=2)
flat = np.full_like(sharp, 127)
index = compute_focus_index([flat, sharp], 'dtcwt', {'N': 2})
assert index.shape == (32, 32)
assert index.mean() > 0.9
"""
    subprocess.run([sys.executable, "-c", script], check=True)


class TestComputeFocusIndex:
    @pytest.mark.parametrize("method", ["dct", "gfgfgf",
                                        "dtcwt", "openfocus_b",
                                        "openfocus_c"])
    def test_thirds_identified(self, method):
        _skip_if_missing_dtcwt(method)
        idx = compute_focus_index(_synthetic_thirds(), method)
        assert idx.shape == (240, 320)
        assert idx.dtype == np.float32
        assert 0.0 <= idx.min() and idx.max() <= 1.0
        assert idx[:, :100].mean() == pytest.approx(0.0, abs=0.1)
        assert idx[:, 110:210].mean() == pytest.approx(0.5, abs=0.1)
        assert idx[:, 220:].mean() == pytest.approx(1.0, abs=0.1)

    @pytest.mark.parametrize("method,parameter", [
        ("openfocus_b", "smoothing"),
        ("openfocus_c", "smoothing"),
    ])
    def test_openfocus_smoothing_changes_depth_transition(self, method, parameter):
        frames = _synthetic_thirds(80, 120)
        sharp = compute_focus_index(frames, method, {parameter: 1})
        smooth = compute_focus_index(frames, method, {parameter: 8})
        assert np.any(np.abs(sharp - smooth) > 0.01)
        assert smooth[:, :30].mean() < smooth[:, 90:].mean()

    @pytest.mark.parametrize("shape", [(1, 131), (131, 1), (2, 2), (3, 3), (129, 131)])
    def test_openfocus_b_depth_keeps_fine_uint16_texture(self, shape):
        sharp = ((np.indices(shape).sum(axis=0) % 2) * 32768 + 32767).astype(np.uint16)
        flat = np.full(shape, 65535, np.uint16)
        depth = compute_focus_index([flat, sharp], "openfocus_b")
        np.testing.assert_array_equal(depth, np.ones(shape, np.float32))

    @pytest.mark.parametrize("method", ["guided_filter", "openfocus_a", "hdr"])
    def test_rejected_methods(self, method):
        """加权平均类融合及不支持的方法不提供深度图。"""
        with pytest.raises(ValueError):
            compute_focus_index(_synthetic_thirds(), method)

    def test_single_frame_rejected(self):
        with pytest.raises(ValueError):
            compute_focus_index([np.zeros((10, 10, 3), np.uint8)], "dct")

    def test_supported_list_complete(self):
        assert {spec.id for spec in depth_algorithms()} == {
            "dct", "dtcwt", "gfgfgf", "stackmffv4", "stackmffv3", "stackmffv2",
            "openfocus_b", "openfocus_c"}


    def test_cancellation(self):
        def cancel():
            return True
        with pytest.raises(DepthMapCancelled):
            compute_focus_index(_synthetic_thirds(), "dct",
                                should_cancel=cancel)

    def test_uint16_input_domain(self):
        frames = [f.astype(np.uint16) * 257 for f in _synthetic_thirds()]
        idx = compute_focus_index(frames, "dct")
        assert idx[:, 220:].mean() > 0.8


class TestSmoothIndexMap:
    def test_zero_strength_passthrough(self):
        m = np.linspace(0, 1, 64).reshape(8, 8).astype(np.float32)
        out = smooth_index_map(m, 0)
        assert np.array_equal(out, m)

    def test_median_kills_speckle(self):
        m = np.full((32, 32), 0.5, np.float32)
        m[16, 16] = 1.0  # single-pixel outlier
        out = smooth_index_map(m, 2)
        assert abs(out[16, 16] - 0.5) < 0.05
        assert out.dtype == np.float32


class TestColormaps:
    def test_builtin_and_lut_lookup(self):
        ids = [c for c, _ in builtin_choices()]
        assert "turbo" in ids or "jet" in ids  # old cv2 fallback
        lut = get_lut("viridis")
        assert lut.shape == (256, 3) and lut.dtype == np.uint8
        assert not np.array_equal(get_lut("jet"), get_lut("jet_r"))
        assert get_lut("gray")[0].tolist() == [0, 0, 0]
        assert get_lut("gray")[255].tolist() == [255, 255, 255]
        assert get_lut("gray_r")[0].tolist() == [255, 255, 255]
        with pytest.raises(ValueError):
            get_lut("does_not_exist")

    def test_stops_and_custom_scheme(self):
        lut = build_lut_from_stops([(0.0, "#0000FF"), (1.0, "#FF0000")])
        assert lut[0].tolist() == [255, 0, 0]      # BGR
        assert lut[255].tolist() == [0, 0, 255]
        assert abs(int(lut[128][0]) - int(lut[128][2])) < 8  # roughly purple midpoint

        single = build_lut_from_stops([(0.5, "#123456")])
        assert (single == np.array([0x56, 0x34, 0x12], np.uint8)).all()

        custom = colorize(np.array([[0.0, 1.0]], np.float32), "custom:x",
                          custom_stops=[(0, "#00FF00"), (1, "#FF00FF")])
        assert custom[0, 0].tolist() == [0, 255, 0]
        assert custom[0, 1].tolist() == [255, 0, 255]

    def test_colorize_modes_gamma_and_clipping(self):
        ramp = np.linspace(0, 1, 256, dtype=np.float32).reshape(16, 16)
        img = colorize(ramp, "turbo")
        assert img.shape == (16, 16, 3) and img.dtype == np.uint8
        assert not np.array_equal(img[0, 0], img[-1, -1])

        zeros = np.zeros((4, 4), np.float32)
        assert colorize(zeros, "turbo")[0, 0].tolist() == get_lut("turbo")[0].tolist()
        assert colorize(zeros, "turbo", invert=True)[0, 0].tolist() == get_lut("turbo")[255].tolist()

        quarter = np.full((4, 4), 0.25, np.float32)
        bright = colorize(quarter, "gray", gamma=0.5)[0, 0]
        dark = colorize(quarter, "gray", gamma=2.0)[0, 0]
        assert bright[0] > dark[0] and bright[0] == 127  # 0.25^(1/0.5)=0.5

        clipped = colorize(np.array([[2.0, -1.0]], np.float32), "gray")
        assert clipped[0, 0].tolist() == [255, 255, 255]
        assert clipped[0, 1].tolist() == [0, 0, 0]


class TestRawQuantization:
    def test_index_to_u16_roundtrip(self):
        idx = np.array([[0.0, 0.5, 1.0]], np.float32)
        u16 = np.clip(idx * 65535.0, 0, 65535).round().astype(np.uint16)
        assert u16.tolist()[0] == [0, 32768, 65535]


class TestReviewFixes:
    """Regressions from the v1.33 code review round."""

    def test_dct_map_matches_stack_size(self):
        # 245/321 are not multiples of the 8px block grid: the map must
        # still come back at full stack size (upscaled like dct's masks),
        # not trimmed like the fused image
        frames = _synthetic_thirds(h=245, w=321)
        idx = compute_focus_index(frames, "dct")
        assert idx.shape == (245, 321)
        assert idx.dtype == np.float32

    def test_cli_rejects_bad_depth_colormap_early(self, capsys):
        from core.cli import run_cli
        rc = run_cli(["-i", "x", "-o", "y.png", "--depth-map",
                      "--depth-colormap", "nope"])
        assert rc == 2  # EXIT_USAGE
        assert "--depth-colormap" in capsys.readouterr().err


def test_raw_depth_export_requires_tiff(qapp, monkeypatch, tmp_path):
    """The raw 16-bit exit must not silently become an 8-bit JPEG."""
    import os as _os
    _os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PyQt6.QtWidgets import QWidget
    from ui.file_dialogs import FileDialog
    import dialogs.depthmap as dm
    from core import depth_map
    from tests.test_depth_dialog import _ramp, _wait
    monkeypatch.setattr(depth_map, "compute_focus_index", _ramp)

    class _Stub(QWidget):
        experimental_features = True
        raw_images = [np.zeros((32, 32, 3), np.uint8) for _ in range(2)]
        ui_theme = "dark"
        use_gpu = False
        fusion_result = None
        current_fusion_method = lambda self: "dct"

    dlg = dm.DepthMapDialog(_Stub())
    try:
        dlg.compute_btn.click()
        _wait(qapp, lambda: dlg._worker is None)
        assert dlg._has_current_map()
        target = tmp_path / "raw.jpg"
        monkeypatch.setattr(FileDialog, "getSaveFileName",
                            staticmethod(lambda *a, **k: (str(target), "")))
        written = []
        monkeypatch.setattr(dm, "imwrite_auto",
                            lambda path, image, *a, **k: written.append(path) or True)
        dlg._save(colorized=False)
        assert written == [], "raw 16-bit data must not be written as JPEG"
    finally:
        dlg.reject()


@pytest.mark.parametrize("first_16bit", [False, True])
def test_mixed_depth_frames_normalize_individually(first_16bit):
    frames = _synthetic_thirds(64, 96)
    baseline = compute_focus_index([f.astype(np.float32) for f in frames], "dct", kernel_size=1)
    mixed = [frame.astype(np.uint16) * 257 if ((i == 0) == first_16bit)
             else frame for i, frame in enumerate(frames)]
    np.testing.assert_array_equal(compute_focus_index(mixed, "dct", kernel_size=1), baseline)


def test_smoothing_preserves_sub_256_plane_precision():
    index = np.full((24, 24), 257 / 1023, np.float32)
    original = index.copy()
    np.testing.assert_allclose(smooth_index_map(index, 1), index, atol=1e-7)
    np.testing.assert_array_equal(index, original)


def test_dct_depth_reconstructs_fusion_at_padded_edges():
    from fusion_methods.dct import dct_focus_stack_fusion
    frames = _synthetic_thirds(245, 321)
    index = compute_focus_index(frames, "dct", kernel_size=1)
    choice = np.rint(index * (len(frames) - 1)).astype(int)
    expected = np.zeros_like(frames[0])
    for i, frame in enumerate(frames):
        expected[choice == i] = frame[choice == i]
    np.testing.assert_array_equal(dct_focus_stack_fusion(frames, kernel_size=1), expected)


def test_empty_effective_depth_stack_never_falls_back_to_registered(qapp):
    from PyQt6.QtWidgets import QWidget
    from dialogs.depthmap import DepthMapDialog
    window = QWidget()
    window.raw_images = _synthetic_thirds(32, 48)
    window.registration_results = window.raw_images
    window.effective_stack = lambda: ([], [], [])
    window.current_fusion_method = lambda: "dct"
    dialog = DepthMapDialog(window)
    try:
        assert dialog._images() is None
        assert dialog._worker is None
        assert not dialog.btn_save_raw.isEnabled()
    finally:
        dialog.reject()


def test_depth_source_and_texture_bind_selected_output(qapp):
    from PyQt6.QtWidgets import QWidget, QListWidget, QListWidgetItem
    from core.render_context import build_render_context
    from controllers.output_manager import OutputRecord, OUTPUT_RECORD_ROLE, OutputManager
    from dialogs.depthmap import DepthMapDialog
    window = QWidget()
    window.raw_images = _synthetic_thirds(32, 48)
    window.effective_stack = lambda: (window.raw_images[:2], ["now-a", "now-b"], [0, 1])
    window.current_fusion_method = lambda: "dtcwt"
    window.output_list = QListWidget(window)
    window.output_manager = OutputManager(window)
    historical = [frame.copy() for frame in window.raw_images]
    image = np.full((32, 48, 3), 32123, np.uint16)
    record = OutputRecord.create(image, "historical", context=build_render_context(
        historical, image, filenames=["A", "B", "C"], source_indices=[0, 2, 5]))
    item = QListWidgetItem("historical", window.output_list)
    item.setData(OUTPUT_RECORD_ROLE, record)
    item.setSelected(True)
    window.fusion_result = np.zeros_like(image)
    dialog = DepthMapDialog(window)
    try:
        assert dialog._images()[0] is historical[0]
        assert np.shares_memory(dialog._matching_texture(), image)
        window.fusion_result = np.ones_like(image)
        assert np.shares_memory(dialog._matching_texture(), image)
        dialog.source_combo.setCurrentIndex(0)
        assert len(dialog._images()) == 2
        assert dialog._matching_texture() is None
    finally:
        dialog.reject()


def test_native_depth_norm_index_parity(monkeypatch):
    from core import _native, depth_map
    native_mod = _native.load_native()
    fn = getattr(native_mod, "of_depth_norm_index_f32", None) if native_mod is not None else None
    if _native.native_available():
        assert fn is not None
    if fn is None:
        pytest.skip("native depth kernel unavailable")
    rng = np.random.default_rng(42)
    for n_frames in (1, 2, 5, 17):
        src = rng.integers(-2, n_frames + 3, size=(37, 53), dtype=np.int32)
        native = depth_map._norm_index(src, n_frames)
        with monkeypatch.context() as mp:
            mp.setattr(depth_map, "_native_depth_kernel", lambda _name: None)
            fallback = depth_map._norm_index(src, n_frames)
        assert native.dtype == np.float32
        np.testing.assert_array_equal(native, fallback)


def test_native_dtcwt_highpass_energy_upsample_add_parity():
    from core import _native
    native_mod = _native.load_native()
    fn = getattr(native_mod, "of_dtcwt_highpass_energy_upsample_add_f32", None) if native_mod is not None else None
    if _native.native_available():
        assert fn is not None
    if fn is None:
        pytest.skip("native dtcwt kernel unavailable")
    rng = np.random.default_rng(7)
    lh, lw, orientations = 13, 19, 6
    hp = (rng.standard_normal((lh, lw, orientations, 2)).astype(np.float32))
    dst_h, dst_w = 41, 67
    mag2 = (hp[..., 0] ** 2 + hp[..., 1] ** 2).sum(axis=2).astype(np.float32)
    expected = np.zeros((dst_h, dst_w), np.float32)
    for _ in range(2):
        expected += cv2.resize(mag2, (dst_w, dst_h), interpolation=cv2.INTER_LINEAR)
    native = np.zeros((dst_h, dst_w), np.float32)
    fn(hp, native)
    fn(hp, native)
    np.testing.assert_allclose(native, expected, rtol=1e-5, atol=1e-5)




@pytest.mark.parametrize('method', ['openfocus_b', 'openfocus_c'])
def test_reversed_depth_map_uses_same_registration_as_fusion(method, qapp):
    from core.registration import ImageRegistration
    from core.source_frames import resolve_frame
    from dialogs.depthmap import DepthWorker

    source = _synthetic_thirds(160, 192)
    frames = [np.roll(image, shift, axis=1)
              for image, shift in zip(source, (0, 6, 12))]
    registration = {'max_shift_ratio': .2, 'magnification': 0.,
                    'reference_frame': 1, 'failure_policy': 'fail'}
    expected_frames = ImageRegistration('openfocus', parameters=registration).process(
        list(reversed(frames)), thread_count=1)
    expected = compute_focus_index(expected_frames, method, thread_count=1)

    worker = DepthWorker(frames, method, False)
    worker.alignment = 'openfocus'
    worker.reverse_order = True
    worker.registration_settings = {'thread_count': 1,
                                    'registration_parameters': registration}
    results, errors = [], []
    worker.ok.connect(results.append)
    worker.failed.connect(errors.append)
    worker.run()

    assert not errors
    assert len(results) == 1
    np.testing.assert_array_equal(results[0], expected)
    assert [frame.frame_id for frame in worker.source_frames] == ['2', '1', '0']
    for actual, expected_frame in zip(worker.source_frames, expected_frames):
        np.testing.assert_array_equal(resolve_frame(actual.image), expected_frame)


def test_physical_roi_export_keeps_outside_as_nan(qapp, monkeypatch, tmp_path):
    from PyQt6.QtWidgets import QWidget, QListWidget, QListWidgetItem
    from ui.file_dialogs import FileDialog
    from controllers.output_manager import OutputManager, OutputRecord, OUTPUT_RECORD_ROLE
    from core.render_context import build_render_context
    from dialogs.depthmap import DepthMapDialog
    from PIL import Image
    from core import depth_map
    from tests.test_depth_dialog import _wait
    monkeypatch.setattr(depth_map, "compute_focus_index",
                        lambda images, method, **kwargs: np.full(images[0].shape[:2], 0.5, np.float32))
    window = QWidget()
    window.experimental_features = True
    frames = [np.full((12, 16, 3), value, np.uint8) for value in (20, 40)]
    image = frames[0].copy()
    context = build_render_context(frames, image, algorithm="dct", roi_rect=(3, 2, 6, 5),
                                   roi_mode="paste", source_indices=[0, 5])
    window.raw_images = frames
    window.output_list = QListWidget(window)
    window.output_manager = OutputManager(window)
    record = OutputRecord.create(image, "ROI", context=context)
    item = QListWidgetItem("ROI", window.output_list)
    item.setData(OUTPUT_RECORD_ROLE, record)
    item.setSelected(True)
    dialog = DepthMapDialog(window)
    target = tmp_path / "物理.tif"
    monkeypatch.setattr(FileDialog, "getSaveFileName", lambda *a, **k: (str(target), ""))
    try:
        dialog.compute_btn.click()
        _wait(qapp, lambda: dialog._worker is None)
        assert dialog._has_current_map()
        dialog.z_step.setValue(2)
        dialog.z_mapping.setChecked(True)
        dialog._save_physical()
        _wait(qapp, lambda: dialog._export_worker is None)
        with Image.open(target) as stored:
            depth = np.asarray(stored)
        assert depth.dtype == np.float32
        assert np.isnan(depth[0, 0])
        np.testing.assert_array_equal(depth[2:7, 3:9], np.full((5, 6), 5, np.float32))
    finally:
        dialog.reject()


def test_direct_depth_rejects_insufficient_ram_before_conversion(monkeypatch):
    from core import resource_policy
    frames = _synthetic_thirds(32, 48)
    originals = [frame.copy() for frame in frames]
    monkeypatch.setattr(resource_policy, 'probe_resources', lambda *args, **kwargs:
                        resource_policy.ResourceSnapshot(available_ram=1024,
                                                         total_ram=8 * 1024 ** 3))
    with pytest.raises(resource_policy.ResourceLimitError):
        compute_focus_index(frames, 'dct')
    for frame, original in zip(frames, originals):
        np.testing.assert_array_equal(frame, original)


def test_depth_cancel_during_last_frame_never_publishes_map():
    cancelled = False

    def progress(done, total):
        nonlocal cancelled
        if done == total - 1:
            cancelled = True

    with pytest.raises(DepthMapCancelled):
        compute_focus_index(_synthetic_thirds(32, 48), 'openfocus_b',
                            progress_callback=progress,
                            should_cancel=lambda: cancelled)


@pytest.mark.parametrize('scale', ['single', 'dual'])
def test_odd_size_neural_depth_uses_fusion_probabilities(scale):
    pytest.importorskip('onnxruntime')
    from fusion_methods import stackmffv3 as ai
    rng = np.random.default_rng(517)
    frames = [rng.integers(0, 65536, (17, 38, 3), np.uint16)[:, ::2]
              for _ in range(3)]
    probabilities = ai.model_probabilities(
        frames, 'weights/stackmff_v3_final.onnx', False, sigma=0.5, thread_count=1,
        inference_scale=scale)
    assert probabilities.shape == (3, 17, 19)
    np.testing.assert_allclose(probabilities.sum(axis=0), 1, atol=1e-6)
    expected = (probabilities * np.arange(3, dtype=np.float32)[:, None, None]).sum(0) / 2
    actual = compute_focus_index(frames, 'stackmffv3', use_gpu=False, thread_count=1,
                                 parameters={'inference_scale': scale})
    np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-6)


def test_neural_depth_cancels_at_final_progress():
    pytest.importorskip('onnxruntime')
    cancelled = False

    def progress(done, total):
        nonlocal cancelled
        cancelled = done == total

    frames = [np.full((17, 19, 3), value, np.uint8) for value in (21, 111)]
    with pytest.raises(DepthMapCancelled):
        compute_focus_index(frames, 'stackmffv3', thread_count=1,
                            progress_callback=progress, should_cancel=lambda: cancelled)


def test_dct_depth_block_size_is_a_legacy_input():
    """``block_size`` selects the DCT depth grid and stays accepted.

    The registry migration replaced the named depth arguments with declared
    parameters; ``block_size`` has no descriptor of its own, so it must still
    be translated at the entry point instead of raising "unknown parameter".
    """
    frames = _synthetic_thirds()
    coarse = compute_focus_index(frames, "dct", block_size=4)
    fine = compute_focus_index(frames, "dct", block_size=16)
    assert coarse.shape == fine.shape == (240, 320)
    assert not np.array_equal(coarse, fine), "block_size did not change the grid"
    # It remains a DCT-only argument: other measures must reject it.
    with pytest.raises(ValueError):
        compute_focus_index(frames, "gfgfgf", block_size=4)


@pytest.mark.parametrize("smoothing", [0, 5])
@pytest.mark.parametrize("winner", [500, 999])
def test_deep_stack_depth_index_is_preserved(smoothing, winner):
    from fusion_methods import openfocus_depth

    blank = np.zeros((2, 2), np.uint8)
    frames = [blank] * 1000
    frames[winner] = np.array([[0, 255], [255, 0]], np.uint8)
    depth = openfocus_depth.depth_map(frames, None, 11, smoothing, None, thread_count=1)
    np.testing.assert_allclose(depth, winner, atol=0.01)




def test_estimated_indices_boundaries_and_invalid_pixels():
    from core.depth_products import estimate_indices

    positions = np.array([[0, .249, .25, .75, 1, np.nan]], np.float32)
    mask = np.array([[True, True, True, True, False, True]])
    np.testing.assert_array_equal(estimate_indices(positions, 3, mask),
                                  [[1, 1, 2, 3, 0, 0]])
    assert estimate_indices(np.array([[1]], np.float32), 65535)[0, 0] == 65535
    with pytest.raises(ValueError):
        estimate_indices(positions, 65536)


@pytest.mark.parametrize('dtype', [np.uint8, np.uint16])
def test_depth_guided_render_copies_exact_source_pixels(dtype):
    from core.depth_products import estimate_indices, render_indices

    frames = [np.array([[[1, 5, 7], [11, 19, 21], [23, 29, 31]]], dtype=dtype),
              np.array([[[101, 105, 107], [111, 119, 121], [123, 129, 131]]], dtype=dtype)]
    if dtype == np.uint16:
        frames = [frame * 257 for frame in frames]
    indices = estimate_indices(np.array([[0, 1, 1]], np.float32), 2,
                               np.array([[True, True, False]]))
    result = render_indices(indices, frames)
    assert result.dtype == dtype
    np.testing.assert_array_equal(result[0, 0], frames[0][0, 0])
    np.testing.assert_array_equal(result[0, 1], frames[1][0, 1])
    np.testing.assert_array_equal(result[0, 2], [0, 0, 0])


def test_depth_products_cancel_and_reject_incompatible_sources():
    from core.depth_map import DepthMapCancelled
    from core.depth_products import estimate_indices, render_indices

    index = np.zeros((2, 2), np.float32)
    with pytest.raises(DepthMapCancelled):
        estimate_indices(index, 2, should_cancel=lambda: True)
    indices = estimate_indices(index, 2)
    with pytest.raises(DepthMapCancelled):
        render_indices(indices, [np.zeros((2, 2), np.uint8)] * 2,
                       should_cancel=lambda: True)
    with pytest.raises(ValueError):
        render_indices(indices, [np.zeros((2, 2), np.uint8),
                                 np.zeros((2, 2), np.float32)])


@pytest.mark.parametrize('reverse', [False, True])
def test_depth_guided_render_promotes_mixed_bit_depth(reverse):
    from core.depth_products import render_indices

    frames = [np.array([[3, 5]], np.uint8), np.array([[40001, 50003]], np.uint16)]
    if reverse:
        frames.reverse()
    result = render_indices(np.array([[1, 2]], np.uint16), frames)
    assert result.dtype == np.uint16
    expected = [[40001, 5 * 257]] if reverse else [[3 * 257, 50003]]
    np.testing.assert_array_equal(result, expected)


def test_depth_guided_render_gathers_strided_bgra_and_invalid_pixels():
    from core.depth_products import render_indices

    rng = np.random.default_rng(42)
    height, width = 133, 23
    frames = [rng.integers(0, 256, (height, 2 * width, 4), dtype=np.uint8)[:, ::2],
              *(rng.integers(0, 65536, (height, width, 4), dtype=np.uint16)
                for _ in range(7))]
    indices = rng.integers(0, len(frames) + 1, (height, 2 * width), dtype=np.uint16)[:, ::2]
    expected = np.zeros((height, width, 4), dtype=np.uint16)
    for number, frame in enumerate(frames, 1):
        mask = indices == number
        expected[mask] = frame[mask] if frame.dtype == np.uint16 else frame[mask].astype(np.uint16) * 257

    np.testing.assert_array_equal(render_indices(indices, frames), expected)


def test_depth_guided_render_rejects_out_of_range_index():
    from core.depth_products import render_indices

    frames = [np.zeros((1, 1), np.uint8)] * 2
    with pytest.raises(ValueError):
        render_indices(np.array([[3]], np.uint16), frames)


def test_openfocus_b_merger_emits_its_normalized_depth():
    from core.multi_focus_fusion import MultiFocusFusion
    from core.render_context import store_rendered_focus
    from core.frame_storage import is_mapped_frame

    frames = _synthetic_thirds(64, 75)
    parameters = {'smoothing': 3, 'radius': 4, 'feather': 2}
    fusion = MultiFocusFusion(algorithm='openfocus_b', use_gpu=False,
        tile_enabled=False, exposure_match=False, base_frame='none',
        sort_mode='desc', fusion_parameters=parameters)
    retained = []
    fusion.fuse(frames, thread_count=1, focus_callback=lambda positions, scale: retained.append(
        store_rendered_focus(positions, scale, frames[0].shape[:2])))
    assert len(retained) == 1
    positions, valid_rect = retained[0]
    assert is_mapped_frame(positions)
    assert valid_rect == (0, 0, 75, 64)
    expected = compute_focus_index(frames[::-1], 'openfocus_b', parameters, thread_count=1)
    np.testing.assert_allclose(positions, expected, atol=1e-7, rtol=0)


@pytest.mark.parametrize('masked', [False, True])
def test_openfocus_b_tiled_fusion_publishes_the_whole_depth_once(masked):
    from core.multi_focus_fusion import MultiFocusFusion
    from core.fusion_masks import MaskRegion

    frames = _synthetic_thirds(48, 72)
    options = dict(algorithm='openfocus_b', use_gpu=False, exposure_match=False,
                   sort_mode='desc', fusion_parameters={'radius': 4, 'smoothing': 3, 'feather': 2})
    region = MaskRegion((6, 7, 11, 13), (1, 2), np.ones((13, 11), bool))
    results = []
    for tiled in (False, True):
        retained = []
        fusion = MultiFocusFusion(**options, tile_enabled=tiled, tile_threshold=16,
                                 tile_block_size=32, tile_overlap=8)
        fused = fusion.fuse(frames, thread_count=1, mask_regions=(region,) if masked else (),
                            focus_callback=lambda positions, scale: retained.append((positions, scale)))
        assert len(retained) == 1
        assert (fusion._tile_grid is not None) is tiled
        results.append((fused, retained[0]))

    (whole, (whole_depth, whole_scale)), (tiled, (tiled_depth, tiled_scale)) = results
    assert whole_scale == tiled_scale == (1 if masked else 65534)
    if masked:
        np.testing.assert_array_equal(tiled_depth[7:20, 6:17], 1)
    np.testing.assert_array_equal(tiled_depth, whole_depth)
    np.testing.assert_array_equal(tiled, whole)


@pytest.mark.parametrize('use_gpu', [False, True])
def test_openfocus_c_records_finest_detail_winners(use_gpu, monkeypatch):
    from fusion_methods.openfocus_bc import openfocus_c_impl
    if use_gpu:
        from fusion_methods import _openfocus_gpu
        if not _openfocus_gpu.gpu_available():
            pytest.skip('OpenCL GPU unavailable')
        monkeypatch.setattr(_openfocus_gpu, '_free_vram',
                            lambda device: (int(device.global_mem_size), int(device.global_mem_size)))

    shape = (41, 47)
    sharp = (np.indices(shape).sum(axis=0) % 2 * 240 + 8).astype(np.uint8)
    flat = np.full(shape, 128, np.uint8)
    maps, devices = [], []
    openfocus_c_impl([flat, sharp, sharp], blend_smoothing=0, thread_count=1, use_gpu=use_gpu,
                     focus_callback=lambda positions, scale: maps.append((positions, scale)),
                     device_callback=devices.append)
    assert len(maps) == 1
    positions, scale = maps[0]
    assert scale == 2
    np.testing.assert_array_equal(positions[1:-1, 1:-1], 1)
    np.testing.assert_array_equal(positions[[0, -1]], 0)
    if use_gpu:
        assert devices[0].startswith('OpenCL: ')


@pytest.mark.parametrize('method, mode', [('stackmffv2', None), ('stackmffv3', 'hard'),
                                         ('stackmffv3', 'soft')])
@pytest.mark.parametrize('tiled', [False, True])
def test_neural_fusion_retains_the_positions_used_to_mix_color(method, mode, tiled):
    pytest.importorskip('onnxruntime')
    from core.multi_focus_fusion import MultiFocusFusion
    from core.render_context import store_rendered_focus

    frames = [np.full((83, 91, 3), value, np.uint8) for value in (11, 87, 163)]
    fusion = MultiFocusFusion(algorithm=method, use_gpu=False, exposure_match=False,
        base_frame='none', tile_enabled=tiled, tile_block_size=64, tile_overlap=16,
        tile_threshold=32, fusion_parameters={'mode': mode} if mode else None)
    focus = []
    progress = []
    fused = fusion.fuse(frames, thread_count=1,
        progress_callback=lambda done, total: progress.append(total),
        focus_callback=lambda positions, scale: focus.append(
            store_rendered_focus(positions, scale, frames[0].shape[:2])[0]))
    assert len(focus) == 1
    assert (max(progress) > 1) is tiled
    reconstructed = np.rint(11 + 152 * focus[0])
    np.testing.assert_allclose(fused[..., 0], reconstructed, rtol=0,
                               atol=1 if mode == 'soft' else 0)


def test_render_focus_intersects_transparency_with_a_full_frame_roi():
    from core.render_context import store_rendered_focus
    from core.frame_storage import is_mapped_frame

    positions = np.arange(24, dtype=np.uint16).reshape(4, 6)
    region = ((7, 10, 4), np.dtype(np.uint8), 2, 6, 3, 9, 255)
    index, rectangle = store_rendered_focus(positions, 23, (7, 10),
        crop=(2, 3, 5, 4), transparent=region)
    assert is_mapped_frame(index)
    assert rectangle == (1, 0, 4, 3)
    expected = np.zeros((4, 5), dtype=np.float32)
    expected[:3, 1:] = positions[1:, :4] / np.float32(23)
    np.testing.assert_array_equal(index, expected)


@pytest.mark.parametrize("method", ["dct", "gfgfgf", "dtcwt", "openfocus_c"])
def test_streaming_depth_methods_skip_full_stack_materialization(monkeypatch, method):
    _skip_if_missing_dtcwt(method)
    from core import source_frames

    frames = _synthetic_thirds(64, 96)
    lazy = [source_frames.process_frame(frame.copy(), lambda img: img, shape=frame.shape)
            for frame in frames]
    monkeypatch.setattr(
        source_frames, "materialize_frames",
        lambda *a, **kw: pytest.fail(f"{method} materialized the whole stack"),
    )
    actual = compute_focus_index(lazy, method, thread_count=2)
    expected = compute_focus_index(frames, method, thread_count=1)
    np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("method", ["dct", "gfgfgf", "dtcwt"])
@pytest.mark.parametrize("first_16bit", [False, True])
def test_mixed_and_parallel_depth_match_serial_reference(method, first_16bit):
    _skip_if_missing_dtcwt(method)
    frames = _synthetic_thirds(65, 97)
    mixed = [frame.astype(np.uint16) * np.uint16(257) if ((i == 0) == first_16bit) else frame
             for i, frame in enumerate(frames)]
    serial = compute_focus_index(mixed, method, thread_count=1)
    parallel = compute_focus_index(mixed, method, thread_count=4)
    np.testing.assert_array_equal(parallel, serial)


def test_dct_low_contrast_depth_matches_padded_block_variance():
    from utils.image_utils import normalize_fuse_input

    rng = np.random.default_rng(145)
    h, w = 131, 103
    frames = [rng.integers(60535, 60660, (h, w, 3), dtype=np.uint16) for _ in range(3)]
    variances = []
    for image in normalize_fuse_input(frames)[0]:
        padded = cv2.copyMakeBorder(image, 0, 5, 0, 1, cv2.BORDER_REPLICATE)
        gray = cv2.cvtColor(padded, cv2.COLOR_BGR2GRAY)
        mean = cv2.resize(gray, (13, 17), interpolation=cv2.INTER_AREA)
        mean_square = cv2.resize(gray ** 2, (13, 17), interpolation=cv2.INTER_AREA)
        variances.append(mean_square - mean ** 2)
    winners = np.argmax(variances, axis=0).astype(np.float32) / np.float32(2)
    expected = winners.repeat(8, axis=0).repeat(8, axis=1)[:h, :w]

    actual = compute_focus_index(frames, "dct", kernel_size=1, thread_count=3)

    np.testing.assert_array_equal(actual, expected)


def test_gfg_depth_uses_fusions_dominant_channel_with_mixed_bit_depth():
    from fusion_methods.gfg_fgf import GfgDecision, gfg_focus_map

    rng = np.random.default_rng(116)
    image = np.zeros((132, 104, 3), np.uint8)
    image[..., 0] = rng.integers(160, 220, image.shape[:2], dtype=np.uint8)
    other = image.copy()
    other[..., 1] = rng.integers(0, 255, image.shape[:2], dtype=np.uint8)
    frames = [image.astype(np.uint16) * np.uint16(257), other]
    decision = GfgDecision()
    for index, source in enumerate((image, other)):
        decision.update(index, gfg_focus_map(source[..., 0] / np.float32(255), 7))

    actual = compute_focus_index(frames, "gfgfgf", kernel_size=7, thread_count=2)

    np.testing.assert_array_equal(actual, decision.idx)


def test_gfg_depth_reuses_fusions_downsampled_focus_decision(monkeypatch):
    from core import resource_policy
    from fusion_methods import gfg_fgf

    snapshot = resource_policy.ResourceSnapshot(available_ram=4 * 1024 ** 3, total_ram=8 * 1024 ** 3)
    monkeypatch.setattr(resource_policy, 'probe_memory', lambda: snapshot)
    monkeypatch.setattr(resource_policy, 'cpu_capacity', lambda snapshot, preference: 2)
    kernels = gfg_fgf._load_kernels()
    if kernels is None:
        pytest.skip('GFG fused kernels unavailable')
    monkeypatch.setattr(gfg_fgf, '_ROW_PARALLEL_PIXELS', 1)
    monkeypatch.setattr(gfg_fgf, '_HAS_XIMGPROC', False)
    original = kernels.fgf_upsample4_sobel_decision_rows
    decisions = []

    def capture(*args):
        original(*args)
        decisions.append(args[5])

    monkeypatch.setattr(kernels, 'fgf_upsample4_sobel_decision_rows', capture)
    frames = _synthetic_thirds(64, 96)
    gfg_fgf.gfgfgf_impl(frames, thread_count=2)
    assert decisions
    expected = decisions[-1] / np.float32(len(frames) - 1)
    decisions.clear()
    actual = compute_focus_index(frames, 'gfgfgf', thread_count=2)
    assert decisions
    np.testing.assert_array_equal(actual, expected)


def test_dtcwt_depth_preserves_near_tied_wavelet_energy():
    from fusion_methods.dtcwt import dtcwt
    from utils.image_utils import normalize_fuse_input

    rng = np.random.default_rng(27)
    h, w = 132, 104
    original = rng.integers(60000, 62000, (h, w, 3), dtype=np.uint16)
    other = original.copy()
    other[h // 2, w // 2, 1] += 1
    energies = []
    for source in normalize_fuse_input([original, other])[0]:
        gray = cv2.cvtColor(source, cv2.COLOR_BGR2GRAY) / np.float32(255)
        acc = np.zeros((h, w), np.float32)
        for highpass in dtcwt.Transform2d().forward(gray, nlevels=3).highpasses:
            power = np.sum(np.abs(highpass) ** 2, axis=2).astype(np.float32)
            acc += cv2.resize(power, (w, h), interpolation=cv2.INTER_LINEAR)
        energies.append(acc)

    actual = compute_focus_index([original, other], "dtcwt", {"N": 3}, thread_count=2)

    expected = energies[1] > energies[0]
    decisive = np.abs(energies[1] - energies[0]) > np.float32(1e-10)
    assert decisive.any() and expected[decisive].any()
    np.testing.assert_array_equal(actual[decisive], expected[decisive])
    np.testing.assert_array_equal(actual[:20, :], 0.0)


@pytest.mark.parametrize("method", ["dct", "gfgfgf", "dtcwt"])
def test_16bit_streaming_depth_stays_below_full_stack_conversion_memory(method):
    _skip_if_missing_dtcwt(method)
    import tracemalloc

    rng = np.random.default_rng(19)
    h, w, n = 128, 160, 16
    frames = [rng.integers(0, 65536, (h, w, 3), dtype=np.uint16) for _ in range(n)]
    full_float_stack_bytes = n * h * w * 3 * 4
    _ = compute_focus_index([f[:32, :32] for f in frames[:2]], method, thread_count=1)

    already_tracing = tracemalloc.is_tracing()
    if not already_tracing:
        tracemalloc.start()
    baseline = tracemalloc.get_traced_memory()[0]
    tracemalloc.reset_peak()
    try:
        compute_focus_index(frames, method, thread_count=1)
        peak = tracemalloc.get_traced_memory()[1] - baseline
    finally:
        if not already_tracing:
            tracemalloc.stop()
    assert peak < full_float_stack_bytes


@pytest.mark.parametrize("method", ["dct", "gfgfgf", "dtcwt"])
def test_depth_admission_is_stack_independent_for_streaming_methods(monkeypatch, method):
    from core import depth_map, resource_policy

    _skip_if_missing_dtcwt(method)
    recorded = []
    real_plan = resource_policy.plan_execution

    def observe(workload, **kwargs):
        recorded.append((workload.frames, workload.fixed_bytes, workload.per_worker_bytes))
        return real_plan(workload, **kwargs)

    monkeypatch.setattr(resource_policy, "plan_execution", observe)
    small = [np.zeros((32, 32, 3), np.uint16)] * 2
    large = [np.zeros((32, 32, 3), np.uint16)] * 100
    depth_map.compute_focus_index(small, method, thread_count=1)
    # Run only admission check for the 100-frame stack by short-circuiting runner.
    monkeypatch.setattr(depth_map, "resolve_runner", lambda _path: (lambda imgs, **_kw: np.zeros((32, 32), np.int32)))
    depth_map.compute_focus_index(large, method, thread_count=1)
    assert len(recorded) == 2
    assert recorded[0][1] == recorded[1][1]
    assert recorded[0][2] == recorded[1][2]


@pytest.mark.parametrize("runner_name", ["_measure_dct", "_measure_gfgfgf", "_measure_dtcwt"])
def test_parallel_depth_runners_cancel_promptly(runner_name):
    _skip_if_missing_dtcwt(runner_name)
    from core import depth_map

    frames = _synthetic_thirds(64, 80) * 4
    calls = 0

    def should_cancel():
        nonlocal calls
        calls += 1
        return calls >= 2

    runner = getattr(depth_map, runner_name)
    with pytest.raises(DepthMapCancelled):
        runner(frames, None, should_cancel, thread_count=4)


def test_depth_map_export_tab_cards_icons_and_compact_mesh_spinbox(qapp):
    from dialogs.depthmap import DepthMapDialog

    dlg = DepthMapDialog(None)
    try:
        dlg._side_controls.setCurrentIndex(2)
        qapp.processEvents()
        assert dlg._export_maps_card is not None
        assert dlg._export_mesh_card is not None
        assert dlg.mesh_size.maximumWidth() <= 140
        for btn_name in (
            "btn_save_color",
            "btn_save_raw",
            "btn_save_indices",
            "btn_save_render",
            "btn_save_contrast",
            "btn_save_physical",
            "btn_save_3d",
        ):
            btn = getattr(dlg, btn_name)
            assert not btn.icon().isNull(), f"{btn_name} should display an icon"
    finally:
        dlg.reject()
        qapp.processEvents()


def test_smooth_index_map_surface_options_and_nan_safety():
    m = np.full((48, 48), 0.5, np.float32)
    m[24, 24] = 1.0
    m[0, 0] = np.nan
    out = smooth_index_map(m, smoothing=50.0, despike=True)
    assert out.dtype == np.float32
    assert np.isnan(out[0, 0])
    assert abs(float(out[24, 24]) - 0.5) < 0.05
    valid = np.isfinite(out)
    assert float(out[valid].min()) >= 0.0 and float(out[valid].max()) <= 1.0


@pytest.mark.parametrize("nonfinite", [False, True])
def test_smooth_index_map_clip_matches_nonfinite_preserving_reference(monkeypatch, nonfinite):
    from core import _surface_smooth
    values = np.array([[-2.0, 0.25, 0.75, 2.0], [np.nan, 1.5, -1.5, 0.5]], dtype=np.float32)
    if nonfinite:
        values[0, 0], values[1, 3] = np.inf, -np.inf
    monkeypatch.setattr(_surface_smooth, "smooth_height_field", lambda *a, **k: values.copy())
    out = smooth_index_map(np.zeros((2, 4), dtype=np.float32), smoothing=1.0, despike=True)
    valid = np.isfinite(values)
    expected = values.copy()
    expected[valid] = np.clip(values[valid], 0.0, 1.0)
    assert np.array_equal(out, expected, equal_nan=True)


def test_estimate_focus_confidence_from_image_and_stack():
    from core._surface_smooth import estimate_focus_confidence

    img = np.zeros((64, 64, 3), dtype=np.uint8)
    checker = ((np.indices((32, 32)).sum(axis=0) % 2) * 220 + 20).astype(np.uint8)
    img[16:48, 16:48, :] = checker[:, :, None]

    conf_single = estimate_focus_confidence(img)
    assert conf_single.shape == (64, 64) and conf_single.dtype == np.float32
    assert float(conf_single[2:10, 2:10].mean()) < 0.15
    assert float(conf_single[24:40, 24:40].mean()) > 0.6

    conf_stack = estimate_focus_confidence([np.zeros_like(img), img])
    assert conf_stack.shape == (64, 64)
    assert float(conf_stack[2:10, 2:10].mean()) < 0.15
    assert float(conf_stack[24:40, 24:40].mean()) > 0.6
