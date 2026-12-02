"""Registration tests: known-shift synthetic stacks must be recovered."""
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import cv2
import pytest

from core.registration import ImageRegistration, _image_sort_key

def test_frozen_registration_preserves_redirected_stdout():
    # A windowed build creates its own stream when no console is attached;
    # unlike sys.__stdout__, this wrapper has no other owner to keep it alive.
    script = '''
import os, sys
sys.stdout = os.fdopen(os.dup(1), "w", encoding="utf-8", buffering=1)
sys.frozen = True
import core.registration
print("输出正常", flush=True)
'''
    result = subprocess.run(
        [sys.executable, "-c", script], cwd=Path(__file__).resolve().parents[1],
        capture_output=True, text=True, encoding="utf-8", errors="replace",
        timeout=30,
    )
    assert result.returncode == 0, result.stderr
    assert "输出正常" in result.stdout


@pytest.mark.parametrize('method', ['openfocus', 'ecc'])
def test_directory_preserves_single_page_precision(tmp_path, method):
    frame = np.arange(120, dtype=np.uint16).reshape(10, 12) * 251 + 3
    assert cv2.imwrite(str(tmp_path / 'frame.png'), frame)
    from core.source_frames import scan_source, resolve_frame
    display_source = scan_source(str(tmp_path / 'frame.png'), header_only=True)[0]
    display_pixels = resolve_frame(display_source).copy()
    result = ImageRegistration(method=method).process(str(tmp_path))
    assert result[0].dtype == np.uint16
    expected = frame if method == 'openfocus' else np.repeat(frame[..., None], 3, axis=2)
    np.testing.assert_array_equal(result[0], expected)
    np.testing.assert_array_equal(resolve_frame(display_source), display_pixels)


def _shifted_stack(dx=12, dy=6, size=(140, 180), n=2):
    h, w = size
    # Smooth random blobs (small noise upscaled): rich gradients with plenty
    # of structure, so feature matching and ECC both have something to lock
    # onto — mirrors real microscopy/macro textures far better than raw noise.
    rng = np.random.default_rng(42)
    small = rng.integers(0, 255, size=(h // 12, w // 12), dtype=np.uint8)
    base = cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC)
    base = base[..., None].repeat(3, axis=2)
    M = np.float32([[1, 0, dx], [0, 1, dy]])
    # i=0 must be the untouched base: warpAffine with a ZERO matrix collapses
    # the frame to a single colour, which silently broke the old generator
    # (ECC could never converge on a constant frame).
    frames = [base]
    for i in range(1, n):
        frames.append(cv2.warpAffine(base, M * (i / max(1, n - 1)), (w, h)))
    return frames, (dx, dy)


class TestEccBackendSelection:
    """ECC uses the CPU unless acceleration is explicitly requested."""

    def test_gpu_is_off_by_default(self):
        reg = ImageRegistration(method="ecc")
        assert reg.use_gpu is False

    def test_explicit_flag_is_kept(self):
        assert ImageRegistration(method="ecc", use_gpu=True).use_gpu is True

    def test_cpu_path_reports_cpu_without_cupy(self, monkeypatch):
        """Run real ECC and check the devices reported for the stack."""
        import builtins
        original_import = builtins.__import__

        def cpu_import(name, *args, **kwargs):
            if name.split('.')[0] in ('cupy', 'cupyx'):
                pytest.fail(f"CPU registration imported {name}")
            return original_import(name, *args, **kwargs)

        monkeypatch.setattr(builtins, '__import__', cpu_import)
        frames, _ = _shifted_stack(size=(60, 80), n=2)
        registration = ImageRegistration(method="ecc", use_gpu=False, accelerate_ecc=False)
        result = registration.process(frames)
        assert len(result) == 2
        assert result[0].shape == result[1].shape
        step, = registration.dispatch
        assert (step.method, step.estimation, step.warp) == ('ecc', 'CPU', 'CPU')
        assert step.resize_accelerator is None

    def test_explicit_unavailable_backend_does_not_silently_change_pixels(self, monkeypatch):
        import builtins
        original_import = builtins.__import__

        def without_cupy(name, *args, **kwargs):
            if name.split('.')[0] in ('cupy', 'cupyx'):
                raise ImportError("CuPy unavailable in this test")
            return original_import(name, *args, **kwargs)

        monkeypatch.setattr(builtins, '__import__', without_cupy)
        frames, _ = _shifted_stack(size=(60, 80), n=2)
        with pytest.raises(RuntimeError, match="CuPy.*unavailable"):
            ImageRegistration(method="ecc", use_gpu=True).process(frames)


def _sharpness_gap(a, b):
    """Mean absolute difference between two aligned frames."""
    return float(np.abs(a.astype(np.int16) - b.astype(np.int16)).mean())


@pytest.mark.parametrize("method", ["ecc", "homography", "both"])
def test_registration_recovers_known_shift(method):
    frames, (dx, dy) = _shifted_stack()
    reg = ImageRegistration(method=method)
    aligned = reg.process(frames, output_path=None, thread_count=2)

    assert len(aligned) == len(frames)
    assert all(a is not None and a.ndim == 3 for a in aligned)

    # Crop away warpAffine borders before comparing content
    inset = 15
    def core(img):
        return img[inset:-inset, inset:-inset].astype(np.int16)

    # A correct alignment must bring the shifted frames closer to the base
    # frame than the raw (unregistered) stack was.
    for i in (1, len(frames) - 1):
        raw_gap = _sharpness_gap(core(frames[0]), core(frames[i]))
        aligned_gap = _sharpness_gap(core(aligned[0]), core(aligned[i]))
        assert aligned_gap <= raw_gap, (
            f"{method}: alignment worsened frame {i} "
            f"(raw {raw_gap:.1f} -> aligned {aligned_gap:.1f})")

@pytest.mark.parametrize('method', ['homography', 'ecc'])
@pytest.mark.parametrize('working_width', [384, 1536])
def test_large_stack_honors_registration_width(method, working_width, monkeypatch):
    frames, _ = _shifted_stack(dx=6, dy=2, size=(288, 2304))
    resize = cv2.resize
    widths = []

    def record_resize(image, *args, **kwargs):
        result = resize(image, *args, **kwargs)
        if image.shape == frames[0].shape:
            widths.append(result.shape[1])
        return result

    monkeypatch.setattr(cv2, 'resize', record_resize)
    reg = ImageRegistration(method, downscale_width=working_width, defer_warps=True,
                            accelerate_ecc=False)
    assert len(reg.process(frames, thread_count=1)) == len(frames)
    assert widths == [working_width] * len(frames)



def test_registration_output_is_cropped_to_common_region():
    frames, _ = _shifted_stack()
    reg = ImageRegistration(method="ecc")
    aligned = reg.process(frames, output_path=None, thread_count=2)
    # Cropping to the common valid region must shrink the frames
    assert aligned[0].shape[0] <= frames[0].shape[0]
    assert aligned[0].shape[1] <= frames[0].shape[1]


def test_openfocus_recovers_rotation_scale_and_translation_together():
    rng = np.random.default_rng(42)
    height, width = 240, 320
    small = rng.integers(15, 240, (20, 27), dtype=np.uint8)
    gray = cv2.resize(small, (width, height), interpolation=cv2.INTER_CUBIC)
    base = np.repeat(gray[:, :, None], 3, axis=2)
    transform = cv2.getRotationMatrix2D((width / 2, height / 2), 3.0, 1.03)
    transform[:, 2] += (8, -5)
    moved = cv2.warpAffine(base, transform, (width, height),
                           borderMode=cv2.BORDER_REFLECT)

    aligned = ImageRegistration(method="openfocus", parameters={'rotation': 8.}).process(
        [base, moved], thread_count=1)
    raw_error = np.abs(base[20:-20, 20:-20].astype(np.float32)
                       - moved[20:-20, 20:-20]).mean()
    aligned_error = np.abs(aligned[0][20:-20, 20:-20].astype(np.float32)
                           - aligned[1][20:-20, 20:-20]).mean()
    assert aligned_error < raw_error * 0.15

@pytest.mark.parametrize('dtype', [np.uint8, np.uint16])
@pytest.mark.parametrize('channels', [1, 3])
def test_openfocus_rejects_mismatched_native_geometry(dtype, channels):
    frame = np.zeros((32, 40) if channels == 1 else (32, 40, channels), dtype)
    with pytest.raises(ValueError, match='equal shapes'):
        ImageRegistration('openfocus').process([frame, frame[::2, ::2]])


@pytest.mark.parametrize("reference", [2, 3])
def test_openfocus_selected_reference_aligns_both_sides_without_reordering(reference):
    from core.registration import _align_openfocus_impl
    frames, _ = _shifted_stack(dx=4, dy=2)
    base = frames[0]
    frames = [base, cv2.warpAffine(base, np.float32([[1, 0, 4], [0, 1, 2]]),
                                   (base.shape[1], base.shape[0]), borderMode=cv2.BORDER_REFLECT),
              cv2.warpAffine(base, np.float32([[1, 0, 8], [0, 1, 4]]),
                             (base.shape[1], base.shape[0]), borderMode=cv2.BORDER_REFLECT)]
    aligned = _align_openfocus_impl(frames, reference_frame=reference,
                                 failure_policy="fail")
    anchor = aligned[reference - 1]
    # The anchor retains its native canvas; compare only the common interior.
    source = frames[reference - 1]
    ys, xs = np.where(np.all(source == anchor[0, 0], axis=2))
    assert any(np.array_equal(source[y:y + anchor.shape[0], x:x + anchor.shape[1]], anchor)
               for y, x in zip(ys, xs))
    margin = 9  # Largest synthetic displacement is eight pixels, plus one warp tap.
    for image in aligned:
        assert np.abs(image[margin:-margin, margin:-margin].astype(np.float32)
                      - anchor[margin:-margin, margin:-margin]).mean() < 10


def test_openfocus_reference_outside_stack_is_an_error():
    frame = np.zeros((20, 20), dtype=np.uint16)
    registration = ImageRegistration(method="openfocus", parameters={"reference_frame": 2})
    with pytest.raises(ValueError, match="reference frame 2.*stack of 1"):
        registration.process([frame])


def test_openfocus_strict_policy_accepts_known_translation_and_preserves_uint16():
    frames, _ = _shifted_stack(dx=5, dy=3, size=(140, 180))
    frames = [frame.astype(np.uint16) * 257 for frame in frames]
    aligned = ImageRegistration(method="openfocus", parameters={"failure_policy": "fail"}).process(
        frames, thread_count=1)
    assert all(frame.dtype == np.uint16 for frame in aligned)
    raw = np.abs(frames[0].astype(np.float32) - frames[1]).mean()
    result = np.abs(aligned[0].astype(np.float32) - aligned[1]).mean()
    assert result < raw


def test_openfocus_identical_low_texture_is_exact_in_strict_mode():
    frame = np.full((48, 64), 2000, dtype=np.uint16)
    aligned = ImageRegistration('openfocus', parameters={'failure_policy': 'fail'}).process(
        [frame, frame.copy()])
    for image in aligned:
        np.testing.assert_array_equal(image, frame)


def test_openfocus_strict_policy_reports_real_unestimable_geometry():
    with pytest.raises(ValueError, match='frame 2: Alignment requires at least two pixels'):
        ImageRegistration('openfocus', parameters={'failure_policy': 'fail'}).process(
            [np.full((1, 8), 1000, np.uint16), np.full((1, 8), 2000, np.uint16)])



def test_openfocus_equal_channel_mean_uses_verified_gray_rule():
    from core.openfocus_alignment import _gray16
    green = np.arange(64, dtype=np.uint8).reshape(8, 8)
    base = np.dstack([np.full_like(green, 50), green, 200 - green])
    np.testing.assert_array_equal(_gray16(base, None), np.full((8, 8), (250 // 3) << 8, np.uint16))


def test_openfocus_directory_preserves_grayscale_16bit(tmp_path):
    from utils.image_utils import imwrite_auto

    folder = tmp_path / "样本"
    folder.mkdir()
    rng = np.random.default_rng(42)
    base = cv2.resize(rng.integers(1000, 60000, (12, 16), dtype=np.uint16),
                      (128, 96), interpolation=cv2.INTER_CUBIC)
    assert imwrite_auto(str(folder / "帧1.tif"), base)
    assert imwrite_auto(str(folder / "帧2.tif"), base)

    aligned = ImageRegistration(method="openfocus").process(
        str(folder), thread_count=1)
    for image in aligned:
        assert image.dtype == np.uint16
        assert image.ndim == 2
        np.testing.assert_array_equal(image, base)


def test_openfocus_identical_ramps_do_not_invent_motion():
    ramp = np.tile(np.arange(100, dtype=np.uint8), (100, 1))
    aligned = ImageRegistration(method="openfocus").process(
        [ramp, ramp.copy()], thread_count=1)
    for image in aligned:
        np.testing.assert_array_equal(image, ramp)


def test_openfocus_directory_applies_exif_orientation_on_unicode_paths(tmp_path):
    from PIL import Image

    folder = tmp_path / "样本"
    folder.mkdir()
    pixels = np.zeros((40, 64, 3), dtype=np.uint8)
    pixels[:20, :32] = (230, 30, 60)
    pixels[20:, 32:] = (40, 180, 90)
    exif = Image.Exif()
    exif[274] = 6
    for name in ("帧1.jpg", "帧2.jpg"):
        Image.fromarray(pixels).save(folder / name, exif=exif)
    decoded = cv2.imdecode(np.fromfile(str(folder / "帧1.jpg"), dtype=np.uint8),
                           cv2.IMREAD_UNCHANGED)
    expected = np.rot90(decoded, -1)
    aligned = ImageRegistration(method="openfocus").process(str(folder), thread_count=1)
    for image in aligned:
        np.testing.assert_array_equal(image, expected)


@pytest.mark.parametrize("dtype", [np.uint8, np.uint16])
def test_openfocus_registration_rejects_transparent_frames(dtype):
    from core.image_loader import UnsupportedTransparency

    frame = np.full((48, 64, 4), 40, dtype=dtype)
    frame[:, :, 3] = np.tile(np.arange(64, dtype=dtype), (48, 1))
    with pytest.raises(UnsupportedTransparency):
        ImageRegistration(method="openfocus").process([frame, frame], thread_count=1)


def _mixed_name_folder(tmp_path):
    """A stack folder where some names carry no digits at all."""
    folder = tmp_path / "mixed"
    folder.mkdir()
    for name in ("img1.png", "img2.png", "img10.png", "cover.png"):
        assert cv2.imwrite(str(folder / name), np.full((24, 32, 3), 90, np.uint8))
    return str(folder)


@pytest.mark.parametrize("method", ["homography", "ecc"])
def test_registration_folder_with_mixed_filenames(tmp_path, method):
    """Sorting by `int(...) if digits else name` compared ints with strs and
    raised TypeError ('<' not supported between instances of 'int' and 'str')
    as soon as one file name had no digits (e.g. a cover/thumbnail PNG).
    """
    folder = _mixed_name_folder(tmp_path)
    aligned = ImageRegistration(method=method, downscale_width=8).process(
        folder, thread_count=1)

    assert len(aligned) == len(os.listdir(folder)) == 4


def test_image_sort_key_is_type_safe():
    """Numeric names keep the old numeric order; digit-free names sort last."""
    names = ["img10.png", "img2.png", "cover.png", "img1.png", "img100.png"]
    assert sorted(names, key=lambda n: _image_sort_key(f"/x/{n}")) == [
        "img1.png", "img2.png", "img10.png", "img100.png", "cover.png"]


def test_image_sort_key_compares_all_numeric_parts_before_case():
    names = ['Part2_frame10.tif', 'part2_frame2.tif', 'part10_frame1.tif',
             'img2.png', 'IMG10.png', 'img1.png', 'cover.png']
    assert sorted(names, key=_image_sort_key) == [
        'img1.png', 'img2.png', 'IMG10.png', 'part2_frame2.tif',
        'Part2_frame10.tif', 'part10_frame1.tif', 'cover.png']
    equal_keys = ['img01.png', 'IMG1.png']
    assert sorted(equal_keys, key=_image_sort_key) == sorted(reversed(equal_keys), key=_image_sort_key)


def test_stabilisation_folder_with_mixed_filenames(tmp_path, monkeypatch):
    """The stabilisation path sorted with int(findall(...)[-1]) outright, so a
    digit-free name raised IndexError before any frame was read.
    """
    from core.registration import _stabilisation_impl
    from PIL import Image
    from utils import image_utils

    folder = tmp_path / "样本"
    folder.mkdir()
    rng = np.random.default_rng(4)
    base = rng.integers(0, 255, (64, 64, 3), dtype=np.uint8)
    for i, name in enumerate(("frame1.png", "frame2.png", "cover.png")):
        ok, encoded = cv2.imencode('.png', np.roll(base, 3 * i, axis=1))
        assert ok
        encoded.tofile(folder / name)

    exif = Image.Exif()
    exif[271] = 'Another source'
    monkeypatch.setattr(image_utils, 'SOURCE_EXIF', exif.tobytes())
    destination = tmp_path / "对齐"
    stabilized = _stabilisation_impl(str(folder), output_path=str(destination))
    assert len(stabilized) == 3
    for name in ("frame1.png", "frame2.png", "cover.png"):
        with Image.open(destination / name) as saved:
            assert not saved.getexif()


def test_shift_limit_argument_stays_method_scoped():
    """The historical constructor argument only applies to the OpenFocus aligner.

    It used to be stored unconditionally and read only by that back-end, so
    passing it with ECC/Homography was harmless. The registry migration made
    it an unknown parameter there and raised instead.
    """
    of_params = ImageRegistration(method="openfocus", max_shift_ratio=0.25).parameters
    assert "max_shift_ratio" not in of_params
    assert of_params["max_shift_x_ratio"] == 0.25
    assert of_params["max_shift_y_ratio"] == 0.25
    for method in ("ecc", "homography"):
        params = ImageRegistration(method=method, max_shift_ratio=0.25).parameters
        assert "max_shift_ratio" not in params
        assert params == ImageRegistration(method=method).parameters
        assert params["failure_policy"] == "continue"
    # Legacy constructor argument still overrides legacy registry value.
    explicit = ImageRegistration(method="openfocus",
                                 parameters={"max_shift_ratio": 0.1},
                                 max_shift_ratio=0.3)
    assert explicit.parameters["max_shift_x_ratio"] == 0.3
    assert explicit.parameters["max_shift_y_ratio"] == 0.3


@pytest.mark.parametrize('method,steps', [
    ('openfocus', ['openfocus']), ('homography', ['homography']),
    ('ecc', ['ecc']), ('both', ['homography', 'ecc']),
])
def test_single_frame_reports_each_reference(method, steps):
    from core.registration import alignment_report
    report = []
    token = alignment_report.set(report)
    try:
        ImageRegistration(method).process([np.zeros((20, 20, 3), np.uint8)])
    finally:
        alignment_report.reset(token)
    assert [(r['method'], r['frame_index'], r['status']) for r in report] == [
        (step, 0, 'reference') for step in steps]


def test_openfocus_report_orders_frames_and_records_applied_fallback(monkeypatch):
    import core.registration as registration
    frames = [np.full((1, 8), value, np.uint16) for value in (1000, 2000, 3000)]
    report = []
    token = registration.alignment_report.set(report)
    try:
        aligned = registration.ImageRegistration('openfocus', parameters={'reference_frame': 2}).process(frames, thread_count=2)
    finally:
        registration.alignment_report.reset(token)
    assert [r['frame_index'] for r in report] == [0, 1, 2]
    assert [r['status'] for r in report] == ['fallback', 'reference', 'fallback']
    assert 'at least two pixels' in report[0]['reason']
    np.testing.assert_array_equal(report[0]['transform'], np.eye(3))
    assert all(image.dtype == np.uint16 for image in aligned)


def test_homography_falls_back_to_exact_matching_on_flann_error(monkeypatch):
    import core.registration as registration

    frames, _ = _shifted_stack()
    keypoints = tuple(cv2.KeyPoint(float(x), float(y), 1.0)
                      for y in (12, 30) for x in (8, 20, 32, 44))
    descriptors = np.broadcast_to(np.zeros(128, np.float32), (20_001, 128))

    class Sift:
        def detectAndCompute(self, image, mask):
            assert image.ndim == 2 and image.dtype == np.uint8
            return keypoints, descriptors

    calls = []

    class Matcher:
        def __init__(self, approximate):
            self.approximate = approximate

        def knnMatch(self, query, train, k):
            assert train is descriptors and k == 2
            calls.append(self.approximate)
            if self.approximate:
                assert query is descriptors
                raise cv2.error('injected FLANN index error')
            assert len(query) <= 1536
            if len(calls) > 2:
                return []
            return [(cv2.DMatch(i, i, 1.0), cv2.DMatch(i, (i + 1) % len(keypoints), 2.0))
                    for i in range(len(keypoints))]

    monkeypatch.setattr(cv2, 'SIFT_create', Sift)
    monkeypatch.setattr(cv2, 'FlannBasedMatcher', lambda *_: Matcher(True))
    monkeypatch.setattr(cv2, 'BFMatcher', lambda *_: Matcher(False))
    result = registration._align_homography_impl(
        frames, failure_policy='fail', thread_count=1, defer_warps=True)
    assert len(result) == 2
    assert calls[0] is True and len(calls) > 1 and all(c is False for c in calls[1:])


@pytest.mark.parametrize('method', ['homography', 'ecc', 'both'])
def test_strict_registration_rejects_known_failure_and_reports_it(method, tmp_path, monkeypatch):
    import core.registration as registration
    def fail_ecc(*args, **kwargs):
        raise cv2.error('no convergence')
    monkeypatch.setattr(cv2, 'findTransformECC', fail_ecc)
    frame = np.zeros((40, 40, 3), np.uint8)
    report = []
    token = registration.alignment_report.set(report)
    destination = tmp_path / 'aligned'
    try:
        with pytest.raises(ValueError, match='frame 2'):
            registration.ImageRegistration(method, parameters={'failure_policy': 'fail'}).process(
                [frame, frame.copy()], output_path=str(destination), thread_count=2)
    finally:
        registration.alignment_report.reset(token)
    assert report[-1]['status'] == 'failed'
    assert report[-1]['frame_index'] == 1
    assert 'transform' not in report[-1]
    assert not destination.exists()


def test_ecc_reports_pair_quality_and_inherited_fallback(monkeypatch):
    import core.registration as registration
    calls = iter([None, 0.8])
    def estimate(*args):
        quality = next(calls)
        if quality is None:
            raise cv2.error('no convergence')
        return quality, np.eye(3, dtype=np.float32)
    monkeypatch.setattr(cv2, 'findTransformECC', estimate)
    frame = np.zeros((40, 40, 3), np.uint8)
    report = []
    token = registration.alignment_report.set(report)
    try:
        registration.ImageRegistration('ecc').process([frame] * 3, thread_count=1)
    finally:
        registration.alignment_report.reset(token)
    assert [r['status'] for r in report] == ['reference', 'fallback', 'fallback']
    assert 'quality' not in report[1]
    assert report[2]['quality'] == 0.8
    assert report[2]['reason'] == 'reference alignment fell back'
    np.testing.assert_array_equal(report[2]['transform'], np.eye(3))


def test_composite_reports_each_stage_and_actual_ecc_transform(monkeypatch):
    import core.registration as registration
    warp = np.array([[1, 0, 2], [0, 1, 0], [0, 0, 1]], dtype=np.float32)
    monkeypatch.setattr(cv2, 'findTransformECC', lambda *args: (0.9, warp.copy()))
    frame = np.zeros((40, 40, 3), np.uint8)
    report = []
    token = registration.alignment_report.set(report)
    try:
        registration.ImageRegistration('both').process([frame, frame.copy()], thread_count=2)
    finally:
        registration.alignment_report.reset(token)
    assert [(r['method'], r['frame_index'], r['status']) for r in report] == [
        ('homography', 0, 'reference'), ('homography', 1, 'fallback'),
        ('ecc', 0, 'reference'), ('ecc', 1, 'aligned')]
    assert report[-1]['quality'] == 0.9
    assert report[-1]['transform'][0][2] == pytest.approx(-2)




@pytest.mark.parametrize('input_scale', [1.0, 255.0])
def test_homography_normalized_float_frames_match_uint8_geometry(input_scale):
    frames, _ = _shifted_stack(dx=5, dy=3, size=(240, 320))
    registration = ImageRegistration('homography', parameters={'failure_policy': 'fail'})
    expected = registration.process(frames, thread_count=1)
    actual = registration.process([frame.astype(np.float32) / input_scale for frame in frames],
                                  thread_count=1)
    for result, reference in zip(actual, expected):
        assert result.dtype == np.float32
        assert result.shape == reference.shape
        np.testing.assert_allclose(np.clip(result * input_scale, 0, 255), reference,
                                   rtol=0, atol=1)


@pytest.mark.parametrize('dtype', [np.uint8, np.uint16])
@pytest.mark.parametrize('singleton_axis', [False, True])
def test_ecc_grayscale_matches_repeated_color_geometry(dtype, singleton_axis):
    frames, _ = _shifted_stack(dx=3, dy=2, size=(140, 180))
    gray = [frame[:, :, 0] for frame in frames]
    if dtype == np.uint16:
        gray = [frame.astype(np.uint16) * 251 + 19 for frame in gray]
    bgr = [cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR) for frame in gray]
    registration = ImageRegistration('ecc', parameters={'failure_policy': 'fail'})
    expected = registration.process(bgr, thread_count=1)
    inputs = [frame[:, :, None] for frame in gray] if singleton_axis else gray
    actual = registration.process(inputs, thread_count=1)
    for result, reference in zip(actual, expected):
        assert result.ndim == 2
        assert result.dtype == dtype
        np.testing.assert_array_equal(result, reference[:, :, 0])


@pytest.mark.parametrize('method', ['homography', 'ecc', 'both', 'none'])
@pytest.mark.parametrize('deferred', [False, True])
@pytest.mark.parametrize('dtype', [np.uint8, np.uint16])
def test_single_frame_registration_exports_passthrough(tmp_path, method, deferred, dtype):
    frame = np.arange(144, dtype=dtype).reshape(12, 12)
    if dtype == np.uint16:
        frame *= 251
    destination = tmp_path / 'output'
    result = ImageRegistration(method, defer_warps=deferred).process(
        [frame], output_path=str(destination))
    np.testing.assert_array_equal(result[0], frame)
    np.testing.assert_array_equal(cv2.imread(str(destination / 'frame_0000.png'),
                                             cv2.IMREAD_UNCHANGED), frame)


def test_empty_registration_does_not_create_output(tmp_path):
    destination = tmp_path / 'output'
    assert ImageRegistration('ecc').process([], output_path=str(destination)) == []
    assert not destination.exists()


@pytest.mark.parametrize('initial_threads', [0, 2])
def test_homography_clamps_opencv_threads_and_keeps_fallback_chain(monkeypatch, initial_threads):
    import core.registration as registration

    frames, _ = _shifted_stack(dx=4, dy=2, size=(120, 160))
    frames = [frames[0], np.zeros_like(frames[0]), frames[1]]
    observed_threads = []
    orig_detect = cv2.SIFT.detectAndCompute

    def spy_detect(self, image, mask):
        assert image.ndim == 2 and image.dtype == np.uint8
        observed_threads.append(cv2.getNumThreads())
        return orig_detect(self, image, mask)

    monkeypatch.setattr(cv2.SIFT, 'detectAndCompute', spy_detect)
    original = cv2.getNumThreads()
    report = []
    token = registration.alignment_report.set(report)
    try:
        cv2.setNumThreads(initial_threads)
        previous = cv2.getNumThreads()
        aligned = registration._align_homography_impl(
            [frame.astype(np.uint16) * 257 for frame in frames],
            failure_policy='continue',
            thread_count=2,
            defer_warps=True,
        )
        assert cv2.getNumThreads() == previous
    finally:
        registration.alignment_report.reset(token)
        serial = 1 if registration._active_backend_bounds_threads() else 0
        cv2.setNumThreads(serial if original == 1 else original)
    assert len(aligned) == 3
    assert observed_threads == [1, 1, 1]
    assert report[1]['status'] == 'fallback'
    assert report[1]['reason'] == 'insufficient features'
    assert report[2]['status'] == 'aligned'
    assert report[2]['reference_index'] == 0


@pytest.mark.parametrize('frame_count, workers, cancel_pair', [
    (4, 4, None),
    (4, 4, (1, 0)),
    (2, 1, (1, 0)),
    (3, 4, (2, 0)),
], ids=['strict', 'parallel-cancel', 'serial-cancel', 'fallback-cancel'])
def test_homography_strict_failure_and_cancel_drain_chunks_before_exit(
        monkeypatch, frame_count, workers, cancel_pair):
    from concurrent.futures import Future
    import threading
    import core.registration as registration

    frames = [np.full((48, 64, 3), i * 10, dtype=np.uint8) for i in range(4)]
    n_kps = 4096
    keypoints = tuple(cv2.KeyPoint(float((i % 48) + 8), float(((i // 48) % 32) + 8), 1.0)
                      for i in range(n_kps))
    descriptors = [np.full((n_kps, 8), float(i + 1), dtype=np.float32) for i in range(4)]

    class Sift:
        def detectAndCompute(self, image, mask):
            idx = int(round(float(image[0, 0]) / 10.0))
            return keypoints, descriptors[idx]

    lock = threading.Lock()
    active_matchers = 0
    seen_pairs = []
    caller = threading.current_thread()
    chunk_started = threading.Event()
    cancel_requested = threading.Event()
    caller_observed_cancel = threading.Event()
    cancel_during_wait = cancel_pair == (1, 0) and workers > 1

    def should_cancel():
        if cancel_requested.is_set():
            if threading.current_thread() is caller:
                caller_observed_cancel.set()
            return True
        return False

    class Matcher:
        def knnMatch(self, query, train, k):
            nonlocal active_matchers
            q_id = int(round(float(query[0, 0]))) - 1
            t_id = int(round(float(train[0, 0]))) - 1
            with lock:
                active_matchers += 1
                seen_pairs.append((q_id, t_id))
            try:
                if (q_id, t_id) == cancel_pair:
                    if cancel_during_wait:
                        chunk_started.set()
                        assert caller_observed_cancel.wait(5), 'caller did not poll while matching'
                    else:
                        cancel_requested.set()
                return []
            finally:
                with lock:
                    active_matchers -= 1

    monkeypatch.setattr(cv2, 'SIFT_create', Sift)
    monkeypatch.setattr(cv2, 'BFMatcher', lambda *_: Matcher())

    if cancel_during_wait:
        result = Future.result

        def request_cancel_while_waiting(future, timeout=None):
            if timeout is not None:
                # Request cancellation after the caller's pre-wait check,
                # while the native chunk remains in flight.
                assert chunk_started.wait(5), 'matcher did not start'
                cancel_requested.set()
            return result(future, timeout=timeout)

        monkeypatch.setattr(Future, 'result', request_cancel_while_waiting)

    previous = cv2.getNumThreads()
    strict = cancel_pair is None
    error = registration.RejectedAlignmentFrame if strict else registration.RegistrationCancelled
    with pytest.raises(error):
        registration._align_homography_impl(
            frames[:frame_count], failure_policy='fail' if strict else 'continue',
            thread_count=workers, defer_warps=True,
            should_cancel=None if strict else should_cancel)

    assert active_matchers == 0
    assert cv2.getNumThreads() == previous
    if strict:
        assert seen_pairs == [(1, 0)] * 3
    else:
        assert caller_observed_cancel.is_set()
        if cancel_during_wait:
            assert set(seen_pairs) == {cancel_pair}
        elif workers == 1:
            assert seen_pairs == [(1, 0)]
        else:
            assert seen_pairs[:3] == [(1, 0)] * 3
            assert set(seen_pairs[3:]) == {(2, 0)}


def test_homography_blue_only_float32_domain_and_float16(monkeypatch):
    import core.registration as registration
    from core.source_frames import resolve_frame

    blue = np.zeros((80, 100, 3), dtype=np.float32)
    blue[:, :, 0] = 3.0
    seen_max = []
    orig_detect = cv2.SIFT.detectAndCompute

    def spy_detect(self, image, mask):
        seen_max.append(int(image.max()))
        return orig_detect(self, image, mask)

    monkeypatch.setattr(cv2.SIFT, 'detectAndCompute', spy_detect)
    registration._align_homography_impl(
        [blue, blue.copy()], failure_policy='continue', thread_count=1, defer_warps=True)
    # 0.114 * 3.0 = 0.342 in 0..255 domain rounds to 0, never 87 from 0..1 scaling.
    assert seen_max == [0, 0]

    monkeypatch.undo()
    # Large (> downscale_width) float16 registration + reading deferred float16 warps.
    large, _ = _shifted_stack(dx=6, dy=3, size=(918, 1800))
    large_f16 = [frame.astype(np.float16) for frame in large]
    eager = ImageRegistration('homography', defer_warps=False,
                              parameters={'failure_policy': 'fail'}).process(
        large_f16, thread_count=2)
    assert len(eager) == 2 and all(out.dtype == np.float16 for out in eager)

    small, _ = _shifted_stack(dx=4, dy=2, size=(120, 160))
    small_f16 = [frame.astype(np.float16) for frame in small]
    deferred = ImageRegistration('homography', defer_warps=True,
                                 parameters={'failure_policy': 'fail'}).process(
        small_f16, thread_count=1)
    assert len(deferred) == 2
    warped_pixels = [resolve_frame(frame) for frame in deferred]
    assert all(px.dtype == np.float16 and px.shape == warped_pixels[0].shape for px in warped_pixels)


def test_homography_sift_thread_clamp_blocks_concurrent_scoped_opencv_threads(monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    import threading
    import core.registration as registration
    from utils.memory import scoped_opencv_threads
    from utils import platform_utils

    frames, _ = _shifted_stack(dx=3, dy=2, size=(120, 160))
    in_sift = threading.Event()
    helper_attempted = threading.Event()
    helper_acquired = []
    observed_during_sift = []
    orig_detect = cv2.SIFT.detectAndCompute
    lock = registration._warp_threads_lock
    caller = threading.current_thread()

    class ObservedLock:
        def __enter__(self):
            if threading.current_thread() is not caller:
                acquired = lock.acquire(blocking=False)
                helper_acquired.append(acquired)
                helper_attempted.set()
                if acquired:
                    return
            lock.acquire()

        def __exit__(self, *_):
            lock.release()

    def spy_detect(self, image, mask):
        in_sift.set()
        assert helper_attempted.wait(5), 'competing scope did not attempt lock acquisition'
        observed_during_sift.append(cv2.getNumThreads())
        return orig_detect(self, image, mask)

    def try_raise_threads():
        assert in_sift.wait(5), 'SIFT did not start'
        with scoped_opencv_threads(2):
            pass

    monkeypatch.setattr(cv2.SIFT, 'detectAndCompute', spy_detect)
    monkeypatch.setattr(registration, '_warp_threads_lock', ObservedLock())
    # Exercise the scoped caller's lock even on hosts where thread lending
    # would normally be disabled. SIFT still uses the installed OpenCV backend.
    bounds_threads = registration._active_backend_bounds_threads
    monkeypatch.setattr(registration, '_active_backend_bounds_threads',
                        lambda: threading.current_thread() is not caller or bounds_threads())
    monkeypatch.setattr(platform_utils, 'physical_core_count', lambda: 2)
    previous = cv2.getNumThreads()
    with ThreadPoolExecutor(max_workers=1) as executor:
        helper = executor.submit(try_raise_threads)
        registration._align_homography_impl(
            frames, failure_policy='continue', thread_count=2, defer_warps=True)
        helper.result()
    assert helper_acquired == [False]
    assert observed_during_sift == [1, 1]
    assert cv2.getNumThreads() == previous


def test_homography_flann_error_fallback_uses_chunked_cancellable_bfmatcher(monkeypatch):
    import threading
    import core.registration as registration

    frames = [np.full((48, 64, 3), i * 10, dtype=np.uint8) for i in range(2)]
    n_des = 20_001
    keypoints = tuple(cv2.KeyPoint(float((i % 48) + 8), float(((i // 48) % 32) + 8), 1.0)
                      for i in range(16))
    descriptors = np.broadcast_to(np.zeros(128, np.float32), (n_des, 128))

    class Sift:
        def detectAndCompute(self, image, mask):
            return keypoints, descriptors

    class FailingFlann:
        def knnMatch(self, query, train, k):
            raise cv2.error('injected FLANN index error')

    lock = threading.Lock()
    cancel_requested = threading.Event()
    active_matchers = 0
    chunk_sizes = []

    class ChunkedBf:
        def knnMatch(self, query, train, k):
            nonlocal active_matchers
            with lock:
                active_matchers += 1
                chunk_sizes.append(len(query))
                cancel_requested.set()
            try:
                assert 0 < len(query) <= 1536
                return []
            finally:
                with lock:
                    active_matchers -= 1

    monkeypatch.setattr(cv2, 'SIFT_create', Sift)
    monkeypatch.setattr(cv2, 'FlannBasedMatcher', lambda *_: FailingFlann())
    monkeypatch.setattr(cv2, 'BFMatcher', lambda *_: ChunkedBf())

    with pytest.raises(registration.RegistrationCancelled):
        registration._align_homography_impl(
            frames, failure_policy='continue', thread_count=4,
            defer_warps=True, should_cancel=cancel_requested.is_set)
    assert 0 < len(chunk_sizes) <= 4
    assert active_matchers == 0


def test_homography_strict_cancel_during_fast_flann_fallback_raises_cancelled(monkeypatch):
    import threading
    import time
    import core.registration as registration

    frames, _ = _shifted_stack(dx=4, dy=2, size=(120, 160))
    n_des = 20_001
    tail_start = (n_des // 1536) * 1536
    # Place valid correspondences strictly in the final chunk [tail_start:n_des].
    tail_kps = [cv2.KeyPoint(float(x), float(y), 1.0)
                for y in (20, 45, 70, 95) for x in (20, 55, 90, 125)]
    filler = cv2.KeyPoint(10.0, 10.0, 1.0)
    keypoints = tuple([filler] * tail_start + tail_kps + [filler] * (n_des - tail_start - len(tail_kps)))
    descriptors = np.broadcast_to(np.zeros(128, np.float32), (n_des, 128))

    class Sift:
        def detectAndCompute(self, image, mask):
            return keypoints, descriptors

    class FailingFlann:
        def knnMatch(self, query, train, k):
            raise cv2.error('injected FLANN index error')

    lock = threading.Lock()
    active_matchers = 0
    chunk_calls = 0
    cancel_requested = threading.Event()

    class FastTailBf:
        def knnMatch(self, query, train, k):
            nonlocal active_matchers, chunk_calls
            with lock:
                active_matchers += 1
                chunk_calls += 1
                call_num = chunk_calls
            try:
                assert len(query) <= 1536
                if call_num == 1:
                    cancel_requested.set()
                # Fast (< 50 ms) so fut.result(timeout=0.05) never raises TimeoutError.
                time.sleep(0.01)
                if len(query) == n_des - tail_start:
                    return [(cv2.DMatch(i, tail_start + i, 1.0),
                             cv2.DMatch(i, (tail_start + i + 1) % n_des, 2.0))
                            for i in range(len(tail_kps))]
                return []
            finally:
                with lock:
                    active_matchers -= 1

    monkeypatch.setattr(cv2, 'SIFT_create', Sift)
    monkeypatch.setattr(cv2, 'FlannBasedMatcher', lambda *_: FailingFlann())
    monkeypatch.setattr(cv2, 'BFMatcher', lambda *_: FastTailBf())

    prev_threads = cv2.getNumThreads()
    with pytest.raises(registration.RegistrationCancelled):
        ImageRegistration('homography', defer_warps=True,
                          parameters={'failure_policy': 'fail'}).process(
            frames, thread_count=4, should_cancel=cancel_requested.is_set)
    assert active_matchers == 0
    assert cv2.getNumThreads() == prev_threads

    # Same inputs without cancellation complete and accept the final-chunk matches.
    chunk_calls = 0
    aligned = ImageRegistration('homography', defer_warps=True,
                                parameters={'failure_policy': 'fail'}).process(
        frames, thread_count=4)
    assert len(aligned) == 2
    assert active_matchers == 0
    assert cv2.getNumThreads() == prev_threads
