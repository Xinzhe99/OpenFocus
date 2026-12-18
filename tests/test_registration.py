"""Registration, resource admission, scheduling, and deep-stack alignment tests."""
from contextlib import contextmanager
from dataclasses import replace
import hashlib
from importlib import import_module
from pathlib import Path
import subprocess
import sys
from threading import Barrier, Event, Lock, Thread, current_thread, get_ident
import time

import cv2
import numpy as np
import pytest
import tifffile

from core import _alignment_kernels as kernels
from core._ecc_area_gpu import ExactAreaGpu, _is_bgr_rev as gpu_is_bgr_rev
from core import openfocus_alignment as oa
import core.registration as registration
from core.registration import (
    ImageRegistration,
    PerspectiveWarp,
    RegistrationCancelled,
    _image_sort_key,
    _perspective_source,
    deferred_warp_threads,
)
from core import resource_policy
from core.image_loader import ImageStackLoader
from core.source_frames import is_direct_rgb_tiff, map_native_rgb_tiffs, resolve_frame


def _textured_rgb(height, width, dtype=np.uint8, seed=42):
    rng = np.random.default_rng(seed)
    lh, lw = max(8, height // 14), max(8, width // 14)
    if np.issubdtype(dtype, np.integer):
        hi = np.iinfo(dtype).max
        low = rng.integers(max(15, hi // 8), (hi * 7) // 8, (lh, lw, 3), dtype=dtype)
        base = cv2.resize(low, (width, height), interpolation=cv2.INTER_CUBIC)
        yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
        wave = (np.sin(xx * 0.041 + yy * 0.023) + np.cos(xx * 0.017 - yy * 0.037)) * (hi * 0.06)
        return np.ascontiguousarray(np.clip(base.astype(np.int32) + wave[..., None].astype(np.int32), 0, hi).astype(dtype))
    low = rng.uniform(0.05, 0.95, (lh, lw, 3)).astype(np.float32)
    return np.ascontiguousarray(cv2.resize(low, (width, height), interpolation=cv2.INTER_CUBIC), dtype=dtype)


def _shifted_stack(dx=12, dy=6, size=(140, 180), n=2, dtype=np.uint8, seed=42):
    h, w = size
    rng = np.random.default_rng(seed)
    small = rng.integers(0, 255, size=(max(4, h // 12), max(4, w // 12)), dtype=np.uint8)
    base = cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC)[..., None].repeat(3, axis=2)
    m = np.float32([[1, 0, dx], [0, 1, dy]])
    frames = [base] + [cv2.warpAffine(base, m * (i / max(1, n - 1)), (w, h), borderMode=cv2.BORDER_REFLECT) for i in range(1, n)]
    if dtype == np.uint16:
        frames = [f.astype(np.uint16) * 257 + 11 for f in frames]
    return frames, (dx, dy)


@contextmanager
def _capture_report():
    report = []
    token = registration.alignment_report.set(report)
    try:
        yield report
    finally:
        registration.alignment_report.reset(token)


def test_frozen_registration_preserves_redirected_stdout():
    script = (
        'import os, sys\n'
        'sys.stdout = os.fdopen(os.dup(1), "w", encoding="utf-8", buffering=1)\n'
        'sys.frozen = True\nimport core.registration\nprint("输出正常", flush=True)\n'
    )
    res = subprocess.run([sys.executable, "-c", script], cwd=Path(__file__).resolve().parents[1],
                         capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=30)
    assert res.returncode == 0, res.stderr
    assert "输出正常" in res.stdout


@pytest.mark.parametrize('method', ['openfocus', 'ecc'])
def test_directory_preserves_single_page_precision_and_empty_noop(tmp_path, method):
    frame = np.arange(120, dtype=np.uint16).reshape(10, 12) * 251 + 3
    assert cv2.imwrite(str(tmp_path / 'frame.png'), frame)
    from core.source_frames import scan_source
    src = scan_source(str(tmp_path / 'frame.png'), header_only=True)[0]
    px = resolve_frame(src).copy()
    result = ImageRegistration(method=method).process(str(tmp_path))
    assert result[0].dtype == np.uint16
    np.testing.assert_array_equal(result[0], frame if method == 'openfocus' else np.repeat(frame[..., None], 3, axis=2))
    np.testing.assert_array_equal(resolve_frame(src), px)
    empty_out = tmp_path / 'empty_out'
    assert ImageRegistration(method).process([], output_path=str(empty_out)) == [] and not empty_out.exists()


def test_ecc_backend_selection(monkeypatch):
    import builtins
    orig_import = builtins.__import__
    assert ImageRegistration(method="ecc").use_gpu is False and ImageRegistration(method="ecc", use_gpu=True).use_gpu is True

    monkeypatch.setattr(builtins, '__import__', lambda n, *a, **k: pytest.fail(f"CPU imported {n}")
                        if n.split('.')[0] in ('cupy', 'cupyx') else orig_import(n, *a, **k))
    frames, _ = _shifted_stack(size=(60, 80), n=2)
    reg = ImageRegistration(method="ecc", use_gpu=False, accelerate_ecc=False)
    res = reg.process(frames)
    step, = reg.dispatch
    assert len(res) == 2 and res[0].shape == res[1].shape
    assert (step.method, step.estimation, step.warp, step.resize_accelerator) == ('ecc', 'CPU', 'CPU', None)

    monkeypatch.setattr(builtins, '__import__', lambda n, *a, **k: (_ for _ in ()).throw(ImportError("no cupy"))
                        if n.split('.')[0] in ('cupy', 'cupyx') else orig_import(n, *a, **k))
    with pytest.raises(RuntimeError, match="CuPy.*unavailable"):
        ImageRegistration(method="ecc", use_gpu=True).process(frames)


@pytest.mark.parametrize("method", ["ecc", "homography", "both"])
def test_registration_recovers_known_shift_and_crops(method):
    frames, _ = _shifted_stack()
    aligned = ImageRegistration(method=method).process(frames, output_path=None, thread_count=2)
    assert len(aligned) == len(frames) and all(a is not None and a.ndim == 3 for a in aligned)
    assert aligned[0].shape[0] <= frames[0].shape[0] and aligned[0].shape[1] <= frames[0].shape[1]
    core = lambda img: img[15:-15, 15:-15].astype(np.int16)  # noqa: E731
    gap = lambda a, b: float(np.abs(a - b).mean())  # noqa: E731
    for i in (1, len(frames) - 1):
        assert gap(core(aligned[0]), core(aligned[i])) <= gap(core(frames[0]), core(frames[i]))


@pytest.mark.parametrize('method', ['homography', 'ecc'])
@pytest.mark.parametrize('working_width', [384, 1536])
def test_large_stack_honors_registration_width(method, working_width, monkeypatch):
    frames, _ = _shifted_stack(dx=6, dy=2, size=(288, 2304))
    resize, widths = cv2.resize, []
    monkeypatch.setattr(cv2, 'resize', lambda img, *a, **k: (
        r := resize(img, *a, **k), widths.append(r.shape[1]) if img.shape == frames[0].shape else None, r)[2])
    reg = ImageRegistration(method, downscale_width=working_width, defer_warps=True, accelerate_ecc=False)
    assert len(reg.process(frames, thread_count=1)) == len(frames) and widths == [working_width] * len(frames)


def test_openfocus_rotation_scale_strict_policy_and_invariants():
    from core.image_loader import UnsupportedTransparency

    rng = np.random.default_rng(42)
    h, w = 240, 320
    gray = cv2.resize(rng.integers(15, 240, (20, 27), dtype=np.uint8), (w, h), interpolation=cv2.INTER_CUBIC)
    base = np.repeat(gray[:, :, None], 3, axis=2)
    tfm = cv2.getRotationMatrix2D((w / 2, h / 2), 3.0, 1.03)
    tfm[:, 2] += (8, -5)
    moved = cv2.warpAffine(base, tfm, (w, h), borderMode=cv2.BORDER_REFLECT)
    aligned = ImageRegistration("openfocus", parameters={'rotation': 8.}).process([base, moved], thread_count=1)
    raw_err = np.abs(base[20:-20, 20:-20].astype(np.float32) - moved[20:-20, 20:-20]).mean()
    al_err = np.abs(aligned[0][20:-20, 20:-20].astype(np.float32) - aligned[1][20:-20, 20:-20]).mean()
    assert al_err < raw_err * 0.15

    # Strict uint16 translation & low-texture / ramp / fixed-brightness identity
    u16, _ = _shifted_stack(dx=5, dy=3, size=(140, 180), dtype=np.uint16)
    al16 = ImageRegistration("openfocus", parameters={"failure_policy": "fail"}).process(u16, thread_count=1)
    assert all(f.dtype == np.uint16 for f in al16)
    assert np.abs(al16[0].astype(np.float32) - al16[1]).mean() < np.abs(u16[0].astype(np.float32) - u16[1]).mean()

    for arr in (np.full((48, 64), 2000, np.uint16), np.tile(np.arange(100, dtype=np.uint8), (100, 1)),
                np.full((32, 40, 3), 80, np.uint8), np.full((32, 40, 3), 80, np.uint16)):
        out = ImageRegistration('openfocus', parameters={'failure_policy': 'fail'}).process([arr, arr.copy()])
        for img in out:
            np.testing.assert_array_equal(img, arr)

    # Gray rule & cancellation
    green = np.arange(64, dtype=np.uint8).reshape(8, 8)
    np.testing.assert_array_equal(oa._gray16(np.dstack([np.full_like(green, 50), green, 200 - green]), None),
                                  np.full((8, 8), (250 // 3) << 8, np.uint16))
    cnt = [0]
    with pytest.raises(RegistrationCancelled):
        oa._gray16(np.zeros((513, 97, 3), np.uint16), lambda: (cnt.__setitem__(0, cnt[0] + 1), cnt[0] == 3)[1])
    assert cnt[0] == 3
    cnt[0] = 0
    g8 = cv2.cvtColor(base, cv2.COLOR_BGR2GRAY).astype(np.uint16)
    with pytest.raises(RegistrationCancelled):
        oa.align_pair_wide(g8, g8, should_cancel=lambda: (cnt.__setitem__(0, cnt[0] + 1), cnt[0] >= 3)[1])
    assert cnt[0] == 3

    # Rejections: mismatched geometry, out-of-range reference, 1px strip, transparent frames
    for dt in (np.uint8, np.uint16):
        for shape in ((32, 40), (32, 40, 3)):
            f = np.zeros(shape, dt)
            with pytest.raises(ValueError, match='equal shapes'):
                ImageRegistration('openfocus').process([f, f[::2, ::2]])
        tf = np.full((48, 64, 4), 40, dtype=dt)
        tf[:, :, 3] = np.tile(np.arange(64, dtype=dt), (48, 1))
        with pytest.raises(UnsupportedTransparency):
            ImageRegistration("openfocus").process([tf, tf], thread_count=1)
    with pytest.raises(ValueError, match="reference frame 2.*stack of 1"):
        ImageRegistration("openfocus", parameters={"reference_frame": 2}).process([np.zeros((20, 20), np.uint16)])
    with pytest.raises(ValueError, match='frame 2: Alignment requires at least two pixels'):
        ImageRegistration('openfocus', parameters={'failure_policy': 'fail'}).process(
            [np.full((1, 8), 1000, np.uint16), np.full((1, 8), 2000, np.uint16)])


@pytest.mark.parametrize("reference", [2, 3])
def test_openfocus_selected_reference_aligns_both_sides_without_reordering(reference):
    frames, _ = _shifted_stack(dx=4, dy=2)
    base = frames[0]
    stack = [base, cv2.warpAffine(base, np.float32([[1, 0, 4], [0, 1, 2]]), (base.shape[1], base.shape[0]), borderMode=cv2.BORDER_REFLECT),
             cv2.warpAffine(base, np.float32([[1, 0, 8], [0, 1, 4]]), (base.shape[1], base.shape[0]), borderMode=cv2.BORDER_REFLECT)]
    aligned = registration._align_openfocus_impl(stack, reference_frame=reference, failure_policy="fail")
    anchor, source = aligned[reference - 1], stack[reference - 1]
    ys, xs = np.where(np.all(source == anchor[0, 0], axis=2))
    assert any(np.array_equal(source[y:y + anchor.shape[0], x:x + anchor.shape[1]], anchor) for y, x in zip(ys, xs))
    for image in aligned:
        assert np.abs(image[9:-9, 9:-9].astype(np.float32) - anchor[9:-9, 9:-9]).mean() < 10


def test_openfocus_directory_grayscale_16bit_and_exif_orientation(tmp_path):
    from PIL import Image
    from utils.image_utils import imwrite_auto

    gdir = tmp_path / "样本_g16"
    gdir.mkdir()
    base = cv2.resize(np.random.default_rng(42).integers(1000, 60000, (12, 16), dtype=np.uint16), (128, 96), interpolation=cv2.INTER_CUBIC)
    assert imwrite_auto(str(gdir / "帧1.tif"), base) and imwrite_auto(str(gdir / "帧2.tif"), base)
    for img in ImageRegistration("openfocus").process(str(gdir), thread_count=1):
        assert img.dtype == np.uint16 and img.ndim == 2
        np.testing.assert_array_equal(img, base)

    edir = tmp_path / "样本_exif"
    edir.mkdir()
    px = np.zeros((40, 64, 3), dtype=np.uint8)
    px[:20, :32], px[20:, 32:] = (230, 30, 60), (40, 180, 90)
    exif = Image.Exif()
    exif[274] = 6
    for name in ("帧1.jpg", "帧2.jpg"):
        Image.fromarray(px).save(edir / name, exif=exif)
    expected = np.rot90(cv2.imdecode(np.fromfile(str(edir / "帧1.jpg"), dtype=np.uint8), cv2.IMREAD_UNCHANGED), -1)
    for img in ImageRegistration("openfocus").process(str(edir), thread_count=1):
        np.testing.assert_array_equal(img, expected)


def test_mixed_filenames_sort_key_and_stabilisation(tmp_path, monkeypatch):
    from PIL import Image
    from utils import image_utils

    assert sorted(["img10.png", "img2.png", "cover.png", "img1.png", "img100.png"], key=lambda n: _image_sort_key(f"/x/{n}")) == [
        "img1.png", "img2.png", "img10.png", "img100.png", "cover.png"]
    assert sorted(['Part2_frame10.tif', 'part2_frame2.tif', 'part10_frame1.tif', 'img2.png', 'IMG10.png', 'img1.png', 'cover.png'], key=_image_sort_key) == [
        'img1.png', 'img2.png', 'IMG10.png', 'part2_frame2.tif', 'Part2_frame10.tif', 'part10_frame1.tif', 'cover.png']
    assert sorted(['img01.png', 'IMG1.png'], key=_image_sort_key) == sorted(['IMG1.png', 'img01.png'], key=_image_sort_key)

    mixed = tmp_path / "mixed"
    mixed.mkdir()
    for name in ("img1.png", "img2.png", "img10.png", "cover.png"):
        assert cv2.imwrite(str(mixed / name), np.full((24, 32, 3), 90, np.uint8))
    for method in ("homography", "ecc"):
        assert len(ImageRegistration(method, downscale_width=8).process(str(mixed), thread_count=1)) == 4

    sdir, s_out = tmp_path / "样本", tmp_path / "对齐"
    sdir.mkdir()
    base = np.random.default_rng(4).integers(0, 255, (64, 64, 3), dtype=np.uint8)
    for i, name in enumerate(("frame1.png", "frame2.png", "cover.png")):
        ok, enc = cv2.imencode('.png', np.roll(base, 3 * i, axis=1))
        assert ok
        enc.tofile(sdir / name)
    exif = Image.Exif()
    exif[271] = 'Another source'
    monkeypatch.setattr(image_utils, 'SOURCE_EXIF', exif.tobytes())
    assert len(registration._stabilisation_impl(str(sdir), output_path=str(s_out))) == 3
    for name in ("frame1.png", "frame2.png", "cover.png"):
        with Image.open(s_out / name) as saved:
            assert not saved.getexif()


def test_shift_limit_and_alignment_reports(tmp_path, monkeypatch):
    of_p = ImageRegistration("openfocus", max_shift_ratio=0.25).parameters
    assert "max_shift_ratio" not in of_p and of_p["max_shift_x_ratio"] == 0.25 and of_p["max_shift_y_ratio"] == 0.25
    for m in ("ecc", "homography"):
        p = ImageRegistration(m, max_shift_ratio=0.25).parameters
        assert "max_shift_ratio" not in p and p == ImageRegistration(m).parameters and p["failure_policy"] == "continue"
    exp = ImageRegistration("openfocus", parameters={"max_shift_ratio": 0.1}, max_shift_ratio=0.3).parameters
    assert exp["max_shift_x_ratio"] == 0.3 and exp["max_shift_y_ratio"] == 0.3

    for method, steps in (('openfocus', ['openfocus']), ('homography', ['homography']), ('ecc', ['ecc']), ('both', ['homography', 'ecc'])):
        with _capture_report() as rep:
            ImageRegistration(method).process([np.zeros((20, 20, 3), np.uint8)])
        assert [(r['method'], r['frame_index'], r['status']) for r in rep] == [(s, 0, 'reference') for s in steps]

    with _capture_report() as rep:
        aligned = ImageRegistration('openfocus', parameters={'reference_frame': 2}).process(
            [np.full((1, 8), v, np.uint16) for v in (1000, 2000, 3000)], thread_count=2)
    assert [r['frame_index'] for r in rep] == [0, 1, 2] and [r['status'] for r in rep] == ['fallback', 'reference', 'fallback']
    assert 'at least two pixels' in rep[0]['reason'] and all(img.dtype == np.uint16 for img in aligned)
    np.testing.assert_array_equal(rep[0]['transform'], np.eye(3))

    frame = np.zeros((40, 40, 3), np.uint8)
    calls = iter([None, 0.8])
    monkeypatch.setattr(cv2, 'findTransformECC', lambda *a: (_ for _ in ()).throw(cv2.error('no convergence'))
                        if (q := next(calls)) is None else (q, np.eye(3, dtype=np.float32)))
    with _capture_report() as rep:
        ImageRegistration('ecc').process([frame] * 3, thread_count=1)
    assert [r['status'] for r in rep] == ['reference', 'fallback', 'fallback'] and 'quality' not in rep[1]
    assert rep[2]['quality'] == 0.8 and rep[2]['reason'] == 'reference alignment fell back'
    np.testing.assert_array_equal(rep[2]['transform'], np.eye(3))

    warp = np.array([[1, 0, 2], [0, 1, 0], [0, 0, 1]], dtype=np.float32)
    monkeypatch.setattr(cv2, 'findTransformECC', lambda *a: (0.9, warp.copy()))
    with _capture_report() as rep:
        ImageRegistration('both').process([frame, frame.copy()], thread_count=2)
    assert [(r['method'], r['frame_index'], r['status']) for r in rep] == [
        ('homography', 0, 'reference'), ('homography', 1, 'fallback'), ('ecc', 0, 'reference'), ('ecc', 1, 'aligned')]
    assert rep[-1]['quality'] == 0.9 and rep[-1]['transform'][0][2] == pytest.approx(-2)

    monkeypatch.setattr(cv2, 'findTransformECC', lambda *a, **k: (_ for _ in ()).throw(cv2.error('no convergence')))
    for method in ('homography', 'ecc', 'both'):
        dest = tmp_path / f'fail_{method}'
        with _capture_report() as rep:
            with pytest.raises(ValueError, match='frame 2'):
                ImageRegistration(method, parameters={'failure_policy': 'fail'}).process([frame, frame.copy()], output_path=str(dest), thread_count=2)
        assert rep[-1]['status'] == 'failed' and rep[-1]['frame_index'] == 1 and 'transform' not in rep[-1] and not dest.exists()


def test_create_sift_caps_features_and_honors_monkeypatch(monkeypatch):
    real_create = registration._ORIGINAL_SIFT_CREATE

    def spy_create(**kwargs):
        spy_create.kwargs = kwargs
        return real_create(**kwargs)

    monkeypatch.setattr(cv2, 'SIFT_create', spy_create)
    monkeypatch.setattr(registration, '_ORIGINAL_SIFT_CREATE', spy_create)
    sift = registration._create_sift()
    assert spy_create.kwargs == {'nfeatures': 4000} and hasattr(sift, 'detectAndCompute')

    sentinel = object()
    monkeypatch.setattr(cv2, 'SIFT_create', lambda: sentinel)
    monkeypatch.setattr(registration, '_ORIGINAL_SIFT_CREATE', real_create)
    assert registration._create_sift() is sentinel


def test_homography_flann_fallback_and_cancel_variants(monkeypatch):
    frames, _ = _shifted_stack(dx=4, dy=2, size=(120, 160))
    n_des = 20_001
    tail_start = (n_des // 1536) * 1536
    tail_kps = [cv2.KeyPoint(float(x), float(y), 1.0) for y in (20, 45, 70, 95) for x in (20, 55, 90, 125)]
    filler = cv2.KeyPoint(10.0, 10.0, 1.0)
    kps = tuple([filler] * tail_start + tail_kps + [filler] * (n_des - tail_start - len(tail_kps)))
    des = np.broadcast_to(np.zeros(128, np.float32), (n_des, 128))
    monkeypatch.setattr(cv2, 'SIFT_create', lambda: type('S', (), {'detectAndCompute': lambda s, i, m: (kps, des)})())

    class FailingFlann:
        def knnMatch(self, query, train, k):
            raise cv2.error('flann err')

    monkeypatch.setattr(cv2, 'FlannBasedMatcher', lambda *_: FailingFlann())

    lock, cancel_req = Lock(), Event()
    active, chunk_calls, chunk_sizes = 0, 0, []

    class TailBf:
        def knnMatch(self, query, train, k):
            nonlocal active, chunk_calls
            with lock:
                active += 1
                chunk_calls += 1
                num = chunk_calls
                chunk_sizes.append(len(query))
            try:
                assert 0 < len(query) <= 1536
                if num == 1:
                    cancel_req.set()
                time.sleep(0.01)
                if len(query) == n_des - tail_start:
                    return [(cv2.DMatch(i, tail_start + i, 1.0), cv2.DMatch(i, (tail_start + i + 1) % n_des, 2.0))
                            for i in range(len(tail_kps))]
                return []
            finally:
                with lock:
                    active -= 1

    monkeypatch.setattr(cv2, 'BFMatcher', lambda *_: TailBf())
    prev = cv2.getNumThreads()
    with pytest.raises(RegistrationCancelled):
        ImageRegistration('homography', defer_warps=True, parameters={'failure_policy': 'fail'}).process(
            frames, thread_count=4, should_cancel=cancel_req.is_set)
    assert active == 0 and cv2.getNumThreads() == prev and 0 < len(chunk_sizes) <= 4

    chunk_calls = 0
    aligned = ImageRegistration('homography', defer_warps=True, parameters={'failure_policy': 'fail'}).process(frames, thread_count=4)
    assert len(aligned) == 2 and active == 0 and cv2.getNumThreads() == prev


@pytest.mark.parametrize('frame_count, workers, cancel_pair', [
    (4, 4, None), (4, 4, (1, 0)), (2, 1, (1, 0)), (3, 4, (2, 0)),
], ids=['strict', 'parallel-cancel', 'serial-cancel', 'fallback-cancel'])
def test_homography_strict_failure_and_cancel_drain_chunks_before_exit(monkeypatch, frame_count, workers, cancel_pair):
    from concurrent.futures import Future

    frames = [np.full((48, 64, 3), i * 10, dtype=np.uint8) for i in range(4)]
    kps = tuple(cv2.KeyPoint(float((i % 48) + 8), float(((i // 48) % 32) + 8), 1.0) for i in range(4096))
    des = [np.full((4096, 8), float(i + 1), dtype=np.float32) for i in range(4)]
    lock, active, seen = Lock(), 0, []
    caller, started, cancel_req, observed = current_thread(), Event(), Event(), Event()
    cancel_wait = cancel_pair == (1, 0) and workers > 1

    def should_cancel():
        if cancel_req.is_set():
            if current_thread() is caller:
                observed.set()
            return True
        return False

    class Matcher:
        def knnMatch(self, query, train, k):
            nonlocal active
            pair = (int(round(float(query[0, 0]))) - 1, int(round(float(train[0, 0]))) - 1)
            with lock:
                active += 1
                seen.append(pair)
            try:
                if pair == cancel_pair:
                    if cancel_wait:
                        started.set()
                        assert observed.wait(5)
                    else:
                        cancel_req.set()
                return []
            finally:
                with lock:
                    active -= 1

    monkeypatch.setattr(cv2, 'SIFT_create', lambda: type('S', (), {'detectAndCompute': lambda s, img, m: (kps, des[int(round(float(img[0, 0]) / 10.0))])})())
    monkeypatch.setattr(cv2, 'BFMatcher', lambda *_: Matcher())
    if cancel_wait:
        orig_res = Future.result

        def cancel_while_waiting(fut, timeout=None):
            if timeout is not None:
                assert started.wait(5), 'matcher did not start'
                cancel_req.set()
            return orig_res(fut, timeout=timeout)

        monkeypatch.setattr(Future, 'result', cancel_while_waiting)

    prev = cv2.getNumThreads()
    strict = cancel_pair is None
    with pytest.raises(registration.RejectedAlignmentFrame if strict else RegistrationCancelled):
        registration._align_homography_impl(frames[:frame_count], failure_policy='fail' if strict else 'continue',
                                            thread_count=workers, defer_warps=True, should_cancel=None if strict else should_cancel)
    assert active == 0 and cv2.getNumThreads() == prev
    if strict:
        assert seen == [(1, 0)] * 3
    else:
        assert observed.is_set()
        if cancel_wait:
            assert set(seen) == {cancel_pair}
        elif workers == 1:
            assert seen == [(1, 0)]
        else:
            assert seen[:3] == [(1, 0)] * 3 and set(seen[3:]) == {(2, 0)}


def test_homography_float_domains_and_ecc_grayscale(monkeypatch):
    frames, _ = _shifted_stack(dx=5, dy=3, size=(240, 320))
    reg = ImageRegistration('homography', parameters={'failure_policy': 'fail'})
    expected = reg.process(frames, thread_count=1)
    for scale in (1.0, 255.0):
        actual = reg.process([f.astype(np.float32) / scale for f in frames], thread_count=1)
        for r, ref in zip(actual, expected):
            assert r.dtype == np.float32 and r.shape == ref.shape
            np.testing.assert_allclose(np.clip(r * scale, 0, 255), ref, rtol=0, atol=1)

    for dt in (np.uint8, np.uint16):
        gray = [f[:, :, 0] if dt == np.uint8 else f[:, :, 0].astype(np.uint16) * 251 + 19 for f in frames]
        exp_bgr = ImageRegistration('ecc', parameters={'failure_policy': 'fail'}).process([cv2.cvtColor(g, cv2.COLOR_GRAY2BGR) for g in gray], thread_count=1)
        for singleton in (False, True):
            act = ImageRegistration('ecc', parameters={'failure_policy': 'fail'}).process([g[:, :, None] for g in gray] if singleton else gray, thread_count=1)
            for r, ref in zip(act, exp_bgr):
                assert r.ndim == 2 and r.dtype == dt
                np.testing.assert_array_equal(r, ref[:, :, 0])

    # Blue-only float32 domain + float16 eager/deferred
    blue, seen_max = np.zeros((80, 100, 3), dtype=np.float32), []
    blue[:, :, 0] = 3.0
    orig_detect = cv2.SIFT.detectAndCompute
    monkeypatch.setattr(cv2.SIFT, 'detectAndCompute', lambda s, img, m: (seen_max.append(int(img.max())), orig_detect(s, img, m))[1])
    registration._align_homography_impl([blue, blue.copy()], failure_policy='continue', thread_count=1, defer_warps=True)
    assert seen_max == [0, 0]
    monkeypatch.undo()
    large, _ = _shifted_stack(dx=6, dy=3, size=(918, 1800))
    eager = ImageRegistration('homography', defer_warps=False, parameters={'failure_policy': 'fail'}).process([f.astype(np.float16) for f in large], thread_count=2)
    assert len(eager) == 2 and all(o.dtype == np.float16 for o in eager)
    small, _ = _shifted_stack(dx=4, dy=2, size=(120, 160))
    deferred = ImageRegistration('homography', defer_warps=True, parameters={'failure_policy': 'fail'}).process([f.astype(np.float16) for f in small], thread_count=1)
    warped = [resolve_frame(f) for f in deferred]
    assert all(px.dtype == np.float16 and px.shape == warped[0].shape for px in warped)


def test_homography_thread_clamp_and_concurrent_scope_lock(monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from utils import platform_utils
    from utils.memory import scoped_opencv_threads

    frames, _ = _shifted_stack(dx=4, dy=2, size=(120, 160))
    orig_detect = cv2.SIFT.detectAndCompute
    original_threads = cv2.getNumThreads()
    for init in (0, 2):
        obs = []
        monkeypatch.setattr(cv2.SIFT, 'detectAndCompute', lambda s, img, m: (obs.append(cv2.getNumThreads()), orig_detect(s, img, m))[1])
        try:
            cv2.setNumThreads(init)
            prev = cv2.getNumThreads()
            with _capture_report() as rep:
                aligned = registration._align_homography_impl(
                    [f.astype(np.uint16) * 257 for f in [frames[0], np.zeros_like(frames[0]), frames[1]]],
                    failure_policy='continue', thread_count=2, defer_warps=True)
            assert cv2.getNumThreads() == prev and len(aligned) == 3 and obs == [1, 1, 1]
            assert rep[1]['status'] == 'fallback' and rep[1]['reason'] == 'insufficient features'
            assert rep[2]['status'] == 'aligned' and rep[2]['reference_index'] == 0
        finally:
            cv2.setNumThreads((1 if registration._active_backend_bounds_threads() else 0) if original_threads == 1 else original_threads)

    # Concurrent scoped_opencv_threads lock check
    in_sift, helper_attempted, helper_acquired, obs_during = Event(), Event(), [], []
    lock, caller = registration._warp_threads_lock, current_thread()

    class ObservedLock:
        def __enter__(self):
            if current_thread() is not caller:
                acq = lock.acquire(blocking=False)
                helper_acquired.append(acq)
                helper_attempted.set()
                if acq:
                    return
            lock.acquire()

        def __exit__(self, *_):
            lock.release()

    def try_raise_threads():
        assert in_sift.wait(5), 'SIFT did not start'
        with scoped_opencv_threads(2):
            pass

    monkeypatch.setattr(cv2.SIFT, 'detectAndCompute', lambda s, img, m: (
        in_sift.set(), helper_attempted.wait(5), obs_during.append(cv2.getNumThreads()), orig_detect(s, img, m))[3])
    monkeypatch.setattr(registration, '_warp_threads_lock', ObservedLock())
    bounds = registration._active_backend_bounds_threads
    monkeypatch.setattr(registration, '_active_backend_bounds_threads', lambda: current_thread() is not caller or bounds())
    monkeypatch.setattr(platform_utils, 'physical_core_count', lambda: 2)
    with ThreadPoolExecutor(max_workers=1) as ex:
        fut = ex.submit(try_raise_threads)
        registration._align_homography_impl(frames, failure_policy='continue', thread_count=2, defer_warps=True)
        fut.result()
    assert helper_acquired == [False] and obs_during == [1, 1] and cv2.getNumThreads() == original_threads


def test_scheduler_cancellation_lease_budget_and_failure_isolation(monkeypatch, tmp_path):
    consumed = []

    def source():
        for i in range(30):
            consumed.append(i)
            yield np.full((8, 8), i, np.float32)

    with registration._bounded_registration_map(np.square, source(), 3) as results:
        np.testing.assert_array_equal(next(results), 0)
        assert len(consumed) == 3
        for idx, res in enumerate(results, 1):
            assert len(consumed) <= idx + 3
            np.testing.assert_array_equal(res, idx * idx)
    assert len(consumed) == 30

    cancelled, started = Event(), []
    with pytest.raises(RegistrationCancelled):
        with registration._bounded_registration_map(
            lambda v: (started.append(v), r := np.square(np.full((32, 32), v, np.float32)), cancelled.set(), r)[3],
            range(20), 1, cancelled.is_set,
        ) as results:
            list(results)
    assert started == [0]

    # Worker count determinism & homography fallback
    for method in ('homography', 'ecc', 'openfocus'):
        for dt in (np.uint8, np.uint16):
            frames, _ = _shifted_stack(dx=1, dy=0.5, size=(96, 128), n=4, dtype=dt, seed=830)
            s = ImageRegistration(method).process(frames, thread_count=1)
            p = ImageRegistration(method).process(frames, thread_count=3)
            assert len(p) == len(frames)
            for a, b in zip(s, p):
                assert b.dtype == dt
                np.testing.assert_array_equal(b, a)

    base, shifted = _shifted_stack(dx=1, dy=0.5, size=(96, 128), n=2, seed=830)[0]
    res_h = ImageRegistration('homography').process([base, np.zeros_like(base), shifted], thread_count=2)
    assert not np.any(res_h[1])
    assert np.abs(res_h[0][10:-10, 10:-10].astype(float) - res_h[2][10:-10, 10:-10]).mean() < np.abs(base[10:-10, 10:-10].astype(float) - shifted[10:-10, 10:-10]).mean()

    # CPU budget cap
    snap = resource_policy.probe_resources()
    monkeypatch.setattr(resource_policy, 'probe_resources', lambda *a, **k: replace(snap, physical_cores=2))
    orig_pool, pool_sizes = registration.concurrent.futures.ThreadPoolExecutor, []

    class ObservedPool(orig_pool):
        def __init__(self, max_workers, *a, **k):
            pool_sizes.append(max_workers)
            super().__init__(max_workers, *a, **k)

    monkeypatch.setattr(registration.concurrent.futures, 'ThreadPoolExecutor', ObservedPool)
    assert len(ImageRegistration('ecc').process(_shifted_stack(size=(96, 128), n=4)[0], thread_count=32, resource_preference='responsive')) == 4
    assert pool_sizes and max(pool_sizes) == 1

    # Preparation resource forwarding
    from core import source_frames
    seen_mat, orig_mat = [], source_frames.materialize_frames
    monkeypatch.setattr(source_frames, 'materialize_frames', lambda *a, **k: (seen_mat.append(k), orig_mat(*a, **k))[1])
    ImageRegistration('none').process([base, shifted], thread_count=1, resource_preference='responsive')
    assert seen_mat[0]['thread_count'] == 1 and seen_mat[0]['resource_preference'] == 'responsive'


@pytest.mark.parametrize('method', ['homography', 'ecc', 'openfocus'])
def test_cancel_after_final_native_warp_and_failure_never_publish(method, monkeypatch, tmp_path):
    cancelled = Event()
    from core import _lanczos_warp
    monkeypatch.setattr(_lanczos_warp, 'warp', lambda *a, **k: None)
    target, fn = (oa, 'apply_alignment') if method == 'openfocus' else (cv2, 'warpPerspective')
    orig = getattr(target, fn)
    frames, _ = _shifted_stack(size=(96, 128), n=2)

    def cancel_after_warp(image, transform, *args, **kwargs):
        result = orig(image, transform, *args, **kwargs)
        is_final = (transform.source_index == len(frames) - 1 if method == 'openfocus'
                    else kwargs.get('flags', 0) & cv2.INTER_LANCZOS4)
        if is_final:
            cancelled.set()
        return result

    monkeypatch.setattr(target, fn, cancel_after_warp)
    dest = tmp_path / 'aligned'
    with pytest.raises(RegistrationCancelled):
        ImageRegistration(method).process(frames, output_path=str(dest), thread_count=1, should_cancel=cancelled.is_set)
    assert not dest.exists()

    if method != 'openfocus':
        dest.mkdir()
        prev = dest / 'frame_0000.png'
        prev.write_bytes(b'previous output')
        monkeypatch.setattr(cv2, 'warpPerspective', lambda *a, **k: (
            _ for _ in ()).throw(RuntimeError('native warp failed')) if k.get('flags', 0) & cv2.INTER_LANCZOS4 else orig(*a, **k))
        with pytest.raises(RuntimeError, match='native warp failed'):
            ImageRegistration(method).process(frames, output_path=str(dest), thread_count=1)
        assert prev.read_bytes() == b'previous output' and len(list(dest.iterdir())) == 1


def test_direct_registration_holds_lease_until_native_work_finishes(monkeypatch):
    from core import _lanczos_warp
    monkeypatch.setattr(_lanczos_warp, 'warp', lambda *a, **k: None)
    frames, _ = _shifted_stack(size=(96, 128), n=2)
    entered, release, cancelled, s_started, s_acquired = Event(), Event(), Event(), Event(), Event()
    original, results, errors, lock, first_call = cv2.warpPerspective, [], [], Lock(), [True]

    def held_warp(*a, **k):
        with lock:
            hold, first_call[0] = first_call[0], False
        if hold:
            entered.set()
            assert release.wait(10)
        return original(*a, **k)

    monkeypatch.setattr(cv2, 'warpPerspective', held_warp)
    t1 = Thread(target=lambda: _run_catch(lambda: results.append(ImageRegistration('homography').process(frames, thread_count=1, should_cancel=cancelled.is_set)), errors))
    def run2():
        s_started.set()
        with resource_policy.heavy_job():
            s_acquired.set()
            results.append(ImageRegistration('homography').process(frames, thread_count=1))
    t2 = Thread(target=lambda: _run_catch(run2, errors))
    t1.start()
    try:
        assert entered.wait(10)
        cancelled.set()
        t2.start()
        assert s_started.wait(10) and not s_acquired.wait(0.1) and not results
    finally:
        release.set()
        t1.join(10)
        if t2.ident is not None:
            t2.join(10)
    assert not t1.is_alive() and not t2.is_alive()
    assert len(errors) == 1 and isinstance(errors[0], RegistrationCancelled) and len(results) == 1 and len(results[0]) == 2


def _run_catch(fn, errors):
    try:
        fn()
    except Exception as err:
        errors.append(err)


def test_memory_admission_guards(tmp_path, monkeypatch):
    from core import image_loader, source_frames

    monkeypatch.setattr(source_frames, "SOURCE_CACHE", source_frames.FrameCache())
    snapshot = replace(resource_policy.probe_resources(), available_ram=1, total_ram=16 * 1024**3)
    monkeypatch.setattr(resource_policy, 'probe_resources', lambda *a, **k: snapshot)
    monkeypatch.setattr(resource_policy, 'probe_memory', lambda *a, **k: snapshot)
    with pytest.raises(resource_policy.ResourceLimitError):
        ImageRegistration('ecc').process(_shifted_stack(size=(96, 128), n=4)[0], thread_count=4)

    assert cv2.imwrite(str(tmp_path / 'frame.png'), np.zeros((8, 8, 3), np.uint8))
    decoded = []
    monkeypatch.setattr(image_loader, 'decode_image', lambda p: decoded.append(p))
    with pytest.raises(resource_policy.ResourceLimitError):
        ImageRegistration('ecc').process(str(tmp_path))
    assert not decoded

    img = np.zeros((32, 1024, 3), dtype=np.uint16)[..., ::-1]
    snapshot = resource_policy.ResourceSnapshot(available_ram=3 * 1024**3, total_ram=4 * 1024**3, commit_headroom=160 * 1024)
    with pytest.raises(resource_policy.ResourceLimitError) as exc:
        ImageRegistration('ecc', downscale_width=64, defer_warps=True).process([img, img], thread_count=1)
    assert exc.value.admission['required_bytes'] >= img.nbytes


@pytest.mark.parametrize('frame_count', [2, 100])
@pytest.mark.parametrize('headroom_mib,admitted', [(300, True), (200, False)])
def test_combined_alignment_admits_disk_backed_stack_by_active_working_set(monkeypatch, frame_count, headroom_mib, admitted):
    from core import source_frames

    frames = [np.broadcast_to(np.zeros((1, 1, 3), np.uint8), (2048, 2048, 3))] * frame_count
    snap = resource_policy.ResourceSnapshot(available_ram=1024**3 + headroom_mib * 1024**2, total_ram=4 * 1024**3, physical_cores=8, logical_cpus=8)
    monkeypatch.setattr(resource_policy, 'probe_resources', lambda *a, **k: snap)
    monkeypatch.setattr(source_frames, 'materialize_frames', lambda imgs, sc, **k: imgs)
    plans, orig_plan = [], resource_policy.plan_execution
    monkeypatch.setattr(resource_policy, 'plan_execution', lambda wl, **k: (ex := orig_plan(wl, **k), plans.append((wl, ex)), ex)[2])
    dispatched = []
    monkeypatch.setattr(ImageRegistration, '_process_homography', lambda s, imgs, **k: (dispatched.append(k['thread_count']), imgs)[1])
    monkeypatch.setattr(ImageRegistration, '_process_ecc', lambda s, imgs, **k: (dispatched.append(k['thread_count']), imgs)[1])
    engine = ImageRegistration('both')
    if not admitted:
        with pytest.raises(resource_policy.ResourceLimitError):
            engine.process(frames, thread_count=8, resource_preference='maximum')
        assert dispatched == []
        return
    res = engine.process(frames, thread_count=8, resource_preference='maximum')
    wl, ex = plans[0]
    fixed, per_w = resource_policy.estimate_working_set(wl)
    assert len(res) == frame_count and len(plans) == 1 and dispatched == [1, 1]
    assert fixed + per_w * ex.workers <= ex.ram_budget < fixed + per_w * (ex.workers + 1)


@pytest.mark.parametrize('outcome', ['aligned', 'native', 'fallback', 'reject', 'fail', 'cancel'])
def test_deferred_ecc_keeps_solvers_parallel_with_one_decode_slot(tmp_path, monkeypatch, outcome):
    from core import source_frames

    image = np.broadcast_to(np.arange(3073, dtype=np.uint16)[None, :, None], (321, 3073, 3))
    path = tmp_path / 'frame.png'
    assert cv2.imwrite(str(path), image)
    source = source_frames.scan_source(str(path), header_only=True)[0]
    mib, prepare_peak = 1024**2, 66 * 1024**2
    assert source_frames.frame_resolution_bytes(source) < prepare_peak
    frames = [source_frames.process_frame(source, lambda px, off=i: px + off, scratch_bytes=prepare_peak - source.nbytes) for i in range(7)]
    if outcome == 'native':
        import_module('core._ecc_native')
    snap = resource_policy.ResourceSnapshot(available_ram=1024**3 + (64 if outcome == 'reject' else 72) * mib, total_ram=4 * 1024**3, physical_cores=3, logical_cpus=3)
    monkeypatch.setattr(resource_policy, 'probe_resources', lambda *a, **k: snap)

    cancelled, together, lock = Event(), Barrier(3), Lock()
    preparing = solving = prepared = estimated = 0
    orig_res = source_frames.ProcessedFrame.full_resolution

    def resolve(frame, **k):
        nonlocal preparing, prepared
        with lock:
            assert preparing == solving == 0
            preparing += 1
        try:
            return orig_res(frame, **k)
        finally:
            with lock:
                preparing, prepared = preparing - 1, prepared + 1

    def estimate(prev, curr, mat, *_a):
        nonlocal solving, estimated
        assert prev.shape == curr.shape == (107, 1024) and prev.dtype == curr.dtype == np.float32
        with lock:
            assert preparing == 0
            solving, estimated = solving + 1, estimated + 1
        try:
            together.wait(timeout=10)
            if outcome in ('fail', 'fallback'):
                raise cv2.error('injected failure')
            if outcome == 'cancel':
                cancelled.set()
            return 1.0, mat
        finally:
            with lock:
                solving -= 1

    monkeypatch.setattr(source_frames.ProcessedFrame, 'full_resolution', resolve)
    if outcome == 'native':
        monkeypatch.setattr(registration, '_load_ecc_native', lambda: (lambda p, c, *, max_iter, eps: estimate(p, c, np.eye(3, dtype=np.float32))))
    else:
        monkeypatch.setattr(cv2, 'findTransformECC', estimate)
    engine = ImageRegistration('ecc', defer_warps=True, downscale_width=1024, parameters={'failure_policy': 'continue' if outcome == 'fallback' else 'fail'})
    dest = tmp_path / 'aligned'
    run = lambda out=None: engine.process(frames, output_path=out, thread_count=3, resource_preference='maximum', should_cancel=cancelled.is_set)  # noqa: E731

    if outcome in ('aligned', 'native', 'fallback'):
        with _capture_report() as rep:
            output = run()
        st = 'fallback' if outcome == 'fallback' else 'aligned'
        assert [r['status'] for r in rep] == ['reference'] + [st] * 6 and estimated == 6 and prepared == len(output) == len(frames)
        assert engine.alignment_plan.stages[0].bounds == (2, 319, 2, 3071)
        monkeypatch.setattr(source_frames.ProcessedFrame, 'full_resolution', orig_res)
        monkeypatch.setattr(resource_policy, 'probe_resources', lambda *a, **k: replace(snap, available_ram=1024**3 + 128 * mib))
        pixels = source_frames.resolve_frame(output[-1])
        assert pixels.dtype == np.uint16
        np.testing.assert_array_equal(pixels, image[2:-2, 2:-2] + len(frames) - 1)
    else:
        errs = {'reject': resource_policy.ResourceLimitError, 'fail': registration.RejectedAlignmentFrame, 'cancel': RegistrationCancelled}
        with pytest.raises(errs[outcome]):
            run(str(dest))
        assert prepared == (0 if outcome == 'reject' else 4) and engine.alignment_plan is None and not dest.exists()
    assert preparing == solving == 0


def test_ecc_color_lifetime_and_shared_budget(monkeypatch):
    from weakref import ref
    from core.source_frames import process_frame

    rng = np.random.default_rng(182)
    for dt, width in ((np.uint8, 64), (np.uint16, 128), (np.float32, 128)):
        base = rng.integers(0, 65536, (96, 128, 3), dtype=np.uint16).astype(dt)
        if dt == np.float32:
            base /= 257.0
        imgs, exp = [base, np.roll(base, 1, axis=1)], []
        for img in imgs:
            if width < img.shape[1]:
                img = cv2.resize(img, None, fx=width / img.shape[1], fy=width / img.shape[1], interpolation=cv2.INTER_AREA)
            exp.append(cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (5, 5), 0).astype(np.float32) / (65535.0 if dt == np.uint16 else 255.0))
        decoded, orig_blur, orig_ecc = [], cv2.GaussianBlur, cv2.findTransformECC

        def check_lifetime(*a):
            assert decoded[-1]() is None
            return orig_blur(*a)

        with monkeypatch.context() as mp:
            mp.setattr(cv2, 'GaussianBlur', check_lifetime)
            mp.setattr(cv2, 'findTransformECC', lambda p, c, *a: ([np.testing.assert_array_equal(x.view(np.uint32), y.view(np.uint32)) for x, y in zip((p, c), exp)], orig_ecc(p, c, *a))[1])
            registration._align_ecc_impl([process_frame(i, lambda px: (c := px.copy(), decoded.append(ref(c)), c)[2]) for i in imgs],
                                        thread_count=1, downscale_width=width, defer_warps=True)
        assert len(decoded) == 2

    # Shared budget across workers
    for workers in (1, 2, 3):
        lock, active, peak, est_started, overlap, orig_blur = Lock(), [0, 0], [0], Event(), Event(), cv2.GaussianBlur

        def enter():
            with lock:
                active[0] += 1
                peak[0] = max(peak[0], active[0])

        def leave():
            with lock:
                active[0] -= 1

        frames, _ = _shifted_stack(size=(96, 128), n=8)
        for idx, f in enumerate(frames):
            f[0, 0] = idx
        with monkeypatch.context() as mp:
            mp.setattr(cv2, 'GaussianBlur', lambda *a, **k: (enter(), (est_started.wait(10), overlap.set()) if workers > 1 and a[0][0, 0] == 2 else None,
                                                            time.sleep(0.005), r := orig_blur(*a, **k), leave(), r)[5])
            mp.setattr(cv2, 'findTransformECC', lambda _p, _c, mat, *_: (enter(), est_started.set(), overlap.wait(10) if workers > 1 else None,
                                                                         time.sleep(0.01), leave(), (1.0, mat))[5])
            res = registration._align_ecc_impl(frames, thread_count=workers, defer_warps=True)
        assert len(res) == 8 and peak[0] <= workers and (workers == 1 or peak[0] >= 2)


@pytest.mark.parametrize('framework,lent', [
    ('pthreads', 3), ('TBB (ver 2022.0 interface 12140)', 3), ('OpenMP', 3),
    ('Concurrency', 3), ('GCD', 1), ('HPX', 1), ('NO', 1), ('', 1),
])
def test_deferred_warp_budget_contracts(monkeypatch, framework, lent):
    monkeypatch.delattr(cv2, 'currentParallelFramework', raising=False)
    monkeypatch.delenv('OPENCV_PARALLEL_BACKEND', raising=False)
    monkeypatch.delenv('OPENCV_PARALLEL_PRIORITY_LIST', raising=False)
    monkeypatch.setattr(cv2, 'getBuildInformation', lambda: f'General configuration\n  Parallel framework:            {framework}\n')
    with deferred_warp_threads(3):
        assert registration._warp_thread_budget() == lent
    assert registration._warp_thread_budget() == 1

    if framework == 'pthreads':
        with deferred_warp_threads(3):
            monkeypatch.setenv('OPENCV_PARALLEL_BACKEND', 'ONETBB')
            assert registration._warp_thread_budget() == 3
            monkeypatch.setenv('OPENCV_PARALLEL_PRIORITY_LIST', 'tbb,custom_pool')
            assert registration._warp_thread_budget() == 1
        monkeypatch.setattr(cv2, 'currentParallelFramework', lambda: 'GCD', raising=False)
        with deferred_warp_threads(3):
            assert registration._warp_thread_budget() == 1
            monkeypatch.setattr(cv2, 'currentParallelFramework', lambda: 'TBB')
            with deferred_warp_threads(1):
                assert registration._warp_thread_budget() == 1
            assert registration._warp_thread_budget() == 3


def test_installed_opencv_lends_warp_threads_on_a_bounded_backend(monkeypatch):
    monkeypatch.delenv('OPENCV_PARALLEL_BACKEND', raising=False)
    monkeypatch.delenv('OPENCV_PARALLEL_PRIORITY_LIST', raising=False)
    fw = next((line.partition(':')[2] for line in cv2.getBuildInformation().splitlines() if line.partition(':')[0].strip() == 'Parallel framework'), '')
    bounded = registration._bounded_backend_name(cv2.currentParallelFramework() if hasattr(cv2, 'currentParallelFramework') else fw)
    with deferred_warp_threads(3):
        assert registration._warp_thread_budget() == (3 if bounded else 1)


def test_deep_perf_predicates_area_gpu_and_streaming_hash(tmp_path, monkeypatch):
    from core import _ecc_area_gpu as area_mod

    rgb = np.zeros((16, 20, 3), dtype=np.uint16)
    assert oa._is_bgr_rev(rgb[..., ::-1]) and gpu_is_bgr_rev(rgb[..., ::-1])
    for bad in (rgb, rgb[:, ::2, :], rgb[::2, :, :], rgb[:, ::-1, :], rgb[..., ::2]):
        assert not oa._is_bgr_rev(bad) and not gpu_is_bgr_rev(bad)
    gpu = ExactAreaGpu()
    assert gpu.resize(rgb[:, ::2, :], (8, 8)) is None and gpu._cl is None

    for dt in (np.uint8, np.uint16):
        for layout in ("contig", "bgr_rev", "strided"):
            s = _textured_rgb(64, 96, dtype=dt, seed=19)
            arr = s if layout == "contig" else (s[..., ::-1] if layout == "bgr_rev" else s[::2, 1::2, :])
            assert oa._hash_pixels(arr, None) == hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()
            big = _textured_rgb(1200, 1200, dtype=dt, seed=23)
            barr = big[..., ::-1] if layout == "bgr_rev" else big
            assert oa._hash_pixels(barr, None) == hashlib.sha256(np.ascontiguousarray(barr).tobytes()).hexdigest()
            calls = [0]
            with pytest.raises(RegistrationCancelled):
                oa._hash_pixels(barr, lambda: (calls.__setitem__(0, calls[0] + 1), calls[0] >= 3)[1])

    # Area GPU memmap test (skips if OpenCL ExactAreaGpu unavailable)
    probe_img, dsize = _textured_rgb(1530, 1965, dtype=np.uint16, seed=7), (262, 204)
    if ExactAreaGpu().resize(probe_img, dsize) is None:
        pytest.skip("OpenCL ExactAreaGpu unavailable on host")
    for dt in (np.uint8, np.uint16):
        if dt == np.uint8:
            monkeypatch.setattr(area_mod, "_MIN_SOURCE_BYTES", 0)
        img = _textured_rgb(1530, 1965, dtype=dt, seed=7)
        bin_p = tmp_path / f"raw_{dt.__name__}.bin"
        mm = np.memmap(bin_p, dtype=dt, mode="w+", shape=img.shape)
        mm[:] = img
        mm.flush()
        del mm
        ro = np.memmap(bin_p, dtype=dt, mode="r", shape=img.shape)
        try:
            bgr_rev = ro[..., ::-1]
            actual = ExactAreaGpu().resize(bgr_rev, dsize)
            assert actual is not None and actual.flags.c_contiguous
            np.testing.assert_array_equal(actual, cv2.resize(bgr_rev, dsize, interpolation=cv2.INTER_AREA))
        finally:
            if getattr(ro, "_mmap", None) is not None:
                ro._mmap.close()


def test_alignment_kernels_bgr_rev_parallel_and_perspective_warp_owned(monkeypatch):
    if not kernels.available():
        pytest.skip("Numba alignment kernels unavailable")
    base = _textured_rgb(544, 640, dtype=np.uint16, seed=31)
    bgr_rev0 = base[..., ::-1]
    contig0 = np.ascontiguousarray(bgr_rev0)
    contig1 = cv2.warpAffine(contig0, np.float32([[1.0, 0.0, 3.25], [0.0, 1.0, -2.5]]), (640, 544), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    bgr_rev1 = np.ascontiguousarray(contig1[..., ::-1])[..., ::-1]
    contig1 = np.ascontiguousarray(bgr_rev1)

    g_par = oa._gray16(bgr_rev0, None)
    with deferred_warp_threads(1):
        g_ser = oa._gray16(contig0, None)
        dh_ser, fd_ser = oa._down_half(g_ser, None), oa.fast_downsize(g_ser, None)
        w_tr_ser = oa._warp(contig0, 3.25, -2.5, None)
    np.testing.assert_array_equal(g_par, g_ser)
    np.testing.assert_array_equal(oa._down_half(g_par, None), dh_ser)
    np.testing.assert_array_equal(oa.fast_downsize(g_par, None), fd_ser)
    np.testing.assert_array_equal(oa._warp(bgr_rev0, 3.25, -2.5, None), w_tr_ser)

    f8 = (2.75, -1.5, 320.0, 272.0, 1.25, 1.008, 1.008, 1.0)
    with deferred_warp_threads(1):
        w_al_ser = oa._warp_alignment(contig0, f8, None)
        mask_ser = oa.alignment_valid_mask(oa.AlignmentTransform(0, f8, f8, oa.SourceFingerprint(contig0.shape, contig0.dtype.str, "x"), 0))
    np.testing.assert_array_equal(oa._warp_alignment(bgr_rev0, f8, None), w_al_ser)
    np.testing.assert_array_equal(oa.alignment_valid_mask(oa.AlignmentTransform(0, f8, f8, oa.SourceFingerprint(bgr_rev0.shape, bgr_rev0.dtype.str, "x"), 0)), mask_ser)

    plan_rev = oa.estimate_alignment_plan([bgr_rev0, bgr_rev1], max_shift_ratio=0.05, rotation=2.0, magnification=2.0)
    used_threads, gray_rows = set(), kernels.gray16_u16_rows
    monkeypatch.setattr(oa.os, "cpu_count", lambda: 4)
    monkeypatch.setattr(kernels, "gray16_u16_rows", lambda *a: (used_threads.add(get_ident()), gray_rows(*a))[1])
    serial = ImageRegistration("openfocus", defer_warps=True, parameters={"max_shift_ratio": 0.05, "rotation": 2.0, "magnification": 2.0})
    serial.process([contig0, contig1], thread_count=1)
    assert used_threads == {get_ident()}
    for t_rev, t_ctg in zip(plan_rev.transforms, serial.alignment_plan.transforms):
        assert t_rev.f8 == t_ctg.f8 and t_rev.source.sha256 == t_ctg.source.sha256
    np.testing.assert_array_equal(oa.apply_alignment(bgr_rev1, plan_rev.transforms[1]), oa.apply_alignment(contig1, serial.alignment_plan.transforms[1]))

    for dt in (np.uint8, np.uint16):
        for lend in (1, 4):
            bgr_rev = _textured_rgb(560, 640, dtype=dt, seed=41)[..., ::-1]
            orig = np.ascontiguousarray(bgr_rev)
            for mat, flags_kw in (
                (np.array([[1, 0, -17], [0, 1, -11], [0, 0, 1]], dtype=np.float32), {}),
                (np.array([[1.003, -0.008, 4.25], [0.006, 0.997, -3.5], [2e-5, -1e-5, 1.0]], dtype=np.float32), {"borderMode": cv2.BORDER_CONSTANT}),
            ):
                warp = PerspectiveWarp(_perspective_source(bgr_rev, bgr_rev, None), tuple(mat.flat), mat.dtype.str, (600, 530))
                with deferred_warp_threads(lend):
                    actual = warp(bgr_rev)
                assert actual.flags.c_contiguous
                np.testing.assert_array_equal(actual, cv2.warpPerspective(orig, mat, (600, 530), flags=cv2.INTER_LANCZOS4, **flags_kw))
                actual[0, 0] ^= 1
                np.testing.assert_array_equal(bgr_rev, orig)


@pytest.mark.parametrize("accelerate_ecc", [False, True])
def test_ecc_registration_direct_rgb16_tiff_and_callable_threads(tmp_path, accelerate_ecc):
    h, w = 1080, 1920
    base_rgb = _textured_rgb(h, w, dtype=np.uint16, seed=53)
    paths, contig_frames = [], []
    for idx in range(3):
        m = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), 0.15 * idx, 1.0 + 0.002 * idx)
        m[0, 2] += 2.4 * idx
        m[1, 2] -= 1.6 * idx
        warped = cv2.warpAffine(base_rgb, m, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        p = tmp_path / f"frame_{idx:02d}.tif"
        tifffile.imwrite(str(p), warped, photometric="rgb", compression=None, rowsperstrip=h)
        paths.append(str(p))
        contig_frames.append(np.ascontiguousarray(warped[..., ::-1]))

    ok, msg, loaded, _ = ImageStackLoader().load_from_filepaths(paths)
    assert ok, msg
    mapped = map_native_rgb_tiffs(loaded)
    assert all(is_direct_rgb_tiff(f) for f in mapped)
    reg_m = ImageRegistration("ecc", downscale_width=1024, defer_warps=True, accelerate_ecc=accelerate_ecc)
    reg_c = ImageRegistration("ecc", downscale_width=1024, defer_warps=True, accelerate_ecc=accelerate_ecc)
    out_m, out_c = reg_m.process(mapped, thread_count=2), reg_c.process(contig_frames, thread_count=2)
    st_m, st_c = reg_m.alignment_plan.stages[0], reg_c.alignment_plan.stages[0]
    assert st_m.dsize == st_c.dsize and st_m.bounds == st_c.bounds
    np.testing.assert_array_equal(st_m.matrices, st_c.matrices)
    digests = [hashlib.sha256(memoryview(f).cast('B')).hexdigest() for f in contig_frames]
    for st in (st_m, st_c):
        assert all(s.digest_kind == 'pixel' for s in st.sources) and [s.sha256 for s in st.sources] == digests
    for fr_m, fr_c in zip(out_m, out_c, strict=True):
        np.testing.assert_array_equal(resolve_frame(fr_m), resolve_frame(fr_c))

    if not accelerate_ecc:
        assert oa._alignment_workers(128) == 1
        with deferred_warp_threads(lambda: 2):
            assert oa._alignment_workers(1_000_000) == 2
            bgr_rev = _textured_rgb(560, 640, dtype=np.uint16, seed=67)[..., ::-1]
            cmat = np.array([[1, 0, -5], [0, 1, -4], [0, 0, 1]], dtype=np.float32)
            actual = PerspectiveWarp(_perspective_source(bgr_rev, bgr_rev, None), tuple(cmat.flat), cmat.dtype.str, (620, 540))(bgr_rev)
            np.testing.assert_array_equal(actual, cv2.warpPerspective(np.ascontiguousarray(bgr_rev), cmat, (620, 540), flags=cv2.INTER_LANCZOS4))
        with deferred_warp_threads(lambda: (_ for _ in ()).throw(RuntimeError("boom"))):
            assert oa._alignment_workers(1_000_000) == 1


def test_openfocus_registration_forwards_progress_callback():
    frames = [_textured_rgb(48, 48, seed=s) for s in (1, 2, 3)]
    seen = []
    ImageRegistration(method='openfocus').process(
        frames, progress_callback=lambda done, total: seen.append((done, total)))
    assert seen
    assert all(done <= total for done, total in seen)
    dones = [done for done, _ in seen]
    assert all(b >= a for a, b in zip(dones, dones[1:]))
    assert seen[-1] == (3, 3)
