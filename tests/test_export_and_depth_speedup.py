"""Regression tests for GIF reduced-JPEG decoding, 8K->4K DCT threshold, and uint8 depth overlay."""
from __future__ import annotations

import cv2
import numpy as np

from core import stack_video_export as sve
from core.source_frames import SourceFrame, _fingerprint


def _jpeg_source(tmp_path, name, height, width, seed=11):
    path = tmp_path / name
    arr = np.random.default_rng(seed).integers(0, 256, (height, width, 3), dtype=np.uint8)
    ok, buf = cv2.imencode(".jpg", arr, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
    assert ok
    path.write_bytes(buf.tobytes())
    return SourceFrame(path=str(path), page=0, fingerprint=_fingerprint(str(path)),
                       shape=(height, width, 3), dtype=np.dtype(np.uint8), preview=None)


def test_reduced_jpeg_threshold_2x_hits_4k_and_guards_empty_bounds(tmp_path, monkeypatch):
    # 2048x1364 -> 960x640 has ratio = 2.133 (same ratio as 8192x5464 -> 3840x2160)
    frame = _jpeg_source(tmp_path, "src.jpg", 1364, 2048)
    flags = []
    real_imdecode = cv2.imdecode
    monkeypatch.setattr(cv2, "imdecode",
                        lambda data, flag: (flags.append(flag), real_imdecode(data, flag))[1])

    out = sve._try_fast_reduced_jpeg(frame, 960, 640, has_annotations=False, linear_dng_metadata=None)
    assert out is not None
    assert flags == [cv2.IMREAD_REDUCED_COLOR_2]
    assert out.shape == (682, 1024, 3)

    flags.clear()
    assert sve._try_fast_reduced_jpeg(frame, 1100, 740, has_annotations=False, linear_dng_metadata=None) is None
    assert sve._try_fast_reduced_jpeg(frame, None, None, has_annotations=False, linear_dng_metadata=None) is None
    assert sve._try_fast_reduced_jpeg(frame, 0, 0, has_annotations=False, linear_dng_metadata=None) is None
    assert flags == []


def test_gif_worker_uses_reduced_jpeg_and_falls_back_when_guarded(tmp_path, monkeypatch):
    from ui.workers._export_workers import GifSaverWorker

    frame = _jpeg_source(tmp_path, "gif.jpg", 2560, 2600)
    reduced_calls, full_calls = [], []
    real_reduced = sve._try_fast_reduced_jpeg
    monkeypatch.setattr(
        sve, "_try_fast_reduced_jpeg",
        lambda *a, **kw: (reduced_calls.append(a[1]), real_reduced(*a, **kw))[1],
    )
    import core.workers as workers_mod
    real_resolve = workers_mod.resolve_frame
    monkeypatch.setattr(
        workers_mod, "resolve_frame",
        lambda *a, **kw: (full_calls.append(1), real_resolve(*a, **kw))[1],
    )

    small_preset = min((k for k, v in sve.RESOLUTION_PRESETS.items() if v and v > 0),
                       key=lambda k: sve.RESOLUTION_PRESETS[k])
    out_gif = tmp_path / "fast.gif"
    worker = GifSaverWorker([frame, frame], str(out_gif), 0.2, None, "raw", resolution=small_preset)
    worker.run()
    assert out_gif.is_file() and out_gif.stat().st_size > 0
    assert len(reduced_calls) == 2 and full_calls == []

    reduced_calls.clear()
    out_orig = tmp_path / "orig.gif"
    worker_orig = GifSaverWorker([frame], str(out_orig), 0.2, None, "raw", resolution="original")
    worker_orig.run()
    assert out_orig.is_file() and len(full_calls) == 1


def test_depth_overlay_uint8_addweighted_matches_float32_and_handles_gray_and_mask():
    from dialogs.depthmap import _depth_color_pixels

    rng = np.random.default_rng(7)
    values = rng.random((96, 128), dtype=np.float32)
    mask = np.ones((96, 128), dtype=bool)
    mask[:16, :16] = False
    colored = _depth_color_pixels(values, mask, dict(
        colormap="jet", invert=False, gamma=1.0, stops=None, opacity=0.4, overlay=None, overlay_metadata=None,
    ), values=values)

    for base in (
        rng.integers(0, 256, (96, 128, 3), dtype=np.uint8),
        rng.integers(0, 256, (96, 128), dtype=np.uint8),
    ):
        opts = dict(colormap="jet", invert=False, gamma=1.0, stops=None,
                    opacity=0.4, overlay=base, overlay_metadata=None)
        out = _depth_color_pixels(values, mask, opts, values=values)
        base_bgr = cv2.cvtColor(base, cv2.COLOR_GRAY2BGR) if base.ndim == 2 else base
        ref = np.clip(base_bgr.astype(np.float32) * 0.6 + colored.astype(np.float32) * 0.4, 0, 255).astype(np.uint8)
        ref[~mask] = base_bgr[~mask]
        assert out.dtype == np.uint8 and out.shape == (96, 128, 3)
        assert int(np.abs(out.astype(np.int16) - ref.astype(np.int16)).max()) <= 1
        np.testing.assert_array_equal(out[~mask], base_bgr[~mask])
