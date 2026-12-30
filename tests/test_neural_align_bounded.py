"""Bounded-memory and DCT-scale regressions for alignment and neural StackMFF.

Covers the desktop ``cache_clear`` guard, JPEG DCT-scaled alignment eligibility
and memory bound for pre-scaled (load scale below 1.0) stacks, sub-pixel
alignment accuracy on a scaled JPEG stack, and the bounded staging invariants
shared by the neural StackMFF back-ends.
"""
import os
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from core import openfocus_alignment as alignment


def _texture(h, w, seed=7):
    rng = np.random.default_rng(seed)
    low = rng.integers(0, 65536, (h // 8 + 1, w // 8 + 1), dtype=np.uint16)
    up = cv2.resize(low, (w, h), interpolation=cv2.INTER_CUBIC).astype(np.int32)
    fine = rng.integers(0, 2048, (h, w), dtype=np.int32) - 1024
    return np.clip(up + fine, 0, 65535).astype(np.uint16)


def _write_jpeg(path, image):
    from PIL import Image
    Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB)).save(path, format='JPEG', quality=92)


def _scaled_jpeg_frames(tmp_path, count, scale, w=2560, h=1920, seed=31):
    """A textured JPEG stack scanned at a load scale below 1.0."""
    from core.source_frames import scan_source
    gray = _texture(h + 96, w + 96, seed)
    full = np.repeat((gray >> 8).astype(np.uint8)[:, :, None], 3, axis=2)
    frames = []
    for i in range(count):
        dx, dy = 3 * i, 2 * i
        crop = full[48 + dy:48 + dy + h, 48 + dx:48 + dx + w]
        path = tmp_path / f'sf_{i:02d}.jpg'
        _write_jpeg(path, crop)
        frames.extend(scan_source(path, scale=scale))
    return frames


# ---------------------------------------------------------------------------
# Desktop cache invalidation must not raise on a plain (uncached) method.
# ---------------------------------------------------------------------------

def test_invalidate_annotation_caches_tolerates_plain_pixmap_method():
    import main
    window = SimpleNamespace(
        _wipe_pix_cache={'a': object()},
        get_or_create_source_pixmap=lambda index: None,
    )
    main.OpenFocus.invalidate_annotation_caches(window)
    assert window._wipe_pix_cache == {}


def test_invalidate_annotation_caches_calls_cache_clear_when_present():
    import main
    cleared = []

    def pixmap(index):
        return None

    pixmap.cache_clear = lambda: cleared.append(True)
    window = SimpleNamespace(_wipe_pix_cache=None, get_or_create_source_pixmap=pixmap)
    main.OpenFocus.invalidate_annotation_caches(window)
    assert cleared == [True]


# ---------------------------------------------------------------------------
# JPEG DCT-scaled alignment eligibility and memory bound.
# ---------------------------------------------------------------------------

def test_dct_proxy_dims_use_ceil_of_the_native_raster():
    frame = SimpleNamespace(native_shape=(1921, 2561, 3), shape=(1344, 1792, 3))
    assert alignment._jpeg_dct_proxy_dims(frame, 2) == (961, 1281)
    assert alignment._jpeg_dct_proxy_dims(frame, 4) == (481, 641)
    # Falls back to the logical shape when no native raster is recorded.
    plain = SimpleNamespace(native_shape=(), shape=(1024, 1024, 3))
    assert alignment._jpeg_dct_proxy_dims(plain, 2) == (512, 512)


def test_dct_scale_qualifies_pre_scaled_jpeg_stack(tmp_path):
    frames = _scaled_jpeg_frames(tmp_path, count=2, scale=0.7)
    h, w = alignment._alignment_stack_geometry(frames)
    # A load scale of 0.7 still decodes 1/2 of the full JPEG as a proxy.
    assert alignment._jpeg_alignment_dct_scale(frames, w, h) == 0.5


def test_dct_scale_never_exceeds_the_load_scale(tmp_path):
    small = _scaled_jpeg_frames(tmp_path, count=2, scale=0.2, w=640, h=360)
    assert alignment._jpeg_alignment_dct_scale(small, *small[0].shape[1::-1]) == 1.0
    large = _scaled_jpeg_frames(tmp_path, count=2, scale=0.4, w=4400, h=2200)
    assert alignment._jpeg_alignment_dct_scale(large, *large[0].shape[1::-1]) == 0.25


@pytest.mark.parametrize('scale,size', [(0.7, (2560, 1920)), (0.5, (2560, 1920)), (0.2, (640, 360))])
def test_downsampled_jpeg_stack_aligns_and_resolves(tmp_path, scale, size):
    """The aligner's own fingerprint must accept the frames it was made from."""
    from core.registration import ImageRegistration
    from core.source_frames import resolve_frame
    frames = _scaled_jpeg_frames(tmp_path, count=3, scale=scale, w=size[0], h=size[1])
    aligned = ImageRegistration('openfocus', defer_warps=True).process(frames)
    assert len(aligned) == 3
    assert len({resolve_frame(frame).shape for frame in aligned}) == 1


def test_downsampled_jpeg_fingerprint_still_rejects_other_sources(tmp_path):
    from core.source_frames import resolve_frame, scan_source
    frames = _scaled_jpeg_frames(tmp_path, count=2, scale=0.5)
    fingerprint = alignment.estimate_alignment_plan(frames, reference_frame=1).transforms[0].source
    assert fingerprint.digest_kind == 'file'
    pixels = resolve_frame(frames[0])
    fingerprint.validate_pixels(pixels, source=frames[0])
    fingerprint.validate_pixels(pixels)
    other_scale = scan_source(frames[0].path, scale=0.25)[0]
    for wrong in (frames[1], other_scale):
        with pytest.raises(ValueError, match='identity changed'):
            fingerprint.validate_pixels(pixels, source=wrong)
    with pytest.raises(ValueError, match='pixels changed'):
        fingerprint.validate_pixels(resolve_frame(frames[1]))


def test_dct_scale_rejects_a_raster_too_small_for_the_dct_factor(tmp_path):
    frames = _scaled_jpeg_frames(tmp_path, count=2, scale=1.0, w=1200, h=1100)
    h, w = alignment._alignment_stack_geometry(frames)
    # 1/2 would leave a long side of 600, below the 1024 refinement cap.
    assert alignment._jpeg_alignment_dct_scale(frames, w, h) == 1.0


def test_jpeg_proxy_decode_peak_is_bounded(tmp_path, monkeypatch):
    frames = _scaled_jpeg_frames(tmp_path, count=2, scale=0.7)
    h, w = alignment._alignment_stack_geometry(frames)
    assert alignment._jpeg_alignment_dct_scale(frames, w, h) < 1.0

    captured = []
    real = alignment._alignment_memory

    def spy(height, width, decode_peak, plane_limit=None):
        captured.append((height, width, decode_peak))
        return real(height, width, decode_peak, plane_limit)

    monkeypatch.setattr(alignment, '_alignment_memory', spy)
    alignment.estimate_alignment_plan(frames, reference_frame=1)

    est_h, est_w, decode_peak = captured[0]
    # The plan is sized for the DCT proxy plus its encoded file buffer, never
    # the full-resolution raster.
    assert (est_h, est_w) == alignment._jpeg_dct_proxy_dims(frames[0], 2)
    assert decode_peak == os.path.getsize(frames[0].path) + est_h * est_w * 3
    assert decode_peak < alignment._decode_bytes(frames[0])


def test_scaled_jpeg_dct_alignment_matches_full_resolution(tmp_path, monkeypatch):
    frames = _scaled_jpeg_frames(tmp_path, count=4, scale=0.7)
    h, w = frames[0].shape[:2]
    corners = np.array([[0., 0.], [w - 1., 0.], [0., h - 1.], [w - 1., h - 1.]])

    def corner_errors(monkeypatch_scale):
        if monkeypatch_scale is not None:
            monkeypatch.setattr(alignment, '_jpeg_alignment_dct_scale',
                                lambda *args: monkeypatch_scale)
        plan = alignment.estimate_alignment_plan(frames, reference_frame=1)
        out = []
        for transform in plan.transforms:
            f8 = np.asarray(transform.f8, dtype=np.float64)
            u, v = alignment.map_coords(alignment.gpu_params(f8), corners[:, 0], corners[:, 1])
            out.append(np.column_stack([np.asarray(u).ravel(), np.asarray(v).ravel()]))
        return out

    dct = corner_errors(None)
    full = corner_errors(1.0)
    assert all(float(np.abs(d - f).max()) < 0.5 for d, f in zip(dct, full))


# ---------------------------------------------------------------------------
# Neural StackMFF bounded staging invariants.
# ---------------------------------------------------------------------------

def test_tiled_output_bytes_is_a_finite_bound():
    from fusion_methods import stackmff_v2_tiled as v2t
    base = v2t.tiled_output_bytes(512, 512, 3, 0)
    assert base > 0
    assert v2t.tiled_output_bytes(512, 512, 3, 4) > base


class _FakeTiledSource:
    """Minimal source recording per-tile reads for ``_stage_tile_planes``."""

    def __init__(self, items, mixed_16=False):
        self.items = items
        self.mixed_16 = mixed_16
        self.reads = []

    def get(self, index, region=None):
        self.reads.append(index)
        return self.items[index]


def test_stage_tile_planes_is_tile_bounded_and_reads_each_frame_once():
    from fusion_methods import stackmff_v2_tiled as v2t
    rng = np.random.default_rng(5)
    items = [rng.integers(0, 255, (64, 64, 3), dtype=np.uint8) for _ in range(5)]
    source = _FakeTiledSource(items)
    planes = v2t._stage_tile_planes(source, (0, 0, 64, 64), None)
    # Staging is bounded to one tile-sized batch, read once per source frame.
    assert planes.shape == (1, 5, 64, 64)
    assert planes.dtype == np.float32
    assert source.reads == list(range(5))
    assert 0.0 <= float(planes.min()) and float(planes.max()) <= 1.0


def test_v4_shares_v3_bounded_staging_and_blend():
    from fusion_methods import stackmffv3, stackmffv4
    assert stackmffv4._stage_gray is stackmffv3._stage_gray
    assert stackmffv4._blend_tile is stackmffv3._blend_tile