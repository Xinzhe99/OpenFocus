"""Bounded-memory behaviour of the GFF and GFG-FGF fusion paths.

Covers the no-kernel CPU fallback (band-streamed OpenCV parity against the
full-frame computation, RAM-bounded frame workers, serial streaming guards)
and the GPU frame-outer macro-strip planners, halo/window coordinate math,
and full-frame vs macro-strip parity (skipped cleanly without OpenCL).
"""
import numpy as np
import pytest

import fusion_methods.gff as gff
import fusion_methods.gfg_fgf as gfg_fgf
from core import resource_policy

try:
    import fusion_methods._openfocus_gpu_gff as gpu_gff
    import fusion_methods._openfocus_gpu_gfg as gpu_gfg
    from fusion_methods._openfocus_gpu import gpu_available

    _GPU_IMPORT_ERROR = None
except Exception as exc:  # pragma: no cover - environments without OpenCL deps
    gpu_gff = gpu_gfg = gpu_available = None
    _GPU_IMPORT_ERROR = exc

_MIB = 1024 * 1024


def _stack(shape, count=5, dtype=np.uint8, seed=11, channels=3):
    """Frames with a sharp texture band at a different height each frame."""
    rng = np.random.default_rng(seed)
    height, width = shape[:2]
    top = 255 if dtype == np.uint8 else (65535 if dtype == np.uint16 else 1.0)
    dims = (height, width) if channels == 1 else (height, width, channels)
    band = max(1, height // count)
    frames = []
    for i in range(count):
        frame = (rng.random(dims) * top * 0.4).astype(dtype)
        y0 = (i * band) % max(1, height - band)
        y1 = min(height, y0 + band)
        frame[y0:y1] = (rng.random((y1 - y0,) + dims[1:]) * top).astype(dtype)
        frames.append(frame)
    return frames


def _max_abs_diff(left, right):
    return float(np.abs(left.astype(np.float64) - right.astype(np.float64)).max())


# --------------------------------------------------------------------------
# CPU: GFF no-kernel band streaming parity
# --------------------------------------------------------------------------

@pytest.mark.parametrize('shape,dtype,tol', [
    ((256, 320), np.uint8, 1.0),
    ((600, 400), np.uint8, 1.0),   # exercises multi-band Pass 2 (>512 rows)
    ((520, 384), np.uint16, 0.05),
    ((300, 256), np.float32, 1e-3),
], ids=['u8-256x320', 'u8-600x400', 'u16-520x384', 'f32-300x256'])
def test_gff_no_kernels_banded_matches_full_frame(monkeypatch, shape, dtype, tol):
    """Band-streamed no-kernel Pass 2 must match the full-frame OpenCV pass."""
    monkeypatch.setattr(gff, '_load_kernels', lambda: None)
    stack = _stack(shape, dtype=dtype)
    got = gff.gff_impl(stack, None, kernel_size=31, thread_count=1)
    monkeypatch.setattr(gff, '_FULL_BAND_H', 1 << 20)
    ref = gff.gff_impl(stack, None, kernel_size=31, thread_count=1)
    assert got.dtype == ref.dtype
    assert _max_abs_diff(got, ref) <= tol


def test_gff_no_kernels_grayscale_matches_full_frame(monkeypatch):
    monkeypatch.setattr(gff, '_load_kernels', lambda: None)
    stack = _stack((256, 320), dtype=np.uint8, channels=1)
    got = gff.gff_impl(stack, None, kernel_size=31, thread_count=1)
    monkeypatch.setattr(gff, '_FULL_BAND_H', 1 << 20)
    ref = gff.gff_impl(stack, None, kernel_size=31, thread_count=1)
    # GFF replicates a gray source across three identical channels.
    assert got.shape == (256, 320, 3)
    assert _max_abs_diff(got, ref) <= 1.0


def test_gff_no_kernels_thread_count_invariance(monkeypatch):
    monkeypatch.setattr(gff, '_load_kernels', lambda: None)
    stack = _stack((256, 320))
    single = gff.gff_impl(stack, None, kernel_size=15, thread_count=1)
    multi = gff.gff_impl(stack, None, kernel_size=15, thread_count=8)
    np.testing.assert_array_equal(multi, single)


# --------------------------------------------------------------------------
# CPU: RAM-bounded frame workers
# --------------------------------------------------------------------------

def test_frame_workers_pass_through_for_small_fast_sources(monkeypatch):
    stack = _stack((64, 64), count=2)
    assert gff.memory_bounded_frame_workers(stack, 64 * 64, 8) == 8
    assert gff.memory_bounded_frame_workers(stack, 64 * 64, 1) == 1


def test_frame_workers_hard_cap_for_large_decodes(monkeypatch):
    import core.source_frames as source_frames
    monkeypatch.setattr(source_frames, 'frame_resolution_bytes',
                        lambda frame, metadata_only=False: 40 * _MIB)
    monkeypatch.setattr(resource_policy, 'probe_memory', lambda: None)
    monkeypatch.setattr(resource_policy, 'ram_ceiling', lambda snap: 10 ** 12)
    # Generous budget still hard-caps lazy >=32 MiB sources at 2 workers.
    assert gff.memory_bounded_frame_workers([None, None], 4096, 8) == 2
    # Tight budget: floor(budget / slot) with slot = decode + 32 B/px.
    monkeypatch.setattr(resource_policy, 'ram_ceiling', lambda snap: 45 * _MIB)
    assert gff.memory_bounded_frame_workers([None, None], 1000, 8) == 1


def test_frame_workers_budget_bound_for_large_images(monkeypatch):
    import core.source_frames as source_frames
    monkeypatch.setattr(source_frames, 'frame_resolution_bytes',
                        lambda frame, metadata_only=False: _MIB)
    monkeypatch.setattr(resource_policy, 'probe_memory', lambda: None)
    pixels = 2_000_000
    slot = _MIB + pixels * 32
    monkeypatch.setattr(resource_policy, 'ram_ceiling', lambda snap: 5 * slot)
    # >=1 MPix bounds workers by budget even for small decodes (no hard cap 2).
    assert gff.memory_bounded_frame_workers([None, None], pixels, 8) == 5


def _worker_spy(monkeypatch, module, capped=1):
    recorded = {}
    real = module.memory_bounded_frame_workers

    def spy(frames, pixels, workers):
        recorded['pixels'] = pixels
        recorded['workers'] = workers
        return min(workers, capped)

    monkeypatch.setattr(module, 'memory_bounded_frame_workers', spy)
    return recorded, real


def test_gff_impl_applies_memory_bound(monkeypatch):
    monkeypatch.setattr(gff, '_load_kernels', lambda: None)
    recorded, real = _worker_spy(monkeypatch, gff)
    stack = _stack((128, 160), count=3)
    out = gff.gff_impl(stack, None, kernel_size=15, thread_count=4)
    assert recorded['workers'] == 4 and recorded['pixels'] == 128 * 160
    ref = gff.gff_impl(stack, None, kernel_size=15, thread_count=1)
    np.testing.assert_array_equal(out, ref)
    assert real is not None


def test_gfg_impl_applies_memory_bound(monkeypatch):
    monkeypatch.setattr(gfg_fgf, '_load_kernels', lambda: None)
    recorded, real = _worker_spy(monkeypatch, gfg_fgf)
    stack = _stack((128, 160), count=3)
    out = gfg_fgf.gfgfgf_impl(stack, kernel_size=7, thread_count=4)
    assert recorded['workers'] == 4 and recorded['pixels'] == 128 * 160
    ref = gfg_fgf.gfgfgf_impl(stack, kernel_size=7, thread_count=1)
    np.testing.assert_array_equal(out, ref)
    assert real is not None


# --------------------------------------------------------------------------
# CPU: serial streaming guards keep results identical
# --------------------------------------------------------------------------

def test_gff_serial_streaming_matches_parallel(monkeypatch):
    monkeypatch.setattr(gff, '_load_kernels', lambda: None)
    stack = _stack((200, 300), count=4)
    ref = gff.gff_impl(stack, None, kernel_size=15, thread_count=2)
    monkeypatch.setattr(gff, '_SERIAL_FRAME_PIXELS', 50_000)
    got = gff.gff_impl(stack, None, kernel_size=15, thread_count=2)
    np.testing.assert_array_equal(got, ref)


def test_gfg_serial_pass3_matches_parallel(monkeypatch):
    monkeypatch.setattr(gfg_fgf, '_load_kernels', lambda: None)
    stack = _stack((200, 300), count=4)
    ref = gfg_fgf.gfgfgf_impl(stack, kernel_size=7, thread_count=2)
    monkeypatch.setattr(gff, '_SERIAL_FRAME_PIXELS', 50_000)
    got = gfg_fgf.gfgfgf_impl(stack, kernel_size=7, thread_count=2)
    np.testing.assert_array_equal(got, ref)


def test_gfg_no_kernels_dtype_parity(monkeypatch):
    """GFG no-kernel CPU path stays deterministic across dtypes and workers."""
    monkeypatch.setattr(gfg_fgf, '_load_kernels', lambda: None)
    for dtype, scale, out_dtype in ((np.uint8, 255, np.uint8),
                                    (np.uint16, 65535, np.float32),
                                    (np.float32, 1.0, np.float32)):
        rng = np.random.default_rng(5)
        stack = [(rng.random((96, 128, 3)) * scale).astype(dtype) for _ in range(3)]
        single = gfg_fgf.gfgfgf_impl(stack, kernel_size=7, thread_count=1)
        multi = gfg_fgf.gfgfgf_impl(stack, kernel_size=7, thread_count=4)
        np.testing.assert_array_equal(multi, single)
        assert single.dtype == out_dtype


# --------------------------------------------------------------------------
# GPU: macro-strip planners and coordinate math (no device needed)
# --------------------------------------------------------------------------

@pytest.mark.parametrize('module,per_row_mult,halo', [
    pytest.param('gff', 96, 90, id='gff'),
    pytest.param('gfg', 32, 24, id='gfg'),
])
def test_plan_macro_strip_h(module, per_row_mult, halo):
    mod = gpu_gff if module == 'gff' else gpu_gfg
    plan = mod._plan_macro_strip_h
    reserve = mod._WORKSPACE_RESERVE_BYTES
    width = 96
    per_row = per_row_mult * width
    huge = 1 << 40

    # 16-aligned, within [64, height], padded strip fits the VRAM budget.
    limit = reserve + 400 * per_row
    strip_h = plan(1000, width, halo, limit, huge)
    assert strip_h % mod._STRIP_ALIGN == 0
    assert mod._STRIP_MIN_H <= strip_h <= 1000
    assert (strip_h + 2 * halo) * per_row + reserve <= limit

    # Generous budget: full height floored to the alignment.
    assert plan(1000, width, halo, huge, huge) == (1000 // 16) * 16
    # Budget too small for the minimum strip: no usable plan.
    assert plan(1000, width, halo, reserve + (63 + 2 * halo) * per_row, huge) is None
    # Sub-minimum images fuse as a single strip when it fits.
    assert plan(48, width, halo, huge, huge) == 48
    # Device single-allocation cap bounds the row budget.
    assert plan(1000, width, halo, huge, 16 * width * 400) == (
        min(400 - 2 * halo, 1000) // 16) * 16


def test_macro_strip_tiling_and_halo_margins():
    """Strips tile the image and pads keep full-width halos except at edges."""
    for mod, halo in ((gpu_gff, 90), (gpu_gfg, 24)):
        height, width, strip_h = 1000, 96, 128
        strips = [(s, min(height, s + strip_h)) for s in range(0, height, strip_h)]
        assert strips[0][0] == 0 and strips[-1][1] == height
        assert all(prev[1] == nxt[0] for prev, nxt in zip(strips, strips[1:]))
        for y0, y1 in strips:
            py0, py1 = max(0, y0 - halo), min(height, y1 + halo)
            if y0 - halo < 0:
                assert py0 == 0  # pad edge coincides with the true image edge
            else:
                assert y0 - py0 >= halo
            if y1 + halo > height:
                assert py1 == height
            else:
                assert py1 - y1 >= halo


def test_gfg_strip_sub_windows_cover_bilinear_support():
    """Pass-2 sub4/ab/mab windows cover every row the upsample can sample."""
    mod = gpu_gfg
    height, width, halo = 1000, 96, 24
    sub = mod._GF_SUB
    r_sub = max(1, mod._GF_RADIUS // sub)
    strip_h = 128
    strips = [(s, min(height, s + strip_h)) for s in range(0, height, strip_h)]
    for y0, y1 in strips:
        pad_y0 = max(0, y0 - halo)
        strip_ph = min(height, y1 + halo) - pad_y0
        assert strip_ph % sub == 0
        strip_hs = strip_ph // sub
        iy0, iy1 = y0 - pad_y0, y1 - pad_y0
        q_lo, q_hi = iy0 // sub, iy1 // sub
        m_lo, m_hi = max(0, q_lo - 1), min(strip_hs, q_hi + 1)
        a_lo, a_hi = max(0, q_lo - 2), min(strip_hs, q_hi + 2)
        s4_lo, s4_hi = max(0, q_lo - 3), min(strip_hs, q_hi + 3)
        for y in range(iy0, iy1):
            fy = (y + 0.5) * strip_hs / strip_ph - 0.5
            r0 = min(max(int(np.floor(fy)), 0), strip_hs - 1)
            r1 = min(r0 + 1, strip_hs - 1)
            assert m_lo <= r0 < m_hi and m_lo <= r1 < m_hi
        for m in range(m_lo, m_hi):
            for dy in (-r_sub, 0, r_sub):
                assert a_lo <= _reflect101(m + dy, strip_hs) < a_hi
        for a in range(a_lo, a_hi):
            for dy in (-r_sub, 0, r_sub):
                assert s4_lo <= _reflect101(a + dy, strip_hs) < s4_hi


def _reflect101(i, n):
    if i < 0:
        return -i
    if i >= n:
        return 2 * (n - 1) - i
    return i


# --------------------------------------------------------------------------
# GPU: full-frame vs forced macro-strip parity (needs an OpenCL device)
# --------------------------------------------------------------------------

def _gpu_skip():
    if _GPU_IMPORT_ERROR is not None:
        pytest.skip(f'GPU fusion modules unavailable: {_GPU_IMPORT_ERROR}')
    if not gpu_available():
        pytest.skip('No OpenCL GPU is available')


def _stable_ram(monkeypatch):
    """Decouple host-staging admission from the machine's momentary free RAM."""
    monkeypatch.setattr(resource_policy, 'ram_ceiling', lambda _snap: 4 * 1024 ** 3)


def _gff_strip_limit(width):
    # Exactly enough rows for a 64-row strip plus its 2*90-row halo.
    return gpu_gff._WORKSPACE_RESERVE_BYTES + (64 + 2 * 90) * 96 * width


def _gfg_strip_limit(width):
    return gpu_gfg._WORKSPACE_RESERVE_BYTES + (64 + 2 * 24) * 32 * width


@pytest.mark.parametrize('height', [600, 601], ids=['div4', 'odd'])
def test_gff_gpu_macro_strip_matches_full_frame(height, monkeypatch):
    _gpu_skip()
    _stable_ram(monkeypatch)
    frames = _stack((height, 96))
    full = gpu_gff.GpuGff().fuse(frames, None, 31)
    gpu_gff._STRIP_LIMIT_OVERRIDE = _gff_strip_limit(96)
    try:
        strip = gpu_gff.GpuGff().fuse(frames, None, 31)
    finally:
        gpu_gff._STRIP_LIMIT_OVERRIDE = None
    assert strip.dtype == full.dtype
    assert _max_abs_diff(strip, full) <= 1.0


def test_gfg_gpu_macro_strip_matches_full_frame(monkeypatch):
    _gpu_skip()
    _stable_ram(monkeypatch)
    frames = _stack((600, 96))
    full = gpu_gfg.GpuGfg().fuse(frames, None, 7, 0.0)
    gpu_gfg._STRIP_LIMIT_OVERRIDE = _gfg_strip_limit(96)
    try:
        strip = gpu_gfg.GpuGfg().fuse(frames, None, 7, 0.0)
    finally:
        gpu_gfg._STRIP_LIMIT_OVERRIDE = None
    assert _max_abs_diff(strip, full) <= 1.0


def test_gfg_gpu_strip_end_to_end_matches_cpu(monkeypatch):
    _gpu_skip()
    _stable_ram(monkeypatch)
    frames = _stack((600, 96))
    cpu = gfg_fgf.gfgfgf_impl(frames, kernel_size=7, thread_count=1)
    progress = []
    gpu_gfg._STRIP_LIMIT_OVERRIDE = _gfg_strip_limit(96)
    try:
        got = gfg_fgf.gfgfgf_impl(frames, kernel_size=7, use_gpu=True, thread_count=1,
                                  progress_callback=lambda c, t: progress.append((c, t)))
    finally:
        gpu_gfg._STRIP_LIMIT_OVERRIDE = None
    assert _max_abs_diff(got, cpu) <= 1.0
    codes = [c for c, _ in progress]
    assert codes == sorted(codes)
    assert progress[-1][0] == progress[-1][1]


def test_gff_gpu_strip_end_to_end_matches_cpu(monkeypatch):
    _gpu_skip()
    _stable_ram(monkeypatch)
    frames = _stack((600, 96))
    cpu = gff.gff_impl(frames, None, kernel_size=31, thread_count=1)
    gpu_gff._STRIP_LIMIT_OVERRIDE = _gff_strip_limit(96)
    try:
        got = gff.gff_impl(frames, None, kernel_size=31, use_gpu=True, thread_count=1)
    finally:
        gpu_gff._STRIP_LIMIT_OVERRIDE = None
    assert _max_abs_diff(got, cpu) <= 1.0


def test_gfg_gpu_strip_odd_height_falls_back_to_cpu(monkeypatch):
    """Non-4-divisible GFG heights cannot stream sub-resolution strips."""
    _gpu_skip()
    _stable_ram(monkeypatch)
    frames = _stack((601, 96))
    cpu = gfg_fgf.gfgfgf_impl(frames, kernel_size=7, thread_count=1)
    gpu_gfg._STRIP_LIMIT_OVERRIDE = _gfg_strip_limit(96)
    try:
        got = gfg_fgf.gfgfgf_impl(frames, kernel_size=7, use_gpu=True, thread_count=1)
    finally:
        gpu_gfg._STRIP_LIMIT_OVERRIDE = None
    np.testing.assert_array_equal(got, cpu)