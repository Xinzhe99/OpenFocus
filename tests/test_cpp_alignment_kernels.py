from pathlib import Path
import subprocess
import sys
import textwrap

import numpy as np
import pytest

import core._alignment_kernels as ak
import core._native as native_mod
from core import resource_policy
from core.openfocus_alignment import (
    apply_alignment,
    apply_alignment_region,
    apply_translation,
    estimate_alignment_plan,
    estimate_translation_plan,
)

_REPO_ROOT = Path(__file__).resolve().parents[1]


def _disable_native(monkeypatch):
    monkeypatch.setattr(ak, "load_native", lambda: None)


def _run_py_subprocess(code):
    res = subprocess.run(
        [sys.executable, "-c", textwrap.dedent(code)],
        cwd=_REPO_ROOT, capture_output=True, text=True, check=False,
    )
    assert res.returncode == 0, f"stdout:\n{res.stdout}\nstderr:\n{res.stderr}"


def _mock_resources(monkeypatch):
    monkeypatch.setattr(
        resource_policy,
        "probe_resources",
        lambda *a, **kw: resource_policy.ResourceSnapshot(
            available_ram=16 * 1024**3,
            total_ram=32 * 1024**3,
            physical_cores=4,
            logical_cpus=8,
            physical_cores_known=True,
            commit_headroom=16 * 1024**3,
        ),
    )


def _assert_cpp_matches_fallback(monkeypatch, run_fn):
    cpp_res = run_fn()
    _disable_native(monkeypatch)
    nb_res = run_fn()
    for a, b in zip(cpp_res, nb_res):
        assert np.array_equal(a, b)


def test_swap_rgb_and_inplace_parity(monkeypatch):
    rng = np.random.default_rng(1)
    src_u8 = rng.integers(0, 256, (37, 53, 3), dtype=np.uint8)
    src_u16 = rng.integers(0, 65536, (37, 53, 3), dtype=np.uint16)

    def run():
        out_u8, out_u16 = np.empty_like(src_u8), np.empty_like(src_u16)
        ak.swap_rgb_to_bgr_rows_u8(src_u8, out_u8, 0, 37)
        ak.swap_rgb_to_bgr_rows_u16(src_u16, out_u16, 0, 37)
        inp_u8, inp_u16 = src_u8.copy(), src_u16.copy()
        ak.swap_bgr_inplace_rows_u8(inp_u8, 3, 29)
        ak.swap_bgr_inplace_rows_u16(inp_u16, 3, 29)
        return out_u8, out_u16, inp_u8, inp_u16

    _assert_cpp_matches_fallback(monkeypatch, run)


@pytest.mark.parametrize("shape", [(41, 57), (41, 57, 3), (41, 57, 4), (41, 57, 2)])
def test_gray16_and_downsize_parity(monkeypatch, shape):
    rng = np.random.default_rng(2)
    img_u8 = rng.integers(0, 256, shape, dtype=np.uint8)
    img_u16 = rng.integers(0, 65536, shape, dtype=np.uint16)
    oh, ow = (shape[0] + 1) // 2, (shape[1] + 1) // 2
    g16_ref = ak.gray16_u16(img_u16, np.empty(shape[:2], dtype=np.uint16))

    def run():
        g8 = ak.gray16_u8(img_u8, np.empty(shape[:2], dtype=np.uint16))
        g16 = ak.gray16_u16(img_u16, np.empty(shape[:2], dtype=np.uint16))
        out = [g8, g16, ak.down_half(g16_ref)]
        fast = np.empty((oh, ow), dtype=np.uint16)
        ak.fast_downsize_u16_rows(g16_ref, fast, 0, oh)
        out.append(fast)
        if len(shape) == 3 and shape[2] >= 3:
            out.append(ak.gray16_u8(img_u8[..., ::-1], np.empty(shape[:2], dtype=np.uint16)))
        return out

    _assert_cpp_matches_fallback(monkeypatch, run)


@pytest.mark.parametrize("dtype", [np.uint8, np.uint16])
@pytest.mark.parametrize("shape", [(45, 61), (45, 61, 3), (45, 61, 4)])
def test_warp_translation_and_similarity_parity(monkeypatch, dtype, shape):
    rng = np.random.default_rng(3)
    img = rng.integers(0, 256 if dtype == np.uint8 else 65536, shape, dtype=dtype)
    dx, dy = np.float32(2.35), np.float32(-1.75)
    tx, ty, cx, cy = np.float32(1.4), np.float32(-0.9), np.float32(30.0), np.float32(22.0)
    p08, p0c, p18, p1c = np.float32(0.015), np.float32(0.014), np.float32(1.012), np.float32(1.011)

    def run():
        t_out, s_out = np.empty_like(img), np.empty_like(img)
        ak.warp_int_rows(img, t_out, dx, dy, 0, shape[0])
        ak.warp_alignment_int_rows(img, s_out, tx, ty, cx, cy, p08, p0c, p18, p1c, 0, shape[0])
        mask = np.empty(shape[:2], dtype=np.bool_)
        ak.valid_mask_rows(mask, shape[0], shape[1], tx, ty, cx, cy, p08, p0c, p18, p1c, 0, shape[0])
        res = [t_out, s_out, mask]
        if dtype == np.uint16:
            res.append(ak.warp_u16(img, dx, dy))
        if len(shape) == 3 and shape[2] == 3:
            rev_t, rev_s = np.empty_like(img), np.empty_like(img)
            ak.warp_int_rows_bgr_rev(img[..., ::-1], rev_t, dx, dy, 0, shape[0])
            ak.warp_alignment_int_rows_bgr_rev(
                img[..., ::-1], rev_s, tx, ty, cx, cy, p08, p0c, p18, p1c, 0, shape[0])
            res.extend((rev_t, rev_s))
        return res

    _assert_cpp_matches_fallback(monkeypatch, run)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("shape", [(33, 47), (33, 47, 3)])
def test_warp_alignment_float_and_region_parity(monkeypatch, dtype, shape):
    img = np.random.default_rng(4).random(shape, dtype=dtype)
    tx, ty, cx, cy = np.float32(22.4), np.float32(18.9), np.float32(23.5), np.float32(16.5)
    p08, p0c, p18, p1c = np.float32(-0.012), np.float32(-0.011), np.float32(0.985), np.float32(0.986)
    src_y0 = 6
    band = img[src_y0:]
    out_shape = (15, 21) if len(shape) == 2 else (15, 21, shape[2])
    band_u16 = (img * 65535.0).astype(np.uint16)[src_y0:]

    def run():
        full = np.empty_like(img)
        ak.warp_alignment_float_rows(img, full, tx, ty, cx, cy, p08, p0c, p18, p1c, 0, shape[0])
        reg = np.empty(out_shape, dtype=dtype)
        ak.warp_alignment_region_float_rows(
            band, reg, shape[0], shape[1], src_y0, 8, 9, tx, ty, cx, cy, p08, p0c, p18, p1c, 0, 15)
        reg_u16_s = np.empty(out_shape, dtype=np.uint16)
        reg_u16_t = np.empty(out_shape, dtype=np.uint16)
        ak.warp_alignment_region_int_rows(
            band_u16, reg_u16_s, shape[0], shape[1], src_y0, 8, 9,
            tx, ty, cx, cy, p08, p0c, p18, p1c, 0, 15)
        ak.warp_translation_region_int_rows(
            band_u16, reg_u16_t, shape[0], shape[1], src_y0, 8, 9,
            np.float32(1.5), np.float32(-0.75), 0, 15)
        res = [full, reg, reg_u16_s, reg_u16_t]
        if len(shape) == 3:
            rev_s = np.empty(out_shape, dtype=np.uint16)
            rev_t = np.empty(out_shape, dtype=np.uint16)
            band_rev = np.ascontiguousarray(band_u16[..., ::-1])
            ak.warp_alignment_region_int_rows_bgr_rev(
                band_rev, rev_s, shape[0], shape[1], src_y0, 8, 9,
                tx, ty, cx, cy, p08, p0c, p18, p1c, 0, 15)
            ak.warp_translation_region_int_rows_bgr_rev(
                band_rev, rev_t, shape[0], shape[1], src_y0, 8, 9,
                np.float32(1.5), np.float32(-0.75), 0, 15)
            res.extend((rev_s, rev_t))
        return res

    _assert_cpp_matches_fallback(monkeypatch, run)


@pytest.mark.parametrize('shape', [(5, 5), (97, 126), (184, 257), (513, 767)])
def test_refinement_strided_edges_and_subpixel_gradients(monkeypatch, shape):
    from core import openfocus_alignment as alignment

    if not hasattr(ak.load_native(), 'of_align_sample_gradient'):
        pytest.skip('Native alignment refinement unavailable')
    h, w = shape
    rng = np.random.default_rng(842)
    src = rng.integers(0, 65536, (h, w * 2), dtype=np.uint16)[::-1, ::2]
    src[:3, :3] = 65535
    x = rng.uniform(0, w, 513).astype(np.float32)
    y = rng.uniform(0, h, 513).astype(np.float32)
    x[:6] = [-1., 0., 1.5, w - 1., w - .125, w]
    y[:6] = [0., 0., .25, h - 1., h - .125, h]
    blurred = alignment._blur5(src)
    sampled = alignment._sample5(src, x, y)
    _disable_native(monkeypatch)
    np.testing.assert_array_equal(blurred, alignment._blur5(src))
    np.testing.assert_array_equal(sampled, alignment._sample5(src, x, y))


def test_scoring_refine_and_perspective_parity(monkeypatch):
    rng = np.random.default_rng(5)
    a = rng.integers(0, 65536, (96, 112), dtype=np.uint16)
    b = rng.integers(0, 65536, (96, 112), dtype=np.uint16)
    a_s = rng.integers(0, 65536, (96, 128), dtype=np.uint16)[:, :112]
    b_s = rng.integers(0, 65536, (96, 128), dtype=np.uint16)[:, :112]
    xs = np.linspace(10.0, 90.0, 20, dtype=np.float32)
    ys = np.linspace(12.0, 80.0, 18, dtype=np.float32)
    ref_patch = a[12:30, 10:30].copy()
    k = 12
    p08 = rng.uniform(-0.02, 0.02, k).astype(np.float32)
    p18 = rng.uniform(0.98, 1.02, k).astype(np.float32)
    tx, ty = rng.uniform(-3.0, 3.0, k).astype(np.float32), rng.uniform(-3.0, 3.0, k).astype(np.float32)
    cx, cy = rng.uniform(50.0, 60.0, k).astype(np.float32), rng.uniform(44.0, 52.0, k).astype(np.float32)
    idx = np.arange(k, dtype=np.int64)
    cx_tab = np.array([55.0, 56.0, 57.0], dtype=np.float32)
    cy_tab = np.array([47.0, 48.0, 49.0], dtype=np.float32)
    p08_tab = np.array([[-0.01, 0.0, 0.01], [0.0, 0.01, -0.01]], dtype=np.float32)
    p18_tab = np.array([[1.0, 1.01, 0.99], [1.01, 1.0, 1.02]], dtype=np.float32)
    inv = np.array([[1.0, 0.002, 0.5], [-0.001, 1.0, -0.25], [1e-5, -2e-5, 1.0]], dtype=np.float64)

    def run():
        ref = ak.refine_level(a, b, np.float32(1.0), np.float32(-0.5), np.float32(3.0), np.float32(1.0), 48)
        ref_strided = ak.refine_level(a_s, b_s, np.float32(1.0), np.float32(-0.5), np.float32(2.0), np.float32(0.5), 40)
        ssum, ssq, cnt = np.zeros(k, np.int64), np.zeros(k, np.int64), np.zeros(k, np.int64)
        ak.score_chunk_u16(ref_patch, b_s, xs, ys, p08, p08.copy(), p18, p18.copy(), tx, ty, cx, cy, idx, ssum, ssq, cnt)
        out_k, out_sc = np.empty(2, dtype=np.int64), np.empty(2, dtype=np.float32)
        ak.score_grid_4d_slice(ref_patch, b_s, xs, ys, np.float32(55.0), np.float32(47.0),
                               cx_tab, cy_tab, p08_tab, p18_tab, 3, 3, 3, 2, 0, 54, out_k, out_sc, 0)
        edge = ak.perspective_has_rounding_edge(inv, 0, 16, 0, 16, 65536.0, 1e-4)
        return np.array(ref), np.array(ref_strided), ssum, ssq, cnt, out_k[:1], out_sc[:1], np.array(edge)

    _assert_cpp_matches_fallback(monkeypatch, run)


def test_grid_scoring_rounds_wide_coordinates_before_mapping(monkeypatch):
    _disable_native(monkeypatch)
    origin = 1 << 24
    xs = np.array([origin + 1, origin + 3, origin + 5], dtype=np.int64)
    ys = np.array([origin + 1], dtype=np.int64)
    cx = np.array([origin], dtype=np.float32)
    cy = np.array([origin - 4, origin], dtype=np.float32)
    image = np.array([[100, 300, 200, 700, 500, 900]], dtype=np.uint16)
    out_k, out_sc = np.empty(1, dtype=np.int64), np.empty(1, dtype=np.float32)
    ak.score_grid_4d_slice(
        image[:, [0, 4, 4]], image, xs, ys, np.float32(0), np.float32(0), cx, cy,
        np.zeros((1, 1), np.float32), np.ones((1, 1), np.float32),
        1, 2, 1, 1, 0, 2, out_k, out_sc, 0,
    )
    assert out_k[0] == 1 and out_sc[0] == 0.0


def test_end_to_end_alignment_and_memmap_parity(monkeypatch, tmp_path):
    _mock_resources(monkeypatch)
    rng = np.random.default_rng(7)
    base = np.zeros((160, 192, 3), dtype=np.uint16)
    yy, xx = np.mgrid[0:160, 0:192]
    pat = 25000.0 + 15000.0 * np.sin(xx * 0.17) * np.cos(yy * 0.13) + 8000.0 * np.sin((xx + yy) * 0.09)
    for c in range(3):
        base[..., c] = np.clip(pat + c * 1500.0 + rng.normal(0, 120, (160, 192)), 0, 65535).astype(np.uint16)

    mm_path = tmp_path / "img.mmap"
    mm = np.memmap(mm_path, dtype=np.uint16, mode="w+", shape=base.shape)
    mm[:] = np.roll(base, shift=(2, -3), axis=(0, 1))
    mm.flush()
    mm_ro = np.memmap(mm_path, dtype=np.uint16, mode="r", shape=base.shape)

    def run(target):
        plan = estimate_alignment_plan([base, target], rotation=2.0, magnification=3.0)
        tplan = estimate_translation_plan([base, target])
        return (
            len(plan.transforms),
            plan.transforms[1].f8,
            tplan.transforms[1].dx,
            tplan.transforms[1].dy,
            apply_alignment(target, plan.transforms[1]),
            apply_translation(target, tplan.transforms[1]),
            apply_alignment_region(target, plan.transforms[1], 20, 24, 80, 64),
        )

    cpp_res = run(mm_ro)
    _disable_native(monkeypatch)
    nb_res = run(mm_ro)
    assert cpp_res[0] == nb_res[0] == 2
    assert cpp_res[1:4] == nb_res[1:4]
    for a, b in zip(cpp_res[4:], nb_res[4:]):
        assert np.array_equal(a, b)
    del mm, mm_ro


def test_alignment_triggers_zero_numba_compilations():
    _run_py_subprocess("""
        import numpy as np
        from core import _native, _alignment_kernels as ak
        from core.openfocus_alignment import (
            estimate_alignment_plan, apply_alignment, estimate_translation_plan, apply_translation
        )
        assert _native.load_native() is not None
        assert hasattr(_native.load_native(), "of_align_gray16_rows")

        try:
            from numba.core.dispatcher import Dispatcher
            orig = Dispatcher.compile
            compiles = []
            def spy(self, sig):
                compiles.append(self.py_func.__name__)
                return orig(self, sig)
            Dispatcher.compile = spy
        except Exception:
            compiles = []

        yy, xx = np.mgrid[0:128, 0:160]
        a = np.clip(30000 + 18000 * np.sin(xx * 0.19) * np.cos(yy * 0.14), 0, 65535).astype(np.uint16)
        b = np.roll(a, shift=(2, -2), axis=(0, 1))
        plan = estimate_alignment_plan([a, b], rotation=2.0, magnification=3.0)
        tplan = estimate_translation_plan([a, b])
        _ = apply_alignment(b, plan.transforms[1])
        _ = apply_translation(b, tplan.transforms[1])
        assert len(compiles) == 0, f"Unexpected Numba compilations: {compiles}"
    """)


def test_import_alignment_kernels_defers_numba_when_native_loaded():
    if native_mod.load_native() is None:
        pytest.skip("C++17 _openfocus_native module not compiled")
    _run_py_subprocess("""
        import sys
        import core._alignment_kernels as ak
        assert ak.available() is True
        assert 'numba' not in sys.modules, 'numba should stay deferred until fallback'
    """)


def test_alignment_kernels_available_false_and_numpy_fallback_on_llvmlite_oserror():
    _run_py_subprocess("""
        import builtins
        import numpy as np
        from core import _native
        _native.load_native = lambda: None

        orig_import = builtins.__import__
        def fail_numba(name, globals=None, locals=None, fromlist=(), level=0):
            if (name == 'llvmlite.binding' or name.startswith('llvmlite.binding.')
                    or (name == 'llvmlite' and 'binding' in (fromlist or ()))):
                raise OSError('broken llvmlite.binding')
            return orig_import(name, globals, locals, fromlist, level)

        builtins.__import__ = fail_numba
        import core._alignment_kernels as ak
        assert ak.available() is False
        from core.registration import ImageRegistration
        f0 = np.random.default_rng(17).integers(0, 256, (64, 80, 3), dtype=np.uint8)
        f1 = np.roll(f0, shift=(2, -1), axis=(0, 1))
        out = ImageRegistration('openfocus', defer_warps=True).process([f0, f1], thread_count=1)
        assert len(out) == 2
    """)


def test_score_grid_4d_parallel_matches_slice_and_tie_breaks():
    if not ak.has_grid_4d_parallel():
        pytest.skip("Native 4D parallel grid scoring unavailable")
    rng = np.random.default_rng(23)
    ref = rng.integers(0, 65536, (96, 112), dtype=np.uint16)
    img_b = rng.integers(0, 65536, (96, 128), dtype=np.uint16)[:, :112]
    xs = np.arange(4.0, 108.0, 4.0, dtype=np.float32)
    ys = np.arange(4.0, 92.0, 4.0, dtype=np.float32)
    n0, n1, n2, n3 = 5, 5, 3, 3
    total = n0 * n1 * n2 * n3  # 225
    # Near-identity tables: every candidate's transformed sample box overlaps
    # the 96x112 grid, so all 225 slots contribute a score.
    cx_tab = np.linspace(54.0, 58.0, n0, dtype=np.float32)
    cy_tab = np.linspace(46.0, 50.0, n1, dtype=np.float32)
    p08_tab = np.linspace(-0.01, 0.01, n2 * n3, dtype=np.float32).reshape(n3, n2)
    p18_tab = np.linspace(0.995, 1.005, n2 * n3, dtype=np.float32).reshape(n3, n2)
    tx0, ty0 = np.float32(0.5), np.float32(-0.5)

    def score(ref_img, b_img, k_start, k_stop, threads):
        return ak.score_grid_4d_parallel(
            ref_img, b_img, xs, ys, tx0, ty0, cx_tab, cy_tab, p08_tab, p18_tab,
            n0, n1, n2, n3, k_start, k_stop, threads)

    out_k = np.empty(1, dtype=np.int64)
    out_sc = np.empty(1, dtype=np.float32)
    ak.score_grid_4d_slice(ref, img_b, xs, ys, tx0, ty0, cx_tab, cy_tab,
                           p08_tab, p18_tab, n0, n1, n2, n3, 0, total,
                           out_k, out_sc, 0)
    slice_k, slice_sc = int(out_k[0]), out_sc[0]
    assert slice_k >= 0
    for threads in (1, 2, 4, 8):
        par = score(ref, img_b, 0, total, threads)
        assert par is not None
        assert int(par[0]) == slice_k, (threads, par, slice_k)
        assert np.float32(par[1]) == slice_sc, (threads, par, slice_sc)

    # Uniform image: every overlapping candidate scores exactly 0.0, so the
    # winner must be the lowest k deterministically, whatever the thread count.
    flat = np.full((96, 112), 1024, dtype=np.uint16)
    for threads in (1, 4, 8):
        par = score(flat, flat, 0, total, threads)
        assert par is not None
        assert int(par[0]) == 0 and np.float32(par[1]) == np.float32(0.0), (threads, par)

    par = score(ref, img_b, 7, 7, 4)
    assert par is not None
    assert int(par[0]) == -1 and par[1] == float('inf')
