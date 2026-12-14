"""Bit-exact parity and wiring tests for the GFG-FGF C++ kernels.

Every kernel exported by ``cpp/gfg_kernels.*`` is compared against the Numba
reference and the pure-NumPy fallback tier across shapes, dtypes (uint8,
uint16, float32; 2-D gray, 3-channel BGR, 4-channel BGRA), and ROI/band edge
cases. The Python kernel module is also verified to import and run cleanly
with numba blocked - including the ``gfgfgf_impl`` end-to-end path - and the
native bindings are checked structurally against the ``of_gfg_*`` symbols the
Python dispatcher references.
"""
import hashlib
import re
import subprocess
import sys
import textwrap
from pathlib import Path

import numpy as np
import pytest

from core import _native
from fusion_methods import _gfg_kernels as K

_REPO_ROOT = Path(__file__).resolve().parents[1]

_NUMBA_AVAILABLE = bool(K._HAS_NUMBA)

_BLOCK_NUMBA_CODE = textwrap.dedent('''
    import sys

    class _BlockNumba:
        def find_spec(self, fullname, path=None, target=None):
            root = fullname.split('.')[0]
            if root in ('numba', 'llvmlite'):
                raise ImportError(root + ' is blocked in this test')
            return None

    sys.meta_path.insert(0, _BlockNumba())
''')


def _require_native():
    mod = _native.load_native()
    if mod is None:
        pytest.skip('Native module not built')
    return mod


def _run_py_subprocess(code, *, timeout=900):
    return subprocess.run(
        [sys.executable, '-c', textwrap.dedent(code)],
        cwd=_REPO_ROOT, capture_output=True, text=True, encoding='utf-8', timeout=timeout,
    )


def _assert_f32_bits_equal(actual, expected, what):
    actual = np.ascontiguousarray(actual)
    expected = np.ascontiguousarray(expected)
    np.testing.assert_array_equal(actual.view(np.uint32), expected.view(np.uint32), err_msg=what)


# --------------------------------------------------------------------------
# Shared scenario: every exported kernel on one deterministic input set.
# --------------------------------------------------------------------------

def _build_inputs(h, w, seed):
    rng = np.random.default_rng(seed)
    u8 = rng.integers(0, 256, (h, w), dtype=np.uint8)
    u16 = rng.integers(0, 65536, (h, w), dtype=np.uint16)
    f32 = (rng.random((h, w)) * 0.8 + 0.1).astype(np.float32)
    u8_bgr = rng.integers(0, 256, (h, w, 3), dtype=np.uint8)
    u8_bgra = rng.integers(0, 256, (h, w, 4), dtype=np.uint8)
    u16_bgr = rng.integers(0, 65536, (h, w, 3), dtype=np.uint16)
    f32_bgr = (rng.random((h, w, 3)) * 0.9).astype(np.float32)
    return {
        'gray': f32,
        'raw_sets': [(u8, 0), (u16, 1), (f32, 2), (u8_bgr, 0), (u8_bgra, 0),
                     (u16_bgr, 1), (f32_bgr, 2)],
        'idm': rng.integers(0, 3, (h, w), dtype=np.int32),
        'idx': rng.integers(0, 4, (h, w), dtype=np.int32),
        'weight': (rng.random((h, w)) * 0.5).astype(np.float32),
        'gx': (rng.random((h, w)) - 0.5).astype(np.float32),
        'gy': (rng.random((h, w)) - 0.5).astype(np.float32),
        'afm': (rng.random((h, w)) * 0.7).astype(np.float32),
    }


def _run_scenario(res, inputs, h, w):
    """Call every exported kernel once, appending comparable results in order."""
    gray = inputs['gray']
    lut = np.arange(256, dtype=np.float32) / np.float32(255.0)
    empty_lut = np.empty(0, dtype=np.float32)
    thr = 0.005
    hs, ws = h // 4, w // 4
    has_area4 = h >= 4 and w >= 4

    def lut_for(mode):
        return lut if mode == 0 else empty_lut

    for raw, mode in inputs['raw_sets']:
        out = np.empty((h, w), np.float32)
        K.extract_channel_rows(raw, 1, lut_for(mode), mode, out, 0, h)
        res.append(out)
        out_band = np.full((h, w), np.nan, np.float32)
        lo, hi = min(1, h), max(1, h - 1)
        if hi > lo:
            K.extract_channel_rows(raw, 2, lut_for(mode), mode, out_band, lo, hi)
        res.append(out_band)

    res.append(float(K.scharr_focus_score_rows(gray, 1, max(1, h - 1))))
    res.append(float(K.scharr_focus_score_exact(gray)))
    res.append(float(K.scharr_focus_score_rows(gray, 0, h)))

    res.append(K.gfg_gradient_exact(gray, thr))

    for ksize in (1, 3, 7):
        ia_full = np.full((h, w), np.nan, np.float32)
        K.gfg_focus_ia_rows(gray, ksize, thr, ia_full, 0, h)
        res.append(ia_full)
        if h > 2:
            ia_band = np.full((h, w), np.nan, np.float32)
            K.gfg_focus_ia_rows(gray, ksize, thr, ia_band, 1, h - 1)
            res.append(ia_band)

    if has_area4:
        for ksize in (1, 5):
            I_sub = np.full((hs, ws), np.nan, np.float32)
            p_sub = np.full((hs, ws), np.nan, np.float32)
            K.gfg_focus_ia_area4_rows(gray, ksize, thr, I_sub, p_sub, 0, hs)
            res.append(I_sub)
            res.append(p_sub)
            for raw, mode in inputs['raw_sets'][:4]:
                I_roi = np.full((hs, ws), np.nan, np.float32)
                p_roi = np.full((hs, ws), np.nan, np.float32)
                K.area4_channel_and_mask_roi(raw, lut_for(mode), mode, 1, inputs['idm'],
                                             2, 0, 0, hs, ws, I_roi, p_roi, 0, hs)
                res.append(I_roi)
                res.append(p_roi)

    if has_area4:
        I_sub = np.full((hs, ws), np.nan, np.float32)
        p_sub = np.full((hs, ws), np.nan, np.float32)
        K.gfg_focus_ia_area4_rows(gray, 3, thr, I_sub, p_sub, 0, hs)
        if ws > 1:
            p_sub[:, 0] = 0.0
        ma_full, mb_full = K.fgf_coeffs_exact(I_sub, p_sub, 1, 0.3)
        res.append(ma_full)
        res.append(mb_full)
        ma_q, mb_q = K.fgf_coeffs_exact(I_sub, p_sub, 2, 0.3)
        res.append(K.fgf_apply_q(ma_q, I_sub, mb_q))
        # The x4 upsample kernels need the exact_div4 grid alignment that
        # gfgfgf_impl enforces (h % 4 == 0 and w % 4 == 0).
        div4 = (h % 4 == 0) and (w % 4 == 0)
        if div4:
            if hs >= 2 and ws >= 3:
                ma_grid, mb_grid = K.fgf_coeffs_exact_roi(
                    I_sub, p_sub, hs, ws, 0, 0, 0, hs, 1, ws - 1, 0, hs, 1, ws - 1, 1, 0.3)
                res.append(ma_grid)
                res.append(mb_grid)
            else:
                ma_grid, mb_grid = ma_full, mb_full

            val = np.zeros((h, w), np.float32)
            sob = np.zeros((h, w), np.float32)
            idx_map = np.zeros((h, w), np.int32)
            # gfgfgf_impl only feeds the full-width grid (4 * ws == w) to the
            # sobel decision pass; the ROI grid feeds the accumulator below.
            for frame_i, first in ((0, True), (1, False), (2, False)):
                K.fgf_upsample4_sobel_decision_rows(
                    ma_full, mb_full, gray, val, sob, idx_map, frame_i, 1e-6, first, 0, h)
            res.append(val)
            res.append(sob)
            res.append(idx_map)

            out_x0, out_x1 = 2, w - 2
            acc = np.zeros((h, w, 3), np.float32)
            sum_w = np.zeros((h, w), np.float32)
            for raw, mode in inputs['raw_sets'][:4]:
                acc[:] = 0
                sum_w[:] = 0
                K.upsample4_accum_roi_rows(
                    raw, lut_for(mode), mode, 1, ma_grid, mb_grid, hs, ws,
                    0, hs, 1, ws - 1, out_x0, out_x1, acc, sum_w, 0, h)
                res.append(acc.copy())
                res.append(sum_w.copy())

    val = np.zeros((h, w), np.float32)
    sob = np.zeros((h, w), np.float32)
    idx_map = np.zeros((h, w), np.int32)
    for frame_i, first in ((0, True), (1, False), (2, False)):
        K.gfg_sobel_decision_rows(inputs['afm'], val, sob, idx_map, frame_i, 1e-6, first, 0, h)
    res.append(val)
    res.append(sob)
    res.append(idx_map)

    sob_out = np.empty((h, w), np.float32)
    K.sobel_abs_sum(inputs['gx'], inputs['gy'], sob_out)
    res.append(sob_out)

    wins = np.zeros(4, np.int64)
    ymin = np.full(4, h, np.int32)
    ymax = np.full(4, -1, np.int32)
    xmin = np.full(4, w, np.int32)
    xmax = np.full(4, -1, np.int32)
    res.append(K.active_bboxes_i32_rows(inputs['idx'], 4, 0, h))
    if h > 2:
        res.append(K.active_bboxes_i32_rows(inputs['idx'], 4, 1, h - 1))

    acc = np.zeros((h, w, 3), np.float32)
    sum_w = np.zeros((h, w), np.float32)
    for raw, mode in inputs['raw_sets']:
        acc[:] = 0
        sum_w[:] = 0
        K.accumulate_gfg(raw, lut_for(mode), mode, inputs['weight'], acc, sum_w)
        res.append(acc.copy())
        res.append(sum_w.copy())

    if sum_w.size:
        sum_w[0, 0] = 0.0
        acc[0, 0] = 0.0
    has_zero = bool(K.normalize_gfg_rows(acc, sum_w, 0, h))
    res.append(has_zero)
    res.append(acc.copy())
    res.append(sum_w.copy())
    K.fill_zero_weight_rows(inputs['raw_sets'][0][0], lut, 0, inputs['idm'], sum_w,
                            1, acc, 0, h)
    res.append(acc.copy())
    out_u8 = np.empty((h, w, 3), np.uint8)
    K.quantize_gfg_rows(acc, out_u8, 0, h)
    res.append(out_u8)
    out_f32 = np.empty((h, w, 3), np.float32)
    K.quantize_gfg_rows(acc, out_f32, 0, h)
    res.append(out_f32)


_SCENARIO_SIZES = [(16, 20), (8, 4), (5, 7), (2, 3), (1, 1)]


def _capture_tier(tier, inputs_by_size, monkeypatch):
    if tier == 'numpy':
        monkeypatch.setattr(K, '_gfg_kernel', lambda name: None)
        monkeypatch.setattr(K, '_HAS_NUMBA', False)
    elif tier == 'numba':
        monkeypatch.setattr(K, '_gfg_kernel', lambda name: None)
        monkeypatch.setattr(K, '_HAS_NUMBA', True)
    results = []
    for (h, w), inputs in inputs_by_size.items():
        _run_scenario(results, inputs, h, w)
    return results


def _results_same(actual, expected, what):
    if isinstance(actual, bool) or isinstance(expected, bool):
        assert bool(actual) == bool(expected), what
        return
    actual = np.asarray(actual)
    expected = np.asarray(expected)
    assert actual.shape == expected.shape and actual.dtype == expected.dtype, what
    if actual.dtype == np.float32:
        _assert_f32_bits_equal(actual, expected, what)
    elif actual.dtype.kind == 'f':
        np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-9, err_msg=what)
    else:
        np.testing.assert_array_equal(actual, expected, err_msg=what)


def test_exported_kernel_tiers_agree(monkeypatch):
    inputs_by_size = {(h, w): _build_inputs(h, w, 1000 + h * 31 + w)
                      for h, w in _SCENARIO_SIZES}
    auto_results = _capture_tier('auto', inputs_by_size, monkeypatch)
    numpy_results = _capture_tier('numpy', inputs_by_size, monkeypatch)
    for index, (auto, numpy) in enumerate(zip(auto_results, numpy_results)):
        _results_same(numpy, auto, f'tier mismatch at result #{index}')
    if not _NUMBA_AVAILABLE:
        pytest.skip('numba unavailable in this process; NumPy tier already compared')
    numba_results = _capture_tier('numba', inputs_by_size, monkeypatch)
    for index, (numba_value, numpy_value) in enumerate(zip(numba_results, numpy_results)):
        _results_same(numba_value, numpy_value, f'numba/NumPy mismatch at result #{index}')
    for index, (numba_value, auto_value) in enumerate(zip(numba_results, auto_results)):
        _results_same(numba_value, auto_value, f'active-tier mismatch at result #{index}')


# --------------------------------------------------------------------------
# numba-free import and operation.
# --------------------------------------------------------------------------

_BLOCK_NUMBA_MODULES_CODE = textwrap.dedent('''
    import sys

    sys.modules['numba'] = None
    sys.modules['llvmlite'] = None
''')


def test_gfg_module_imports_with_numba_blocked():
    code = _BLOCK_NUMBA_MODULES_CODE + textwrap.dedent('''
        import sys

        import numpy as np
        import fusion_methods._gfg_kernels as K
        import fusion_methods._gff_kernels as GFF
        assert 'numba' not in sys.modules or sys.modules['numba'] is None
        assert not K._HAS_NUMBA
        assert GFF.active_bboxes_rows is K.active_bboxes_i32_rows

        rng = np.random.default_rng(11)
        h, w = 12, 16
        u8 = rng.integers(0, 256, (h, w), dtype=np.uint8)
        u8_bgr = rng.integers(0, 256, (h, w, 3), dtype=np.uint8)
        gray = (rng.random((h, w)) * 0.8 + 0.1).astype(np.float32)
        lut = np.arange(256, dtype=np.float32) / np.float32(255.0)
        empty = np.empty(0, np.float32)

        out = np.empty((h, w), np.float32)
        K.extract_channel_rows(u8_bgr, 1, lut, 0, out, 0, h)
        assert out.dtype == np.float32 and np.isfinite(out).all()
        assert 0.0 <= out.min() and out.max() <= 1.0

        score = float(K.scharr_focus_score_exact(gray))
        assert np.isfinite(score)

        grad = K.gfg_gradient_exact(gray, 0.005)
        assert grad.dtype == np.float32 and grad.shape == (h, w)

        ia = K.gfg_focus_ia_exact(gray, 3, 0.005)
        assert ia.dtype == np.float32 and ia.shape == (h, w)

        I_sub = np.empty((h // 4, w // 4), np.float32)
        p_sub = np.empty((h // 4, w // 4), np.float32)
        K.gfg_focus_ia_area4_rows(gray, 3, 0.005, I_sub, p_sub, 0, h // 4)
        mean_a, mean_b = K.fgf_coeffs_exact(I_sub, p_sub, 1, 0.3)
        q = K.fgf_apply_q(mean_a, I_sub, mean_b)
        assert q.shape == I_sub.shape and np.isfinite(q).all()

        val = np.zeros((h, w), np.float32)
        sob = np.zeros((h, w), np.float32)
        idx_map = np.zeros((h, w), np.int32)
        K.gfg_sobel_decision_rows(gray, val, sob, idx_map, 0, 1e-6, True, 0, h)
        K.gfg_sobel_decision_rows(gray, val, sob, idx_map, 1, 1e-6, False, 0, h)

        acc = np.zeros((h, w, 3), np.float32)
        sum_w = np.zeros((h, w), np.float32)
        K.accumulate_gfg(u8_bgr, lut, 0, np.full((h, w), 0.5, np.float32), acc, sum_w)
        assert bool(K.normalize_gfg_rows(acc, sum_w, 0, h)) is False
        out_u8 = np.empty((h, w, 3), np.uint8)
        K.quantize_gfg_rows(acc, out_u8, 0, h)
        assert out_u8.dtype == np.uint8

        wins, ymin, ymax, xmin, xmax = K.active_bboxes_i32_rows(idx_map, 2, 0, h)
        assert wins.dtype == np.int64 and wins.sum() == h * w
        print('IMPORT-OK')
    ''')
    res = _run_py_subprocess(code, timeout=300)
    assert res.returncode == 0, res.stdout + res.stderr
    assert 'IMPORT-OK' in res.stdout


# --------------------------------------------------------------------------
# End-to-end gfgfgf_impl parity with numba blocked.
# --------------------------------------------------------------------------

_E2E_STACK_CODE = textwrap.dedent('''
    import numpy as np

    def build_stack():
        rng = np.random.default_rng(20261214)
        h, w = 48, 64
        base = rng.random((h, w))
        frames = []
        for i in range(3):
            if i == 0:
                plane = np.where(np.arange(w)[None, :] < w // 2, base, rng.random((h, w)))
            elif i == 1:
                plane = np.where(np.arange(w)[None, :] < w // 2, rng.random((h, w)), base)
            else:
                plane = 0.5 * base + 0.5 * rng.random((h, w))
            gray = np.clip(plane * 255.0, 0, 255).astype(np.uint8)
            frames.append(np.stack([gray, gray // 2, np.roll(gray, 5, axis=0)], axis=2))
        return frames
''')


def _e2e_hash_script():
    return _BLOCK_NUMBA_CODE + _E2E_STACK_CODE + textwrap.dedent('''
        import hashlib

        from fusion_methods.gfg_fgf import gfgfgf_impl

        stack = build_stack()
        out = np.ascontiguousarray(np.asarray(gfgfgf_impl(stack, thread_count=1)))
        digest = hashlib.sha256(out.tobytes()).hexdigest()
        print('E2E', digest, out.dtype, *out.shape)
    ''')


def test_gfgfgf_impl_end_to_end_matches_numba_free_run():
    namespace = {}
    exec(_E2E_STACK_CODE, namespace)
    stack = namespace['build_stack']()

    from fusion_methods.gfg_fgf import gfgfgf_impl

    out = np.ascontiguousarray(np.asarray(gfgfgf_impl(stack, thread_count=1)))
    assert out.dtype == np.uint8 and out.shape == (48, 64, 3)
    parent_digest = hashlib.sha256(out.tobytes()).hexdigest()
    parent_tier = ('native' if _native.load_native() is not None
                   else 'numba' if _NUMBA_AVAILABLE else 'numpy')

    res = _run_py_subprocess(_e2e_hash_script(), timeout=900)
    assert res.returncode == 0, res.stdout + res.stderr
    blocked_line = [line for line in res.stdout.splitlines() if line.startswith('E2E')]
    assert len(blocked_line) == 1, res.stdout
    _, blocked_digest, blocked_dtype, height, width, channels = blocked_line[0].split()
    assert blocked_dtype == 'uint8', blocked_line[0]
    assert (int(height), int(width), int(channels)) == (48, 64, 3), blocked_line[0]

    # The numba-free run must also be deterministic on its own.
    res2 = _run_py_subprocess(_e2e_hash_script(), timeout=900)
    assert res2.returncode == 0, res2.stdout + res2.stderr
    blocked_line2 = [line for line in res2.stdout.splitlines() if line.startswith('E2E')]
    assert blocked_line2[0].split()[1] == blocked_digest, 'numba-free gfgfgf_impl is not deterministic'

    assert parent_digest == blocked_digest, (
        f'gfgfgf_impl output differs between the {parent_tier} tier and the '
        'numba-free NumPy tier')


# --------------------------------------------------------------------------
# Structural wiring between the Python dispatcher and the C++ bindings.
# --------------------------------------------------------------------------

def test_cpp_bindings_cover_python_symbols():
    hpp = (_REPO_ROOT / 'cpp' / 'gfg_kernels.hpp').read_text(encoding='utf-8')
    cpp = (_REPO_ROOT / 'cpp' / 'gfg_kernels.cpp').read_text(encoding='utf-8')
    py = (_REPO_ROOT / 'fusion_methods' / '_gfg_kernels.py').read_text(encoding='utf-8')

    assert 'namespace openfocus' in hpp
    assert 'void register_gfg_kernels(nanobind::module_& m);' in hpp
    assert re.search(r'void\s+register_gfg_kernels\s*\(\s*nb::module_&\s*m\s*\)', cpp)

    py_names = set(re.findall(r'of_gfg_[A-Za-z0-9_]+', py))
    assert py_names, 'the Python dispatcher references no of_gfg_* export'
    bound = set(re.findall(r'm\.def\(\s*"(of_gfg_[A-Za-z0-9_]+)"', cpp))
    assert py_names == bound, (
        f'unbound native symbols: {sorted(py_names - bound)}; '
        f'bindings without Python references: {sorted(bound - py_names)}')
    assert cpp.count('nb::gil_scoped_release') >= len(bound)