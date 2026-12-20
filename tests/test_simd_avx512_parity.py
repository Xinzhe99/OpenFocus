"""AVX-512, AVX2 and scalar parity for the runtime-dispatched SIMD row kernels.

The native extension picks AVX-512 at runtime when the CPU supports
AVX-512F/BW/VL. ``OPENFOCUS_SIMD_BACKEND=avx2`` pins the AVX2 entry points and
``set_force_scalar(True)`` selects the scalar code, so every public kernel that
uses the dispatched row functions can be run three ways and compared byte for
byte.

Only the horizontal upsample (one and three channels) and the u8 pyramid output
quantization are dispatched to AVX-512; the downsample rows and the f32 output
row always run on AVX2. Every public kernel that reaches a row function is run
with each backend pinned and once in scalar code and compared byte for byte.
"""

import ctypes
import os
import pickle
import subprocess
import sys

import numpy as np
import pytest

from core import _native

_BACKEND_ENV = "OPENFOCUS_SIMD_BACKEND"

# PROCESSOR_FEATURE_ID value for PF_AVX512F_INSTRUCTIONS_AVAILABLE. It only
# decides whether the test can claim AVX-512 coverage; the C++ runtime check
# (CPUID plus XCR0) is authoritative for the dispatch itself.
_WIN_AVX512F_FEATURE = 41


def _host_reports_avx512() -> bool:
    if sys.platform == "win32":
        try:
            return bool(ctypes.windll.kernel32.IsProcessorFeaturePresent(_WIN_AVX512F_FEATURE))
        except (AttributeError, OSError):
            return False
    try:
        with open("/proc/cpuinfo", encoding="utf-8") as handle:
            return "avx512f" in handle.read()
    except OSError:
        return False


def _require_native():
    mod = _native.load_native()
    if mod is None:
        pytest.skip("native extension is not built")
    mod.set_force_scalar(False)
    if mod.simd_info() == "Scalar":
        pytest.skip("host CPU does not report AVX2")
    return mod


def _require_avx512():
    mod = _require_native()
    if not _host_reports_avx512():
        pytest.skip("host CPU does not report AVX-512F")
    return mod


def _run_in_subprocess(backend: str, code: str, payload: dict):
    """Run ``code`` in a fresh process so the cached backend env var applies."""
    env = os.environ.copy()
    if backend is None:
        env.pop(_BACKEND_ENV, None)
    else:
        env[_BACKEND_ENV] = backend
    data = pickle.dumps(payload)
    proc = subprocess.run(
        [sys.executable, "-c", code],
        input=data,
        capture_output=True,
        env=env,
        check=True,
    )
    return pickle.loads(proc.stdout)


def _run_backends(mod, monkeypatch, run, *, avx2_code=None, payload=None):
    """Run the same call under the AVX-512, AVX2 and scalar backends."""
    results = {}
    try:
        mod.set_force_scalar(False)
        results["avx512"] = run()
        if avx2_code is not None:
            results["avx2"] = _run_in_subprocess("avx2", avx2_code, payload)
        else:
            monkeypatch.setenv(_BACKEND_ENV, "avx2")
            results["avx2"] = run()
        mod.set_force_scalar(True)
        results["scalar"] = run()
    finally:
        mod.set_force_scalar(False)
        monkeypatch.delenv(_BACKEND_ENV, raising=False)
    return results


def _assert_three_way_equal(results, label):
    scalar = results["scalar"]
    for name in ("avx2", "avx512"):
        assert len(results[name]) == len(scalar), f"{label}: {name} result count"
        for idx, (got, want) in enumerate(zip(results[name], scalar)):
            assert np.array_equal(
                np.ascontiguousarray(got).view(np.uint8),
                np.ascontiguousarray(want).view(np.uint8),
            ), f"{label}: {name} differs from scalar at {idx}"
    for idx, (wide, narrow) in enumerate(zip(results["avx512"], results["avx2"])):
        assert np.array_equal(
            np.ascontiguousarray(wide).view(np.uint8),
            np.ascontiguousarray(narrow).view(np.uint8),
        ), f"{label}: avx512 differs from avx2 at {idx}"


@pytest.mark.parametrize("w", [9, 17, 33, 129])
def test_pyramid_kernels_avx512_vs_avx2_vs_scalar(monkeypatch, w):
    mod = _require_avx512()
    rng = np.random.default_rng(77 + w)
    h = 33
    raw = rng.integers(0, 65536, (h, w, 3), dtype=np.uint16)
    target = rng.random((h, w, 3), dtype=np.float32)
    ch, cw = (h + 1) // 2, (w + 1) // 2

    def run():
        coarse = np.empty((ch, cw, 3), dtype=np.float32)
        scratch_down = np.empty((h, cw, 3), dtype=np.float32)
        mod.of_pyr_down_from_raw(raw, coarse, scratch_down, 1.0 / 65535.0, 0, ch)
        w0 = np.empty((h, w), dtype=np.uint16)
        scratch_up = np.empty((ch, w, 3), dtype=np.float32)
        mod.of_pyr_level0_weights_from_raw(coarse, raw, w0, scratch_up, 1.0 / 65535.0, 0, h)
        w1 = np.empty((h, w), dtype=np.uint16)
        target_det = target.copy()
        mod.of_pyr_detail_weight_f32(coarse, target_det, w1, scratch_up, 0, h)
        recon = target.copy()
        mod.of_pyr_reconstruct_f32(coarse, recon, scratch_up, 0, h)
        return coarse, w0, target_det, w1, recon

    avx2_code = (
        "import pickle, sys, numpy as np\n"
        "from core import _native\n"
        "mod = _native.load_native(); mod.set_force_scalar(False)\n"
        "p = pickle.loads(sys.stdin.buffer.read())\n"
        "raw, target, ch, cw, h, w = p['raw'], p['target'], p['ch'], p['cw'], p['h'], p['w']\n"
        "coarse = np.empty((ch, cw, 3), dtype=np.float32)\n"
        "scratch_down = np.empty((h, cw, 3), dtype=np.float32)\n"
        "mod.of_pyr_down_from_raw(raw, coarse, scratch_down, 1.0 / 65535.0, 0, ch)\n"
        "w0 = np.empty((h, w), dtype=np.uint16)\n"
        "scratch_up = np.empty((ch, w, 3), dtype=np.float32)\n"
        "mod.of_pyr_level0_weights_from_raw(coarse, raw, w0, scratch_up, 1.0 / 65535.0, 0, h)\n"
        "w1 = np.empty((h, w), dtype=np.uint16)\n"
        "target_det = target.copy()\n"
        "mod.of_pyr_detail_weight_f32(coarse, target_det, w1, scratch_up, 0, h)\n"
        "recon = target.copy()\n"
        "mod.of_pyr_reconstruct_f32(coarse, recon, scratch_up, 0, h)\n"
        "sys.stdout.buffer.write(pickle.dumps((coarse, w0, target_det, w1, recon)))\n"
    )
    payload = {"raw": raw, "target": target, "ch": ch, "cw": cw, "h": h, "w": w}
    _assert_three_way_equal(_run_backends(mod, monkeypatch, run, avx2_code=avx2_code, payload=payload), f"pyr {w}")


@pytest.mark.parametrize("w", [17, 129, 2049])
def test_pyramid_down_f32_backends_match_scalar(monkeypatch, w):
    """The downsample rows are AVX2-only; pinning AVX-512 must change nothing."""
    mod = _require_avx512()
    rng = np.random.default_rng(1234 + w)
    h = 15
    ch, cw = (h + 1) // 2, (w + 1) // 2
    src3 = rng.uniform(-50.0, 65600.0, size=(h, w, 3)).astype(np.float32)
    src1 = rng.uniform(-50.0, 65600.0, size=(h, w)).astype(np.float32)

    def run():
        d3 = np.empty((ch, cw, 3), dtype=np.float32)
        d1 = np.empty((ch, cw), dtype=np.float32)
        sc3 = np.empty((h, cw, 3), dtype=np.float32)
        sc1 = np.empty((h, cw), dtype=np.float32)
        mod.of_pyr_down_f32(src3, d3, sc3, 0, ch)
        mod.of_pyr_down_f32(src1, d1, sc1, 0, ch)
        return d3, d1

    avx2_code = (
        "import pickle, sys, numpy as np\n"
        "from core import _native\n"
        "mod = _native.load_native(); mod.set_force_scalar(False)\n"
        "p = pickle.loads(sys.stdin.buffer.read())\n"
        "src3, src1, ch, cw, h = p['src3'], p['src1'], p['ch'], p['cw'], p['h']\n"
        "d3 = np.empty((ch, cw, 3), dtype=np.float32)\n"
        "d1 = np.empty((ch, cw), dtype=np.float32)\n"
        "sc3 = np.empty((h, cw, 3), dtype=np.float32)\n"
        "sc1 = np.empty((h, cw), dtype=np.float32)\n"
        "mod.of_pyr_down_f32(src3, d3, sc3, 0, ch)\n"
        "mod.of_pyr_down_f32(src1, d1, sc1, 0, ch)\n"
        "sys.stdout.buffer.write(pickle.dumps((d3, d1)))\n"
    )
    payload = {"src3": src3, "src1": src1, "ch": ch, "cw": cw, "h": h}
    _assert_three_way_equal(_run_backends(mod, monkeypatch, run, avx2_code=avx2_code, payload=payload), f"pyr down {w}")


@pytest.mark.parametrize("w", [9, 129, 2049])
def test_pyramid_reconstruct_and_output_backends_match_scalar(monkeypatch, w):
    """The up kernels and u8 output are AVX-512 dispatched; the f32 output is AVX2."""
    mod = _require_avx512()
    rng = np.random.default_rng(4321 + w)
    h = 11
    ch, cw = (h + 1) // 2, (w + 1) // 2
    coarse3 = rng.uniform(0.0, 65535.0, size=(ch, cw, 3)).astype(np.float32)
    coarse1 = rng.uniform(0.0, 65535.0, size=(ch, cw)).astype(np.float32)
    target3 = rng.uniform(0.0, 65535.0, size=(h, w, 3)).astype(np.float32)
    target1 = rng.uniform(0.0, 65535.0, size=(h, w)).astype(np.float32)
    # Special values exercise the clamp/round contract of the output kernels.
    out_src = rng.uniform(-0.5, 1.5, size=(h, w, 3)).astype(np.float32)
    out_src[0, :6, 0] = [-0.0, np.inf, -np.inf, -1.0, 2.0, 0.5]

    def run():
        rec3 = target3.copy()
        rec1 = target1.copy()
        sc3 = np.empty((ch, w, 3), dtype=np.float32)
        sc1 = np.empty((ch, w), dtype=np.float32)
        mod.of_pyr_reconstruct_f32(coarse3, rec3, sc3, 0, h)
        mod.of_pyr_reconstruct_f32(coarse1, rec1, sc1, 0, h)
        u8 = np.empty((h, w, 3), dtype=np.uint8)
        f32 = np.empty((h, w, 3), dtype=np.float32)
        mod.of_pyr_output_f32(out_src, u8, True, 0, h)
        mod.of_pyr_output_f32(out_src, f32, False, 0, h)
        return rec3, rec1, u8, f32

    avx2_code = (
        "import pickle, sys, numpy as np\n"
        "from core import _native\n"
        "mod = _native.load_native(); mod.set_force_scalar(False)\n"
        "p = pickle.loads(sys.stdin.buffer.read())\n"
        "coarse3, coarse1, target3, target1, out_src = p['coarse3'], p['coarse1'], p['target3'], p['target1'], p['out_src']\n"
        "ch, h, w = p['ch'], p['h'], p['w']\n"
        "rec3, rec1 = target3.copy(), target1.copy()\n"
        "sc3 = np.empty((ch, w, 3), dtype=np.float32)\n"
        "sc1 = np.empty((ch, w), dtype=np.float32)\n"
        "mod.of_pyr_reconstruct_f32(coarse3, rec3, sc3, 0, h)\n"
        "mod.of_pyr_reconstruct_f32(coarse1, rec1, sc1, 0, h)\n"
        "u8 = np.empty((h, w, 3), dtype=np.uint8)\n"
        "f32 = np.empty((h, w, 3), dtype=np.float32)\n"
        "mod.of_pyr_output_f32(out_src, u8, True, 0, h)\n"
        "mod.of_pyr_output_f32(out_src, f32, False, 0, h)\n"
        "sys.stdout.buffer.write(pickle.dumps((rec3, rec1, u8, f32)))\n"
    )
    payload = {"coarse3": coarse3, "coarse1": coarse1, "target3": target3, "target1": target1, "out_src": out_src, "ch": ch, "h": h, "w": w}
    _assert_three_way_equal(_run_backends(mod, monkeypatch, run, avx2_code=avx2_code, payload=payload), f"pyr up/out {w}")


def test_avx2_backend_pin_matches_default(monkeypatch):
    """Pinning the backend to avx2 must reproduce the default dispatch output."""
    mod = _require_avx512()
    rng = np.random.default_rng(99)
    src = rng.uniform(-0.5, 1.5, size=(7, 257, 3)).astype(np.float32)

    monkeypatch.delenv(_BACKEND_ENV, raising=False)
    default_u8 = np.empty(src.shape, dtype=np.uint8)
    mod.of_pyr_output_f32(src, default_u8, True, 0, src.shape[0])

    avx2_u8 = _run_in_subprocess(
        "avx2",
        "import pickle, sys, numpy as np\n"
        "from core import _native\n"
        "src = pickle.loads(sys.stdin.buffer.read())['src']\n"
        "mod = _native.load_native(); mod.set_force_scalar(False)\n"
        "out = np.empty(src.shape, dtype=np.uint8)\n"
        "mod.of_pyr_output_f32(src, out, True, 0, src.shape[0])\n"
        "sys.stdout.buffer.write(pickle.dumps(out))\n",
        {"src": src},
    )
    np.testing.assert_array_equal(default_u8, avx2_u8)
