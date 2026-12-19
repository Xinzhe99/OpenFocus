"""Tests for the self-contained fusion_methods._dtcwt_transform module."""
from __future__ import annotations

import json
import subprocess
import sys

import numpy as np
import pytest

from fusion_methods import _dtcwt_transform as dtcwt_mod


@pytest.mark.parametrize("shape", [(16, 16), (33, 39), (65, 67), (7, 9), (2, 2)])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("nlevels", [0, 1, 2, 4])
def test_forward_inverse_roundtrip_exact(shape, dtype, nlevels):
    rng = np.random.default_rng(123)
    x = rng.standard_normal(shape).astype(dtype)
    tr = dtcwt_mod.Transform2d()
    pyr = tr.forward(x, nlevels=nlevels, include_scale=True)
    assert len(pyr.highpasses) == nlevels
    assert pyr.scales is not None and len(pyr.scales) == nlevels
    expected_complex = np.complex64 if dtype == np.float32 else np.complex128
    for hp in pyr.highpasses:
        assert hp.dtype == expected_complex
        assert hp.shape[2] == 6
    rec = tr.inverse(pyr)
    atol = 1e-4 if dtype == np.float32 else 1e-7
    np.testing.assert_allclose(rec[:shape[0], :shape[1]], x, atol=atol, rtol=0)


def test_gain_mask_zeroes_highpasses():
    rng = np.random.default_rng(5)
    x = rng.standard_normal((32, 32)).astype(np.float64)
    tr = dtcwt_mod.Transform2d()
    pyr = tr.forward(x, nlevels=2)
    zero_gain = np.zeros((6, 2), dtype=np.float64)
    rec = tr.inverse(pyr, gain_mask=zero_gain)
    assert rec.shape == (32, 32)
    assert np.isfinite(rec).all()
    assert np.std(rec) < np.std(x)


def test_dtcwt_fusion_and_depth_run_with_scipy_and_third_party_dtcwt_blocked():
    script = "\n".join([
        "import json, sys",
        "for mod in ('scipy', 'dtcwt', 'six'):",
        "    sys.modules[mod] = None",
        "import numpy as np",
        "from fusion_methods.dtcwt import _dtcwt_impl",
        "from core.depth_map import compute_focus_index",
        "rng = np.random.default_rng(42)",
        "frames = [rng.integers(0, 256, (34, 38, 3), dtype=np.uint8) for _ in range(3)]",
        "fused = _dtcwt_impl(frames, None, 2, False, thread_count=1)",
        "depth = compute_focus_index(frames, 'dtcwt', {'N': 2}, thread_count=1)",
        "assert fused.shape == (34, 38, 3) and fused.dtype == np.uint8",
        "assert depth.shape == (34, 38)",
        "print(json.dumps({'ok': True}))",
    ])
    proc = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, timeout=120)
    assert proc.returncode == 0, proc.stderr
    assert json.loads(proc.stdout.strip().splitlines()[-1])["ok"] is True
