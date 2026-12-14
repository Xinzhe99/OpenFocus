"""Bounded DTCWT memory: O(1) lowpass weights, compiler-free tiers, native bindings."""
from __future__ import annotations

import contextlib
import pathlib
import re
import sys
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from fusion_methods import _dtcwt_kernels
from fusion_methods import dtcwt as module
import fusion_methods._dtcwt_native  # noqa: F401 - keep the module cached for save/restore

pytestmark = pytest.mark.skipif(module.dtcwt is None, reason="dtcwt backend not installed")

# Modules whose fresh import must observe the blocked compiler runtime.
_COMPILER_MODULES = (
    "fusion_methods._depth_kernel",
    "fusion_methods._dtcwt_native",
    "fusion_methods._dtcwt_kernels",
)


@contextlib.contextmanager
def _numba_blocked(fresh=_COMPILER_MODULES):
    """Block ``import numba`` and force the listed modules to re-import.

    ``from package import submodule`` prefers the package attribute over
    sys.modules, so both the registry entry and the attribute are removed
    for the duration and both are restored afterwards.
    """
    saved = {}
    for name in fresh:
        module_obj = sys.modules.pop(name, None)
        package, _, attribute = name.rpartition(".")
        parent = sys.modules.get(package)
        if parent is not None:
            parent.__dict__.pop(attribute, None)
        saved[name] = (module_obj, parent, attribute)
    saved_numba = sys.modules.get("numba")
    sys.modules["numba"] = None
    _dtcwt_kernels._compiled_vote.cache_clear()
    try:
        yield
    finally:
        for name, (module_obj, parent, attribute) in saved.items():
            sys.modules.pop(name, None)
            if parent is not None:
                parent.__dict__.pop(attribute, None)
            if module_obj is not None:
                sys.modules[name] = module_obj
                if parent is not None:
                    setattr(parent, attribute, module_obj)
        sys.modules["numba"] = saved_numba
        _dtcwt_kernels._compiled_vote.cache_clear()


def _focus_stack(count: int, shape: tuple, dtype=np.uint8, channels: int = 3,
                 seed: int = 4019) -> list:
    rng = np.random.default_rng(seed)
    height, width = shape
    texture = rng.integers(0, 256, (height, width), dtype=np.uint8)
    blur = cv2.GaussianBlur(texture, (15, 15), 0)
    frames = []
    for k in range(count):
        band = np.zeros((height, width), dtype=bool)
        band[(k * height) // count:((k + 1) * height) // count, :] = True
        gray = np.where(band, texture, blur)
        arr = gray if channels == 1 else cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        frames.append(arr.astype(np.uint16) * 257 if dtype == np.uint16 else arr)
    return frames


# ---------------------------------------------------------------------------
# 1. O(1) lowpass weights
# ---------------------------------------------------------------------------

def test_compute_lp_weights_is_o1_and_exact(monkeypatch):
    n_frames = 20
    rng = np.random.default_rng(11)
    coarse = rng.integers(0, n_frames, (11, 15)).astype(np.int32)
    lp_shape = (9, 13)
    active_lp = [k % 4 != 3 for k in range(n_frames)]

    stored, framed = [], []
    real_transient = module.create_transient_frame
    monkeypatch.setattr(module, "store_frame", lambda image, **kw: stored.append(image))
    monkeypatch.setattr(module, "create_transient_frame",
                        lambda shape, dtype, **kw: (framed.append(tuple(shape)),
                                                    real_transient(shape, dtype))[1])
    weights = module._compute_lp_weights(coarse, n_frames, lp_shape, active_lp, None,
                                         transient=True)

    # One managed plane (the retained sum) regardless of the frame count, and
    # no stored per-frame weight planes at all.
    assert stored == []
    assert framed == [lp_shape]
    assert not isinstance(weights, list)

    lp_size = (lp_shape[1], lp_shape[0])
    total = np.zeros(lp_shape, dtype=np.float32)
    blurs = {}
    for k in range(n_frames):
        if not active_lp[k]:
            continue
        mask = cv2.resize((coarse == k).astype(np.float32), lp_size, interpolation=cv2.INTER_LINEAR)
        blur = cv2.GaussianBlur(mask, (0, 0), 1.5)
        blurs[k] = blur
        total += blur
    np.maximum(total, 1e-6, out=total)

    for k in range(n_frames):
        got = weights[k]
        if not active_lp[k]:
            assert got is None
            continue
        assert got.dtype == np.float32 and got.shape == lp_shape
        np.testing.assert_array_equal(got, blurs[k] / total)
    # Repeated lazy access allocates no additional managed planes.
    assert framed == [lp_shape]
    assert stored == []


def test_compute_lp_weights_all_inactive_and_legacy_all_active():
    coarse = np.zeros((5, 6), dtype=np.int32)
    inactive = module._compute_lp_weights(coarse, 3, (4, 5), [False, False, False], None)
    assert all(inactive[k] is None for k in range(3))

    active = module._compute_lp_weights(coarse, 4, (4, 5), None, None)
    assert all(active[k] is not None for k in range(4))
    assert np.all(active[0] >= 0.0)


def test_prefetch_slots_allow_up_to_four_within_budget(monkeypatch):
    from core import resource_policy

    small = SimpleNamespace(shape=(8, 8, 3), ndim=3, dtype=np.uint8)
    images = [small, small]
    monkeypatch.setattr(resource_policy, "probe_memory", lambda: SimpleNamespace(ram_known=True))

    monkeypatch.setattr(resource_policy, "ram_ceiling", lambda snap: 8 * 1024 ** 3)
    assert module._dtcwt_prefetch_slots(images, True, SimpleNamespace(ram_budget=0)) == 4

    # The 512 MiB byte ceiling binds before the four-slot ceiling.
    big = SimpleNamespace(shape=(200 * 1024 * 1024 // 3, 1, 3), ndim=3, dtype=np.uint8)
    monkeypatch.setattr(resource_policy, "ram_ceiling", lambda snap: 4 * 512 * 1024 ** 2)
    assert module._dtcwt_prefetch_slots([big, big], True, SimpleNamespace(ram_budget=0)) == 2

    # A quarter of the headroom affords exactly one frame.
    monkeypatch.setattr(resource_policy, "ram_ceiling", lambda snap: 800 * 1024 ** 2)
    assert module._dtcwt_prefetch_slots([big, big], True, SimpleNamespace(ram_budget=0)) == 1

    monkeypatch.setattr(resource_policy, "ram_ceiling", lambda snap: 0)
    assert module._dtcwt_prefetch_slots(images, True, SimpleNamespace(ram_budget=0)) == 0
    assert module._dtcwt_prefetch_slots(images, False, SimpleNamespace(ram_budget=0)) == 0


# ---------------------------------------------------------------------------
# 2. Compiler-free dispatch tiers
# ---------------------------------------------------------------------------

def test_consistent_vote_without_numba():
    labels = np.array([
        [0, 0, 1, 1, 2],
        [0, 1, 1, 2, 2],
        [2, 2, 1, 0, 0],
        [1, 1, 0, 0, 2],
        [2, 0, 1, 2, 0],
    ], dtype=np.int32)
    expected = np.zeros_like(labels)
    _dtcwt_kernels._vote(labels, expected, 0, labels.shape[0])

    with _numba_blocked(fresh=("fusion_methods._depth_kernel",)):
        vote = _dtcwt_kernels.consistent_vote()
        actual = np.zeros_like(labels)
        vote(labels, actual, 0, labels.shape[0])
    np.testing.assert_array_equal(actual, expected)


def test_engine_unavailable_without_numba_or_native(monkeypatch):
    from core import _native
    # Block both compiler tiers: the DCT engine must degrade to pure NumPy even
    # once the native extension exports the of_dtcwt_* kernels.
    monkeypatch.setattr(_native, "load_native", lambda: None)
    with _numba_blocked():
        import fusion_methods._dtcwt_native as fresh_native
        assert fresh_native._NATIVE_KERNELS is None
        assert fresh_native._HAS_NUMBA is False
        assert fresh_native.get_engine() is None


@pytest.mark.parametrize("dtype,channels", [(np.uint8, 3), (np.uint8, 1),
                                            (np.uint16, 3), (np.uint16, 1)])
@pytest.mark.parametrize("nlevels", [3, 4])
def test_dtcwt_impl_parity_with_numba_blocked(dtype, channels, nlevels):
    frames = _focus_stack(3, (37, 53), dtype=dtype, channels=channels)
    expected = module._dtcwt_impl(frames, None, nlevels, False, thread_count=1)
    with _numba_blocked():
        actual = module._dtcwt_impl(frames, None, nlevels, False, thread_count=1)
    np.testing.assert_array_equal(actual, expected)


def test_dtcwt_impl_parity_odd_shapes_and_deep_stack():
    frames = _focus_stack(5, (41, 29), dtype=np.uint8, channels=3, seed=77)
    expected = module._dtcwt_impl(frames, None, 3, False, thread_count=2)
    with _numba_blocked():
        actual = module._dtcwt_impl(frames, None, 3, False, thread_count=2)
    np.testing.assert_array_equal(actual, expected)


# ---------------------------------------------------------------------------
# 3. Native kernel binding structure
# ---------------------------------------------------------------------------

def test_native_kernel_bindings_cover_python_references():
    root = pathlib.Path(__file__).resolve().parents[1]
    header = (root / "cpp" / "dtcwt_kernels.hpp").read_text(encoding="utf-8")
    source = (root / "cpp" / "dtcwt_kernels.cpp").read_text(encoding="utf-8")

    assert "namespace openfocus" in header
    assert re.search(r"void\s+register_dtcwt_kernels\s*\(\s*nanobind::module_\s*&\s*m\s*\)", header)
    assert "void register_dtcwt_kernels(nb::module_& m)" in source

    bound = set(re.findall(r'm\.def\(\s*"(of_dtcwt_[A-Za-z0-9_]+)"', source))
    referenced = set()
    for relative in ("fusion_methods/_dtcwt_kernels.py", "fusion_methods/_dtcwt_native.py"):
        text = (root / relative).read_text(encoding="utf-8")
        referenced |= set(re.findall(r'"(of_dtcwt_[A-Za-z0-9_]+)"', text))
    assert referenced
    assert referenced <= bound, sorted(referenced - bound)
    assert bound <= referenced, sorted(bound - referenced)
    # Every bound wrapper releases the GIL around its kernel call.
    assert source.count("nb::gil_scoped_release") >= len(bound)