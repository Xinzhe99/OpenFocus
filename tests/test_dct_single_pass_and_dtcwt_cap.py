"""Single-pass DCT fusion and the DTCWT 8K single-channel cap."""
from __future__ import annotations

from types import SimpleNamespace

import cv2
import numpy as np

from fusion_methods import dct as dct_mod
from fusion_methods.dct import dct_focus_stack_fusion
from fusion_methods.dtcwt import _choose_channel_groups


def _frames(with_patch: bool):
    rng = np.random.default_rng(7)
    base = rng.integers(0, 256, (64, 96, 3), dtype=np.uint8)
    frames = [base]
    for _ in range(5):
        frames.append(cv2.GaussianBlur(base, (9, 9), 3.0))
    if with_patch:
        block = frames[1][16:24, 24:32]
        yy, xx = np.mgrid[0:8, 0:8]
        block[:] = np.where((xx + yy) % 2 == 0, 255, 0).astype(np.uint8)[..., None]
    return [frame.copy() for frame in frames]


def _count_resolves(monkeypatch):
    calls = []
    real = dct_mod.resolve_uncached

    def counting(source, should_cancel=None):
        calls.append(source)
        return real(source, should_cancel=should_cancel)

    monkeypatch.setattr(dct_mod, "resolve_uncached", counting)
    return calls


def _two_pass_reference(frames, block_size=8, kernel_size=3):
    """The original two-pass algorithm, replayed through the same kernels."""
    from core.frame_storage import create_frame
    from fusion_methods import _dct_kernels as kernels

    height, width = frames[0].shape[:2]
    map_h = (height + block_size - 1) // block_size
    map_w = (width + block_size - 1) // block_size
    max_var = np.full((map_h, map_w), -1.0, dtype=np.float32)
    best_idx = np.zeros((map_h, map_w), dtype=np.int32)
    for idx, frame in enumerate(frames):
        var_map = np.empty((map_h, map_w), dtype=np.float32)
        kernels.block_variance_bgr_u8(np.ascontiguousarray(frame), height, width, block_size, var_map)
        kernels.argmax_update_blocks(var_map, max_var, best_idx, idx)
    tmp = np.empty_like(best_idx)
    kernels.median_filter_i32(best_idx, tmp, kernel_size)
    kernels.median_filter_i32(tmp, best_idx, kernel_size)
    out = create_frame((height, width, 3), np.uint8)
    out[...] = 0
    for idx in sorted({int(value) for value in np.unique(best_idx)}):
        kernels.copy_selected_blocks(np.ascontiguousarray(frames[idx]), best_idx, out,
                                     height, width, block_size, idx, False)
    return np.asarray(out)


def test_no_flips_skips_second_pass(monkeypatch):
    frames = _frames(with_patch=False)
    calls = _count_resolves(monkeypatch)
    out = dct_focus_stack_fusion(frames, block_size=8, kernel_size=3, thread_count=1)
    assert len(calls) == len(frames)
    np.testing.assert_array_equal(out, _two_pass_reference(frames))


def test_flips_revisit_only_dirty_frames(monkeypatch):
    frames = _frames(with_patch=True)
    calls = _count_resolves(monkeypatch)
    out = dct_focus_stack_fusion(frames, block_size=8, kernel_size=3, thread_count=1)
    assert len(calls) < 2 * len(frames)
    np.testing.assert_array_equal(out, _two_pass_reference(frames))


def test_disk_memmap_frames_use_frame_region_and_match(monkeypatch):
    from core.frame_storage import create_frame

    plain = _frames(with_patch=True)
    region_calls = []
    real_region = dct_mod.frame_region

    def counting_region(image, *args, **kwargs):
        region_calls.append(image)
        return real_region(image, *args, **kwargs)

    monkeypatch.setattr(dct_mod, "frame_region", counting_region)
    mapped = []
    for frame in plain:
        view = create_frame(frame.shape, frame.dtype)
        view[...] = frame
        mapped.append(view)
    out = dct_focus_stack_fusion(mapped, block_size=8, kernel_size=3, thread_count=1)
    assert region_calls
    np.testing.assert_array_equal(out, _two_pass_reference(plain))


def _standin_plans(height, width, nlevels):
    r0, c0 = height + (height & 1), width + (width & 1)
    plans = [SimpleNamespace(hp_h=r0 >> 1, hp_w=c0 >> 1, lolo_r=r0, lolo_c=c0)]
    prev_r, prev_c = r0, c0
    for _ in range(1, nlevels):
        pad_r = prev_r + (2 if prev_r % 4 != 0 else 0)
        pad_c = prev_c + (2 if prev_c % 4 != 0 else 0)
        lr, lc = pad_r >> 1, pad_c >> 1
        plans.append(SimpleNamespace(hp_h=lr >> 1, hp_w=lc >> 1, lolo_r=lr, lolo_c=lc))
        prev_r, prev_c = lr, lc
    return plans


def test_dtcwt_channel_groups_8k_single_and_4k_merged():
    plan = SimpleNamespace(ram_budget=8 * 1024 ** 3)
    assert _choose_channel_groups(False, _standin_plans(5464, 8192, 3), plan,
                                  has_lazy=True, single_workspace=True) == ((0,), (1,), (2,))
    assert _choose_channel_groups(False, _standin_plans(2160, 3840, 3), plan,
                                  has_lazy=True, single_workspace=True) == ((0, 1, 2),)