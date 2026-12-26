"""Sparse Top-K tiled StackMFF V4 selection, end-to-end tiling, and focus remap."""
from __future__ import annotations

import numpy as np
import pytest

from core.multi_focus_fusion import MultiFocusFusion, is_ai_fusion_available

H, W = 128, 256
BLOCK = 128
LEFT_TILE = (0, 0, 128, 128)
RIGHT_TILE = (128, 0, 256, 128)
TILES = [LEFT_TILE, RIGHT_TILE]


def _focus_stack(n=32, h=H, w=W):
    """Position-dependent focus: frames 2-6 sharp on the left, 24-28 on the right, peak at 4 / 26."""
    import cv2
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    left = xx < (w // 2)
    texture = np.sin(xx * 1.1) * np.cos(yy * 1.1)
    amp = {}
    for i, a in ((2, 0.35), (3, 0.7), (4, 1.0), (5, 0.7), (6, 0.35)):
        amp[i] = a
    for i, a in ((24, 0.35), (25, 0.7), (26, 1.0), (27, 0.7), (28, 0.35)):
        amp[i] = a
    frames = []
    for i in range(n):
        img = 60.0 + 8.0 * np.sin(yy * 0.05)
        strength = amp.get(i)
        if strength is not None:
            mask = left if i <= 6 else ~left
            img = img + strength * 110.0 * texture * mask
        gray = np.clip(img, 0, 255).astype(np.uint8)
        frames.append(cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR))
    return frames


def _sharpness_probs(planes):
    """Softmax over frames of a per-pixel gradient-magnitude focus logit -> [1, N, h, w].

    The gradient magnitude is scaled into a logit-like range so the in-focus frame
    dominates the way a trained model's logits do (normalized diffs alone are too soft).
    """
    arr = planes[0].astype(np.float32)
    gx = np.abs(np.diff(arr, axis=1, prepend=arr[:, :1, :]))
    gy = np.abs(np.diff(arr, axis=2, prepend=arr[:, :, :1]))
    score = (gx + gy) * 30.0
    top = score.max(axis=0, keepdims=True)
    exp = np.exp(score - top)
    return (exp / exp.sum(axis=0, keepdims=True))[None].astype(np.float32)


def test_select_tile_active_frames_picks_per_region_focus():
    from fusion_methods._stackmff_v4_sparse import select_tile_active_frames

    frames = [np.zeros((H, W, 3), np.uint8) for _ in range(32)]
    probs = np.full((32, H, W), 0.01, np.float32)
    for idx, value in ((3, 0.8), (4, 1.0), (5, 0.8)):
        probs[idx, :, 0:W // 2] = value
    for idx, value in ((25, 0.8), (26, 1.0), (27, 0.8)):
        probs[idx, :, W // 2:] = value

    selected = select_tile_active_frames(frames, TILES, None, False, 'soft', preview_probs=probs)

    assert selected is not None and len(selected) == 2
    left, right = selected
    assert len(left) <= 10 and len(right) <= 10          # K << 32 on each tile
    assert set(left) <= set(range(1, 8))                  # left focuses near [2..6]
    assert set(right) <= set(range(23, 30))               # right focuses near [24..28]
    assert {3, 4, 5} & set(left)
    assert {25, 26, 27} & set(right)


def test_sparse_gate_and_cancel():
    from core.registration import RegistrationCancelled
    from fusion_methods._stackmff_v4_sparse import select_tile_active_frames

    shallow = [np.zeros((64, 64, 3), np.uint8) for _ in range(8)]
    shallow_tiles = [(0, 0, 32, 32), (32, 0, 64, 32)]
    assert select_tile_active_frames(shallow, shallow_tiles, None, False, 'soft',
                                     preview_probs=np.zeros((8, 64, 64), np.float32)) is None

    deep = [np.zeros((64, 64, 3), np.uint8) for _ in range(32)]
    single = [(0, 0, 64, 64)]
    assert select_tile_active_frames(deep, single, None, False, 'soft',
                                     preview_probs=np.zeros((32, 64, 64), np.float32)) is None

    tiles = [(0, 0, 32, 32), (32, 0, 64, 32)]
    with pytest.raises(RegistrationCancelled):
        select_tile_active_frames(deep, tiles, None, False, 'soft', should_cancel=lambda: True,
                                  preview_probs=np.full((32, 64, 64), 0.5, np.float32))


def test_sparse_preview_gate_resource_limit_falls_back_to_dense(monkeypatch):
    """Issue 809: 29 frames at 1525x2033 on an 8 GB machine with 1.27 GB free plan a
    smaller tile for the sparse stack; the 768 px preview gate then admits its own
    full-stack forward, which does not fit the 100 MB commit budget, and the sparse path
    must fall back to dense tiling instead of propagating ResourceLimitError."""
    from core import resource_policy as policy
    from core.multi_focus_fusion import MultiFocusFusion

    height, width = 2033, 1525
    frames = [np.zeros((height, width, 3), np.uint8) for _ in range(29)]
    snap = policy.ResourceSnapshot(available_ram=1_273_741_312, total_ram=8_345_964_544,
                                   physical_cores=8, logical_cpus=8, device_kind='CPU',
                                   commit_headroom=100 * 1024 * 1024)
    monkeypatch.setattr(policy, 'probe_memory', lambda: snap)
    monkeypatch.setattr(policy, 'probe_resources', lambda *a, **k: snap)

    planned = {}
    original_plan = policy.plan_neural_tiles

    def spy_plan(frame_count, *args, **kwargs):
        block, plan = original_plan(frame_count, *args, **kwargs)
        planned['block'] = block
        return block, plan

    monkeypatch.setattr(policy, 'plan_neural_tiles', spy_plan)
    fusion = MultiFocusFusion(algorithm='stackmffv4', use_gpu=False, exposure_match=False,
                              fusion_parameters={'mode': 'soft'})
    dense_calls = []
    monkeypatch.setattr(MultiFocusFusion, '_fuse_tiled_neural',
                        lambda self, *a, **kw: dense_calls.append(kw) or np.zeros((height, width, 3), np.uint8))

    fused = fusion._fuse_tiled_stackmffv4(frames, None, height, width, 3, 512, 0, mode='soft',
                                          model_path='stackmff_v4_flash.onnx')

    assert 64 <= planned['block'] < 512  # reduced block, still below the requested tile
    assert len(dense_calls) == 1
    assert fused.shape[:2] == (height, width)


@pytest.mark.skipif(not is_ai_fusion_available(), reason="ONNX Runtime not installed")
def test_sparse_e2e_runs_k_frames_per_tile_and_remapping_focus(monkeypatch):
    from core import resource_policy as policy
    from fusion_methods import neural_runtime, stackmffv4

    frames = _focus_stack()
    calls = []

    def _fake(planes, path, device, threads, sigma, cancel=None, **kwargs):
        calls.append(tuple(planes.shape))
        return _sharpness_probs(planes)

    monkeypatch.setattr(neural_runtime, 'probabilities', _fake)
    # Pin the RAM probe so admission does not depend on the host's free memory.
    snap = policy.ResourceSnapshot(available_ram=16 * 1024**3, total_ram=32 * 1024**3,
                                   free_vram=6 * 1024**3, total_vram=8 * 1024**3, device_kind="CPU")
    monkeypatch.setattr(policy, 'probe_resources', lambda dev="CPU": snap)
    fusion = MultiFocusFusion(algorithm='stackmffv4', use_gpu=False, exposure_match=False,
                              fusion_parameters={'mode': 'soft'})
    focus = {}
    sparse = fusion._fuse_tiled_stackmffv4(frames, None, H, W, 3, BLOCK, 0, mode='soft',
                                           focus_callback=lambda m, _s: focus.update(m=np.array(m)))

    assert calls[0][1] == 32                              # one global preview forward
    tile_calls = calls[1:]
    assert len(tile_calls) >= 2
    for shape in tile_calls:
        assert shape[1] <= 10                             # each tile fuses K << 32 frames

    calls.clear()
    dense = fusion._fuse_tiled_neural(frames, None, H, W, 3, BLOCK, 0, label='test',
                                      default_weights=stackmffv4.DEFAULT_WEIGHTS,
                                      mode_normalizer=stackmffv4.normalize_mode, mode='soft')
    assert all(shape[1] == 32 for shape in calls)         # dense feeds every frame per tile
    assert sparse.shape[:2] == (H, W)
    assert float(np.abs(sparse.astype(np.float32) - dense.astype(np.float32)).mean()) < 2.0

    focus_map = focus['m']
    assert abs(float(focus_map[H // 2, (3 * W) // 4]) - 26.0) < 3.0    # right half -> original frame 26
    assert abs(float(focus_map[H // 2, W // 4]) - 4.0) < 3.0           # left half -> original frame 4